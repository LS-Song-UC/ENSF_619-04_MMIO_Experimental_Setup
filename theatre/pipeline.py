"""One measured request: [StresSLM] -> Qwen -> [FLUX], with energy per stage.

Inside the window: feature extraction, transfers, every model call, and decoding to host memory.
Outside: loading models, warm-up, reading stimuli, writing files. Same boundary as DECISIONS.md D8.
All models stay loaded in every condition, so idle draw is the same everywhere.
"""
from __future__ import annotations

import os
import platform
import re
import secrets
import subprocess
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from PIL import Image

from mmio import device as dev
from mmio.conditions import Condition
from mmio.metering import derive, make_meter
from mmio.pipeline import StageError, _cpu_model, _pkg_version, _placement

from . import config as cfg
from . import records

PACKAGES = ("transformers", "diffusers", "peft", "accelerate", "codecarbon", "nvidia-ml-py", "huggingface-hub",
            "numpy", "librosa", "soundfile", "pillow", "zeus-apple-silicon")


def _git_state() -> str | None:
    r = subprocess.run(["git", "describe", "--always", "--dirty"], cwd=cfg.REPO_ROOT, capture_output=True, text=True)
    return r.stdout.strip() or None


def stage_seed(block_seed: int, stage: str) -> int:
    return int(np.random.SeedSequence([block_seed, cfg.SEED_STAGES[stage]]).generate_state(1)[0])


def resolve(request_id: int) -> tuple:
    """(mode, Condition): mode is 'main' for 1-16, else the control's name."""
    if request_id in cfg.CONTROLS:
        mode, cid = cfg.CONTROLS[request_id]
        return mode, Condition.from_id(cid)
    return "main", Condition.from_id(request_id)


def model_dir(name: str) -> str:
    """Local folder of a pinned checkpoint. A repo id with revision= is not enough offline: transformers looks up
    Qwen's speaker file without the revision and fails when no "main" ref is cached."""
    from huggingface_hub import snapshot_download
    repo, sha = cfg.MODELS[name]
    return snapshot_download(repo, revision=sha, local_files_only=True)


def heard_words(raw: str) -> str:
    words = re.findall(r"[a-z]+(?:'[a-z]+)*", raw.lower().replace("’", "'"))
    return " ".join(w for w in words if w not in cfg.ARTICLES)


def user_text(item: dict, mode: str, word: str | None) -> str:
    text = f'My line is: "{item["line"]}"'
    if word:
        text += cfg.NOTE.format(word=word)
    if mode == "written":
        text += cfg.WRITTEN_SCENE.format(scene=item["description"])
    return f"{text}\n{cfg.RULE}"


class StageMeter:
    """GPU energy per stage, read from the same hardware counter as the whole window."""

    def __init__(self, meter, device):
        self.meter, self.device, self.out = meter, device, {}
        self.apple = getattr(meter, "monitor", None)

    def run(self, name, fn):
        dev.synchronize(self.device)
        if self.apple:
            self.apple.begin_window("stage_" + name)
        else:
            e0 = self.meter.nvml_energy_mJ()
        t = time.perf_counter()
        try:
            return fn()
        except Exception as e:  # noqa: BLE001
            raise StageError(name, e) from e
        finally:
            dev.synchronize(self.device)
            self.add(f"t_{name}_s", time.perf_counter() - t)
            mj = self.apple.end_window("stage_" + name).gpu_mj if self.apple else self.meter.nvml_energy_mJ() - e0
            self.add(f"{name}_Wh", mj / 3.6e6)

    def add(self, key, value):
        self.out[key] = self.out.get(key, 0.0) + value  # summed over the requests of a group


class Session:
    def __init__(self, out_root: Path, items: list, skip: tuple = ()):
        self.device = dev.pick()
        self.skip = set(skip)  # smoke tests only: models left out to fit a small machine
        self.session_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + secrets.token_hex(2)
        self.out_dir = Path(out_root) / self.session_id
        (self.out_dir / "artifacts").mkdir(parents=True)
        self.n = 0
        self.stim = {}
        for it in items:
            audio, sr = sf.read(cfg.STIMULI / it["audio"]["path"], dtype="float32")
            assert sr == cfg.AUDIO_IN_RATE and audio.ndim == 1
            self.stim[it["id"]] = (audio, Image.open(cfg.STIMULI / it["image"]["path"]).convert("RGB"))
        load_s = self._load_models()
        dev.synchronize(self.device)
        self.meter = make_meter(self.device)
        self.manifest = {
            "session_id": self.session_id, "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "git": _git_state(),
            "hardware": {"meter": self.meter.describe(), "device": self.device, "power_state": dev.power_state(),
                         "cpu": _cpu_model(), "cpu_count": os.cpu_count(), "platform": platform.platform(),
                         "slurm": {k: v for k, v in os.environ.items() if k in (
                             "SLURM_JOB_ID", "SLURM_JOB_PARTITION", "SLURMD_NODENAME", "SLURM_CPUS_PER_TASK")}},
            "software": {"python": platform.python_version(), "torch": torch.__version__, "cuda": torch.version.cuda,
                         **{p: _pkg_version(p) for p in PACKAGES}},
            "models": {k: {"repo": r, "sha": s} for k, (r, s) in cfg.MODELS.items()}, "skipped": sorted(self.skip),
            "placement": {k: _placement(m) for k, m in self._modules().items()}, "load_s": load_s,
            "gpu_mem_after_load_GB": round(dev.allocated_bytes(self.device) / 1e9, 2),
            "frozen": records.frozen_settings(), "items": items, "idle_baseline": None, "warmup": None,
        }
        self.save_manifest()

    # ----------------------------------------------------------------- setup
    def _load_models(self) -> dict:
        from transformers import (AutoProcessor, Qwen2_5OmniForConditionalGeneration, Qwen2_5OmniProcessor,
                                  Qwen2AudioForConditionalGeneration)
        dtype, times = getattr(torch, cfg.DTYPE), {}
        self.qwen = self.listener = self.flux = None
        t = time.perf_counter()
        self.qwen = Qwen2_5OmniForConditionalGeneration.from_pretrained(
            model_dir("qwen"), torch_dtype=dtype, device_map=self.device, attn_implementation=cfg.ATTN).eval()
        self.qwen_proc = Qwen2_5OmniProcessor.from_pretrained(model_dir("qwen"))
        times["qwen"] = round(time.perf_counter() - t, 1)
        if "listener" not in self.skip:
            from peft import PeftModel
            t = time.perf_counter()
            base = Qwen2AudioForConditionalGeneration.from_pretrained(
                model_dir("listener_base"), torch_dtype=dtype, device_map=self.device, attn_implementation=cfg.ATTN)
            self.listener_proc = AutoProcessor.from_pretrained(model_dir("listener_base"))
            self.listener = PeftModel.from_pretrained(base, model_dir("listener")).to(self.device, dtype).eval()
            times["listener"] = round(time.perf_counter() - t, 1)
        if "flux" not in self.skip:
            from diffusers import Flux2KleinPipeline
            t = time.perf_counter()
            self.flux = Flux2KleinPipeline.from_pretrained(model_dir("flux"), torch_dtype=dtype).to(self.device)
            self.flux.set_progress_bar_config(disable=True)
            times["flux"] = round(time.perf_counter() - t, 1)
        return times

    def _modules(self) -> dict:
        m = {"qwen": self.qwen}
        if self.listener is not None:
            m["listener"] = self.listener
        if self.flux is not None:
            m |= {"flux_transformer": self.flux.transformer, "flux_text_encoder": self.flux.text_encoder,
                  "flux_vae": self.flux.vae}
        return m

    def save_manifest(self):
        records.write_json(self.out_dir / "session_manifest.json", self.manifest)

    def can_run(self, request_id: int) -> bool:
        mode, c = resolve(request_id)
        return not (("listener" in self.skip and c.speech_in and mode == "main") or ("flux" in self.skip and c.image_out))

    # ---------------------------------------------------------------- stages
    def _listen(self, item) -> str:
        p, audio = self.listener_proc, self.stim[item["id"]][0]
        conv = [{"role": "user", "content": [{"type": "audio", "audio_url": "clip"}, {
            "type": "text", "text": cfg.LISTENER_PROMPT.format(line=item["line"])}]}]
        x = p(text=[p.apply_chat_template(conv, add_generation_prompt=True, tokenize=False)], audio=[audio],
              sampling_rate=cfg.AUDIO_IN_RATE, return_tensors="pt", padding=True).to(self.device)
        x["input_features"] = x["input_features"].to(getattr(torch, cfg.DTYPE))
        g = self.listener.generate(**x, max_new_tokens=cfg.LISTENER_MAX_NEW, do_sample=False,
                                   top_p=None, top_k=None, temperature=None)
        return p.batch_decode(g[:, x["input_ids"].shape[1]:], skip_special_tokens=True)[0].strip()

    def _ask_qwen(self, item, cond, mode, word, seed) -> dict:
        audio, photo = self.stim[item["id"]]
        hears = mode == "direct"
        content = ([{"type": "audio", "audio": "clip"}] if hears else []) + \
                  ([{"type": "image", "image": "photo"}] if cond.image_in else []) + \
                  [{"type": "text", "text": user_text(item, mode, word)}]
        conv = [{"role": "system", "content": [{"type": "text", "text": cfg.SYSTEM_PROMPT}]},
                {"role": "user", "content": content}]
        p = self.qwen_proc
        x = p(text=p.apply_chat_template(conv, add_generation_prompt=True, tokenize=False),
              audio=[audio] if hears else None, images=[photo] if cond.image_in else None,
              return_tensors="pt", padding=True).to(self.qwen.device).to(self.qwen.dtype)
        torch.manual_seed(seed)
        r = self.qwen.generate(**x, return_audio=cond.speech_out, **cfg.QWEN_GEN)
        seq, wav = r if cond.speech_out else (r, None)
        n_in = int(x["input_ids"].shape[1])
        new = getattr(seq, "sequences", seq)[:, n_in:]
        out = {"answer": p.batch_decode(new, skip_special_tokens=True)[0].strip(), "input_tokens": n_in,
               "text_tokens": int(new.shape[1]),
               "text_truncated": int(new.shape[1]) >= cfg.QWEN_GEN["thinker_max_new_tokens"]}
        if wav is not None:
            out["speech"] = wav.reshape(-1).float().cpu().numpy()
        return out

    def _draw(self, answer, seed) -> tuple:
        prompt = cfg.IMAGE_PROMPT.format(answer=" ".join(answer.replace('"', "").split()))
        im = self.flux(prompt=prompt, generator=torch.Generator("cpu").manual_seed(seed), **cfg.FLUX_GEN).images[0]
        return prompt, im

    @torch.inference_mode()
    def _execute(self, item, cond, mode, seeds, out, sm=None) -> None:
        """Everything inside the measured window. Fills `out` so a failed request keeps its partial results."""
        sm = sm or StageMeter(self.meter, self.device)
        out["stages"] = sm.out
        word = item["stressed"] if mode == "written" else None
        if cond.speech_in and mode == "main":
            out["listener_raw"] = sm.run("listener", lambda: self._listen(item))
            out["heard"] = word = heard_words(out["listener_raw"])
        out.update(sm.run("qwen", lambda: self._ask_qwen(item, cond, mode, word or None, seeds["qwen"])))
        if cond.image_out:
            out["image_prompt"], out["image"] = sm.run("flux", lambda: self._draw(out["answer"], seeds["flux"]))

    # --------------------------------------------------------------- session
    def warmup(self, item, reps=1):
        """Run every path once, unrecorded: 16 uses all three models, 17 sends audio to Qwen, 1 is the bare path."""
        log, seeds = [], {k: stage_seed(0, k) for k in cfg.SEED_STAGES}
        for _ in range(reps):
            for rid in (r for r in (16, 14, 11, 17, 1) if self.can_run(r)):
                mode, cond = resolve(rid)
                out, t = {}, time.perf_counter()
                self._execute(item, cond, mode, seeds, out)
                log.append({"request_id": rid, "s": round(time.perf_counter() - t, 2), "answer": out["answer"]})
        self.manifest["warmup"] = log
        self.save_manifest()

    def idle_baseline(self, seconds=10.0) -> dict:
        """GPU draw with all models loaded and no work. Reported as context, never subtracted (D13)."""
        dev.synchronize(self.device)
        self.meter.start("meter_setup")  # the first window also pays for CodeCarbon's own setup: discard it
        self.meter.stop()
        self.manifest["hardware"]["meter"] = self.meter.describe()  # CodeCarbon lists its hardware only after a window
        self.meter.start("idle")
        time.sleep(seconds)
        raw = self.meter.stop()
        d = derive(raw)
        self.manifest["idle_baseline"] = {"seconds": seconds, **d, "raw": raw}
        self.save_manifest()
        return d

    def run_request(self, item, request_id, *, phase, block, position, block_seed, order_seed, retry_of=None,
                    repeat=1) -> dict:
        mode, cond = resolve(request_id)
        self.n += 1
        attempt = f"{self.session_id}-a{self.n:03d}"
        seeds = {k: stage_seed(block_seed, k) for k in cfg.SEED_STAGES}
        group, answers = cfg.GROUP_SIZES.get(request_id, 1), set()
        out, err, interrupted = {}, None, False
        stages = StageMeter(self.meter, self.device)
        dev.synchronize(self.device)
        dev.reset_peak_memory(self.device)
        self.meter.start(attempt)
        try:
            for _ in range(group):  # identical requests, same seeds; outputs of the last one are kept
                self._execute(item, cond, mode, seeds, out, stages)
                answers.add(out["answer"])
        except StageError as e:
            err = e
        except KeyboardInterrupt:
            interrupted = True  # record the attempt, then stop below
        finally:
            try:
                dev.synchronize(self.device)
            except Exception:  # noqa: BLE001 - a GPU fault must not lose the reading
                pass
            raw = self.meter.stop()

        art = self.out_dir / "artifacts" / attempt
        art.mkdir()
        paths, rel = {}, lambda p: str(p.relative_to(self.out_dir))
        if "answer" in out:
            (art / "answer.txt").write_text(out["answer"] + "\n")
        if "speech" in out:
            sf.write(art / "speech.wav", out["speech"], cfg.AUDIO_OUT_RATE)
            paths["audio_path"] = rel(art / "speech.wav")
        if "image" in out:
            out["image"].save(art / "illustration.png")
            paths["image_path"] = rel(art / "illustration.png")
        if err:
            (art / "error.txt").write_text(err.tb + "\n" + "".join(traceback.format_exception(err)))
        row = {
            "phase": phase, "session_id": self.session_id, "attempt_id": attempt, "retry_of": retry_of,
            "block": block, "position": position, "group_size": group, "condition_id": request_id, "mode": mode,
            **cond.flags(), "item": item["id"], "repeat": repeat, "scene": item["scene"], "stressed": item["stressed"],
            "target": item["target"], "order_seed": order_seed, "block_seed": block_seed,
            "status": "interrupted" if interrupted else "error" if err else "ok",
            "error_stage": err.stage if err else None,
            "error": str(err) if err else "KeyboardInterrupt" if interrupted else None,
            **derive(raw), **out.get("stages", {}),
            "distinct_answers": len(answers), "peak_gpu_mem_GB": round(dev.peak_memory_bytes(self.device) / 1e9, 2),
            **{k: out.get(k) for k in ("listener_raw", "heard", "input_tokens", "text_tokens", "text_truncated",
                                       "answer", "image_prompt")},
            "audio_duration_s": len(out["speech"]) / cfg.AUDIO_OUT_RATE if "speech" in out else None, **paths,
            **records.initial_scores(cond, out, item),
        }
        records.append_row(self.out_dir / "trials.csv", row)
        records.append_jsonl(self.out_dir / "telemetry_raw.jsonl", {"attempt_id": attempt, "request_id": request_id, **raw})
        if interrupted:
            raise KeyboardInterrupt(f"stopped during {attempt} (recorded)")
        return row

    def close(self):
        self.meter.close()


