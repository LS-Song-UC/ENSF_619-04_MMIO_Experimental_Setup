"""Inference session and the single measured-request function.

Measurement window (handoff doc, "One measured request"):
    sync -> [open window] chat template, tokenization, media feature
    extraction, H2D transfer, Qwen generate (text [+ speech]), decode to host,
    [Janus prompt -> image tokens -> VQ decode -> uint8 pixels] -> sync -> [close]
Outside: model loading, warm-up, stimulus decoding into host memory, seeding of
the first stage, file writes, review.
"""

from __future__ import annotations

import collections
import collections.abc
import importlib.metadata as md
import json
import os
import platform
import secrets
import time
import traceback
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from PIL import Image

from . import config as cfg
from . import device as dev
from . import records
from .conditions import Condition
from .metering import derive, make_meter


class StageError(RuntimeError):
    def __init__(self, stage: str, exc: BaseException):
        super().__init__(f"{stage}: {type(exc).__name__}: {exc}")
        self.stage = stage
        self.tb = traceback.format_exc()


def stage_seed(block_seed: int, stage: str) -> int:
    """Independent per-stage seed derived from the block seed (D14)."""
    ss = np.random.SeedSequence([block_seed, cfg.SEED_STAGES[stage]])
    return int(ss.generate_state(1)[0])


def _pkg_version(name: str) -> str | None:
    try:
        return md.version(name)
    except md.PackageNotFoundError:
        return None



def _import_janus():
    """Import Janus (which also registers it with AutoModel), or explain how to install it."""
    # attrdict (a Janus dependency) imports ABCs from `collections`, removed in
    # Python 3.10. Restore the aliases before importing janus; harmless otherwise.
    for name in ("Mapping", "MutableMapping", "Sequence"):
        if not hasattr(collections, name):
            setattr(collections, name, getattr(collections.abc, name))
    try:
        from janus.models import VLChatProcessor
    except ModuleNotFoundError as e:
        import sys
        py = sys.executable
        if (e.name or "").split(".")[0] == "janus":
            fix = f'{py} -m pip install --no-deps "git+https://github.com/deepseek-ai/Janus.git"'
        else:  # Janus is present but one of its runtime dependencies is not
            req = "requirements-mac.txt" if sys.platform == "darwin" else "requirements-colab.txt"
            fix = f"{py} -m pip install -r {req}"
        raise RuntimeError(f"{e} (interpreter: {py}). Install it with:\n  {fix}\n"
                           "Use this same python, and drop -q so pip errors are visible.") from e
    return VLChatProcessor


def _janus_vcs() -> dict | None:
    try:
        txt = md.distribution("janus").read_text("direct_url.json")
        return json.loads(txt) if txt else None
    except md.PackageNotFoundError:
        return None


def _placement(model: torch.nn.Module) -> dict:
    devs = {str(p.device) for p in model.parameters()} | {str(b.device) for b in model.buffers()}
    dtypes = {str(p.dtype) for p in model.parameters()}
    return {"devices": sorted(devs), "param_dtypes": sorted(dtypes),
            "n_params": sum(p.numel() for p in model.parameters())}


def _cpu_model() -> str:
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return dev.cpu_name() or platform.processor() or platform.machine()


def _resolve_revision(repo: str, revision: str) -> str:
    from huggingface_hub import model_info
    return model_info(repo, revision=revision).sha


@dataclass
class Stimuli:
    audio: np.ndarray  # float32, mono, 16 kHz
    image: Image.Image  # RGB, decoded
    manifest: dict

    @classmethod
    def load(cls) -> "Stimuli":
        import hashlib
        manifest = json.loads(cfg.STIMULUS_MANIFEST.read_text())
        for kind in ("audio", "image"):
            p = cfg.REPO_ROOT / manifest[kind]["path"]
            got = hashlib.sha256(p.read_bytes()).hexdigest()
            if got != manifest[kind]["sha256"]:
                raise RuntimeError(f"{kind} stimulus hash mismatch: {p}")
        if manifest["task"]["typed_prompt"] != cfg.TYPED_PROMPT:
            raise RuntimeError("stimulus manifest prompt differs from mmio/config.py")
        audio, sr = sf.read(cfg.AUDIO_STIMULUS, dtype="float32")
        assert sr == cfg.AUDIO_SAMPLE_RATE and audio.ndim == 1, (sr, audio.shape)
        image = Image.open(cfg.IMAGE_STIMULUS).convert("RGB")
        image.load()
        return cls(audio=audio, image=image, manifest=manifest)


@dataclass
class Session:
    out_dir: Path
    session_id: str
    qwen: object
    qwen_proc: object
    janus: object
    janus_proc: object
    stim: Stimuli
    meter: object  # EnergyMeter or AppleEnergyMeter
    device: str = cfg.DEVICE
    manifest: dict = field(default_factory=dict)
    _n_attempts: int = 0

    # ------------------------------------------------------------------ setup

    @classmethod
    def create(cls, out_root: Path, qwen_revision: str = "main",
               janus_revision: str = "main") -> "Session":
        device = dev.pick()
        VLChatProcessor = _import_janus()  # fail before any download or model load
        session_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + secrets.token_hex(2)
        out_dir = Path(out_root) / session_id
        (out_dir / "artifacts").mkdir(parents=True)

        stim = Stimuli.load()
        qwen_sha = _resolve_revision(cfg.QWEN_ID, qwen_revision)
        janus_sha = _resolve_revision(cfg.JANUS_ID, janus_revision)

        from transformers import (AutoModelForCausalLM, Qwen2_5OmniForConditionalGeneration,
                                  Qwen2_5OmniProcessor)

        t = time.perf_counter()
        qwen = Qwen2_5OmniForConditionalGeneration.from_pretrained(
            cfg.QWEN_ID, revision=qwen_sha, torch_dtype=getattr(torch, cfg.QWEN_DTYPE),
            device_map=device, attn_implementation=cfg.QWEN_ATTN_IMPL,
        ).eval()
        qwen_proc = Qwen2_5OmniProcessor.from_pretrained(cfg.QWEN_ID, revision=qwen_sha)
        t_qwen_load = time.perf_counter() - t

        t = time.perf_counter()
        janus_proc = VLChatProcessor.from_pretrained(cfg.JANUS_ID, revision=janus_sha)
        janus = AutoModelForCausalLM.from_pretrained(
            cfg.JANUS_ID, revision=janus_sha, trust_remote_code=True,
        ).to(getattr(torch, cfg.JANUS_DTYPE)).to(device).eval()
        t_janus_load = time.perf_counter() - t

        dev.synchronize(device)
        meter = make_meter(device)

        s = cls(out_dir=out_dir, session_id=session_id, qwen=qwen, qwen_proc=qwen_proc,
                janus=janus, janus_proc=janus_proc, stim=stim, meter=meter,
                device=device)
        s.manifest = s._build_manifest(qwen_revision, qwen_sha, janus_revision, janus_sha,
                                       t_qwen_load, t_janus_load)
        s.save_manifest()
        return s

    def _build_manifest(self, qrev, qsha, jrev, jsha, tq, tj) -> dict:
        return {
            "session_id": self.session_id,
            "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "hardware": {
                "meter": self.meter.describe(),
                "device": self.device,
                "power_state": dev.power_state(),
                "cpu": _cpu_model(),
                "cpu_count": os.cpu_count(),
                "ram_GB": round(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1e9, 1),
                "platform": platform.platform(),
            },
            "software": {
                "python": platform.python_version(),
                "torch": torch.__version__,
                "cuda": torch.version.cuda,
                "cudnn": torch.backends.cudnn.version(),
                **{p: _pkg_version(p) for p in (
                    "transformers", "accelerate", "codecarbon", "nvidia-ml-py", "pynvml",
                    "huggingface-hub", "numpy", "soundfile", "pillow", "janus", "timm",
                    "zeus-apple-silicon")},
                "janus_source": _janus_vcs(),
            },
            "checkpoints": {
                "qwen": {"repo": cfg.QWEN_ID, "requested": qrev, "sha": qsha},
                "janus": {"repo": cfg.JANUS_ID, "requested": jrev, "sha": jsha},
            },
            "placement": {
                "qwen": {"dtype": cfg.QWEN_DTYPE, "attn": cfg.QWEN_ATTN_IMPL,
                         "hf_device_map": getattr(self.qwen, "hf_device_map", None),
                         **_placement(self.qwen)},
                "janus": {"dtype": cfg.JANUS_DTYPE, **_placement(self.janus)},
                "load_s": {"qwen": round(tq, 1), "janus": round(tj, 1)},
                "gpu_mem_after_load_GB": round(dev.allocated_bytes(self.device) / 1e9, 3),
            },
            "templates": {
                "system_prompt": cfg.SYSTEM_PROMPT,
                "typed_prompt": cfg.TYPED_PROMPT,
                "qwen_content_order": cfg.QWEN_CONTENT_ORDER,
                "janus_template": cfg.JANUS_TEMPLATE,
            },
            "generation": {"qwen": cfg.QWEN_GEN, "janus": cfg.JANUS_GEN,
                           "qwen_audio_out_rate_hz": cfg.QWEN_AUDIO_OUT_RATE},
            "stimulus_manifest": self.stim.manifest,
            "ab_intensity": {"g_per_kWh": cfg.AB_INTENSITY_G_PER_KWH,
                             "source": cfg.AB_INTENSITY_SOURCE, "year": cfg.AB_INTENSITY_YEAR,
                             "sensitivity_g_per_kWh": cfg.AB_INTENSITY_SENSITIVITY_G_PER_KWH},
            "warmup": None,
            "idle_baseline": None,
        }

    def save_manifest(self) -> None:
        records.write_json(self.out_dir / "session_manifest.json", self.manifest)

    # -------------------------------------------------------------- inference

    def _qwen_conversation(self, cond: Condition) -> list:
        parts = {
            "audio": {"type": "audio", "audio": cfg.AUDIO_STIMULUS.name} if cond.speech_in else None,
            "image": {"type": "image", "image": cfg.IMAGE_STIMULUS.name} if cond.image_in else None,
            "text": {"type": "text", "text": cfg.TYPED_PROMPT},
        }
        content = [parts[k] for k in cfg.QWEN_CONTENT_ORDER if parts[k] is not None]
        return [
            {"role": "system", "content": [{"type": "text", "text": cfg.SYSTEM_PROMPT}]},
            {"role": "user", "content": content},
        ]

    @torch.inference_mode()
    def _janus_generate(self, answer: str, seed: int) -> tuple[np.ndarray, str]:
        g = cfg.JANUS_GEN
        P, N = g["parallel_size"], g["image_token_num_per_image"]
        proc, m = self.janus_proc, self.janus
        caption = cfg.JANUS_TEMPLATE.format(answer=" ".join(answer.split()))
        conv = [{"role": "<|User|>", "content": caption}, {"role": "<|Assistant|>", "content": ""}]
        sft = proc.apply_sft_template_for_multi_turn_prompts(
            conversations=conv, sft_format=proc.sft_format, system_prompt="")
        prompt = sft + proc.image_start_tag

        torch.manual_seed(seed)
        ids = torch.tensor(proc.tokenizer.encode(prompt), dtype=torch.long, device=self.device)
        tokens = ids.repeat(2 * P, 1)
        tokens[1::2, 1:-1] = proc.pad_id  # odd rows: unconditional branch for CFG
        embeds = m.language_model.get_input_embeddings()(tokens)
        gen = torch.zeros((P, N), dtype=torch.int, device=self.device)
        past = None
        for i in range(N):
            o = m.language_model.model(inputs_embeds=embeds, use_cache=True, past_key_values=past)
            past = o.past_key_values
            logits = m.gen_head(o.last_hidden_state[:, -1, :])
            cond_l, uncond_l = logits[0::2, :], logits[1::2, :]
            logits = uncond_l + g["cfg_weight"] * (cond_l - uncond_l)
            nxt = torch.multinomial(torch.softmax(logits / g["temperature"], dim=-1), num_samples=1)
            gen[:, i] = nxt.squeeze(-1)
            embeds = m.prepare_gen_img_embeds(torch.cat([nxt, nxt], dim=1).view(-1)).unsqueeze(1)
        side = g["img_size"] // g["patch_size"]
        dec = m.gen_vision_model.decode_code(gen, shape=[P, 8, side, side])
        dec = dec.to(torch.float32).cpu().numpy().transpose(0, 2, 3, 1)
        pixels = np.clip((dec + 1) / 2 * 255, 0, 255).astype(np.uint8)
        return pixels[0], caption

    @torch.inference_mode()
    def _execute(self, cond: Condition, seeds: dict) -> dict:
        """Everything inside the measurement window. Raises StageError."""
        out: dict = {"stage_s": {}}
        stage = "qwen_preprocess"
        try:
            t = time.perf_counter()
            torch.manual_seed(seeds["qwen"])
            prompt = self.qwen_proc.apply_chat_template(
                self._qwen_conversation(cond), add_generation_prompt=True, tokenize=False)
            inputs = self.qwen_proc(
                text=prompt,
                audio=[self.stim.audio] if cond.speech_in else None,
                images=[self.stim.image] if cond.image_in else None,
                return_tensors="pt", padding=True,
            ).to(self.qwen.device).to(self.qwen.dtype)
            n_in = int(inputs["input_ids"].shape[1])
            out["input_tokens"] = n_in

            stage = "qwen_generate"
            res = self.qwen.generate(**inputs, return_audio=cond.speech_out, **cfg.QWEN_GEN)
            seq, wav = res if cond.speech_out else (res, None)
            seq = getattr(seq, "sequences", seq)
            new = seq[:, n_in:]
            out["text"] = self.qwen_proc.batch_decode(
                new, skip_special_tokens=True, clean_up_tokenization_spaces=False)[0].strip()
            out["text_tokens"] = int(new.shape[1])
            out["text_truncated"] = out["text_tokens"] >= cfg.QWEN_GEN["thinker_max_new_tokens"]
            if wav is not None:
                out["speech"] = wav.reshape(-1).to(torch.float32).cpu().numpy()
            out["stage_s"]["qwen"] = time.perf_counter() - t

            if cond.image_out:
                stage = "janus"
                t = time.perf_counter()
                out["image"], out["janus_prompt"] = self._janus_generate(out["text"], seeds["janus"])
                out["stage_s"]["janus"] = time.perf_counter() - t
        except Exception as e:  # noqa: BLE001
            err = StageError(stage, e)
            err.partial = out
            raise err from e
        return out

    # ---------------------------------------------------------------- warm-up

    def warmup(self, reps: int = 1, seed: int = 0) -> None:
        """Exercise every inference path (16 covers all; 1 is the bare path). Unmetered."""
        log = []
        for _ in range(reps):
            for cid in (16, 1):
                cond = Condition.from_id(cid)
                seeds = {k: stage_seed(seed, k) for k in cfg.SEED_STAGES}
                t = time.perf_counter()
                o = self._execute(cond, seeds)
                dev.synchronize(self.device)
                log.append({"condition_id": cid, "wall_s": round(time.perf_counter() - t, 3),
                            "text": o.get("text")})
        self.manifest["warmup"] = {"reps": reps, "seed": seed, "runs": log}
        self.save_manifest()

    def idle_baseline(self, seconds: float = 10.0) -> dict:
        """Gross GPU draw with models resident and no work. Context only (D13)."""
        dev.synchronize(self.device)
        self.meter.start("idle_baseline")
        time.sleep(seconds)
        dev.synchronize(self.device)
        raw = self.meter.stop()
        d = derive(raw)
        self.manifest["idle_baseline"] = {"seconds": seconds, **d, "raw": raw}
        self.save_manifest()
        return d

    # ------------------------------------------------------- measured request

    def run_request(self, condition_id: int, *, phase: str, block: int | None,
                    position: int | None, block_seed: int, order_seed: int | None = None,
                    retry_of: str | None = None) -> dict:
        cond = Condition.from_id(condition_id)
        self._n_attempts += 1
        attempt_id = f"{self.session_id}-a{self._n_attempts:03d}"
        seeds = {k: stage_seed(block_seed, k) for k in cfg.SEED_STAGES}

        # --- window -------------------------------------------------------
        dev.synchronize(self.device)
        dev.reset_peak_memory(self.device)
        self.meter.start(attempt_id)
        err, interrupted, out = None, False, {"stage_s": {}}
        try:
            out = self._execute(cond, seeds)
        except StageError as e:
            err, out = e, getattr(e, "partial", out)
        except KeyboardInterrupt:
            interrupted = True  # record the partial attempt, then re-raise below
        finally:
            try:
                dev.synchronize(self.device)
            except Exception:  # noqa: BLE001 - a CUDA fault must not lose the reading
                pass
            raw = self.meter.stop()
        # --- end window ---------------------------------------------------

        peak_gb = dev.peak_memory_bytes(self.device) / 1e9
        energy = derive(raw)
        art = self.out_dir / "artifacts" / attempt_id
        art.mkdir(parents=True)
        paths: dict = {}
        if "text" in out:
            (art / "answer.txt").write_text(out["text"] + "\n")
            paths["text_path"] = str((art / "answer.txt").relative_to(self.out_dir))
        if "speech" in out:
            sf.write(art / "speech.wav", out["speech"], cfg.QWEN_AUDIO_OUT_RATE)
            paths["audio_path"] = str((art / "speech.wav").relative_to(self.out_dir))
        if "image" in out:
            Image.fromarray(out["image"]).save(art / "illustration.png")
            paths["image_path"] = str((art / "illustration.png").relative_to(self.out_dir))
        if err is not None:
            (art / "error.txt").write_text(err.tb)

        have = {"text": bool(out.get("text")), "speech": "speech" in out, "image": "image" in out}
        row = {
            "phase": phase, "session_id": self.session_id, "attempt_id": attempt_id,
            "retry_of": retry_of, "block": block, "position": position, "group_size": 1,
            "condition_id": cond.id, **cond.flags(),
            "order_seed": order_seed, "block_seed": block_seed,
            "qwen_seed": seeds["qwen"], "janus_seed": seeds["janus"] if cond.image_out else None,
            "status": "interrupted" if interrupted else ("ok" if err is None else "error"),
            "error_stage": err.stage if err else None,
            "error": str(err) if err else ("KeyboardInterrupt" if interrupted else None),
            **energy,
            "t_qwen_s": out["stage_s"].get("qwen"), "t_janus_s": out["stage_s"].get("janus"),
            "peak_gpu_mem_GB": round(peak_gb, 3),
            "input_tokens": out.get("input_tokens"), "text_tokens": out.get("text_tokens"),
            "text_truncated": out.get("text_truncated"), "text_answer": out.get("text"),
            "audio_duration_s": (len(out["speech"]) / cfg.QWEN_AUDIO_OUT_RATE) if "speech" in out else None,
            "image_w": out["image"].shape[1] if "image" in out else None,
            "image_h": out["image"].shape[0] if "image" in out else None,
            "janus_prompt": out.get("janus_prompt"),
            **paths,
            **records.initial_verdicts(cond.flags(), have),
        }
        records.append_row(self.out_dir / "trials.csv", row)
        records.append_jsonl(self.out_dir / "telemetry_raw.jsonl",
                             {"attempt_id": attempt_id, "condition_id": cond.id, **raw})
        if interrupted:
            raise KeyboardInterrupt(f"interrupted during {attempt_id} (row recorded)")
        return row

    def close(self) -> None:
        self.meter.close()
