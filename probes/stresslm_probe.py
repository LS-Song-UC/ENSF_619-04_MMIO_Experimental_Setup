"""StresSLM on the theatre recordings, using the authors' own prompts. No energy measured.

Each question is asked twice: with the StresSLM adapter, and with it switched off (plain
Qwen2-Audio), so a gain can be credited to the stress training. Run in runs/envs/stress.
  detect   which words were stressed?            (authors' SSD prompt)
  meaning  which of two meanings? both orders    (authors' SSR prompt)
  bell     which word follows the bell?          (our question; not something it was trained on)
"""
import csv
import re
import sys
from collections import defaultdict
from pathlib import Path

import soundfile as sf
import torch
from peft import PeftModel
from transformers import AutoProcessor, Qwen2AudioForConditionalGeneration

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from probes.theatre_items import SCENES  # noqa: E402

BASE = ROOT / "runs/theatre_probe"
OUT = BASE / "stresslm"
QA = ("Qwen/Qwen2-Audio-7B-Instruct", "0a095220c30b7b31434169c3086508ef3ea5bf0a")
SL = ("slprl/StresSLM", "711c31102bd6cfb9fb2be0c3cb38f7cefae8ef38")
SSD = ('The speaker said "{line}". \nAccording to the audio, what words did the speaker stress?\n'
       "Answer format: [stressed_word_1, ...]\nAnswer: ")
SSR = ("Out of the following answers, according to the speaker's stressed words, what is most likely the "
       "underlying intention of the speaker?\n1. {a}\n2. {b}\nAnswer:")
BELL = ('The speaker said "{line}". A bell may ring just before one word. Which word comes right after the '
        'bell? Answer with only that word, or "none" if there is no bell.')


def words(s):
    """Lowercase words; keeps the apostrophe in didn't but drops quote marks around a word."""
    return re.findall(r"[a-z]+(?:'[a-z]+)*", s.lower().replace("’", "'"))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "mps"
    proc = AutoProcessor.from_pretrained(QA[0], revision=QA[1])
    base = Qwen2AudioForConditionalGeneration.from_pretrained(QA[0], revision=QA[1], torch_dtype=torch.bfloat16)
    model = PeftModel.from_pretrained(base, SL[0], revision=SL[1]).to(device, torch.bfloat16).eval()

    @torch.inference_mode()
    def ask(text, audio, max_new):
        conv = [{"role": "user", "content": [{"type": "audio", "audio_url": "x"}, {"type": "text", "text": text}]}]
        p = proc.apply_chat_template(conv, add_generation_prompt=True, tokenize=False)
        x = proc(text=[p], audio=[audio], sampling_rate=16000, return_tensors="pt", padding=True).to(device)
        x["input_features"] = x["input_features"].to(torch.bfloat16)
        g = model.generate(**x, max_new_tokens=max_new, do_sample=False, top_p=None, top_k=None, temperature=None)
        return proc.batch_decode(g[:, x["input_ids"].shape[1]:], skip_special_tokens=True)[0].strip()

    rows, load = [], lambda p: sf.read(p, dtype="float32")[0]

    def run(which):
        def add(test, clip, group, expected, correct, answer):
            rows.append(dict(model=which, test=test, clip=clip, group=group, expected=expected,
                             correct=correct, answer=answer))
            print(f"{which:8} {test:8} {clip:15} exp={expected:7} {correct!s:5} {answer!r}", flush=True)
        for sid, s in SCENES.items():
            real = {n: d for n, d in s["deliveries"].items() if d["word"] != "none"}
            opts = list(real.values())
            for f in sorted((BASE / "hear_7b/wav16k").glob(f"{sid}_*.wav")):
                d, audio = s["deliveries"][f.stem.rsplit("_", 1)[0]], load(f)
                ans = ask(SSD.format(line=s["line"]), audio, 24)
                # Exact: names the stressed word and nothing else. Neutral clips have no right answer.
                add("detect", f.stem, "neutral" if d["word"] == "none" else "stressed", d["word"],
                    "" if d["word"] == "none" else words(ans) == [d["word"]], ans)
                if d["word"] != "none":
                    for o in (opts, opts[::-1]):
                        ans = ask(SSR.format(a=o[0]["meaning"], b=o[1]["meaning"]), audio, 24)
                        exp = str(o.index(d) + 1)
                        # The base model wraps its answer in prose; read those by hand.
                        add("meaning", f.stem, "stressed", exp, ans[:1] == exp if ans[:1] in "12" else "", ans)
            for f in sorted((BASE / "bell/clips").glob(f"{sid}_*.wav")):
                w = f.stem.split("_")[2]
                ans = ask(BELL.format(line=s["line"]), load(f), 8)
                add("bell", f.stem, "no bell" if w == "none" else "bell", w, words(ans)[:1] == [w], ans)

    run("stresslm")
    with model.disable_adapter():
        run("base")
    with (OUT / "results.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, rows[0].keys()); w.writeheader(); w.writerows(rows)
    score = defaultdict(list)
    for r in rows:
        if r["correct"] != "":
            score[(r["model"], r["test"], r["group"])].append(r["correct"])
    print("\nSUMMARY")
    for k, v in sorted(score.items()):
        print(f"  {k[0]:9} {k[1]:8} {k[2]:9} {sum(v)}/{len(v)}")


if __name__ == "__main__":
    main()
