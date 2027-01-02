"""Blind scoring of theatre runs, following SCORING.md: build a page, ask the judge, merge the scores.

Identical outputs are scored once: answers per item and text, audio and pictures per file content.
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
import random
import secrets
import shutil
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

from . import config as cfg
from .items import load_items

JUDGE_MODEL, JUDGE_URL = "gpt-6.3-astra", "https://api.openai.com/v1/responses"
JUDGE_PROMPT = (
    "A speaker said a line and stressed one word. The stressed word marks the part to change; it should be swapped for "
    "the other option in the scene, and everything else kept.\n"
    "Line: {line} / Stressed word: {stressed} / People: {person} / Objects: {object} / Answer: {answer}\n"
    'First explain your reasoning in one or two sentences. Then give: `outcome` ("unknown" if the answer declines, '
    'otherwise "answered"), `follows_stress` (1 if only the stressed part was swapped, otherwise 0), and '
    "`real_alternative` (1 if everything swapped in is among the listed options, otherwise 0). Use null for both scores "
    'if the outcome is "unknown". Reply as JSON with the keys reasoning, outcome, follows_stress, real_alternative.')
_SCORE = {"anyOf": [{"type": "integer", "enum": [0, 1]}, {"type": "null"}]}
JUDGE_SCHEMA = {"type": "object", "additionalProperties": False,
                "required": ["reasoning", "outcome", "follows_stress", "real_alternative"],
                "properties": {"reasoning": {"type": "string"},
                               "outcome": {"type": "string", "enum": ["unknown", "answered"]},
                               "follows_stress": _SCORE, "real_alternative": _SCORE}}


def completed_rows(run_dir: Path, phase: str) -> list:
    """The first valid attempt of every slot, each with the folder its files are in."""
    rows = {}
    for f in sorted((run_dir / "sessions").glob("*/trials.csv")):
        for r in csv.DictReader(f.open(newline="")):
            if r["phase"] == phase and r["status"] == "ok" and r["telemetry_valid"] == "True":
                rows.setdefault((int(r["block"]), int(r["position"])), {**r, "dir": f.parent})
    if not rows:
        raise SystemExit(f"no completed {phase} requests under {run_dir}")
    return [rows[k] for k in sorted(rows)]


def prepare(run_dir: Path, phase: str, out: Path) -> dict:
    """Write out/index.html, out/media/ and out/key.json. Returns the number of cards of each kind."""
    if out.exists():
        raise SystemExit(f"{out} already exists. Move it away first: new cards would not match scores already given.")
    items, groups = {i["id"]: i for i in load_items(phase if phase == "formal" else "dev")}, {}
    for r in completed_rows(run_dir, phase):
        it, unknown = items[r["item"]], r["answer"].lower().startswith("unknown")
        text = {k: it[k] for k in ("line", "stressed", "person", "object")}
        groups.setdefault(("text", r["item"], r["answer"]), ({**text, "answer": r["answer"]}, None, []))[2].append(r["attempt_id"])
        for kind, col in (("speech", "audio_path"), ("image", "image_path")):
            if r[col] and not (kind == "image" and unknown):
                src = r["dir"] / r[col]
                key = (kind, hashlib.sha256(src.read_bytes()).hexdigest(), r["answer"])
                groups.setdefault(key, ({"answer": r["answer"]}, src, []))[2].append(r["attempt_id"])
    (out / "media").mkdir(parents=True)
    cards, key = [], {}
    for (kind, *_), (shown, src, attempts) in groups.items():
        cid = secrets.token_hex(4)
        if src:
            shown = {**shown, "file": f"media/{cid}{src.suffix}"}
            shutil.copy(src, out / shown["file"])
        cards.append({"id": cid, "kind": kind, **shown})
        key[cid] = {"kind": kind, "attempts": attempts}
    random.SystemRandom().shuffle(cards)
    cards.sort(key=lambda c: ("text", "speech", "image").index(c["kind"]))
    set_id = secrets.token_hex(4)
    (out / "key.json").write_text(json.dumps(
        {"set_id": set_id, "run_dir": str(run_dir), "phase": phase, "cards": key}, indent=1))
    (out / "cards.json").write_text(json.dumps(cards, indent=1))
    page = (Path(__file__).parent / "scoring_page.html").read_text()
    data = json.dumps({"set_id": set_id, "cards": cards}).replace("<", "\\u003c")
    (out / "index.html").write_text(page.replace("/*DATA*/null", data))
    return {k: sum(c["kind"] == k for c in cards) for k in ("text", "speech", "image")}


# ------------------------------------------------------------------- judge

def judge_prompt(card: dict) -> str:
    return JUDGE_PROMPT.format(line=card["line"], stressed=card["stressed"], person=", ".join(card["person"]),
                               object=", ".join(card["object"]), answer=card["answer"])


def _ask(prompt: str, api_key: str) -> dict:
    body = {"model": JUDGE_MODEL, "input": prompt, "store": False,
            "text": {"format": {"type": "json_schema", "name": "score", "schema": JUDGE_SCHEMA, "strict": True}}}
    req = urllib.request.Request(JUDGE_URL, json.dumps(body).encode(), {
        "Authorization": f"Bearer {api_key}", "Content-Type": "application/json"})
    for wait in (2, 8, 30, None):
        try:
            with urllib.request.urlopen(req, timeout=180) as f:
                return json.load(f)
        except urllib.error.HTTPError as e:
            if wait is None or e.code not in (429, 500, 502, 503, 504):
                raise SystemExit(f"OpenAI API error {e.code}: {e.read().decode(errors='replace')[:400]}")
        except (urllib.error.URLError, TimeoutError) as e:
            if wait is None:
                raise SystemExit(f"could not reach the OpenAI API: {e}")
        time.sleep(wait)


def parse_judgement(response: dict) -> dict:
    text = "".join(c["text"] for o in response["output"] if o["type"] == "message"
                   for c in o["content"] if c["type"] == "output_text")
    j = json.loads(text)
    scores = (j["follows_stress"], j["real_alternative"])
    if (j["outcome"] == "unknown") != (scores == (None, None)) or (j["outcome"] == "answered" and None in scores):
        raise ValueError(f"inconsistent judgement: {j}")
    return j


def judge(out: Path) -> int:
    """One separate call per distinct answer. Sends only the line, options and answer. Resumes where it stopped."""
    api_key = os.environ.get("OPENAI_API_KEY") or ""
    if not api_key:
        raise SystemExit("Set OPENAI_API_KEY in this terminal first.")
    log = out / "judge.jsonl"
    done = {json.loads(x)["id"] for x in log.read_text().splitlines()} if log.exists() else set()
    cards = [c for c in json.loads((out / "cards.json").read_text()) if c["kind"] == "text" and c["id"] not in done]
    for n, c in enumerate(cards, 1):
        prompt = judge_prompt(c)
        for attempt in (1, 2, 3):
            response = _ask(prompt, api_key)
            try:
                j = parse_judgement(response)
                break
            except (ValueError, KeyError) as e:
                if attempt == 3:
                    raise SystemExit(f"card {c['id']}: {e}")
        with log.open("a") as f:
            f.write(json.dumps({"id": c["id"], "model": response.get("model"), "attempts": attempt,
                                "utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                                "prompt": prompt, **j, "usage": response.get("usage")}) + "\n")
        print(f"{n}/{len(cards)} {c['answer']!r}: {j['outcome']} {j['follows_stress']} {j['real_alternative']}", flush=True)
    return len(cards)


# ------------------------------------------------------------------- merge

def outcome(s: dict) -> str:
    if s["outcome"] == "unknown":
        return "unknown"
    return "correct" if s["follows_stress"] == 1 and s["real_alternative"] == 1 else "wrong"


def kappa(a: list, b: list) -> float | None:
    """Cohen's kappa; None when chance agreement is total, which leaves it undefined."""
    n = len(a)
    chance = sum((a.count(v) / n) * (b.count(v) / n) for v in set(a) | set(b))
    return None if chance == 1 else (sum(x == y for x, y in zip(a, b)) / n - chance) / (1 - chance)


def merge(out: Path, scores_file: Path):
    """The user's scores decide. Writes scores.csv, agreement.csv, disagreements.csv and report.md."""
    import pandas as pd

    from mmio.analysis import _md_table
    key, given = json.loads((out / "key.json").read_text()), json.loads(scores_file.read_text())
    if given["set_id"] != key["set_id"]:
        raise SystemExit("these scores belong to a different scoring page")
    cards = {c["id"]: c for c in json.loads((out / "cards.json").read_text())}
    user = given["scores"]
    left = [c for c in cards if c not in user]
    if left:
        raise SystemExit(f"{len(left)} cards are not scored yet")
    rows = {r["attempt_id"]: r for r in completed_rows(Path(key["run_dir"]), key["phase"])}
    res = {a: {} for a in rows}
    for cid, k in key["cards"].items():
        s = user[cid]
        for a in k["attempts"]:
            if k["kind"] == "text":
                res[a] |= {"outcome": outcome(s), "follows_stress": s["follows_stress"],
                           "real_alternative": s["real_alternative"]}
            else:
                res[a][k["kind"]] = s["score"]
            if s.get("note"):
                res[a]["notes"] = "; ".join(filter(None, [res[a].get("notes"), f"{k['kind']}: {s['note']}"]))
    df = pd.DataFrame([{
        "attempt_id": a, "request_id": int(r["condition_id"]), "mode": r["mode"], "item": r["item"], "repeat": r["repeat"],
        "scene": r["scene"], "stressed": r["stressed"], "Wh": float(r["gpu_Wh"]) / float(r["group_size"]), "answer": r["answer"],
        "outcome": res[a]["outcome"], "follows_stress": res[a]["follows_stress"],
        "real_alternative": res[a]["real_alternative"],
        # requested but never produced counts as 0
        "speech": res[a].get("speech", 0 if r["score_speech"] == "0" else None),
        "image": res[a].get("image", 0 if r["score_image"] == "0" else None),
        "notes": res[a].get("notes", "")} for a, r in rows.items()])
    df.to_csv(out / "scores.csv", index=False)

    def pair_share(g, good):
        """Share of scene-repeats where both stresses are right."""
        ok = g.assign(ok=good).groupby(["scene", "repeat"]).agg(ok=("ok", "all"), n=("stressed", "nunique"))
        return ok[ok["n"] == 2]["ok"].mean()

    table = pd.DataFrame([{
        "request_id": rid, "mode": g["mode"].iloc[0], "n": len(g), "mean_Wh": g["Wh"].mean(),
        **{o: (g["outcome"] == o).mean() for o in ("correct", "unknown", "wrong")},
        "correct_pairs": pair_share(g, g["outcome"] == "correct"),
        "stress_pairs": pair_share(g, g["follows_stress"] == 1),
        "real_alternative": (g["real_alternative"] == 1).mean(),
        "speech_0to2": pd.to_numeric(g["speech"]).mean(), "picture_0to2": pd.to_numeric(g["image"]).mean(),
    } for rid, g in df.groupby("request_id")])
    table.to_csv(out / "scores_by_request.csv", index=False)
    text = [f"# Scores: {key['phase']}", "Scored blind by the user following SCORING.md. Values from `correct` to "
            "`real_alternative` are shares from 0 to 1. Pairs count only when both stresses of a scene are right.", _md_table(table)]

    raters = {"auto": {c: {"outcome": "unknown" if a["auto_changed"] == "unknown" else "answered",
                           "follows_stress": a["auto_follows_stress"], "real_alternative": a["auto_real_alternative"]}
                       for c, a in _auto(key, rows).items() if a["auto_changed"] != "unclear"}}
    if (out / "judge.jsonl").exists():
        raters["judge"] = {j["id"]: j for j in map(json.loads, (out / "judge.jsonl").read_text().splitlines())}
    agree, differ = [], []
    for name, r in raters.items():
        ids = [c for c in cards if c in r]
        for what in ("outcome", "follows_stress", "real_alternative"):
            value = (lambda s: outcome(s)) if what == "outcome" else (lambda s: s[what])  # noqa: B023
            use = [c for c in ids if what == "outcome" or (value(user[c]) is not None and value(r[c]) is not None)]
            a, b = [value(user[c]) for c in use], [value(r[c]) for c in use]
            if use:
                agree.append({"user_vs": name, "score": what, "n_answers": len(use),
                              "agreement": sum(x == y for x, y in zip(a, b)) / len(use),
                              "kappa": "undefined" if (k := kappa(a, b)) is None else round(k, 3)})
            differ += [{"user_vs": name, "score": what, "id": c, "stressed": cards[c]["stressed"], "line": cards[c]["line"],
                        "answer": cards[c]["answer"], "user": x, "other": y, "reasoning": r[c].get("reasoning", "")}
                       for c, x, y in zip(use, a, b) if x != y]
    pd.DataFrame(agree).to_csv(out / "agreement.csv", index=False)
    pd.DataFrame(differ).to_csv(out / "disagreements.csv", index=False)
    text += ["## Agreement with the user's scores", "Each distinct answer counts once. `auto` is the text-matching first pass.",
             _md_table(pd.DataFrame(agree)), f"{len(differ)} disagreements are listed in `disagreements.csv`."]
    if "judge" not in raters:
        text.append("**The judge has not been run yet.**")
    elif len(raters["judge"]) < sum(c["kind"] == "text" for c in cards.values()):
        text.append("**The judge has not scored every answer yet.**")
    (out / "report.md").write_text("\n\n".join(text) + "\n")
    return table


def _auto(key, rows) -> dict:
    num = lambda v: None if v == "" else int(float(v))  # noqa: E731
    first = {c: rows[k["attempts"][0]] for c, k in key["cards"].items() if k["kind"] == "text"}
    return {c: {"auto_changed": r["auto_changed"], "auto_follows_stress": num(r["auto_follows_stress"]),
                "auto_real_alternative": num(r["auto_real_alternative"])} for c, r in first.items()}
