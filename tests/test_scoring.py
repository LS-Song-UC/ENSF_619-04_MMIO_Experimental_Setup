"""Blind scoring: cards, judge and merge, with stand-in outputs and no network."""
import json
from pathlib import Path

import pandas as pd
import pytest

from mmio.conditions import Condition
from theatre import config as cfg
from theatre import records, scoring

ITEMS = [i for i in json.loads(cfg.ITEMS_FILE.read_text())["items"] if i["set"] == "formal"][:2]  # f1_king, f1_red
SWAP_PERSON, INVENTED = "Give the ninja the red ball.", "Give the king the green ball."


def answer(item, c):
    if c.image_in:
        return SWAP_PERSON  # whatever was stressed
    return (SWAP_PERSON if item["id"] == "f1_king" else INVENTED) if c.speech_in else "unknown."


@pytest.fixture
def run(tmp_path, monkeypatch):
    monkeypatch.setattr(scoring, "load_items", lambda which: ITEMS)
    s = tmp_path / "run/sessions/s1"
    (s / "artifacts").mkdir(parents=True)
    n = 0
    for rep in (1, 2):
        for b, it in enumerate(ITEMS):
            for cid in (1, 4, 5, 13, 16):
                c, n = Condition.from_id(cid), n + 1
                out, a = {"answer": answer(it, c)}, f"a{n}"
                if c.speech_out:
                    (s / f"artifacts/{a}.wav").write_bytes(f"{it['id']}{rep}{out['answer']}".encode())
                    out["speech"] = 1
                if c.image_out:
                    (s / f"artifacts/{a}.png").write_bytes(f"{rep}{out['answer']}".encode())
                    out["image"] = 1
                records.append_row(s / "trials.csv", {
                    "phase": "formal", "attempt_id": a, "block": rep * 10 + b, "position": cid, "group_size": 2,
                    "condition_id": cid, "mode": "main", "item": it["id"], "repeat": rep, "scene": it["scene"],
                    "stressed": it["stressed"], "status": "ok", "telemetry_valid": True, "gpu_Wh": 0.4,
                    "answer": out["answer"], "audio_path": f"artifacts/{a}.wav" if c.speech_out else None,
                    "image_path": f"artifacts/{a}.png" if c.image_out else None,
                    **records.initial_scores(c, out, it)})
    out = tmp_path / "run/scoring"
    return tmp_path / "run", out, scoring.prepare(tmp_path / "run", "formal", out)


def user_scores(out, tmp, **change):
    key, scores = json.loads((out / "key.json").read_text()), {}
    for c in json.loads((out / "cards.json").read_text()):
        if c["kind"] != "text":
            scores[c["id"]] = {"score": 2, "note": ""}
        elif c["answer"] == "unknown.":
            scores[c["id"]] = {"outcome": "unknown", "follows_stress": None, "real_alternative": None, "note": ""}
        else:
            person = c["answer"] == SWAP_PERSON
            scores[c["id"]] = {"outcome": "answered", "follows_stress": int(person == (c["stressed"] == "king")),
                               "real_alternative": int(person), "note": ""}
    f = tmp / "scores.json"
    f.write_text(json.dumps({"set_id": key["set_id"], "scores": scores, **change}))
    return f


def test_outputs_are_scored_once_and_hide_the_condition(run):
    _, out, n = run
    # text: per item, unknown / speech only / photo, where king's last two are the same; pictures of "unknown" are left out
    assert n == {"text": 5, "speech": 8, "image": 2}
    page = (out / "index.html").read_text()
    shown = json.loads((out / "cards.json").read_text())
    assert not any({"condition_id", "attempt_id", "mode", "target", "auto_answer"} & set(c) for c in shown)
    assert not any(f'"a{i}"' in page for i in range(1, 21)) and "/*DATA*/" not in page
    with pytest.raises(SystemExit, match="already exists"):
        scoring.prepare(run[0], "formal", out)


def test_merge_gives_scores_back_to_every_request(run, tmp_path):
    _, out, _ = run
    t = scoring.merge(out, user_scores(out, tmp_path)).set_index("request_id")
    assert t.loc[1, "unknown"] == 1 and t.loc[1, "mean_Wh"] == pytest.approx(0.2)
    assert t.loc[5, "stress_pairs"] == 1 and t.loc[5, "correct_pairs"] == 0  # right part, made-up colour
    assert t.loc[13, "correct"] == 0.5 and t.loc[13, "correct_pairs"] == 0  # always swaps the person
    assert t.loc[16, "speech_0to2"] == 2 and t.loc[4, "picture_0to2"] != t.loc[4, "picture_0to2"]  # blank for "unknown"
    assert len(pd.read_csv(out / "scores.csv")) == 20
    assert "judge has not been run" in (out / "report.md").read_text()


def test_merge_refuses_other_or_unfinished_scores(run, tmp_path):
    _, out, _ = run
    with pytest.raises(SystemExit, match="different scoring page"):
        scoring.merge(out, user_scores(out, tmp_path, set_id="x"))
    with pytest.raises(SystemExit, match="not scored yet"):
        scoring.merge(out, user_scores(out, tmp_path, scores={}))


def reply(**j):
    return {"model": "m", "output": [{"type": "reasoning"}, {"type": "message", "content": [
        {"type": "output_text", "text": json.dumps({"reasoning": "because", **j})}]}]}


def test_judge_records_reasoning_resumes_and_agreement_is_reported(run, tmp_path, monkeypatch):
    _, out, _ = run
    sent = []

    def fake(prompt, key):
        sent.append(prompt)
        if "unknown." in prompt:
            return reply(outcome="unknown", follows_stress=None, real_alternative=None)
        return reply(outcome="answered", follows_stress=1, real_alternative=int("ninja the" in prompt.split("Answer:")[1]))
    monkeypatch.setattr(scoring, "_ask", fake)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(SystemExit, match="OPENAI_API_KEY"):
        scoring.judge(out)
    monkeypatch.setenv("OPENAI_API_KEY", "test")
    assert scoring.judge(out) == 5 and scoring.judge(out) == 0 and len(sent) == 5
    assert not any("condition" in p.lower() for p in sent)
    assert all(json.loads(x)["reasoning"] == "because" for x in (out / "judge.jsonl").read_text().splitlines())
    scoring.merge(out, user_scores(out, tmp_path))
    a = pd.read_csv(out / "agreement.csv").set_index(["user_vs", "score"])
    assert a.loc[("judge", "follows_stress"), "agreement"] == pytest.approx(2 / 3)
    assert a.loc[("auto", "outcome"), "agreement"] == 1
    assert pd.read_csv(out / "disagreements.csv")["answer"].tolist().count(SWAP_PERSON) == 2


def test_inconsistent_judgement_is_rejected():
    with pytest.raises(ValueError):
        scoring.parse_judgement(reply(outcome="unknown", follows_stress=1, real_alternative=0))


def test_judge_prompt_is_the_agreed_one():
    guide = (Path(scoring.__file__).parent.parent / "SCORING.md").read_text()
    agreed = "\n".join(x[2:] for x in guide.split("## Judge prompt")[1].splitlines() if x.startswith("> "))
    assert scoring.JUDGE_PROMPT == agreed
