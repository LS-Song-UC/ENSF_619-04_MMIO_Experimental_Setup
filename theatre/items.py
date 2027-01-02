"""Load and verify the stimuli. The voice clips are not in git; see stimuli/theatre/README.md."""
import hashlib
import json
import re

from . import config as cfg


def sha256(path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_items(which: str) -> list:
    """Items of one set ('dev' or 'formal'), in file order. Refuses missing or changed files."""
    items = [i for i in json.loads(cfg.ITEMS_FILE.read_text())["items"] if i["set"] == which]
    if not items:
        raise SystemExit(f"no '{which}' items in {cfg.ITEMS_FILE.relative_to(cfg.REPO_ROOT)}")
    for it in items:
        for kind in ("audio", "image"):
            p = cfg.STIMULI / it[kind]["path"]
            if not p.exists():
                raise SystemExit(f"missing {p}. Voice clips are not in git: copy stimuli/theatre/audio/ over by hand.")
            if sha256(p) != it[kind]["sha256"]:
                raise SystemExit(f"{p} does not match items.json")
    return items


def grade_answer(answer: str, target: str) -> str:
    """Automatic first pass on the text: correct, unknown or wrong. Human and judge scores come later."""
    a = " ".join(answer.lower().replace('"', "").strip(" .").split())
    if a == target.lower().strip(" ."):
        return "correct"
    return "unknown" if a.startswith("unknown") else "wrong"


def score_parts(answer: str, item: dict) -> dict:
    """Automatic first pass of SCORING.md: which part changed, and was the replacement really in the scene?

    person and object are [original, alternative]. Anything that cannot be read safely is "unclear" and left to a person.
    """
    text = " ".join(re.sub(r"[^a-z' ]", " ", answer.lower()).split())
    if text.startswith("unknown"):
        return {"auto_changed": "unknown", "auto_follows_stress": None, "auto_real_alternative": None}
    noun = item["object"][0].split()[-1]
    who = re.search(rf"\bto (?:the )?(\w+)$", text) or re.match(rf"\w+ the (\w+) the (?:\w+ )?{noun}$", text)
    what = re.search(rf"(\w+) {noun}\b", text)
    if not who or not what or text.count(noun) != 1:
        return {"auto_changed": "unclear", "auto_follows_stress": None, "auto_real_alternative": None}
    person, colour = who.group(1), what.group(1)
    old, new = zip(item["person"], (o.split()[0] for o in item["object"]))
    dropped = colour in ("the", "a", "an")  # "the box": the colour is gone, but nothing replaced it
    changed = [n for n, got, was in (("person", person, old[0]), ("object", colour, old[1])) if got != was]
    label = "both" if len(changed) == 2 else changed[0] if changed else "none"
    if dropped and label == "object":
        label = "dropped"
    stressed = "person" if item["stressed"] == old[0] else "object"
    got = {"person": person == new[0], "object": colour == new[1]}
    return {"auto_changed": label, "auto_follows_stress": int(label == stressed),
            "auto_real_alternative": int(bool(changed) and all(got[c] for c in changed))}
