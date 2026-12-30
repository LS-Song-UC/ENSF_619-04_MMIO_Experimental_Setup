"""Load and verify the stimuli. The voice clips are not in git; see stimuli/theatre/README.md."""
import hashlib
import json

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
