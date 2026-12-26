# Handoff: 2026-12-26

Start here, then see `README.md` (how to run) and `DECISIONS.md` (why). Delete or replace this file once it is stale.

## Where things stand

- The Mac pilot works end to end. **No A100 data exists yet**: feasibility and formal runs are waiting on campus-cluster access (D21).
- The work is on branch `mac-pilot-explicit-prompt`, pushed to GitHub, with a pull request into `main` prepared. Check whether it has been opened or merged.
- The GitHub repo is public, including this file.
- `runs/` is gitignored, so all pilot data exists only on this Mac. It is not backed up.

## Settled this session

| Topic | Outcome |
|---|---|
| Question (D4) | "A yellow cube is supporting a blue cylinder. Which object is on top of the other? Reply with only one complete sentence that names both objects. Do not add anything after that sentence." |
| Target answer | "The blue cylinder is on top of the yellow cube." (12 tokens) |
| Why it changed | The old answer ("...is supporting...") made Janus misplace the objects. Same 20 seeds: old wording 0 pass / 5 borderline / 15 fail; new wording 16 / 3 / 1. Scored by Claude, not checked by a human. |
| Speech input | Re-recorded, 10.53 s. The input image is unchanged. |
| Alberta factor (D12) | 438 g CO2e/kWh primary (user accepted), 346 sensitivity. Footnote 42 is verified. ECCC designates 346 for 2027 activity, so revisit which is primary if formal collection slips into 2027. |
| Janus size | Staying with Janus-Pro-1B; it can draw the scene. |
| Watermarks | Meant for synthetic data only and now switched off (user's decision). |

## Latest pilot: `runs/mac_pilot_v2`

80/80 valid, no retries, all 80 written answers exact. Report: `runs/mac_pilot_v2/analysis/report.md`.

| Factor | First pilot (Wh) | New pilot (Wh) |
|---|---:|---:|
| Image output | 0.0504 | 0.0494 |
| Speech output | 0.0253 | 0.0254 |
| Image input | 0.0066 | 0.0060 |
| Speech input | 0.0027 | 0.0028 |

- Mac figures only. Never pool or compare absolute values with the A100 (D22).
- **Speech input is noisy when Qwen also speaks**: block averages run from -0.0008 to 0.0049 Wh, probably because the spoken reply varies in length (2.52-3.74 s). With text-only output it is a steady 0.0033-0.0034 Wh. Suggested for the paper: use the text-only comparisons (conditions 5-1 and 13-9) as the clean estimate, and report the overall average beside them. Not yet decided or logged in `DECISIONS.md`.
- The 5 distinct illustrations look like passes to Claude, but no verdict is recorded. They share their seeds with 5 images from the wording test, so they are not independent evidence.

## Next steps

1. **Score the pilot.** All verdicts in `trials.csv` are blank, so successes per Wh cannot be calculated. Claude offered to fill in text and image verdicts and set up a folder and sheet for the 20 distinct speech clips; the user has not answered yet. The user scores the speech. It is low priority, since this is feasibility data.
2. **Paper, section 3.2:** update the prompt, reference answer, facts F1/F2 and audio length (10.53 s). Section 3.5: sensitivity value 346.
3. **Docs cleanup:** the README (section 5), D19, and the docstrings in `analyze.py` and `make_synthetic.py` still describe figure watermarks. The README status list predates the Mac pilots.
4. **Merge** the pull request into `main` when ready.
5. **When A100 access opens:** work through the D21 checklist (exclusive non-MIG GPU, checkpoints downloaded in advance; `_resolve_revision` still calls the Hub, so offline nodes need a fix). Then run feasibility on conditions 16 and 1, then all 16, before formal collection.

## Data on this Mac

| Folder | Contents |
|---|---|
| `runs/mac_pilot_v2/` | Current pilot, new question |
| `runs/mac_pilot/` | First pilot, old question; cannot be resumed. Its stimuli are saved in `stimuli/` inside it |
| `runs/janus_wording/` | 40 test images, `scored.csv`, script |
| `runs/qwen_wording/` | Answers to 6 candidate questions, audio, script |

## Useful commands

```bash
.venv/bin/python -m pytest -q tests            # 19 passed on 2026-12-26
.venv/bin/python make_stimuli.py --check
.venv/bin/python analyze.py runs/mac_pilot_v2
```

Do not rebuild the stimuli without a reason: `make_stimuli.py` also rewrites `scene.png`, and on this Mac the file hash changes although the pixels are identical. That changes the config fingerprint, so existing plans will not resume. If it happens, restore the image and its manifest entry from git.
