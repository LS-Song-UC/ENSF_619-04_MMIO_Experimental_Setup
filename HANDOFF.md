# Handoff: 2027-01-01

`README.md` still describes the old cube task; the theatre task's rules are in `DECISIONS.md`, D24-D35.

## First ARC run: done (job 52407732, 2026-12-31)

114/114 requests valid. Energy readings are usable. Main pattern in the answers (6 development items, so only a pattern): speech alone makes Qwen change the right part but invent the replacement; with the photo it uses a real replacement but always swaps the person, whatever was stressed. Details in `DECISIONS.md` D33-D35.

Since then: short requests are measured in groups, the meter label is fixed, and answers are scored by part. Smoke-tested on the Mac; **not yet run on ARC**.

**Next:** rerun on ARC to check grouping; settle the remaining drafts in `SCORING.md`; then decide repeats and make the formal items (balanced between person and colour stresses).

Settings changed, so the rerun needs a new folder: `sbatch --export=ALL,RUN_DIR=runs/theatre_feasibility2 slurm/theatre.slurm`, after repeating the rsync below.

## Submit on ARC

**1. From this folder on the Mac**, copy the code and the voice clips (the clips are not in git, so a `git clone` alone is not enough):

```bash
rsync -av --exclude runs --exclude .venv --exclude __pycache__ --exclude seeded_pairs.csv ./ USER@arc.ucalgary.ca:mmio/
```

**2. On the ARC login node**, once. It makes its own Python 3.11 environment in `~/mmio-theatre-env`, leaves any existing one alone, downloads about 55 GB of models, and must end with `ok`:

```bash
cd ~/mmio && bash slurm/setup_arc.sh
```

**3. Submit, then watch:**

```bash
sbatch slurm/theatre.slurm
squeue -u $USER
tail -f slurm-mmio-theatre-*.out
```

This runs 6 development items x 19 requests = 114 requests, then writes `runs/theatre_feasibility/analysis/report.md`. If it stops or runs out of time, submit the same command again; finished requests are kept.

**4. Check before trusting any number:**
- the log says `nvml=True codecarbon=True`, and `nvml_over_cc` in the report is close to 1;
- `not_in_stages_Wh` is small;
- repeated conditions have a spread that is small next to the effects;
- a few answers, voices and pictures look right.

**Smoke tests on the Mac, 2026-12-30** (one item; the energy is only a code check):
- Qwen + FLUX: 6/6 requests passed.
- Qwen + StresSLM, both kept on the GPU: **crashed 2/2 times** during warm-up, when Qwen speaks (`probability tensor contains either inf, nan`). The two take 39.2 GB and this Mac's GPU limit is 40.2 GB.
- The same run with StresSLM moved off the GPU between uses: 11/11 passed, including the request that had crashed. A related test also logged a GPU out-of-memory error, so the cause is taken to be the Mac's memory.
- One loose end: Qwen's voice survived 17 GB of dummy data in StresSLM's place. **If the same error appears on the A100, it is a real bug**, so look there first. The job stops during warm-up, before collecting anything.

## How it works

One block is one item (scene + stressed word). Each block runs the 16 conditions plus 3 controls in random order: 17 and 18 let Qwen hear the clip directly, 19 gives the stress and scene in writing. The formal phase refuses to start until formal items exist.

| Path | Contents |
|---|---|
| `theatre/config.py` | Frozen prompts, models, settings |
| `theatre/pipeline.py` | One measured request, with energy per stage |
| `run_theatre.py`, `analyze_theatre.py` | Collect; summarize |
| `make_theatre_items.py`, `stimuli/theatre/` | Items, images, clips (clips gitignored) |
| `slurm/`, `requirements-arc.txt`, `fetch_models.py` | Cluster setup, job, model download and check |
| `probes/` | Earlier model tests |

## Agreed with the user

- Theatre task, with speech deciding the answer. The intended meaning is never typed.
- "More modalities give better answers" is a hypothesis that may fail, not a target.
- Graded scoring instead of pass/fail. Levels are not final (see Open decisions).
- **Paired scoring (2026-12-30):** each scene and line is used with both stresses, and credit is given only when both are right. Confident guesses score below "I can't tell".
- Our condition numbers (1-16) stay. The user is the main rater, with GPT Astra 6.3 as an LLM judge whose reasoning is recorded. No other human raters.
- The old paper is a skeleton to adapt later. The D22 bridge run is no longer needed; the old task can serve as a cluster smoke test.
- Contribution as the user frames it: advice on using today's multimodal systems effectively and efficiently, even where the cues are artificial.

- **Energy first (2026-12-30):** this is an energy study. Do not tune for success rate, which would make the pipeline cherry-picked. Qwen's reasoning errors are results to report.

## Test results

Small tests: one speaker, two sentences, two takes each. Good enough to choose a direction, not to report.

**1. Hearing natural stress** (pass mark set before the 7B and StresSLM runs: 6/8 words, 13/16 meanings)

| Model | Stressed word | Right meaning of two |
|---|---:|---:|
| Qwen2.5-Omni-3B | 0/8 | 9/16 |
| Qwen2.5-Omni-7B | 0/8 | 8/16 |
| **StresSLM** | **7/8** | **14/16** |
| Qwen2-Audio (StresSLM's base) | 0/8 | about 8/16, read by hand |

StresSLM named a stressed word in all 4 neutral clips, so it cannot report "no stress". It takes audio and text only: no images, no speech output. Licence is CC BY-NC 4.0.

**2. Bell before the key word**
- Qwen 7B named the marked word in 14/34 clips, but meanings stayed at chance (8/16).
- StresSLM got 16/34, and named a word in all 4 clips without a bell.
- Known flaw: in the scarf clips the bell before "she" comes slightly late, after the start of "sh". Not fixed.

**3. Middle stage: Qwen 7B given the stressed word as text**

| Line style | With photo | With written description | Stress only: says "unknown" |
|---|---:|---:|---:|
| Denial: "I never said she took the red scarf" | 6/8 | 2/8 | 0/8 |
| **Instruction: "Give the green box to the woman"** | **8/8** | 7/8 | **0/8** |

- **The instruction style works.** Both misses in the denial style with the photo were on "him".
- **Qwen guesses instead of saying "unknown".** With instruction lines and no photo, 5 of 8 guesses were right anyway (man/woman, red/blue). The photo looks less useful than it is, so formal scenes need alternatives nobody can guess.
- **Drawing instructions are the weak part.** For instruction lines with the photo, 3 of 4 described the finished scene when the prompt had a worked example, and 0 of 4 without one (read by Claude).

**4. Images** (ideal instructions written by Claude, judged by eye by Claude)
- FLUX.2 Klein 4B: 12/12 correct, about 15 s per image, 12.4 GB peak on the Mac at 8-bit.
- Janus-Pro-1B: mostly the right target, but colours and objects leak onto other people.
- FLUX editing the input photo: only 1 of 4 clean. Draw from text instead.

**5. Spoken output (Qwen 3B), judged by the user:** the intended word was recognizable in 6/8 stressed clips, but only 1/8 sounded natural. The test was flawed: the stressed word was in capitals, which Qwen probably spelled out. Unresolved.

**6. Full chain, 2026-12-30** (`probes/chain.py`; 3 new scenes, 6 lines, 2 takes; pictures judged by Claude)

| Stage | Right |
|---|---:|
| StresSLM, ignoring "the" | 12/12 (9/12 if "the chef" counts as wrong) |
| Qwen, corrected instruction | 10/12 |
| FLUX, picture matches Qwen's instruction | 12/12 |
| **Voice to correct picture** | **10/12** (7/12 if the three "the" clips count as failures) |

- The "drop articles" rule was chosen after seeing StresSLM's output on these clips, before the chain ran.
- Qwen's text input is the same for both takes, so 10/12 is really 5 of 6 distinct cases. The failure: "Give the chef the GREEN box" became "Give the pirate the green box".
- **Qwen's default is to swap the person.** With the photo but no stressed word it did so 3/3 times, so person-stress items can be right without speech. Only colour-stress items show that speech helped.
- With stress but no photo it was right by luck 0/6 times (5/8 with the old scenes), so the new alternatives work. It still said "unknown" 0/6 times; with neither input, 3/3.
- Prompt D in `chain_prompt.py` was locked on the old scenes first. Asking for more lines made Qwen worse.

**7. Qwen 7B's voice, 2026-12-30:** with a one-line reply (prompt F), the user heard all 6 clips word for word and rated each 5/5. The answers themselves were right in 4 of 6 cases and 1 of 3 pairs; both errors were colour stresses answered by swapping the person. Prompt history: 9 versions tried on the old scenes; D, F and one unnumbered one-line version run on the new scenes.

## Open decisions

1. **Scoring.** The two-part answer score is agreed. The speech and picture scales and the judge prompt in `SCORING.md` are still drafts; fix them before formal collection.
2. **Formal items.** Draft: 5 new scenes x 2 stresses. They need new recordings and pictures, with alternatives nobody can guess. The development items must not be reused.
3. **Repeats.** Items replace repeated blocks. Decide after feasibility whether each item also needs repeats.
4. **Alberta factor (D12).** Formal runs fall in 2027, when ECCC designates 346 g CO2e/kWh instead of 438. Decide which is primary.

## Cluster facts

- `gpu-a100`: 5 nodes, 2 GPUs each. All 10 were busy in the user's snapshot, so expect a queue.
- `mmg1` in `bigmem` has 40 GB A100s: too small, since the three models need roughly 55 GB. `mg1` is split: avoid it.
- Use one GPU type for all formal runs.

## Local files

- `runs/theatre_probe/audio/`: the user's 12 original clips, backed up by the user. Results of the earlier tests are in the folders beside it.
- `runs/envs/arc/`: Python 3.11 with the same package versions as the cluster. `stress/` and `flux/` are older probe environments.
- `runs/` is gitignored and the GitHub repo is public. Keep the voice clips out of git unless the user decides to publish them.
- Tests: `.venv/bin/python -m pytest tests -q`. Name the folder, or pytest also searches the environments.

## Repo state

- PR #1 is merged into `main` on GitHub. Local `main` is 3 commits behind.
- Branch `mac-pilot-explicit-prompt` holds the theatre pipeline, committed and pushed, last on 2027-01-01. Not yet in `main`.
- All 42 tests pass.

## Carried over from the old pilot

- The scoring of `runs/mac_pilot_v2` was never done and no longer matters.
- Do not rebuild the old stimuli with `make_stimuli.py`: the image hash changes on this Mac.
