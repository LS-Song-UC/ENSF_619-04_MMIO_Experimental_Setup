# Handoff: 2026-12-29

Start here. `README.md` and `DECISIONS.md` still describe the **old** cube-and-cylinder task: use them for the energy pipeline, not for the current task. Replace this file once it is stale.

## Where things stand

The cube question was only a feasibility pilot. The real study moves to a **theatre task**: the words are always typed, but *which word the speaker stresses* changes the correct answer, and the photo shows the alternatives. We spent this session testing whether models can do it. No energy was measured, and nothing in `mmio/` changed.

**Leading candidate, not yet agreed:** StresSLM hears the stress → passes the stressed word as text → Qwen2.5-Omni-7B combines it with the photo → FLUX.2 Klein draws the result. Each stage has worked separately. **The whole chain has never been run.**

## Agreed with the user

- Theatre task, with speech deciding the answer. The intended meaning is never typed.
- "More modalities give better answers" is a hypothesis that may fail, not a target.
- Graded scoring instead of pass/fail. Levels are not final (see Open decisions).
- Our condition numbers (1-16) stay. The user is the main rater, with GPT Astra 6.3 as an LLM judge whose reasoning is recorded. No other human raters.
- The old paper is a skeleton to adapt later. The D22 bridge run is no longer needed; the old task can serve as a cluster smoke test.
- Contribution as the user frames it: advice on using today's multimodal systems effectively and efficiently, even where the cues are artificial.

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

## Open decisions

1. **Route.** StresSLM + natural stress (passes, but it is a chain of models) or one model + bell (simpler claim, has not passed). Claude leans towards StresSLM.
2. **Line style.** Results favour the instruction style. The user has not chosen.
3. **Spoken output.** Retest Qwen without capitals, or add a small local text-to-speech model with controllable stress. Cloud voices such as ElevenLabs cannot be metered.
4. **Scoring levels.** Draft 0-4 for understanding, plus 0-2 each for speech and image. Confident guesses should score below "I can't tell".
5. **Study size.** Draft: 10 items (5 scenes x 2 stresses) x 16 conditions = 160 trials, plus controls.

If StresSLM is used, its energy counts whenever speech input is on. We also need a control that gets the stressed word as text without the audio, because Qwen itself did not hear the stress.

## Next steps

1. Settle decisions 1 and 2.
2. Run the whole chain once: voice → StresSLM → Qwen → FLUX. This needs new recordings if the instruction style is chosen, since the current clips use the denial lines.
3. Design scenes with unguessable alternatives, and get Qwen to say "unknown".
4. Settle spoken output, then freeze scenes, rubric and judge prompt, keeping development items separate from formal ones.
5. Update the pipeline: several items, graded scores, a longer answer limit (now 64 tokens), new models, Slurm. Log decisions in `DECISIONS.md`.

## Cluster (UCalgary ARC)

- Access works. A `bigmem` job got a whole A100 (40 GB, not split), and that node can reach the internet.
- ARC's guide lists `gpu-a100` as 80 GB cards (not checked by us). All 10 were busy in the user's snapshot; the 4 GPUs on `mmg1` in `bigmem` were free.
- StresSLM + Qwen 7B + FLUX need very roughly 55 GB if all stay loaded: too much for 40 GB, probably fine on 80 GB.
- Avoid `mg1` for energy runs, because its GPU is split. Use one GPU type for all formal runs.
- MFLUX runs FLUX here through Apple's MLX. The A100 needs another implementation, so recheck image quality there.
- A Qwen3-Omni-30B test was planned and dropped. No job was written.
- Offline nodes: load models by snapshot folder or pinned revision. `_resolve_revision` still calls the Hub.

## Files

| Path | Contents |
|---|---|
| `probes/` | All probe code, **not committed**. `theatre_items.py` holds the lines and correct answers |
| `runs/theatre_probe/audio/` | The user's 12 voice clips. **Only copy; not backed up** |
| `runs/theatre_probe/{hear,hear_7b,bell,stresslm,middle_7b,speak,draw,flux}/` | Results. `hear/` is the 3B model |
| `runs/envs/{stress,flux}/` | Python 3.12 environments for StresSLM and FLUX (3.8 GB with cache) |

`runs/` is gitignored and the GitHub repo is public. Keep the voice clips out of git unless the user decides to publish them.

```bash
Q=~/.cache/huggingface/hub/models--Qwen--Qwen2.5-Omni-7B/snapshots/ae9e1690543ffd5c0221dc27f79834d0294cba00
export HF_HUB_OFFLINE=1
.venv/bin/python probes/middle_probe.py --qwen $Q          # about 4 min
runs/envs/stress/bin/python probes/stresslm_probe.py       # about 3 min
runs/envs/flux/bin/python probes/flux_probe.py             # about 4 min
```

Each command overwrites its previous results. Run GPU tests one at a time; running them together was slower. Read the answers before trusting automatic scores: two scorers had bugs this session. Both are fixed and the saved results rescored.

## Repo state

- PR #1 is merged into `main` on GitHub. Local `main` is 3 commits behind.
- Still on branch `mac-pilot-explicit-prompt`. Uncommitted: `probes/` and this file.
- All 19 tests pass and the old stimuli match their manifest.

## Carried over from the old pilot

- **Alberta factor (D12):** formal runs will now fall in 2027, when ECCC designates 346 g CO2e/kWh instead of 438. Decide which is primary.
- The scoring of `runs/mac_pilot_v2` was never done and no longer matters.
- Do not rebuild the old stimuli with `make_stimuli.py`: the image hash changes on this Mac.
