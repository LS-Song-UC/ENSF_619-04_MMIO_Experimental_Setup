# Multimodal I/O energy benchmark (ENSF 619)

> **The study has moved to a theatre task** (`theatre/`, `run_theatre.py`, `slurm/`). See `HANDOFF.md` for how to run it and `DECISIONS.md` D24-D32 for its design. The rest of this page describes the earlier cube-and-cylinder pilot.

This repository measures gross GPU energy (Wh) per request for one fixed question, answered with every combination of four optional modalities:

| Flag | When enabled |
|---|---|
| `speech_in` | Qwen also receives a spoken recording of the prompt |
| `image_in` | Qwen also receives an image of the scene |
| `speech_out` | Qwen also returns speech |
| `image_out` | Janus illustrates the written answer |

Every request includes the typed prompt and a written answer. Energy is metered with CodeCarbon inside the Colab process that runs inference.

- **Models:** `Qwen/Qwen2.5-Omni-3B` handles every request. `deepseek-ai/Janus-Pro-1B` runs only when an illustration is requested.
- **Hardware:** one Google Colab GPU runtime, targeting an A100.
- **Design:** 2⁴ = 16 conditions, numbered `condition_id = 1 + 4*speech_in + 8*image_in + speech_out + 2*image_out`. Rows are inputs and columns are requested outputs.
- **Schedule:** five randomized complete blocks, 80 trials in total.

|  | out T | T+S | T+I | T+S+I |
|---|---:|---:|---:|---:|
| **in T** | 1 | 2 | 3 | 4 |
| **T+S** | 5 | 6 | 7 | 8 |
| **T+I** | 9 | 10 | 11 | 12 |
| **T+S+I** | 13 | 14 | 15 | 16 |

Protocol choices that affect the paper are logged in [DECISIONS.md](DECISIONS.md).

## Repository layout

```
mmio/config.py        all frozen settings: prompt, templates, generation, metering
mmio/conditions.py    condition ID <-> flags, plus a check of the 16-cell design
mmio/metering.py      CodeCarbon task window and NVML cross-check; Apple counters on a Mac
mmio/device.py        CUDA / MPS differences (sync, memory, device names)
mmio/pipeline.py      model session, warm-up, idle baseline, run_request()
mmio/records.py       trial CSV schema and writers
mmio/schedule.py      formal block plan, resume state, config fingerprint
mmio/analysis.py      summaries, paired factor effects, figures, report
make_stimuli.py       builds and hashes the input audio and image (run on a Mac)
run_feasibility.py    feasibility (A100) and smoke (any GPU) runs on Colab
run_formal.py         formal 5 × 16 randomized-block collection, resumable
analyze.py            tables, figures and report.md from any trials.csv tree
make_synthetic.py     SYNTHETIC records in the real schema, for building the analysis
tests/                schedule and analysis tests (no GPU needed)
stimuli/              canonical input files and stimulus_manifest.json
```

## The task

| | |
|---|---|
| System prompt (all conditions) | Qwen2.5-Omni's required audio prompt; see `mmio/config.py` |
| Typed prompt | "A yellow cube is supporting a blue cylinder. Which object is on top of the other? Reply with only one complete sentence that names both objects. Do not add anything after that sentence." |
| Reference answer | "The blue cylinder is on top of the yellow cube." |
| Speech input | The typed prompt spoken by macOS TTS, 16 kHz mono WAV, 10.53 s |
| Image input | 448×448 drawing of a blue cylinder on a yellow cube |
| Illustration prompt | `A simple illustration of the following scene: {answer} Plain white background, flat colors, one scene.` |

The scoring criteria are in `mmio/config.py` (`SCORING_CRITERIA`) and are copied into the stimulus manifest.

## 1. Speech and image stimuli (macOS client)

The committed files in `stimuli/` are canonical. Regenerate them only if the task wording changes, and do so before formal collection.

**Requirements:** macOS (for `say` and `afconvert`), Python 3.10 or later, and Pillow (`pip install pillow`).

1. Check that the TTS voice is installed:
   ```bash
   say -v '?' | grep Samantha
   ```
   If it is missing, add it in System Settings → Accessibility → Spoken Content → System Voice → Manage Voices → English (US) → Samantha.

2. Listen to the voice reading the prompt:
   ```bash
   say -v Samantha -r 175 "A yellow cube is supporting a blue cylinder."
   ```

3. Build the stimuli:
   ```bash
   python3 make_stimuli.py
   ```
   This runs two commands and writes the results to `stimuli/`:
   - `say -v Samantha -r 175 -o prompt.aiff "<typed prompt>"`, which reads the exact prompt from `mmio/config.py`;
   - `afconvert -f WAVE -d LEI16@16000 -c 1 prompt.aiff stimuli/prompt_speech.wav`, which converts it to 16 kHz, 16-bit, mono.

   It then draws `stimuli/scene.png` and writes `stimuli/stimulus_manifest.json` with the SHA-256 hashes, audio duration, sample rate, image dimensions, voice, macOS version and the exact commands.

4. Listen to `stimuli/prompt_speech.wav` and look at `stimuli/scene.png`.

5. Verify the files and commit them:
   ```bash
   python3 make_stimuli.py --check
   ```

Different macOS releases can synthesize slightly different audio. This is why the committed WAV and its hash define the stimulus, and why runs check the hash rather than regenerating the file.

## 2. Colab setup

1. Choose **Runtime → Change runtime type → A100 GPU**, then run `!nvidia-smi` to confirm the GPU.

2. Optional: mount Drive so results survive the runtime.
   ```python
   from google.colab import drive; drive.mount('/content/drive')
   ```

3. Get the code. If the repository is private, use a GitHub token or upload a zip instead.
   ```python
   !git clone https://github.com/LS-Song-UC/ENSF_619-04_MMIO_Experimental_Setup.git
   %cd ENSF_619-04_MMIO_Experimental_Setup
   ```

4. Install the dependencies:
   ```python
   !pip install -q -r requirements-colab.txt
   !pip install -q --no-deps "git+https://github.com/deepseek-ai/Janus.git"
   ```
   Janus is installed with `--no-deps` so it cannot change the Colab torch or transformers versions. Its runtime dependencies are listed in `requirements-colab.txt`. If pip changed the transformers version, restart the runtime (**Runtime → Restart session**), then `%cd` back into the repository.

5. Check the stimuli:
   ```python
   !python make_stimuli.py --check
   ```

## 3. Feasibility runs

```python
!python run_feasibility.py --out /content/drive/MyDrive/mmio_runs
```

The default sequence is as follows. Feasibility trials are recorded with `phase=feasibility`; this is not formal data.

1. Load both models onto `cuda:0` in bf16.
2. Record the hardware, versions, checkpoint SHAs and placement.
3. Warm up with conditions 16 and 1.
4. Measure a 10 s idle baseline.
5. Run condition 16 once and condition 1 five times.

Other options:
- `--conditions all` exercises every path once.
- `--conditions 1 1 1 1 1 1 1 1 1 1` repeats condition 1 to check meter resolution.
- `--phase smoke` runs a code-path test on any GPU, for example an L4 while waiting for an A100. Its rows are labelled `smoke` and are never deployment data. Without this flag, the script refuses to run on a GPU other than an A100.

**What to check:**

| Check | Where |
|---|---|
| Tracker sees the inference GPU | Console header; `session_manifest.json` → `hardware.meter` (`device_match_*`, `codecarbon_hardware`) |
| No offloading | Console `placement` line: each model's device set is `['cuda:0']` |
| Condition 16 fits and completes | `status=ok`, `peak_gpu_mem_GB`, and `answer.txt`, `speech.wav` and `illustration.png` under `artifacts/<attempt>/` |
| Janus received the same answer | `janus_prompt` contains `text_answer` |
| Condition 1 resolves | Per-condition summary: non-zero `gpu_Wh`, small CV, `nvml/cc` ratio close to 1 |
| CPU/RAM provenance | `codecarbon_hardware` in the manifest, to see whether readings are measured or estimated |

### Local smoke test on an Apple Silicon Mac

```bash
python3 -m venv .venv
.venv/bin/pip install --upgrade pip
.venv/bin/pip install -r requirements-mac.txt
.venv/bin/pip install --no-deps "git+https://github.com/deepseek-ai/Janus.git"
caffeinate -i .venv/bin/python run_feasibility.py --phase smoke --out runs/mac_smoke
```

The Mac uses Apple's energy counters instead of CodeCarbon and NVML, so its readings are never pooled with A100 data (DECISIONS.md, D22). Plug the Mac in and close other GPU-heavy apps first.

To pilot the full randomized schedule on the Mac (80 requests, labelled `smoke`, resumable):

```bash
caffeinate -i .venv/bin/python run_formal.py --phase smoke --run-dir runs/mac_pilot
```

## 4. Formal collection

```python
!python run_formal.py --run-dir /content/drive/MyDrive/mmio_runs/formal --dry-run   # inspect the plan
!python run_formal.py --run-dir /content/drive/MyDrive/mmio_runs/formal
```

- **Plan:** the first call writes `plan.json`, with five blocks of the 16 conditions. Each block's order is shuffled independently by a dedicated order seed, and a separate generation seed draws one seed per block. Both seeds are in `mmio/config.py`.
- **Pinning:** the first session pins the checkpoint SHAs and package versions into the plan.
- **Resuming:** after a disconnect, rerun the same command. It starts a new session, warms up again, and continues with the first unfinished slot.
- **Retries:** a slot is finished when one attempt has `status=ok` and a valid GPU reading, whatever the quality of the output. A failed attempt is retried up to twice, linked through `retry_of`.
- **Stopping:** the run stops after three consecutive failed attempts (errors or invalid GPU readings), which usually means a broken CUDA context or meter. Restart the runtime and rerun the command.
- **Safety checks:** it refuses to resume if the frozen settings or stimuli changed (config fingerprint) or if package versions drifted. A version change is allowed only with `--accept-software-change`, which is recorded in the plan.
- **Hardware:** it refuses any GPU other than an A100.

## 5. Analysis

```python
!python analyze.py /content/drive/MyDrive/mmio_runs/formal          # -> formal/analysis/
```

**What it writes:**
- `report.md`;
- CSVs: per-condition summary, paired differences, factor effects (per block and overall), anchor comparisons (E2−E1, E16−E14) and conditional increments;
- three figures, each as PNG (for viewing) and PDF (for LaTeX).

It reads every `trials.csv` under the root and never mixes phases. Data from any phase other than formal is watermarked "NOT RESULTS".

**Synthetic data:** `make_synthetic.py` writes 80 invented trials in the real schema (`phase=synthetic`) to `runs/synthetic/`, so the analysis and the Results-section layout can be built before real data exists. Its numbers come from a hand-set model in that script, not from measurements. Every output made from it is labelled as synthetic, and it must never be reported as a result.

**Tests** (local, no GPU):
```bash
pip install -r requirements-analysis.txt
python -m pytest -q tests
```

## Outputs

Each session writes to `<out>/<session_id>/`:

| File | Contents |
|---|---|
| `session_manifest.json` | Hardware, software versions, checkpoint SHAs, precision and placement, meter configuration, templates, generation settings, stimulus manifest, warm-up log, idle baseline |
| `trials.csv` | One row per attempt (schema in `mmio/records.py`), including failed and interrupted attempts |
| `telemetry_raw.jsonl` | Raw CodeCarbon `EmissionsData` and NVML counter readings per attempt |
| `artifacts/<attempt_id>/` | `answer.txt`, `speech.wav` (24 kHz), `illustration.png`, `error.txt` |

**Energy fields:**
- `gpu_Wh` is CodeCarbon's GPU kWh × 1000, the gross energy during the window. It is the primary outcome.
- `mean_gpu_W = 3600 * gpu_Wh / elapsed_s`.
- `nvml_gpu_Wh` is the independent counter cross-check.
- `cpu_Wh`, `ram_Wh` and `combined_Wh` are CodeCarbon's other components.
- `ab_scenario_gCO2e = combined_Wh / 1000 * 438`, using the 2026 Alberta consumption intensity from ECCC (DECISIONS.md, D12).

**Review fields:** `pending` means not yet scored. `not requested` means the output was disabled. A requested output that is missing is recorded as `fail` automatically.

## Status

- [x] Task, stimuli and scoring key drafted
- [x] Single-request function and feasibility runner
- [x] Alberta factor (D12) and formal seeds (D17) frozen
- [x] Formal randomized-block runner (5 × 16), resumable with linked retries
- [x] Analysis pipeline, tested on synthetic data
- [ ] Optional smoke test on an L4 (`--phase smoke`)
- [ ] Feasibility on the A100 (conditions 16 and 1, then all 16 paths)
- [ ] Freeze package versions and checkpoint SHAs (pinned automatically by the first formal session)
- [ ] Formal collection
- [ ] Scoring pass (fill in the verdict columns), then `analyze.py` on formal data
