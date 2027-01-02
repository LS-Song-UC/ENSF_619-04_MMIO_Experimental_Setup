# Protocol decisions log

Each entry records a choice made after the methods draft (ENSF619F28 manuscript, §3) that the paper must state, revise, or discuss. IDs are referenced from code comments in `mmio/config.py`.

**Paper sync (2026-11-28):** The manuscript's §3.2–§3.5 now reflect D1–D16 (D17–D20 came later; only their optional sentences touch the paper) as adopted, with the D12 sensitivity sentence left out pending footnote 42. Any later change to an entry needs a matching edit to the paper. Two parts of that text depend on the feasibility run: the 256 visual tokens (D5) and both models resident in bf16 (D10).

**Status key:** **Adopted** = in code and frozen unless revisited. **Pending feasibility** = adopted, but the smoke tests could still overturn it. **Open** = not yet decided.

| ID | Decision | Status | Paper section |
|---|---|---|---|
| D1 | Greedy Qwen text decoding; seeded sampling only for speech and image | Adopted | §3.4 (revise) |
| D2 | Speech input is macOS TTS, not a human recording | Adopted | §3.2, Discussion |
| D3 | Qwen's audio system prompt used in all 16 conditions | Adopted | §3.3 |
| D4 | Prompt asks for one sentence naming both objects | Adopted | §3.2, Discussion |
| D5 | Input image rendered programmatically at 448×448 | Adopted | §3.2 |
| D6 | Janus: 1 image, 384×384, CFG 5, temperature 1, fixed template | Adopted | §3.3 |
| D7 | Qwen user-turn order: audio, image, text | Adopted | §3.3 |
| D8 | Window boundary: file decoding outside, processor and output decoding inside | Adopted | §3.4 |
| D9 | CodeCarbon task API plus an independent NVML counter cross-check | Pending feasibility | §3.5 |
| D10 | bf16, SDPA attention, both models resident on one GPU | Pending feasibility | §3.3 |
| D11 | Fixed Qwen voice "Chelsie", talker sampling at library defaults | Adopted | §3.3 |
| D12 | Alberta grid intensity 438 g CO₂e/kWh (ECCC 2026), 346 as sensitivity | Adopted | §3.5 |
| D13 | Per-session idle baseline, reported as context only | Adopted | §3.5, Results |
| D14 | Per-stage seeds derived from the block seed | Adopted | §3.4 |
| D15 | Warm-up runs conditions 16 and 1 once each, unmetered | Adopted | §3.4 |
| D16 | Written-answer cap of 64 tokens, truncation flagged | Adopted | §3.3 |
| D17 | Formal plan: fixed order and generation seeds, written to `plan.json` once | Adopted | §3.4 (optional) |
| D18 | A slot counts as complete after its first attempt with a valid reading; up to 2 linked retries | Adopted | §3.6 (optional sentence) |
| D19 | Phase labels (`smoke` / `feasibility` / `formal` / `synthetic`) and GPU guard | Adopted | none |
| D20 | Synthetic data only for building the analysis and the Results layout | Adopted | Results (labelling) |
| D21 | Deployment moves from Colab to a campus-cluster A100 | **Pending** (cluster access) | §1, §3.3, §3.5 |
| D22 | Local pilot on an Apple Silicon Mac, metered with Apple's counters; never pooled with the A100 | Adopted | §3.5, Discussion |
| D23 | Successful responses per Wh; failed responses count in the energy | Adopted | §3.6, Results |

---

### D1. Greedy text decoding

The Qwen "thinker" (text) uses greedy decoding (`do_sample=False`) capped at 64 new tokens. The Qwen "talker" (speech tokens) and Janus (image tokens) use seeded sampling.

- **Rationale:** Reproducibility. For a given input set, the written answer is identical in every repetition. Text-length variation therefore drops out of repeated measurements, and the Janus prompt is fixed for each input combination.
- **Paper impact:** §3.4 says "For sampled generation … Wording may vary across trials." Revise it to: *"Qwen's written answer is decoded greedily, so it is fixed for each input combination. Only speech synthesis and illustration are sampled, with seeds reset per stage."*
- **Discussion point:** Different input modalities can still produce different wording, so the input factors can change answer length. This is why `text_tokens` is recorded per trial.

### D2. Synthetic speech input

The speech stimulus is `TYPED_PROMPT` read by macOS `say` with the voice Samantha at 175 wpm, converted with `afconvert` to a 16 kHz mono 16-bit WAV (10.53 s). The committed file and its SHA-256 are canonical.

- **Rationale:** Anyone can regenerate it from documented commands. It contains exactly the typed words. 16 kHz is the rate of Qwen's audio encoder, so no resampling happens inside the measurement window.
- **Paper impact:** In §3.2, replace "a recording of that prompt" with this specification, and report the duration and sample rate.
- **Discussion point (limitation):** Clean TTS speech is not representative of user recordings, which have noise, disfluency, and variable length. Audio-encoder cost scales with duration, so the input-speech increment applies to a 10.53 s utterance.

### D3. One system prompt for all conditions

Qwen2.5-Omni needs a specific system prompt to produce audio. That prompt is used in all 16 conditions, not only when `speech_out = 1`.

- **Rationale:** If the system prompt were used only for speech output, the `speech_out` factor would change the text input as well as the output.
- **Paper impact:** In §3.3, state that the system prompt is fixed across conditions and quote it in the protocol appendix.

### D4. Prompt wording

The typed prompt is: "A yellow cube is supporting a blue cylinder. Which object is on top of the other? Reply with only one complete sentence that names both objects. Do not add anything after that sentence." It never refers to attachments, and it never asks for an output modality. Output modality is controlled only by `return_audio` and by whether Janus runs.

- **Rationale:** The prompt must be answerable from text alone, and identical in all conditions. "Names both objects" ensures the written answer is a usable illustration prompt for Janus. A bare "The blue cylinder." would produce an image fail that has nothing to do with energy.
- **Revised 2026-12-25, before any formal data:** the earlier ending ("Answer in one complete sentence that names both objects.") produced the right sentence plus an unrequested follow-up in all 16 conditions of the Mac pilot (26–29 tokens, 7.5–8.7 s of speech), with wording that varied by input. Of four replacement endings tried on Qwen's text answers with every input combination, only this one gave a single sentence each time: the reference answer at the time, 10 tokens. It was chosen on answer text, not on energy. The speech stimulus was re-recorded; the image is unchanged.
- **Revised 2026-12-26, before any formal data:** the question was "A blue cylinder is resting on top of a yellow cube. Which object is supporting the blue cylinder?", answered "The yellow cube is supporting the blue cylinder." All five distinct pilot illustrations made from that answer failed, mostly on placement. In a paired Janus test (20 seeds, scored in shuffled order by Claude, not yet by a human), that answer gave 0 passes, 5 borderline and 15 fails; "The blue cylinder is on top of the yellow cube." gave 16, 3 and 1. Six questions were then tried on Qwen with every input combination. Three gave exactly that sentence all four times (12 tokens), and this one was chosen because it names the relation "on top" without stating the answer. The choice was based on output quality, not energy. The speech stimulus was re-recorded; the image is unchanged. The Mac pilot of 2026-12-25 used the previous question, so it is not comparable trial for trial.
- **Paper impact:** In §3.2, give the exact prompt, the reference answer ("The blue cylinder is on top of the yellow cube."), and required facts F1 and F2.
- **Discussion point (limitation):** The answers are deliberately short (12 tokens on the Mac, a few seconds of speech). The speech-output and illustration increments are measured at this length, and longer answers would raise the speech cost.

### D5. Input image

The input image is a PIL drawing of a blue cylinder on a yellow cube on a white background, 448×448 RGB PNG.

- **Rationale:** It is deterministic and has a hash. 448 is a multiple of 28, so Qwen produces exactly 16×16 = 256 merged visual tokens with no resizing. Confirm this with the `input_tokens` difference between conditions 1 and 9 in feasibility.
- **Paper impact:** In §3.2, report the dimensions and the expected visual-token count.

### D6. Janus generation settings

- One image per request (`parallel_size=1`; the upstream demo generates 16).
- 384×384, 576 image tokens, classifier-free guidance weight 5, temperature 1.
- Template: `"A simple illustration of the following scene: {answer} Plain white background, flat colors, one scene."`
- **Paper impact:** In §3.3, list these settings. Note that classifier-free guidance runs a conditional and an unconditional sequence together, which doubles the batch, and that this is part of the deployed illustration cost.

### D7. Content order

The user turn always contains its parts in the order audio, image, text, omitting any absent ones.

- **Paper impact:** One line in §3.3 or the appendix, for reproducibility.

### D8. Measurement-window boundary

**Outside the window:**
- reading the WAV and PNG files into memory, as a float array and decoded PIL image;
- model loading and warm-up;
- writing artifacts (WAV, PNG and text) to disk.

**Inside the window:**
- chat templating and tokenization;
- audio feature extraction and image patching;
- transfers to the GPU;
- generation;
- decoding audio to a host array and image tokens to uint8 pixels.

- **Paper impact:** §3.4 already says that model-specific preprocessing and transfers occur inside the window. Add that file decoding is treated as part of staging assets in host memory.

### D9. Energy instrumentation

The primary reading is CodeCarbon's `OfflineEmissionsTracker` task API (`start_task` / `stop_task`), with `tracking_mode="machine"`, `country_iso_code="CAN"`, `region="alberta"`, and `measure_power_secs=1`. On an A100, CodeCarbon's GPU energy comes from NVML's cumulative energy counter. The same counter is read directly around each window as an independent cross-check (`nvml_gpu_Wh`). Raw telemetry is kept in `telemetry_raw.jsonl`.

- **Primary outcome:** `gpu_Wh` from CodeCarbon. Conditions 1 and 16 check that it agrees with `nvml_gpu_Wh`.
- **To confirm in feasibility:** CodeCarbon's CPU and RAM provenance. Inside a Colab VM these are probably model-based estimates rather than RAPL measurements. Check `codecarbon_hardware` in the session manifest.
- **Paper impact:** In §3.5, name the tracker class, task API, tracking mode, NVML backend and cross-check, and the CPU/RAM provenance.

### D10. Precision and placement

Both models run in bf16. Qwen uses PyTorch SDPA attention (no flash-attn build). Both models are resident on `cuda:0` with no offloading. The manifest records the device set for each component.

- **Status:** Pending feasibility. If condition 16 does not fit, one policy will be chosen and applied to all conditions (§3.3).

### D11. Speech output

The voice is fixed to Qwen's speaker "Chelsie". Talker sampling uses the library defaults, set explicitly so they are recorded: temperature 0.9, top-k 40, top-p 0.8, repetition penalty 1.05, max 4096 tokens. Output audio is 24 kHz.

### D12. Alberta intensity factor

`AB_INTENSITY_G_PER_KWH = 438` g CO₂e/kWh of electricity consumed.

- **Source:** Environment and Climate Change Canada, *Emission factors and reference values*, Version 4.0 (September 9, 2026), §4.2 "Grid electricity consumption", Table 5.3, PDF pp. 16–17 (catalogue En84-294-2026). That table is designated for activity in calendar year 2026, the year of the experiment. It is a *consumption* intensity ("as it is delivered to the consumer"), which matches multiplying consumed energy (`combined_Wh`) by the factor.
- **Provenance:** Footnote 40 cites ECCC (2025), *NIR 1990–2023*, Part 3, Tables A13-2 to A13-14. So 438 is Alberta's measured intensity for inventory year 2023. ECCC applies NIR values to the calendar year after publication (§3.2), so each table's year is when the factor applies, not when the data were collected.
- **Sensitivity (settled 2026-12-26):** 346 g CO₂e/kWh from Table 5.4, 21% lower than 438. Footnote 42 cites ECCC (2026), *NIR 1990–2024*, Part 3, Tables A7-2 to A7-14, so it is Alberta's 2024 inventory-year intensity. The table's title says "for 2026", but the text above it designates it for calendar year 2027, which matches §3.2 of the document. It replaces 540 (Table 5.1), which came from an older edition.
- **Gas coverage:** The ECCC document does not list the gases. Its own note c on Table 5.1 says consumption intensities "are impacted by unallocated energy and SF6 transmission emissions", so the factor is not CO₂-only. For the exact breakdown, see NIR 1990–2023, Part 3, Annex 13, Tables A13-2 to A13-14. The general list of seven NIR gases is not evidence for this particular factor. In the paper, write "CO₂e consumption intensity including transmission SF₆ emissions" and cite note c; don't list gases unless they are verified in Annex 13.
- **Paper wording:** "We use Alberta's electricity consumption intensity of 438 g CO₂e/kWh (ECCC 2026, Table 5.3), derived from the 2023 inventory year (NIR 1990–2023)."
- **Paper impact:** In §3.5, set I_AB = 438 g CO₂e/kWh and give the source, the reference year 2026, and the 346 sensitivity value. Keep the label "deployment scenario", because the Colab host's location is not Alberta.

### D13. Idle baseline

Each session measures 10 s of GPU energy with both models resident and no work running. It is reported as context, so readers can see how much of each gross reading is idle draw. It is **not** subtracted from the primary outcome, which remains gross energy as defined in §3.5.

### D14. Seeds

The per-stage seed is `SeedSequence([block_seed, stage_index]).generate_state(1)[0]`, with stage 0 for Qwen and stage 1 for Janus. `torch.manual_seed` is reset immediately before the Qwen call and before Janus. Because the text decoding is greedy (D1), the Qwen seed governs only the talker and the waveform decoder.

- **Paper impact:** In §3.4, this is how "reset the relevant generator before each stage" is implemented.

### D15. Warm-up

After loading, condition 16 and then condition 1 run once each, unmetered, through the same code path as the measured trials. Condition 16 exercises every component: the audio and vision encoders, the talker, the waveform decoder and Janus.

### D16. Output limits

The written answer is capped at 64 new tokens. Reaching the cap sets `text_truncated=True`. A truncated answer is still scored and keeps its energy reading.

### D17. Formal plan and seeds

- **Seeds:** `FORMAL_ORDER_SEED = 61901` shuffles the 16 conditions independently within each of the five blocks. `FORMAL_GENERATION_SEED = 61902` draws each block's generation seed, from which the per-stage seeds of D14 are derived. The two random generators are separate, so changing one never changes the other.
- **Plan file:** the plan is written once to `plan.json`, and every later session resumes from that file.
- **Pinning:** the first formal session pins the checkpoint SHAs and package versions into the plan.
- **Refusals:** a later session refuses to continue if the config fingerprint (frozen settings plus stimulus hashes) has changed. It also refuses if package versions differ, unless the change is explicitly accepted, in which case it is recorded.
- **Paper impact:** optional. The seed values can go in an appendix. §3.4 already says the order uses a separate recorded seed.

### D18. When a slot counts as complete, and retries

- **Completion:** a slot (block × position) is complete once an attempt finishes with `status=ok` and a valid GPU reading, whatever the quality of the output. Incorrect outputs keep their energy, as §3.6 requires.
- **Retries:** errors, interruptions and telemetry failures are retried up to twice, linked by `retry_of`. A slot that is still incomplete after three attempts is left missing and reported.
- **Observation:** the observation for a slot is its first valid attempt. All attempts still count in the attempted totals.
- **Stopping:** the run stops after three consecutive failed attempts, counting both errors and invalid GPU readings.
- **Paper impact:** optional sentence for §3.6: *"A failed attempt is retried up to twice within its slot; the first attempt with a valid reading is the observation."*

### D19. Phase labels and GPU guard

Every row carries a phase label:
- `smoke`: a code-path test on any GPU;
- `feasibility`: A100 checks before collection;
- `formal`: the 80 planned trials;
- `synthetic`: invented data for building the analysis.

Feasibility and formal runs refuse to start on any GPU except an A100. The analysis never mixes phases, and watermarks every phase except formal as "NOT RESULTS". There is no paper impact; this is a safeguard against mixing data.

### D20. Synthetic data

`make_synthetic.py` generates data in the real schema from a hand-set energy model. Its stages are:
- prefill, audio encoding and vision encoding;
- about 28 ms per written-answer token;
- about 1.05 s of speech generation per second of audio;
- about 10.5 s for Janus.

Its power values range from 170 to 250 W, plus noise. The model is additive by construction, so it cannot show interactions.

- **Use:** only to build and test the analysis, and to lay out the Results section, which the course template asks to be imagined.
- **Paper impact:** any number or figure taken from it must be labelled hypothetical, and replaced by formal data before final submission if that data exists.
- **Design note from the synthetic run:** small input increments of a few mWh sit in the same pairs as Janus, whose run-to-run spread is about ±0.03 Wh. In contexts with image output, the conditional increments for speech and image input may therefore not be resolvable with five blocks. Check this against real variance after feasibility.

### D21. Deployment: campus cluster instead of Colab (PENDING)

No Colab A100 has been available, so collection will run on a University of Calgary computing cluster A100 once access opens. Everything else stays fixed: the code, models and settings are not tied to Colab.

- **Paper impact:**
  - Replace "Google Colab GPU runtime" in the Introduction and §3.3.
  - Replace "inside the Colab process" in §3.5.
  - Name the cluster, the GPU variant (40 or 80 GB, SXM or PCIe) and the job scheduler.
- **Emissions upgrade:** because the host is in Alberta, the location can be verified. §3.5's "deployment scenario" framing can become an estimate for the actual grid region. Caveat: check whether the campus draws part of its electricity from on-site generation, which would make the provincial grid factor an approximation.
- **Before the first cluster run:**
  - Done in code: the NVML and CodeCarbon device is selected by the UUID of the GPU torch is using, not by index 0, and the session refuses to start if there is no match. Under a scheduler, `CUDA_VISIBLE_DEVICES` remaps torch's indices but not NVML's, so index 0 could meter another job's GPU.
  - Request an exclusive (non-shared, non-MIG) GPU, because gross readings include any co-located work.
  - Compute nodes may have no internet. Pre-download the checkpoints and pass the pinned SHAs, because `_resolve_revision` calls the Hub.

### D22. Local pilot on an Apple Silicon Mac

The first end-to-end runs use a MacBook Pro (M4 Pro, 20-core GPU, 48 GB) through PyTorch MPS, with `phase=smoke`. Headline results still come from the A100.

- **Meter:** Apple's IOReport energy counters, read through `zeus-apple-silicon` around the same request window as D8. CodeCarbon is not used on the Mac: its Apple backend samples `sudo powermetrics` for about 1 s after a task ends and multiplies that power by the task duration, so it does not measure the task. There is no independent cross-check on this platform.
- **What is comparable:** on both platforms `gpu_Wh` is the change in a vendor hardware energy counter over the same request steps (on the A100, CodeCarbon reads NVML's counter). The counters differ in scope: NVML covers the whole GPU including its memory, while Apple's GPU figure excludes the shared memory (`ram_Wh`). Idle draw and CPU/RAM provenance differ too.
- **Rule:** effects are estimated within one platform. Absolute Wh, combined Wh and CO₂e are never pooled or ranked across platforms.
- **Bridge:** before any larger configuration runs on the cluster, this same small configuration must run there. Otherwise model size and hardware change together and cannot be separated.
- **Memory column:** MPS has no peak-memory counter, so `peak_gpu_mem_GB` is the driver's pool, including cached blocks.
- **Paper wording:** *"GPU energy was obtained from vendor hardware energy counters over an identical request window: NVML via CodeCarbon on the A100, and IOReport on Apple Silicon, where CodeCarbon does not support task-aligned GPU measurement. Because the counters differ in physical scope, absolute values are not compared across platforms; all effects are estimated within a platform."*

### D23. Successful responses per watt-hour

For each condition, `success_per_Wh` = responses with `verdict_overall = pass` ÷ total GPU energy (Wh) of all its observations, passed and failed. It is left blank until every observation in the condition is scored.

- **Rationale:** failures are part of the outcome. A failed response uses energy without adding a success.
- **Unit:** the denominator is energy (Wh), not power (W). Average power alone ignores how long a request takes.
- **Scope:** energy from errored or interrupted attempts is not included; those are reported in the attempt accounting.
- **Limits:** if no response in a condition passes, the measure is 0 whatever the energy, so report the pass count and Wh per request beside it. Illustrations that share an answer and a block seed are the same image, so image verdicts within a block are not independent.

---

## Theatre task (from 2026-12-30)

D1-D23 describe the cube-and-cylinder pilot in `mmio/`. The theatre task lives in `theatre/` and reuses the pilot's metering window (D8), gross energy (D13), seeds (D14), schedule and resume rules (D17), and phase separation. Where they differ, the entries below win.

### D24. Task and items

The typed line is always present. Which word the speaker stresses says what must change, and the photo shows the alternative. The typed prompt never states the intended meaning. Each scene and line appears with both stresses, and a pair counts only when both are right, so a fixed guess earns nothing.

- One block is one item, so items replace the pilot's five repeats. The spread over blocks mixes item differences with run-to-run noise, and the paper must say so.
- The current six items (`dev`) were used to develop the prompts. `--phase formal` refuses to start until separate `formal` items exist.
- Every item uses take 1 of its recording, by rule.

### D25. Models

StresSLM (on Qwen2-Audio-7B) names the stressed word, Qwen2.5-Omni-7B answers and speaks, and FLUX.2 Klein 4B draws. Commits are pinned in `theatre/config.py`, and jobs run offline.

- StresSLM's licence is CC BY-NC 4.0.
- Articles are dropped from StresSLM's answer. This rule was chosen after seeing its output on the development clips.

### D26. What each modality flag means

- `speech_in`: StresSLM runs, and its word is added to Qwen's prompt as `{"stressed_word": ...}`. Qwen does not hear the clip. **The energy of speech input is therefore the energy of a separate 7B listener plus a few tokens.** The paper must not describe it as Qwen's cost of processing audio.
- `image_in`: Qwen also receives the photo.
- `speech_out`: Qwen speaks its whole reply.
- `image_out`: FLUX draws Qwen's reply as it is, right or wrong, even when it is "unknown". Skipping some drawings would make the energy of image output depend on correctness.

### D27. Prompts are frozen

Prompt F was frozen on 2026-12-30 because its reply is one line, which is what gets spoken, not because of its score. Nine versions were tried on older scenes; D, F and one unnumbered version also ran on the current development scenes. Scenes the models fail on are kept. **This is an energy study, so reasoning errors are results.** The FLUX prompt is a general template and has no wording specific to any scene.

### D28. Controls

Three extra requests per item, with ids above 16 so they cannot enter the factorial analysis:

| Id | Copy of | Difference |
|---|---|---|
| 17 | condition 5 | Qwen hears the clip itself; no StresSLM |
| 18 | condition 13 | the same, with the photo |
| 19 | condition 1 | the stressed word and the scene are given in writing |

17 and 18 show what the separate listener costs and gains. 19 shows whether the information, rather than the modality, is what helps.

### D29. Energy per stage

The GPU counter is also read at stage boundaries, giving `listener_Wh`, `qwen_Wh` and `flux_Wh`. `gpu_Wh` for the whole request stays the primary outcome. Stages add a GPU synchronization at each boundary, in every condition. The counter updates in steps, so very short stages are less certain.

### D30. All models stay loaded

Every condition runs with all three models on the GPU, so idle draw is the same everywhere. That needs an 80 GB card. Absolute Wh therefore includes the idle draw of a GPU holding models the request may not use.

### D31. Safeguards

Feasibility and formal runs require an A100 with at least 75 GB. After warm-up, a run stops before collecting anything if CodeCarbon and the GPU's own counter differ by more than 15% while idle. Smoke runs may leave models out (`--skip`) so the code can be tested on a Mac.

### D32. Scoring (levels still open)

`auto_answer` (correct, unknown, wrong) is an exact text match and only a first pass. `score_understanding`, `score_speech` and `score_image` are filled in after the run by the user, with GPT Astra 6.3 as a second judge whose reasoning is recorded. The levels must be fixed before formal collection.

### D33. Grouped requests (2027-01-01)

On the A100 the energy counter moves in steps of about 0.0045 Wh, seen in job 52407732 and as large as one condition-1 request. Short requests are therefore repeated back to back inside one window until it lasts about 3 s (`GROUP_SIZES` in `theatre/config.py`), and energy is reported per request. Requests in a group are identical, with the same seeds. `distinct_answers` records whether their answers really matched. The paper must say that short requests were measured in groups.

### D34. First ARC run (job 52407732, 2026-12-31, development items)

- 114/114 valid on an 80 GB A100 PCIe. The three models take 55.2 GB, idle draw is 73 W, and the whole job took about 7 minutes. The voice crash seen on the Mac did not occur.
- `codecarbon=None` in that log was a reporting bug: CodeCarbon 3.3.3 lists its hardware only after its first window. Fixed.
- CPU energy on that node is a load-based estimate, because its CPU counters are not readable. Use GPU energy.
- The energy added by speech or image input depends on the reply: without them Qwen says only "unknown", which is quick to speak. Compare input costs with speech output off, or report reply length beside them.

### D35. Scoring by part (agreed 2027-01-01)

Replaces `score_understanding` in D32 with two questions: was the stressed part changed, and is the replacement really in the scene? See `SCORING.md`. **Chosen after seeing the development answers**, which the paper must disclose. In job 52407732: speech alone followed the stress in 5/6 items with no real alternative; any condition with the photo always swapped the person (3/6, 0/3 pairs) and always used a real alternative.

### D36. Rerun with grouping, and card-to-card difference (job 52417235, 2027-01-01)

All 114 answers matched the first run. Grouping cut the spread of condition 1 across items from about 25% to about 2%. Average energy of the longest conditions was 6-8% lower than in the first run, on a different node (mg6, before mg3), with run times within about 2%. Card and day cannot be separated with one run each.

- **Rule:** all formal data comes from one job on one GPU. If the job has to be resumed on another GPU, report it.
- The paper reports this difference, because it is larger than some of the effects.

### D37. Formal items and repeats (agreed 2027-01-01)

Five new scenes x 2 stresses = 10 items, each repeated 3 times: 30 blocks, 570 requests. Each repeat has a new order and seed, and all items run once before any repeats. Repeats are averaged within an item before items are compared, so 3 repeats never count as 3 items.

- Scenes are in `theatre/formal_scenes.py`: no person or object from development, no alternative in red or blue (which Qwen tended to invent), and the original on the left or right in a mixed way.
- Pictures: the lowest seed with the right contents, judged by eye, which was seed 0 for all five. One bag was changed from white to green because it was nearly invisible.
- No formal scene is shown to any answering model before the formal run.

### D38. Formal recordings and final scoring (2027-01-01)

- 20 clips, one speaker, 10 lines x 2 takes. All were checked for file names, words, clipping and noise, using a speech-to-text model that is not part of the study. None was damaged, so **take 1 is used for all 10 items**.
- **The user recorded them with noise cancellation**, so the gaps are digitally silent. The development clips have normal room noise. The paper must state this; results may not carry over to noisy rooms.
- `SCORING.md` is final. It was agreed before any formal data was collected.

### D39. How scoring is carried out (2027-01-01, before any formal data)

- **Identical outputs are scored once** and the score applies to every request that produced them: answers by item and text, audio and pictures by file content. Report how many distinct outputs were scored as well as how many requests they cover.
- **Blinding:** the page shows random ids, no condition, no automatic score and no target answer. It cannot hide everything: an invented alternative, for example, hints that there was no photo. The text of a voice clip appears only after the clip has played.
- **Judge:** `gpt-6.3-astra` through the OpenAI Responses API, one separate call per distinct answer, with the prompt from `SCORING.md` and a fixed output format. Only the line, options and answer are sent. Prompt, reasoning and returned model name are saved in `judge.jsonl`.
- **Agreement** is counted per distinct answer, with Cohen's kappa. It is undefined when everything gets the same score. The user's scores decide.
