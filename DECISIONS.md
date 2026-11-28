# Protocol decisions log

Each entry records a choice made after the methods draft (ENSF619F28 manuscript, §3) that the paper must state, revise, or discuss. IDs are referenced from code comments in `mmio/config.py`.

**Paper sync (2026-11-28):** The manuscript's §3.2–§3.5 now reflect D1–D16 as adopted, with the D12 sensitivity sentence left out pending footnote 42. Any later change to an entry needs a matching edit to the paper. Two parts of that text depend on the feasibility run: the 256 visual tokens (D5) and both models resident in bf16 (D10).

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
| D12 | Alberta grid intensity 438 g CO₂e/kWh (ECCC 2026), 540 as sensitivity | Adopted | §3.5 |
| D13 | Per-session idle baseline, reported as context only | Adopted | §3.5, Results |
| D14 | Per-stage seeds derived from the block seed | Adopted | §3.4 |
| D15 | Warm-up runs conditions 16 and 1 once each, unmetered | Adopted | §3.4 |
| D16 | Written-answer cap of 64 tokens, truncation flagged | Adopted | §3.3 |

---

### D1. Greedy text decoding

The Qwen "thinker" (text) uses greedy decoding (`do_sample=False`) capped at 64 new tokens. The Qwen "talker" (speech tokens) and Janus (image tokens) use seeded sampling.

- **Rationale:** Reproducibility. For a given input set, the written answer is identical in every repetition. Text-length variation therefore drops out of repeated measurements, and the Janus prompt is fixed for each input combination.
- **Paper impact:** §3.4 says "For sampled generation … Wording may vary across trials." Revise it to: *"Qwen's written answer is decoded greedily, so it is fixed for each input combination. Only speech synthesis and illustration are sampled, with seeds reset per stage."*
- **Discussion point:** Different input modalities can still produce different wording, so the input factors can change answer length. This is why `text_tokens` is recorded per trial.

### D2. Synthetic speech input

The speech stimulus is `TYPED_PROMPT` read by macOS `say` with the voice Samantha at 175 wpm, converted with `afconvert` to a 16 kHz mono 16-bit WAV (8.75 s). The committed file and its SHA-256 are canonical.

- **Rationale:** Anyone can regenerate it from documented commands. It contains exactly the typed words. 16 kHz is the rate of Qwen's audio encoder, so no resampling happens inside the measurement window.
- **Paper impact:** In §3.2, replace "a recording of that prompt" with this specification, and report the duration and sample rate.
- **Discussion point (limitation):** Clean TTS speech is not representative of user recordings, which have noise, disfluency, and variable length. Audio-encoder cost scales with duration, so the input-speech increment applies to an 8.75 s utterance.

### D3. One system prompt for all conditions

Qwen2.5-Omni needs a specific system prompt to produce audio. That prompt is used in all 16 conditions, not only when `speech_out = 1`.

- **Rationale:** If the system prompt were used only for speech output, the `speech_out` factor would change the text input as well as the output.
- **Paper impact:** In §3.3, state that the system prompt is fixed across conditions and quote it in the protocol appendix.

### D4. Prompt wording

The typed prompt is: "A blue cylinder is resting on top of a yellow cube. Which object is supporting the blue cylinder? Answer in one complete sentence that names both objects." It never refers to attachments, and it never asks for an output modality. Output modality is controlled only by `return_audio` and by whether Janus runs.

- **Rationale:** The prompt must be answerable from text alone, and identical in all conditions. "Names both objects" ensures the written answer is a usable illustration prompt for Janus. A bare "The yellow cube." would produce an image fail that has nothing to do with energy.
- **Paper impact:** In §3.2, give the exact prompt, the reference answer ("The yellow cube is supporting the blue cylinder."), and required facts F1 and F2.
- **Discussion point (limitation):** The answers are deliberately short (about 10–15 tokens, a few seconds of speech). The speech-output and illustration increments are measured at this length, and longer answers would raise the speech cost.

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
- **Sensitivity (pending):** The probable candidate is 346 g CO₂e/kWh from Table 5.4, designated for 2027 and probably from NIR 1990–2024, i.e. 2024 data. That would make it the most recent measured year, 21% lower than 438. Confirm with footnote 42 before adopting it. The 540 currently stored (Table 5.1) comes from an older edition and is not the latest data.
- **Gas coverage:** The ECCC document does not list the gases. Its own note c on Table 5.1 says consumption intensities "are impacted by unallocated energy and SF6 transmission emissions", so the factor is not CO₂-only. For the exact breakdown, see NIR 1990–2023, Part 3, Annex 13, Tables A13-2 to A13-14. The general list of seven NIR gases is not evidence for this particular factor. In the paper, write "CO₂e consumption intensity including transmission SF₆ emissions" and cite note c; don't list gases unless they are verified in Annex 13.
- **Still to check:** footnote 42 (Table 5.4).
- **Paper wording:** "We use Alberta's electricity consumption intensity of 438 g CO₂e/kWh (ECCC 2026, Table 5.3), derived from the 2023 inventory year (NIR 1990–2023)."
- **Paper impact:** In §3.5, set I_AB = 438 g CO₂e/kWh and give the source, the reference year 2026, and the 540 sensitivity value. Keep the label "deployment scenario", because the Colab host's location is not Alberta.

### D13. Idle baseline

Each session measures 10 s of GPU energy with both models resident and no work running. It is reported as context, so readers can see how much of each gross reading is idle draw. It is **not** subtracted from the primary outcome, which remains gross energy as defined in §3.5.

### D14. Seeds

The per-stage seed is `SeedSequence([block_seed, stage_index]).generate_state(1)[0]`, with stage 0 for Qwen and stage 1 for Janus. `torch.manual_seed` is reset immediately before the Qwen call and before Janus. Because the text decoding is greedy (D1), the Qwen seed governs only the talker and the waveform decoder.

- **Paper impact:** In §3.4, this is how "reset the relevant generator before each stage" is implemented.

### D15. Warm-up

After loading, condition 16 and then condition 1 run once each, unmetered, through the same code path as the measured trials. Condition 16 exercises every component: the audio and vision encoders, the talker, the waveform decoder and Janus.

### D16. Output limits

The written answer is capped at 64 new tokens. Reaching the cap sets `text_truncated=True`. A truncated answer is still scored and keeps its energy reading.
