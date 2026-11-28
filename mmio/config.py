"""Frozen experimental constants.

This module is the single source of truth for every setting that must stay
identical across the 16 conditions. It imports nothing beyond the standard
library so the stimulus generator can run on the client Mac without torch.

Anything changed here after formal collection starts invalidates the run.
Log every change in DECISIONS.md.
"""

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
STIMULI_DIR = REPO_ROOT / "stimuli"
STIMULUS_MANIFEST = STIMULI_DIR / "stimulus_manifest.json"
AUDIO_STIMULUS = STIMULI_DIR / "prompt_speech.wav"
IMAGE_STIMULUS = STIMULI_DIR / "scene.png"

# --- Task (D3, D4) ----------------------------------------------------------

# Qwen2.5-Omni requires this exact system prompt for audio output. It is used
# in all 16 conditions so the request does not change with the speech_out flag.
SYSTEM_PROMPT = (
    "You are Qwen, a virtual human developed by the Qwen Team, Alibaba Group, "
    "capable of perceiving auditory and visual inputs, as well as generating "
    "text and speech."
)

# Identical in every condition. It never refers to attachments, so it can be
# answered from text alone, and output modality is never requested in words.
TYPED_PROMPT = (
    "A blue cylinder is resting on top of a yellow cube. "
    "Which object is supporting the blue cylinder? "
    "Answer in one complete sentence that names both objects."
)

REFERENCE_ANSWER = "The yellow cube is supporting the blue cylinder."

REQUIRED_FACTS = {
    "F1": "The yellow cube is the object supporting the blue cylinder.",
    "F2": "The blue cylinder is on top of (resting on) the yellow cube.",
}

SCORING_CRITERIA = {
    "text": "Pass if the written answer states F1 and does not contradict F2. "
    "Equivalent wording passes.",
    "speech": "Pass if the waveform is intelligible and conveys F1 without "
    "contradicting F2.",
    "image": "Pass if the image depicts a blue cylinder in contact with and on top "
    "of a yellow cube. Fail if either object is missing, the colours are "
    "swapped, the objects are side by side, or the stacking is inverted. "
    "Visual style is not scored.",
    "overall": "Pass only if every requested output passes. A missing requested "
    "output fails.",
}

# --- Input stimuli (D2, D5) -------------------------------------------------

TTS_VOICE = "Samantha"  # macOS `say` voice (en_US)
TTS_RATE_WPM = 175  # explicit so it does not follow the user's system setting
AUDIO_SAMPLE_RATE = 16_000  # Qwen2.5-Omni's audio encoder rate: no resampling in-window
INPUT_IMAGE_SIZE = (448, 448)  # multiple of 28: 16x16 merged patches = 256 visual tokens

# --- Models (D10) ------------------------------------------------------------

QWEN_ID = "Qwen/Qwen2.5-Omni-3B"
JANUS_ID = "deepseek-ai/Janus-Pro-1B"
QWEN_DTYPE = "bfloat16"
JANUS_DTYPE = "bfloat16"
QWEN_ATTN_IMPL = "sdpa"
DEVICE = "cuda:0"

# --- Qwen generation (D1, D11) -----------------------------------------------

# Order of media parts in the user turn. Text is always last.
QWEN_CONTENT_ORDER = ("audio", "image", "text")

QWEN_GEN = {
    "thinker_do_sample": False,  # greedy: the written answer is reproducible
    "thinker_max_new_tokens": 64,
    "speaker": "Chelsie",
    # Talker (speech-token) sampling, set explicitly to the library defaults so
    # they are recorded and cannot drift with a transformers upgrade.
    "talker_do_sample": True,
    "talker_temperature": 0.9,
    "talker_top_k": 40,
    "talker_top_p": 0.8,
    "talker_repetition_penalty": 1.05,
    "talker_max_new_tokens": 4096,
}
QWEN_AUDIO_OUT_RATE = 24_000

# --- Janus illustration (D6) ------------------------------------------------

JANUS_TEMPLATE = (
    "A simple illustration of the following scene: {answer} "
    "Plain white background, flat colors, one scene."
)
JANUS_GEN = {
    "parallel_size": 1,  # the upstream demo defaults to 16 images per call
    "temperature": 1.0,
    "cfg_weight": 5.0,
    "image_token_num_per_image": 576,
    "img_size": 384,
    "patch_size": 16,
}

# --- Metering (D9, D12) -----------------------------------------------------

CODECARBON = {
    "country_iso_code": "CAN",
    "region": "alberta",
    "measure_power_secs": 1,
    "tracking_mode": "machine",
}

# Alberta grid consumption intensity for the deployment scenario (D12).
# ECCC "Emission factors and reference values", v4.0 (2026-09-09), Section 4.2,
# Table 5.3, designated for activity in calendar year 2026. Footnote 40: values
# come from NIR 1990-2023 (ECCC 2025), Part 3, Tables A13-2 to A13-14, i.e.
# Alberta's 2023 inventory-year intensity. Table years are application years,
# not data years. The sensitivity value is pending: candidate 346 (Table 5.4,
# likely NIR 1990-2024 = 2024 data; confirm footnote 42). The 540 currently
# stored (Table 5.1) comes from an older edition.
AB_INTENSITY_G_PER_KWH = 438
AB_INTENSITY_SOURCE = (
    "Environment and Climate Change Canada, Emission factors and reference values, "
    "Version 4.0 (September 9, 2026), Section 4.2, Table 5.3 (PDF pp. 16-17, "
    "catalogue En84-294-2026): electricity consumption intensity, g CO2e/kWh "
    "electricity consumed; values from NIR 1990-2023, Part 3, Tables A13-2 to "
    "A13-14 (footnote 40). "
    "https://www.canada.ca/en/environment-climate-change/services/climate-change/"
    "pricing-pollution-how-it-will-work/output-based-pricing-system/"
    "federal-greenhouse-gas-offset-system/emission-factors-reference-values.html"
)
AB_INTENSITY_YEAR = 2026
AB_INTENSITY_SENSITIVITY_G_PER_KWH = 540  # Table 5.1 (older NIR edition); to change to 346 if footnote 42 confirms

# Seed stage indices for SeedSequence derivation (D14).
SEED_STAGES = {"qwen": 0, "janus": 1}

# --- Formal schedule (D17, D18) ---------------------------------------------

N_BLOCKS = 5
FORMAL_ORDER_SEED = 61901  # shuffles the condition order within each block
FORMAL_GENERATION_SEED = 61902  # draws one generation seed per block
MAX_RETRIES = 2  # per slot, after the first attempt (so at most 3 attempts)
MAX_CONSECUTIVE_ERRORS = 3  # stop the session: likely a broken CUDA context
# Requests per measured window. 1 = one request per observation. If condition 1
# cannot be resolved, a timed group of identical requests becomes one
# observation and energy is reported per request as group energy / GROUP_SIZE.
GROUP_SIZE = 1
FORMAL_GPU_SUBSTRING = "A100"  # formal and feasibility phases refuse other GPUs
