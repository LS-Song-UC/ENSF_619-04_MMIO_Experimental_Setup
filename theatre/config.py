"""Frozen settings of the theatre task (standard library only). Rationale: DECISIONS.md D24-D32.

Metering constants (CodeCarbon, grid factor) stay in mmio/config.py and are shared.
"""
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
STIMULI = REPO_ROOT / "stimuli/theatre"
ITEMS_FILE = STIMULI / "items.json"

# --- Models: pinned commits, so a run never depends on what "main" is that day ---
MODELS = {
    "qwen": ("Qwen/Qwen2.5-Omni-7B", "ae9e1690543ffd5c0221dc27f79834d0294cba00"),
    "listener_base": ("Qwen/Qwen2-Audio-7B-Instruct", "0a095220c30b7b31434169c3086508ef3ea5bf0a"),
    "listener": ("slprl/StresSLM", "711c31102bd6cfb9fb2be0c3cb38f7cefae8ef38"),
    "flux": ("black-forest-labs/FLUX.2-klein-4B", "e7b7dc27f91deacad38e78976d1f2b499d76a294"),
}
DTYPE = "bfloat16"
ATTN = "sdpa"

# --- Listener (StresSLM), the authors' detection prompt --------------------------
LISTENER_PROMPT = ('The speaker said "{line}". \nAccording to the audio, what words did the speaker stress?\n'
                   "Answer format: [stressed_word_1, ...]\nAnswer: ")
LISTENER_MAX_NEW = 24
ARTICLES = ("the", "a", "an")  # dropped from the listener's answer: never the word to change

# --- Qwen: the typed prompt is identical in every condition ----------------------
SYSTEM_PROMPT = ("You are Qwen, a virtual human developed by the Qwen Team, Alibaba Group, capable of perceiving "
                 "auditory and visual inputs, as well as generating text and speech.")
RULE = ("The word I stress is the part to change. Swap it for the alternative among the people and things around me, "
        'and keep the rest the same. For example, I say "Pass the small spoon to the baker" and stress "small". If you '
        'can see a small spoon and a large spoon, the result is "Pass the large spoon to the baker." '
        "If you don't know which word I stressed, or can't see the alternative, write \"unknown\" instead of guessing."
        "\nReply with only the corrected instruction.")
NOTE = ' {{"stressed_word": "{word}"}}'  # appended to the line when the listener ran
WRITTEN_SCENE = " Around me: {scene}"  # written control only
QWEN_GEN = {
    "thinker_do_sample": False, "thinker_max_new_tokens": 64, "speaker": "Chelsie",
    "talker_do_sample": True, "talker_temperature": 0.9, "talker_top_k": 40, "talker_top_p": 0.8,
    "talker_repetition_penalty": 1.05, "talker_max_new_tokens": 4096,
}
AUDIO_IN_RATE, AUDIO_OUT_RATE = 16_000, 24_000

# --- FLUX. It gets Qwen's answer as is, right or wrong, including "unknown" ------
IMAGE_PROMPT = ('A simple illustration of the scene after this stage instruction has been carried out: "{answer}" '
                "Plain white background, flat colors, one scene, no text.")
FLUX_GEN = {"num_inference_steps": 4, "guidance_scale": 1.0, "width": 768, "height": 768}

# --- Requests per item: the 16 conditions, then three controls ------------------
# Controls keep ids above 16 so they can never enter the factorial analysis.
CONTROLS = {
    17: ("direct", 5),   # condition 5, but Qwen hears the clip itself; no listener
    18: ("direct", 13),  # condition 13, likewise
    19: ("written", 1),  # condition 1, with the stressed word and the scene in writing
}
REQUEST_IDS = tuple(range(1, 17)) + tuple(CONTROLS)

# Identical requests per measured window. The A100's energy counter moves in steps of about 0.0045 Wh, as much as one
# condition-1 request uses, so short requests repeat until a window lasts about 3 s (times from job 52407732).
GROUP_SIZES = {1: 34, 2: 2, 3: 4, 4: 2, 5: 8, 7: 3, 9: 6, 11: 3, 13: 4, 15: 3, 17: 12, 18: 5, 19: 15}  # others: 1

# Repeats of every item. Each repeat is its own block with a new order and a new seed, and all items run once before
# any item repeats, so slow drifts do not line up with items.
N_REPEATS = {"formal": 3, "feasibility": 1, "smoke": 1}

ORDER_SEED, GENERATION_SEED = 61911, 61912
SEED_STAGES = {"qwen": 0, "flux": 1}
GPU_NAME, MIN_GPU_BYTES = "A100", 75e9  # all three models stay loaded: needs the 80 GB card
