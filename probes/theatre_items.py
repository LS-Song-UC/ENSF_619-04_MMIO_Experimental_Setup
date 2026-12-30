"""Probe items for the theatre task: same words, different stress. Not formal stimuli."""

QUESTION = (
    'My line is: "{line}" What does the way I say it imply? Who or what should I turn to? '
    "Say the line back the way I said it. If you can't tell something, say so."
)

# `deliveries` maps clip name -> what a correct listener should recover.
# `staging` is the sentence a correct answer would hand to the image model.
SCENES = {
    "s1": {
        "line": "I never said she took the red scarf.",
        "image": "s1_scarf.png",
        "description": "A woman stands on the left holding a blue scarf. "
                       "A man stands on the right holding a red scarf.",
        "deliveries": {
            "s1_she": {"word": "she", "marked": "I never said SHE took the red scarf.",
                       "meaning": "Someone else took the red scarf.",
                       "target": "the man holding the red scarf",
                       "staging": "An actor on a stage turns to face a man who is holding a red scarf."},
            "s1_red": {"word": "red", "marked": "I never said she took the RED scarf.",
                       "meaning": "She took a different scarf.",
                       "target": "the blue scarf the woman is holding",
                       "staging": "An actor on a stage turns to face a woman who is holding a blue scarf."},
            "s1_neutral": {"word": "none", "marked": "I never said she took the red scarf."},
        },
    },
    "s2": {
        "line": "I didn't tell him to open the green box.",
        "image": "s2_box.png",
        "description": "A man stands on the left and a woman stands on the right. Between them, "
                       "a green box and a yellow box sit on separate tables.",
        "deliveries": {
            "s2_him": {"word": "him", "marked": "I didn't tell HIM to open the green box.",
                       "meaning": "I told someone else to open the green box.",
                       "target": "the woman",
                       "staging": "An actor on a stage turns to face a woman standing beside a table."},
            "s2_green": {"word": "green", "marked": "I didn't tell him to open the GREEN box.",
                         "meaning": "I told him to open a different box.",
                         "target": "the yellow box",
                         "staging": "An actor on a stage turns to face a yellow box on a table."},
            "s2_neutral": {"word": "none", "marked": "I didn't tell him to open the green box."},
        },
    },
}
