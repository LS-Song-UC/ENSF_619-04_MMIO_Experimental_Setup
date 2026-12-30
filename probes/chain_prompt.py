"""Prompt versions for the reasoning stage. Tuned on the OLD box/ball scenes only."""
import re

RULE = ("The word I stress is the part to change. Swap it for the alternative among the people and things around me, "
        "and keep the rest the same. ")
EX = ('For example, I say "Pass the small spoon to the baker" and stress "small". If you can see a small spoon and a large '
      'spoon, the result is "Pass the large spoon to the baker." ')
NO_GUESS = "If you don't know which word I stressed, or can't see the alternative, write \"unknown\" instead of guessing."
UNK = ('If I stress "small" but there is no picture showing another spoon, the result is "unknown". If I don\'t tell you '
       'which word I stressed, the result is "unknown", even if there is a picture. Never guess.')
FIELDS = ("Reply with exactly four lines:\n"
          "STRESSED: <the word I stressed, or unknown>\n"
          "ALTERNATIVE: <the person or thing you can see that replaces it, or unknown>\n"
          "RESULT: <the corrected instruction, or unknown>\n"
          "DRAW: <one sentence for an illustrator: who is now holding what, or unknown>")
VERSIONS = {
    "A_two_lines": RULE + EX + NO_GUESS + "\nReply with exactly two lines:\nRESULT: <the corrected instruction>\n"
                   "DRAW: <one sentence for an illustrator: who is now holding what>",
    "B_four_lines": RULE + EX + NO_GUESS + "\n" + FIELDS,
    "C_four_lines_unknown_examples": RULE + EX + "If I stress \"small\" but you can't see any other spoon, STRESSED is small "
                   "and the other three lines are unknown. If I don't tell you which word I stressed, all four lines are "
                   "unknown, even if you can see other people and things. Never guess.\n" + FIELDS,
    "D_two_lines_unknown_examples": RULE + EX + UNK + "\nReply with exactly two lines:\nRESULT: <the corrected "
                   "instruction, or unknown>\nDRAW: <one sentence for an illustrator: who is now holding what, or unknown>",
    "E_look_first": RULE + EX + UNK + "\nReply with exactly three lines:\nSEEN: <the people and things in the picture, or "
                   "no picture>\nRESULT: <the corrected instruction, or unknown>\nDRAW: <one sentence for an illustrator: "
                   "who is now holding what, or unknown>",
    # Speakable replies: no labels, because Qwen voices its whole answer.
    "F_one_line": RULE + EX + NO_GUESS + "\nReply with only the corrected instruction.",
    "G_one_line_no_unknown": RULE + EX + "\nReply with only the corrected instruction.",
    "H_two_sentences": RULE + EX + UNK + "\nReply with exactly two short sentences and no labels: first the corrected "
                       "instruction, then who is now holding what. If the result is unknown, reply only \"unknown\".",
    "I_two_sentences_short": RULE + EX + NO_GUESS + "\nReply with exactly two short sentences and no labels: first the "
                             "corrected instruction, then who is now holding what.",
}


def build(version, line, stressed=None):
    note = f' {{"stressed_word": "{stressed}"}}' if stressed else ""
    return f'My line is: "{line}"{note}\n{VERSIONS[version]}'


def parse(ans):
    if "RESULT" not in ans and "STRESSED" not in ans:  # unlabelled: corrected line, then the drawing sentence
        parts = [x.strip(' .,"') for x in re.split(r"(?<=[.!?])\s*(?=[A-Z])", ans.replace("\n", " ").replace('"', "").strip())] + [""]
        return dict(seen="", stressed="", alternative="", result=parts[0], draw=parts[1])
    out = {}
    for k in ("SEEN", "STRESSED", "ALTERNATIVE", "RESULT", "DRAW"):
        m = re.search(k + r":\s*(.*?)(?=\s*(?:SEEN|STRESSED|ALTERNATIVE|RESULT|DRAW):|\n|$)", ans)
        out[k.lower()] = m.group(1).strip(' .,"') if m else ""
    return out
