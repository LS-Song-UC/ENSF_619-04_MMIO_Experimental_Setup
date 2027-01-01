# Scoring guide (partly agreed, see Status)

Written on 2027-01-01, **after** seeing the development answers from ARC job 52407732. The paper must say so. It applies unchanged to the formal items, and must be final before they are collected.

Example item: *"Give the chef the green box"*, stress on **green**. The photo shows a chef, a pirate, a green box and a purple box. Correct: *"Give the chef the purple box."*

## 1. The written answer: two separate questions

| Question | 1 | 0 | What it tests |
|---|---|---|---|
| **A. Follows the stress** | Only the stressed part was swapped (here, the colour) | Another part, both parts, or nothing was swapped, or the word was just dropped | Speech |
| **B. Real alternative** | Everything swapped in is in the photo (purple, pirate) | It was made up (red, waiter), or nothing was swapped | Photo |

- "Give the chef the **red** box" scores A = 1, B = 0. "Give the **pirate** the green box" scores A = 0, B = 1.
- Word order does not matter: "Give the purple box to the chef" is fine.
- **"Unknown" is not scored on A or B.** It is counted as its own outcome.

**Outcome:** correct (A = 1 and B = 1), unknown, or wrong. Report all three shares. If one number is needed: correct +1, unknown 0, wrong -1, so a confident wrong answer ranks below "I can't tell".

**Pairs:** each line is used with both stresses. A scene earns pair credit, for A and for the outcome, only when both are right. Always swapping the person therefore earns 0, although it looks half right item by item. B is reported per item, because it does not depend on the stress.

## 2. Spoken answer (0-2), against Qwen's own written answer

| 2 | 1 | 0 |
|---|---|---|
| Every word matches and is clear | Understandable, but a word is wrong, missing or unclear | Cannot be understood, or no audio |

## 3. Picture (0-2), against Qwen's own written answer

One point for the right person, and one for the right object in the right colour with that person. Extra people or objects that make it unclear who gets what lose the second point. Not rated when the answer is "unknown": there is nothing to draw.

Speech and pictures are judged against what Qwen wrote, even when that was wrong, so one mistake is not counted twice.

## Who scores

1. `auto_*` columns are a first pass from the text. "Unclear" answers are left for a person.
2. The user scores everything without seeing the condition number.
3. GPT Astra 6.3 scores the same answers separately and its reasoning is saved. Report agreement, and keep the user's score where they differ.

## Judge prompt (draft, for A and B)

> A speaker said a line and stressed one word. The stressed word marks the part to change; it should be swapped for the other option in the scene, and everything else kept.
> Line: {line} / Stressed word: {stressed} / People: {person} / Objects: {object} / Answer: {answer}
> First explain your reasoning in one or two sentences. Then give: `outcome` ("unknown" if the answer declines, otherwise "answered"), `follows_stress` (1 if only the stressed part was swapped, otherwise 0), and `real_alternative` (1 if everything swapped in is among the listed options, otherwise 0). Use null for both scores if the outcome is "unknown". Reply as JSON with the keys reasoning, outcome, follows_stress, real_alternative.

## Status

- **Agreed by the user, 2027-01-01:** A and B replace the earlier 0-4 scale for understanding, and a dropped word ("the box") scores A = 0.
- **Still draft:** the speech and picture scales, the +1/0/-1 number, and the judge prompt.
