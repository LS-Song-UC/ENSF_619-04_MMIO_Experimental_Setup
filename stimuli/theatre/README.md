# Theatre-task stimuli

- `items.json`: one entry per item (scene + stressed word) with the target answer and file hashes.
- `images/`: input scenes, generated with FLUX.2 Klein 4B and checked by eye.
- `audio/`: 16 kHz voice clips. **Not in git**, because they are a real person's voice. Copy the folder by hand; runs check every file against `items.json`.

All current items are the `dev` set, already used to develop the prompts. Formal collection needs a separate `formal` set and refuses to start without one.
