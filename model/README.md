# Model v2 (Teachable Machine, exported 3 Dec 2026) — the model the simulation uses now

- `model_unquant.tflite`: TensorFlow Lite, floating point export
- `labels.txt`: the class names the code uses. **Edited by hand** so they match `config.json`.
- `labels_teachable_machine.txt`: the original names from Teachable Machine, kept for the record.

Why we edited `labels.txt`: the model only outputs 4 numbers (one per class, in order 0–3).
`labels.txt` just gives each number a name. Teachable Machine called them
`Plastic, Metal, Glass`, `Paper`, `General Waste`, `Food Waste`, but `config.json` and the
`test_photos` folders use `Plastic, metal and glass`, `Paper`, `General waste`, `Food waste`.
We kept the same order and only changed the spelling. Next time, name the classes in Teachable
Machine exactly like `config.json`, and this step isn't needed.

Still missing: a `Nothing` class (empty tray).

## Test results (`python sorter_sim.py --test test_photos`, 3 Dec 2026)

75 TrashNet test photos (25 each: Paper, Plastic, metal and glass, General waste). No Food waste test photos yet.
Confidence threshold 70%. Full tables: `../results/model-tests/`.

| | Model v1 (1 Dec) | Model v2 (3 Dec) |
|---|---|---|
| Paper | 20/25 | 21/25 |
| Plastic, metal and glass | 22/25 | 23/25 |
| General waste | 16/25 | **11/25** |
| AI correct, all photos | 58/75 (77%) | 55/75 (73%) |
| Whole loop (right drawer, or rightly held back) | 57/75 (76%) | 54/75 (72%) |
| Mechanism (landed where the AI sent it) | 73/73 | 71/71 |

v2 mostly mistakes General waste for Paper (10 of 25). These test numbers only count if none of the
75 test photos were uploaded to Teachable Machine.

Model v1 is kept in `archive/model-v1/` (its `labels.txt` has the original Teachable Machine names).
To go back to v1: copy its `.tflite` here, and write `labels.txt` as
`0 Paper`, `1 Plastic, metal and glass`, `2 Food waste`, `3 General waste`.

Training data: see `../data/README.md`.
