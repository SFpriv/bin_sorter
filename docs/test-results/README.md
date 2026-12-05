# Test results: the same 75 test photos for every model

`python sorter_sim.py --test test_photos`: 25 TrashNet photos each for Paper, "Plastic, metal and glass" and
General waste (none of them used for training). Confidence threshold 70%: below it the bin holds the item back.
No Food waste test photos yet.

| | Teachable Machine v1 (1 Dec) | Teachable Machine v2 (3 Dec) | SentiSight model 1 (4 Dec, 5 min) |
|---|---|---|---|
| Paper | 20/25 | 21/25 | 21/25 |
| Plastic, metal and glass | 22/25 | 23/25 | 23/25 |
| General waste | 16/25 | 11/25 | 16/25 |
| **AI correct, all photos** | **58/75 (77%)** | **55/75 (73%)** | **60/75 (80%)** |
| Sent to a drawer | 73 | 71 | 67 |
| **Sent to the WRONG drawer** | **16** | **17** | **10** |
| Held back ("ask a person") | 2 | 4 | 8 |
| ...of which the AI was actually right | 1 | 1 | 3 |
| Whole loop (right drawer, or rightly held back) | 57/75 (76%) | 54/75 (72%) | 57/75 (76%) |
| Mechanism (landed where the AI sent it) | 73/73 | 71/71 | 67/67 |

Files: `model-v1_test_2026-12-03.csv`, `model-v2_test_2026-12-03.csv`, `sentisight-model-1_test_2026-12-05.csv`.

How the SentiSight row was made: the team ran the 75 photos through the model on the SentiSight website
("Make a new prediction") and downloaded the results (`sentisight-model-1_website-predictions/`). Claude fed
those answers into the same `--test` code (same threshold, same simulation), instead of calling the API.
SentiSight's label `Plastic_and_metal` counts as "Plastic, metal and glass" (`config.json` → `sentisight.label_names`).

Things that differ between the models: Teachable Machine v1 and SentiSight were trained on the same photo folder
(SentiSight kept 30% of it aside for validation). We don't know which photos v2 was trained on.
