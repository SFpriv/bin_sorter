# Test results: the same 75 test photos for every model

`python sorter_sim.py --test test_photos`: 25 TrashNet photos each for Paper, "Plastic, metal and glass" and
General waste (none of them used for training). Confidence threshold 70%: below it the bin holds the item back.
No Food waste test photos yet.

| | Teachable Machine v1 (1 Dec) | Teachable Machine v2 (3 Dec) | SentiSight model 1 (4 Dec, 5 min) | **Teachable Machine v3 (13 Dec)** |
|---|---|---|---|---|
| Paper | 20/25 | 21/25 | 21/25 | 21/25 |
| Plastic, metal and glass | 22/25 | 23/25 | 23/25 | 25/25 |
| General waste | 16/25 | 11/25 | 16/25 | 12/25 |
| **AI correct, all photos** | **58/75 (77%)** | **55/75 (73%)** | **60/75 (80%)** | **58/75 (77%)** |
| Sent to a drawer | 73 | 71 | 67 | 73 |
| **Sent to the WRONG drawer** | **16** | **17** | **10** | **17** |
| Held back ("ask a person") | 2 | 4 | 8 | 2 |
| ...of which the AI was actually right | 1 | 1 | 3 | 2 |
| Whole loop (right drawer, or rightly held back) | 57/75 (76%) | 54/75 (72%) | 57/75 (76%) | 56/75 (75%) |
| Mechanism (landed where the AI sent it) | 73/73 | 71/71 | 67/67 | not run (AI only) |

Files: `model-v1_test_2026-12-03.csv`, `model-v2_test_2026-12-03.csv`, `sentisight-model-1_test_2026-12-05.csv`, `tm-v3_test_2026-12-13.csv`.

How the SentiSight row was made: the team ran the 75 photos through the model on the SentiSight website
("Make a new prediction") and downloaded the results (`sentisight-model-1_website-predictions/`). Claude fed
those answers into the same `--test` code (same threshold, same simulation), instead of calling the API.
SentiSight's label `Plastic_and_metal` counts as "Plastic, metal and glass" (`config.json` → `sentisight.label_names`).

Things that differ between the models: Teachable Machine v1 and SentiSight were trained on the same photo folder
(SentiSight kept 30% of it aside for validation). We don't know which photos v2 was trained on.

## Added 13 Dec 2026

**How the v3 row was made:** Claude ran the v3 export (`model_unquant.tflite`, labels Plastic, Metal, Glass / Paper /
General Waste / Food Waste) on the 75 photos with the same image preparation and 70% threshold as `--test`, but
without the physics simulation. To check the method, model v1 was run the same way and gave 58 correct and 16 wrong
drawers again, the same as on 3 Dec. v3 confusion: General waste went 9 to Paper and 4 to Plastic; 13 of the
17 wrong drawers were at 90% confidence or more. v3's labels.txt names don't match config.json, so rename them before
using v3 in the sim. We don't know for sure which photo folder v3 was trained on.

**Food waste check (not a fair test yet):** 150 random photos from `3 Photos/new_photos_v2_only/Food waste`
(Garbage Dataset "biological"). These photos are also in `training_photos_v2`.

| | TM v1 (never saw these photos) | TM v3 (probably trained on them) |
|---|---|---|
| Top answer Food waste | 88/150 (59%) | 148/150 (99%) |
| Sent to the WRONG drawer | 55 | 1 |
| Held back | 9 | 1 |

v1's score is the fair one. v3's 99% is probably memory, so it isn't v3's Food waste score. We still have no
Food waste photos that no model has trained on. Files: `food-gd-sample150_tm-v1.csv`, `food-gd-sample150_tm-v3.csv`.

**SentiSight model 2 (trained 9 Dec, not valid):** its predictions on 300 Garbage Dataset glass/metal/plastic photos (shared 13 Dec) put
290/300 in Plastic, metal and glass. These were probably training photos, and model 2 was trained with duplicate
uploads, so this doesn't count as a test score. File: `sentisight-model-2_predictions_gd-glass-metal-plastic.json`.
