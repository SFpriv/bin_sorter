# Training and test photos

Credit these in the process log and the AI disclosure.

| Dataset | Licence | Link | Used for |
| --- | --- | --- | --- |
| TrashNet (Gary Thung, Mindy Yang) | MIT, see `TRASHNET_LICENSE.txt` | https://github.com/garythung/trashnet | Paper, Plastic, metal and glass, General waste |
| RealWaste (Single, Iranmanesh & Raad, 2023) | CC BY 4.0 | https://doi.org/10.24432/C5SS4G | All four bins, including Food waste |

## In this repo

- `training_photos/`: the TrashNet photos used to train model v1 (sorted 1 Dec 2026, random seed 2026)
  - Paper 250 (125 paper + 125 cardboard), "Plastic, metal and glass" 250 (84 plastic + 83 metal + 83 glass),
    General waste 112
- `../test_photos/`: 25 TrashNet photos per bin, picked BEFORE the training photos and never trained on

## Not in this repo (too big for GitHub)

The RealWaste photos (about 650 MB). Download from the link above. These are the folders that
match the class counts below (worked out from the counts, so check them against what you uploaded):

| Teachable Machine class | RealWaste folders |
| --- | --- |
| Paper | Paper |
| Plastic, Metal, and Glass | Plastic, Metal, Glass |
| Food Waste | Food Organics |
| General Waste | Miscellaneous Trash |

Teachable Machine counts for model v1: Paper 752, Plastic/Metal/Glass 2384, Food Waste 413, General Waste 607.
