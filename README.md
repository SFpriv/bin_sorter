# Bin sorter simulation (sense → decide → act)

A real AI model looks at a photo, decides which drawer the item belongs in, and a physics
simulation of your v2 bin turns the tray, tips it, and checks which drawer the item really lands in.

- **Sense:** your Mac's webcam, or a folder of photos
- **Decide:** your Teachable Machine model + a confidence check ("not sure" → hold the item back)
- **Act:** MuJoCo physics of the v2 bin (turn to position 1 or 2, tip ±40°)

The YAI quest page says simulations are judged the same as hardware builds.

Team plan: [two-week plan with a Gantt chart](docs/two-week-plan.md) (30 Nov to 13 Dec 2026).

---

## 1. Set up (once, on your MacBook)

Open **Terminal**, go into this folder, then:

```bash
python3 --version          # needs 3.12 or 3.13. If not, install Python 3.12 from python.org
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Every time you open a new Terminal later, run `source .venv/bin/activate` first.

## 2. Try it without AI first

```bash
python sorter_sim.py --manual
```

Press **1–4** to drop an item into drawer A–D. This checks the physics works on your Mac.

## 3. Train your AI in Teachable Machine

1. teachablemachine.withgoogle.com → **Image Project → Standard image model**
2. Make one class per bin, plus a class called **Nothing** (photos of the empty tray).
   The class names must match the names in `config.json` → `classes` **exactly**
   (or change `config.json` to match yours).
3. Train, then **Export Model → Tensorflow Lite → Floating point → Download my model**.
4. Unzip it into the `model` folder. You should have `model/labels.txt` and a `.tflite` file.

Why TensorFlow Lite and not Keras? Teachable Machine's Keras `.h5` file often fails to load
in new TensorFlow versions (the "DepthwiseConv2D groups" error). The TFLite file loads fine.

## 4. Run the full loop

| What | Command |
|---|---|
| Webcam: hold an item up, press SPACE | `python sorter_sim.py` |
| Photos from a folder (SPACE = next) | `python sorter_sim.py --images test_photos` |
| Same, but runs by itself (good for a video) | `python sorter_sim.py --images test_photos --auto` |
| **Test table** (no window) | `python sorter_sim.py --test test_photos` |
| Physics stress test | `python sorter_sim.py --stress 10` |
| Heavier items (×3 mass) | `python sorter_sim.py --stress 10 --mass-scale 3` |
| Stickier items/tray | `python sorter_sim.py --stress 10 --friction 0.9` |
| Make a demo video (no window) | `python sorter_sim.py --record-demo demo.mp4` |

The first webcam run asks for camera permission. If it doesn't work:
**System Settings → Privacy & Security → Camera** → allow Terminal (or VS Code), then run again.

### Keys in the window

| Key | Does |
|---|---|
| SPACE | take photo (webcam) / next photo (folder) |
| 1–4 | manual drop into A–D (logged as MANUAL, not AI) |
| R | start / stop recording a video into `runs/` |
| A / D, W / S, Z / X | turn, tilt and zoom the 3D view |
| V | hide / show the see-through walls |
| Q | quit |

## 5. Results (for your test table and process log)

Every run saves a CSV in `runs/`:

| Column | Meaning |
|---|---|
| `true_label` | the correct class (from the photo's folder name, `--test` / `--images` only) |
| `predicted`, `confidence` | what the AI said |
| `decision_section` | the drawer it sent the item to (`none` = held back as not sure) |
| `landed` | where the item really ended up in the physics |
| `mechanism_ok` | landed where the AI sent it? (tests the bin) |
| `overall_ok` | ended in the correct drawer, or was rightly held back? (tests the whole loop) |
| `peak_*_torque_nm` | the most torque each servo needed (compare with your servo's rating) |

`--test` also prints the accuracy per class and a confusion table: copy them into your test table.

**Test photos:** put them in `test_photos/<class name>/`. Use photos the AI was **not** trained on.

## 6. Change the setup (`config.json`)

- `classes`: which class goes to which drawer, and which shape is dropped in the simulation
- `confidence_threshold`: below this, the bin holds the item back ("ask a person")
- `servo`: tilt angle, speed, torque (from your servo's datasheet: kg·cm × 0.098 = N·m)
- `physics`: tray friction (smooth acrylic is lower than cardboard)
- `items`: sizes (metres) and masses (kg). **These are rough guesses: weigh your real items and update them.**

The bin's shape comes from the `meshes` folder (exported from the Fusion/STEP model).

## 7. Be honest about what this is

- The **AI is real**: it's your model running on real photos.
- The **bin is simulated**: friction, masses and servo behaviour are approximations, so results
  show trends (what fails and why), not exact real-world numbers.
- YAI rules: list every AI tool you used and what it did, e.g. Teachable Machine (image model),
  MuJoCo (physics), and any AI assistant that helped write this code or design the bin.
  Make sure every team member can explain how the code works; judges score your understanding.

## Troubleshooting

| Problem | Fix |
|---|---|
| `No module named mujoco` | run `source .venv/bin/activate`, then `pip install -r requirements.txt` |
| "AI model not loaded" | check the `model` folder has a `.tflite` and `labels.txt` |
| "Add to config.json classes: …" | a class name in `labels.txt` isn't in `config.json` → add it |
| A line saying `Failed to initialize VideoWriter` | harmless: it falls back to another video format |
| Window is slow | close other apps, or lower `view` width/height in `config.json` |
