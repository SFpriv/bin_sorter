# Bin sorter simulation — project notes for Claude Code

## What this project is

A secondary-school team (3 students) entry for the **YAI Singapore youth AI hackathon, Season 26/27**,
**AI Robotics & Smart Devices** quest. It's a 4-drawer trash sorter that runs a full
**sense → decide → act** loop:

- **Sense:** webcam photo (OpenCV), or photos from a folder
- **Decide:** the team's own Teachable Machine image model (TensorFlow Lite export, run with LiteRT)
  plus a confidence threshold — below it, the bin holds the item back ("ask a person")
- **Act:** a MuJoCo physics simulation of the team's 3D-designed bin: the tray turns to one of two
  positions, tips ±40°, and the item slides into a drawer; the code then checks which drawer it landed in

**Classes (team decision, 28 Nov 2026):** A Paper, B Plastic and metal, C Food waste, D General waste, plus Nothing.
The food-waste angle came from the team's research into Singapore's waste categories. (They first found NEA's
*general waste collector licence* classes A–D; those cover what trucks may carry, e.g. sludge and sewage, so they
don't suit a camera bin. Only Class B, food waste, carried over.)

**Size:** the simulation runs at canteen size, `bin_scale` 2.5 (900 mm wide, opening about 1 m high, drawers
about 42 L each). The 3D-print STEP/STL files stay at the original size (`bin_scale` 1.0). Items are always real size.

The quest allows simulations ("judged the same" as hardware). Judges score the loop, the tests and the
students' decisions — **not** code size or cleverness.

## Who you're working with

Students aged about 13–17, learning as they go. When you change code:

- Explain **what** you changed and **why** in plain English, short sentences, no jargon without a one-line meaning.
- Prefer small, readable changes over clever ones. Students must be able to explain every line to judges.
- Don't write the team's process log or test-table conclusions for them. After a change, give a 2–3 line
  summary they can put into their own words.
- Ask before adding new dependencies, paid services, or online APIs.

## Files

| File | Role |
|---|---|
| `sorter_sim.py` | Main program: `Classifier` (AI), `decide()` (safety rule), `BinSim` (physics + servos), `SortCycle` (state machine for one item), `ResultLog` (CSV), window/`panel()`, modes (`interactive`, `test_folder`, `stress`, `record_demo`) |
| `bin_model.py` | Builds the MuJoCo MJCF XML. Collisions = simple boxes; visuals = STL meshes |
| `config.json` | All settings (classes → drawers, threshold, servos, friction, items). Change behaviour here first |
| `meshes/` | 54 STL files + `parts.json` (all bin dimensions in mm, at `bin_scale` 1.0) exported from the CAD model |
| `model/` | The team's Teachable Machine export (`*.tflite` + `labels.txt`) — not in the repo by default |
| `test_photos/<class>/` | Test photos the AI was NOT trained on |
| `runs/` | Output CSVs and videos (generated) |

## How to run (Mac, Python 3.12/3.13, inside `.venv`)

```bash
source .venv/bin/activate
python sorter_sim.py --manual              # no AI, keys 1-4 drop into A-D
python sorter_sim.py                       # webcam + AI (SPACE = photo)
python sorter_sim.py --images test_photos  # photos from folder
python sorter_sim.py --test test_photos    # no window: accuracy per class + confusion table + CSV
python sorter_sim.py --stress 10           # no window: every item into every drawer 10x
python sorter_sim.py --record-demo demo.mp4
```

**After any change to physics, servos or the cycle, run `--stress 5` and compare with the baseline below.**
After any change to the AI or `decide()`, run `--test test_photos`.

## Key facts — don't change these silently

- Units in MuJoCo: metres, kg, N·m. CAD/`parts.json`: millimetres.
- +Y = front (display side). Facing the display: C front-left, D front-right, A behind D, B behind C.
- Turn + tip recipe (`config.json` → `servo.section_moves`): position 1 (45°) → A (tip −) / C (tip +);
  position 2 (135°) → B (tip −) / D (tip +). Home = position 1. Motors only need 180° of travel
  (small hobby servos are fine at 3D-print size; canteen size needs much stronger motors, see baseline).
- At `bin_scale` 1.0: tilt axle z = 200 mm; tray underside 206 mm; divider tops 140 mm; drawer tops 126 mm.
  Every length is multiplied by `bin_scale`; mechanism masses by `bin_scale`³; items are NOT scaled.
- Max safe tilt is about 45°: further, the tray hits the dividers and position plate (checked in the sim).
- MuJoCo treats collision meshes as convex hulls, so **collision geometry must stay as primitives**
  (boxes/cylinders). Meshes are visual only (`contype=0`).
- Friction: MuJoCo uses the higher of two touching geoms' friction. Textbook: a flat item slides at angle θ
  only if friction < tan θ (0.84 at 40°, 1.0 at 45°). In the sim, flat items still slid at 0.9 and stuck at 1.2
  (at both 40° and 45°): MuJoCo's slightly soft contacts let items creep near the limit. Round items roll regardless.
- Contact stiffness: `physics.contact_time_s` = 0.004 (MuJoCo default 0.02 is too soft: a falling flat item sank
  21 mm into the tray and fell through). Don't raise it. Don't thicken collision boxes to work around this.
- Item sizes/masses in `config.json` are rough guesses until the team weighs real items.
- The Keras `.h5` export from Teachable Machine often fails in new TensorFlow ("DepthwiseConv2D groups").
  Use the TensorFlow Lite floating-point export.
- macOS: don't use MuJoCo's `launch_passive` viewer (needs `mjpython` and clashes with OpenCV windows).
  The app renders offscreen with `mujoco.Renderer` and shows everything in one OpenCV window.

## Baseline results (28 Nov 2026)

**Canteen size (`bin_scale` 2.5, default config, tilt 40°):**

- Stress test, 8 items × 4 drawers × 5 drops: **160/160** in the right drawer (can, 1.5 L bottle, carton,
  folded paper, takeaway box, food lump, wrapper, 250 g jar).
- Peak motor torque needed: tilt about 3–3.5 N·m (jar; varies run to run), pan 2.3 N·m, with the 1.6 kg simulated tray (400×325×10 mm).
  At 45°: tilt peak 4.6 N·m. Limits in config are 5 N·m. Pick real motors rated at least ~2× the peak.
- Items ×3 heavier (`--mass-scale 3`): all still land correctly, but the 750 g jar **maxes out the 5 N·m
  tilt motor** (450 g food: 4.5 N·m). Heavy items are the motor-sizing case.
- **Sticky items (`--friction 1.2`, like wet food): flat items stay stuck at 40° and 45° (0/12 for food).**
  The tray can't tip further without hitting the dividers. Ideas to test: a non-stick tray surface, a shake
  routine, raising the axle/lowering the dividers to allow a steeper tip, a scraper.

**3D-print size (`bin_scale` 1.0):** all items pass except round 200 mm bottles, which sometimes roll off the
open tray ends (37/40 in the latest run). At canteen size the bigger tray fixed this.

**Both sizes:**

- Full loop with a test model: 15/15 dispatched items landed correctly; a 54%-confidence wrong guess was
  correctly held back.
- Not yet tested on real hardware: the live webcam.

## YAI rules that affect the code

- Every AI tool and model used must be disclosed (Teachable Machine, any API, and AI assistants such as
  Claude Code that helped write code). Keep that list up to date.
- Work must be done inside the build window (from 19 Oct 2026).
- Minimum deliverables include a working demo, a test table, and one round of improvements with
  before/after numbers — the `--test` and `--stress` outputs are the evidence.
- Never put API keys in code or in files that get shared. Use an environment variable.
- Photos: no faces or personal items in training/test photos.
