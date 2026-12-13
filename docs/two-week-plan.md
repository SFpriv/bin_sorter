# Two-week plan: Mon 30 Nov to Sun 13 Dec 2026

By Sun 13 Dec the full loop runs on the laptop: webcam photo → Teachable Machine names the item type → our code picks the drawer → the simulation tips the tray into it. SentiSight is trained on the same photos as a comparison.

**Owners** (roles still to be confirmed): Data & testing owns the photos, test set and comparison table. Model & software owns both models, the simulation code and the colour-rule baseline. Build & story owns the 3D model, the photo rig, the log and the intro.

![Gantt chart of the two-week plan, 30 Nov to 13 Dec 2026](two-week-plan-gantt.png)

TM = Teachable Machine. The day-by-day tables below have the detail and the owner of each task.

## Week 1: 30 Nov to 6 Dec, set up and first models

| Day | Data & testing | Model & software | Build & story |
| --- | --- | --- | --- |
| Mon 30 Nov | **All, 30 min:** name the 4 bins, agree roles and a check-in time, and confirm the model split (Teachable Machine for the demo, SentiSight to compare). Then list the item types for each bin | Write the item type → drawer mapping into `config.json` | Ask the teacher: when did the school project start, and can it also be our YAI entry? Write log entry 3 |
| Tue 1 Dec | Count what's wrong in one school bin and photograph it (no faces) | Claim the SentiSight power-up (opens today). A parent sets up accounts for anyone under 16 | 3D: set the largest item we accept. Lock the tray size and camera height |
| Wed 2 Dec | Pick the test items, 20 per bin. Keep them apart and never train on them | Sim: weigh 5 real items, put the weights in `config.json`, and rerun `--stress 5` as the new baseline | 3D: at 3D-print size the v3 deck catches long items (78 of 96). Sketch more clearance: lower the dividers and deck, or raise the axle |
| Thu 3 Dec | Build the photo rig with Build & story: cardboard tray, fixed camera and lamp at the model's positions | Sim: run `--stress 5 --friction 1.2` for the sticky-food before number (0 of 12 food at 40°). Then try one fix idea, such as a shake routine or a steeper tip | Photo rig, with Data & testing |
| Fri 4 Dec | Photos batch 1: about 15 per item type, on the rig | Sim: first live webcam test (not tested yet). Note what goes wrong | 3D: update the model to the clearance fix that tested best |
| Sat 5 Dec | Photos batch 2: other lighting, angles, crushed and dirty items. Upload to both tools with exactly the same item-type names | Sim: rerun `--stress 5 --friction 1.2` with the fix. Record before and after | 3D: freeze v4. Export the STEP and the meshes for the sim |
| Sun 6 Dec | **All:** check-in, log entry 4 | Train Teachable Machine v1 (TFLite floating-point export) and a short SentiSight run (about 10 min) | Write down which 3D sizes changed and why |

**Week 1 is done when:** the bins and mapping are set, the teacher has answered, both models have trained once, sticky food has before and after numbers, and 3D v4 is frozen.

## Week 2: 7 to 13 Dec, full loop and the comparison

| Day | Data & testing | Model & software | Build & story |
| --- | --- | --- | --- |
| Mon 7 Dec | List the items each model got wrong (the hard cases) | Put the Teachable Machine model in `model/`. Run `--test test_photos` | Print the tray and camera bracket if you have a printer (optional) |
| Tue 8 Dec | Take about 10 more photos of each weak item | SentiSight: predict the same test photos on the website and download the CSV | Draft the intro: the problem, our 4 bins and why |
| Wed 9 Dec | Upload the new photos to both tools. Set up the comparison table: item, correct bin, Teachable Machine, SentiSight, colour rule | Colour-rule baseline on the test photos | Finish the printed or cardboard parts |
| Thu 10 Dec | Check the test set is still untouched | Retrain both models (v2) | **Checkpoint:** if Teachable Machine isn't sorting in the sim yet, pause the 3D work and everyone helps |
| Fri 11 Dec | Fill in the comparison table | Full loop: live webcam and Teachable Machine v2 in the sim | Screen-record one full loop (`--record-demo`) |
| Sat 12 Dec | Finish the comparison numbers | Choose a starting confidence threshold from the results | Log notes for Sunday |
| Sun 13 Dec | **All:** live demo of the full loop on 10 items, and log entry 5 with the numbers. Decide whether to keep Teachable Machine for the demo or switch to SentiSight online (needs internet and a code change) | | |

**Week 2 is done when:** a webcam photo goes through Teachable Machine and the sim tips it into the right drawer, and we have Teachable Machine vs SentiSight vs colour rule on the same test photos. The full test table v1 stays in week 3.

## Postmortem of this plan

The simulation is the plan's safety net: YAI counts simulations the same as real builds ([YAI Quests](https://yai.sg/tracks/)). Running two models adds evidence, but also work.

| # | Weak point | Fix in the plan |
| --- | --- | --- |
| 1 | **3D and sim earn no marks on their own.** Judges score "the loop, your tests, and your decisions, not the hardware" | Thu 10 Dec checkpoint: if Teachable Machine isn't sorting in the sim, 3D pauses |
| 2 | **Photos must match the final camera view.** If the tray or camera moves after we take photos, accuracy can drop | Lock tray size and camera height on Tue 1 Dec, before the photo rig is built |
| 3 | **Labelling by item type means more classes.** At 15 photos each, 12 item types already need about 180 photos | Count photos per item type each weekend. Merge item types that are rare or look alike |
| 4 | **Two models double the uploads and training,** and item-type names can drift apart | Upload the same folders on the same day with the same names. Compare only on the same test photos |
| 5 | **SentiSight needs internet.** Its offline server runs only on Linux and needs a paid licence after a 30-day trial | Teachable Machine is the demo model. Switch to SentiSight online only if the team agrees on 13 Dec |
| 6 | **A sim success rate is not a real servo's** | Label sim results as simulation in the log |
| 7 | **A non-stick tray can't be tested by lowering the tray's friction alone.** The sim uses the higher of the two touching frictions, so a sticky item stays sticky | Test a shake routine or a steeper tip first. If we lower the item's friction to stand for a coating, say so in the log |
