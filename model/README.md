# Model v1 (Teachable Machine, exported 1 Dec 2026)

- `model_unquant.tflite`: TensorFlow Lite, floating point export
- `labels.txt`: `Paper`, `Plastic, Metal, and Glass`, `Food Waste`, `General Waste`

**Not ready to run yet:** these class names don't match `config.json`
(`Plastic and metal`, `Food waste`, `General waste`, `Nothing`), so `sorter_sim.py` stops with
"Add to config.json classes". There is also no `Nothing` class. Next version: rename the classes in
Teachable Machine (or change `config.json`), add `Nothing`, retrain and export again.

Training data: see `../data/README.md`.
