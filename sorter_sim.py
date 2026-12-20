"""Bin sorter simulation: sense -> decide -> act.

  sense  : webcam photo (or photos from a folder)
  decide : your Teachable Machine model (TensorFlow Lite export) or your SentiSight.ai model
           (online) + confidence check
  act    : MuJoCo physics model of the v2 bin turns the tray, tips it, and the item
           slides into a drawer. The program then checks which drawer it really landed in.

Run `python sorter_sim.py --help` for all modes. Keys in the window are listed on screen.
"""
import argparse
import csv
import datetime as dt
import json
import math
import os
import random
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import bin_model  # noqa: E402

try:
    import mujoco
except ImportError:
    sys.exit("MuJoCo is not installed. Run:  pip install -r requirements.txt")
try:
    import cv2
except ImportError:
    sys.exit("OpenCV is not installed. Run:  pip install -r requirements.txt")


# --------------------------------------------------------------------------- config
def load_config(path):
    with open(path) as f:
        cfg = json.load(f)
    for k in ("model", "labels"):
        if cfg.get(k) and not os.path.isabs(cfg[k]):
            cfg[k] = os.path.join(os.path.dirname(os.path.abspath(path)), cfg[k])
    # Teachable Machine names the file model_unquant.tflite (floating point) or model.tflite: accept either
    if cfg.get("model") and not os.path.exists(cfg["model"]):
        folder = os.path.dirname(cfg["model"])
        found = sorted(f for f in os.listdir(folder) if f.endswith(".tflite")) if os.path.isdir(folder) else []
        if found:
            cfg["model"] = os.path.join(folder, found[0])
    return cfg


# --------------------------------------------------------------------------- AI (decide)
class Classifier:
    """Runs a Teachable Machine TensorFlow Lite model on a photo."""

    def __init__(self, model_path, labels_path):
        if not os.path.exists(model_path):
            raise FileNotFoundError(
                f"Model not found: {model_path}\nExport from Teachable Machine: Export Model -> "
                "Tensorflow Lite -> Floating point -> Download, unzip into the 'model' folder.")
        Interpreter = None
        try:
            from ai_edge_litert.interpreter import Interpreter
        except ImportError:
            try:
                from tflite_runtime.interpreter import Interpreter
            except ImportError:
                try:
                    import tensorflow as tf
                    Interpreter = tf.lite.Interpreter
                except ImportError:
                    raise ImportError("No TFLite runtime found. Run:  pip install ai-edge-litert")
        self.it = Interpreter(model_path=model_path)
        self.it.allocate_tensors()
        self.inp = self.it.get_input_details()[0]
        self.out = self.it.get_output_details()[0]
        _, self.h, self.w, _ = self.inp["shape"]
        self.labels = []
        with open(labels_path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                parts = line.split(maxsplit=1)
                self.labels.append(parts[1] if len(parts) == 2 and parts[0].isdigit() else line)

    def predict(self, bgr):
        h, w = bgr.shape[:2]
        s = min(h, w)
        crop = bgr[(h - s) // 2:(h - s) // 2 + s, (w - s) // 2:(w - s) // 2 + s]
        img = cv2.cvtColor(cv2.resize(crop, (int(self.w), int(self.h)), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
        dtype = self.inp["dtype"]
        if dtype == np.float32:
            x = img.astype(np.float32) / 127.5 - 1.0          # same scaling as Teachable Machine's sample code
        elif dtype == np.int8:
            x = (img.astype(np.int16) - 128).astype(np.int8)
        else:                                                   # quantized (uint8) export
            x = img.astype(dtype)
        self.it.set_tensor(self.inp["index"], x[None])
        self.it.invoke()
        y = self.it.get_tensor(self.out["index"])[0].astype(np.float32)
        scale, zero = self.out.get("quantization", (0, 0))
        if scale:
            y = (y - zero) * scale
        if y.min() < 0 or abs(y.sum() - 1) > 0.05:
            e = np.exp(y - y.max())
            y = e / e.sum()
        order = np.argsort(-y)
        return [(self.labels[i] if i < len(self.labels) else f"class {i}", float(y[i])) for i in order]


class SentiSightClassifier:
    """Asks our SentiSight.ai model (online) what is in a photo. Same predict() as Classifier.

    Needs internet. Each photo is sent to SentiSight, which may use credit - check your wallet.
    The API token is read from the SENTISIGHT_TOKEN environment variable, never from a file,
    so it can't end up on GitHub (YAI rule: no API keys in code).
    """
    URL = "https://platform.sentisight.ai/api/predict/{project}/{model}/"

    def __init__(self, cfg):
        s = cfg.get("sentisight", {})
        self.token = os.environ.get("SENTISIGHT_TOKEN", "").strip()
        if not self.token:
            raise RuntimeError("Set your SentiSight API token first:  export SENTISIGHT_TOKEN=...")
        if not s.get("project_id") or not s.get("model_name"):
            raise RuntimeError("Fill in sentisight.project_id and sentisight.model_name in config.json")
        self.url = self.URL.format(project=s["project_id"], model=s["model_name"])
        # SentiSight doesn't send us a list of labels, so use the bin names from config.json
        self.labels = [name for name, e in cfg["classes"].items() if e.get("section")]
        # SentiSight labels can't have spaces, so "Food_waste" or "FoodWaste" must still find "Food waste"
        self.names = {self.simple(name): name for name in cfg["classes"]}
        # Labels named differently on SentiSight, e.g. "Plastic_and_metal" -> "Plastic, metal and glass"
        for sentisight_label, name in s.get("label_names", {}).items():
            self.names[self.simple(sentisight_label)] = name

    @staticmethod
    def simple(label):
        """'Food_waste', 'food-waste', 'FoodWaste' and 'Food waste' all become 'foodwaste'."""
        return "".join(ch for ch in label.lower() if ch.isalnum())

    def predict(self, bgr):
        import urllib.request
        import urllib.error
        ok, jpg = cv2.imencode(".jpg", bgr)                     # send the photo as a JPEG file
        req = urllib.request.Request(self.url, data=jpg.tobytes(), method="POST", headers={
            "X-Auth-token": self.token, "Content-Type": "application/octet-stream"})
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                answer = json.loads(r.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            raise RuntimeError(f"SentiSight said {e.code}: {e.read().decode('utf-8', 'replace')[:200]}")
        # Expected answer: a list like [{"label": "Paper", "score": 97.3}, ...], score in percent
        if not isinstance(answer, list) or not all("label" in a and "score" in a for a in answer):
            raise RuntimeError(f"Unexpected answer from SentiSight: {str(answer)[:200]}")
        ranked = [(self.names.get(self.simple(a["label"]), a["label"]), float(a["score"])) for a in answer]
        if any(score > 1 for _, score in ranked):              # percent -> 0..1, like Teachable Machine
            ranked = [(label, score / 100) for label, score in ranked]
        return sorted(ranked, key=lambda x: -x[1])


class FallbackClassifier:
    """SentiSight first, Teachable Machine as the backup. Same predict() as Classifier.

    If SentiSight fails during a run (no internet, out of credit, wrong token, odd answer),
    we switch to Teachable Machine for the rest of the run, so a live demo keeps going.
    Only the live window uses this: --test never switches, so a test table comes from one model.
    """

    def __init__(self, main, cfg):
        self.main = main
        self.labels = main.labels
        self.on_backup = False        # True once we have switched to Teachable Machine
        self.note = ""                # message for the window, set when we switch
        try:                          # load the backup now, so a missing model shows up before the demo
            self.backup = Classifier(cfg["model"], cfg["labels"])
        except Exception as e:
            print(f"\n[!] No backup: the Teachable Machine model didn't load ({e})\n")
            self.backup = None

    def predict(self, bgr):
        if not self.on_backup:
            try:
                return self.main.predict(bgr)
            except Exception as e:
                if self.backup is None:
                    raise                 # no backup to switch to, so stop as before
                print(f"\n[!] SentiSight failed: {e}\n    Switching to Teachable Machine for the rest of this run.\n")
                self.on_backup = True
                self.labels = self.backup.labels
                self.note = "SentiSight failed: now using Teachable Machine"
        return self.backup.predict(bgr)


def make_classifier(cfg, fallback=False):
    """Picks the AI from config.json "ai": "teachable_machine" (offline) or "sentisight" (online).

    fallback=True (live window only): SentiSight with Teachable Machine as the backup.
    """
    if cfg.get("ai", "teachable_machine") == "sentisight":
        if not fallback:
            return SentiSightClassifier(cfg)
        try:
            return FallbackClassifier(SentiSightClassifier(cfg), cfg)
        except RuntimeError as e:     # no token or no project_id: start on Teachable Machine
            print(f"\n[!] SentiSight not ready: {e}\n    Using Teachable Machine instead.\n")
    return Classifier(cfg["model"], cfg["labels"])


def show_switch(clf, msg):
    """If the AI just switched to the backup, put that message in the window."""
    note = getattr(clf, "note", "")
    if note:
        clf.note = ""
        return note
    return msg


def decide(cfg, ranked):
    """Turns the AI's answer into a decision. Returns dict(label, conf, section, item, reason)."""
    label, conf = ranked[0]
    entry = cfg["classes"].get(label)
    if entry is None:
        return dict(label=label, conf=conf, section=None, item="carton",
                    reason=f"'{label}' is not in config.json classes")
    if conf < cfg["confidence_threshold"]:
        return dict(label=label, conf=conf, section=None, item=entry.get("item") or "carton",
                    reason=f"Not sure ({conf:.0%} < {cfg['confidence_threshold']:.0%}) - ask a person")
    if entry.get("section") is None:
        return dict(label=label, conf=conf, section=None, item=None, reason="Nothing on the tray")
    return dict(label=label, conf=conf, section=entry["section"], item=entry.get("item") or "carton", reason="")


# --------------------------------------------------------------------------- physics (act)
class BinSim:
    def __init__(self, cfg):
        self.cfg = cfg
        self.m = mujoco.MjModel.from_xml_string(bin_model.build_xml(cfg))
        self.d = mujoco.MjData(self.m)
        self.dt = self.m.opt.timestep
        sv = cfg["servo"]
        self.pos_rad = {k: math.radians(v) for k, v in sv["pan_positions_deg"].items()}
        self.home = self.pos_rad[sv["home_position"]]
        self.speed = math.radians(sv["speed_deg_per_s"])
        self.jp = self.m.joint("pan").qposadr[0]
        self.jt = self.m.joint("tilt").qposadr[0]
        self.vp = self.m.joint("pan").dofadr[0]
        self.vt = self.m.joint("tilt").dofadr[0]
        self.d.qpos[self.jp] = self.home
        self.pan_cmd = self.pan_target = self.home
        self.tilt_cmd = self.tilt_target = 0.0
        self.d.ctrl[:] = 0.0
        self.d.ctrl[0] = self.home
        self.items = {}   # preset -> list of body ids
        for b in range(self.m.nbody):
            n = self.m.body(b).name
            if n.startswith("item_"):
                preset = n[5:].rsplit("_", 1)[0]
                self.items.setdefault(preset, []).append(b)
        self.next_copy = {k: 0 for k in self.items}
        self.S = cfg.get("bin_scale", 1.0)
        self.bounds = bin_model.drawer_bounds(self.S)
        self.limits = (sv["pan_torque_nm"], sv["tilt_torque_nm"])
        # deck + doors design: one motor per door (actuators after pan and tilt)
        mech = cfg.get("mechanism", {})
        self.deck = bool(mech.get("deck_doors", False))
        self.door_act, self.door_q, self.door_open = {}, {}, {}
        if self.deck:
            for key, sy in (("A", -1), ("B", -1), ("C", 1), ("D", 1)):
                self.door_act[key] = self.m.actuator(f"door_{key}_servo").id
                self.door_q[key] = self.m.joint(f"door_{key}").qposadr[0]
                self.door_open[key] = sy * math.radians(mech["door_open_deg"])
            self.door_speed = math.radians(mech["door_speed_deg_per_s"])
        self.door_cmd = {k: 0.0 for k in self.door_act}
        tilt_body = self.m.body("tilt").id
        self.tray_geoms = {g for g in range(self.m.ngeom)
                           if self.m.geom_bodyid[g] == tilt_body and self.m.geom_contype[g] != 0}
        self.deck_z0 = bin_model.load_parts()["dims"].get("DECK_Z0", 140.0) * 0.001 * self.S
        self.door_target = {k: 0.0 for k in self.door_act}
        mujoco.mj_forward(self.m, self.d)
        self.reset_peaks()

    def reset_peaks(self):
        self.peak = [0.0, 0.0]

    def step(self, n=1):
        lim = self.speed * self.dt
        for _ in range(n):
            self.pan_cmd += float(np.clip(self.pan_target - self.pan_cmd, -lim, lim))
            self.tilt_cmd += float(np.clip(self.tilt_target - self.tilt_cmd, -lim, lim))
            self.d.ctrl[0], self.d.ctrl[1] = self.pan_cmd, self.tilt_cmd
            for k, a in self.door_act.items():
                dl = self.door_speed * self.dt
                self.door_cmd[k] += float(np.clip(self.door_target[k] - self.door_cmd[k], -dl, dl))
                self.d.ctrl[a] = self.door_cmd[k]
            mujoco.mj_step(self.m, self.d)
            f = self.d.actuator_force
            self.peak[0] = max(self.peak[0], abs(f[0]))
            self.peak[1] = max(self.peak[1], abs(f[1]))

    def _qadr(self, body):
        return self.m.jnt_qposadr[self.m.body_jntadr[body]]

    def _vadr(self, body):
        return self.m.jnt_dofadr[self.m.body_jntadr[body]]

    def spawn(self, preset, rng):
        if preset not in self.items:
            raise KeyError(f"No item preset '{preset}' in config.json items")
        k = self.next_copy[preset]
        self.next_copy[preset] = (k + 1) % len(self.items[preset])
        b = self.items[preset][k]
        q, v = self._qadr(b), self._vadr(b)
        it = self.cfg["items"][preset]
        s = it["size"]
        h = 0.7071
        # lie the item down: longest sides horizontal, like it would go through the opening
        if it["type"] == "sphere":
            q_lie, vert, horiz = np.array([1.0, 0, 0, 0]), s[0], s[0]
        elif it["type"] == "cylinder":   # size = radius, half-length; axis is z
            q_lie, vert, horiz = np.array([h, h, 0, 0]), s[0], math.hypot(s[0], s[1])
        else:                            # box half-sizes
            i_min = int(np.argmin(s))
            q_lie = {0: np.array([h, 0, h, 0]), 1: np.array([h, h, 0, 0]), 2: np.array([1.0, 0, 0, 0])}[i_min]
            rest = [s[j] for j in range(3) if j != i_min]
            vert, horiz = s[i_min], math.hypot(*rest)
        yaw = rng.uniform(0, 2 * math.pi)
        tiltax, tilt = rng.uniform(0, 2 * math.pi), math.radians(rng.uniform(-8, 8))
        q_yaw = np.array([math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)])
        q_tilt = np.array([math.cos(tilt / 2), math.cos(tiltax) * math.sin(tilt / 2), math.sin(tiltax) * math.sin(tilt / 2), 0])
        tmp, quat = np.zeros(4), np.zeros(4)
        mujoco.mju_mulQuat(tmp, q_tilt, q_lie)
        mujoco.mju_mulQuat(quat, q_yaw, tmp)
        S = self.S
        jit = 0.012 * S
        dims = bin_model.load_parts()["dims"]
        W, H, R, O, t = (dims[k_] * 0.001 * S for k_ in ("W", "H", "R", "O", "t"))

        def inner_half(z):  # half-width inside the roof at height z (horizontal wall thickness included)
            if z <= H:
                return W / 2 - t
            return W / 2 - (W - O) / 2 * (z - H) / R - t / math.cos(math.atan2((W - O) / 2, R))

        z = 0.375 * S - vert
        while z - vert > 0.235 * S and inner_half(z + vert) < horiz + vert * 0.15 + jit + 0.006:
            z -= 0.002
        self.d.qpos[q:q + 3] = [rng.uniform(-jit, jit), rng.uniform(-jit, jit), z]
        self.d.qpos[q + 3:q + 7] = quat
        self.d.qvel[v:v + 6] = 0
        mujoco.mj_forward(self.m, self.d)
        return b

    def park(self, body):
        q, v = self._qadr(body), self._vadr(body)
        self.d.qpos[q:q + 3] = [bin_model.PARK_X + 2.0 + random.random(), random.random(), 0.1]
        self.d.qvel[v:v + 6] = 0

    def item_pos(self, body):
        return self.d.xpos[body].copy()

    def item_speed(self, body):
        v = self._vadr(body)
        return float(np.linalg.norm(self.d.qvel[v:v + 3]))

    def touching_tray(self, body):
        """True if the item is actually touching the tray (better than guessing from its height)."""
        g0 = self.m.body_geomadr[body]
        for i in range(self.d.ncon):
            c = self.d.contact[i]
            if (c.geom1 == g0 and c.geom2 in self.tray_geoms) or (c.geom2 == g0 and c.geom1 in self.tray_geoms):
                return True
        return False

    def where(self, body):
        if self.touching_tray(body):
            return "tray"
        x, y, z = self.item_pos(body)
        for key, (x0, x1, y0, y1, zt) in self.bounds.items():
            if x0 <= x <= x1 and y0 <= y <= y1 and z <= zt:
                return key
        S = self.S
        if self.deck and 0.135 * S < z < 0.20 * S and abs(x) < 0.175 * S and abs(y) < 0.175 * S:
            return "deck"
        if math.hypot(x, y) < 0.11 * S and 0.17 * S < z < 0.30 * S:
            return "tray"
        return "elsewhere"

    def set_door(self, key, open_):
        if key in self.door_target:
            self.door_target[key] = self.door_open[key] if open_ else 0.0

    def door_done(self, key, tol_deg=4.0):
        if key not in self.door_q:
            return True
        return abs(self.d.qpos[self.door_q[key]] - self.door_target[key]) < math.radians(tol_deg)

    def at_target(self, tol_deg=1.5):
        return (abs(self.d.qpos[self.jp] - self.pan_target) < math.radians(tol_deg)
                and abs(self.d.qpos[self.jt] - self.tilt_target) < math.radians(tol_deg)
                and abs(self.pan_cmd - self.pan_target) < 1e-6 and abs(self.tilt_cmd - self.tilt_target) < 1e-6)


class SortCycle:
    """One item: drop -> land -> (photo) -> turn -> tip -> return -> check."""

    def __init__(self, sim, decision, rng):
        self.sim, self.dec, self.cfg = sim, decision, sim.cfg
        self.tm = self.cfg["timing"]
        self.phase = "drop"
        self.t_phase = 0.0
        self.settled_for = 0.0
        self.result = None
        self.body = None
        sim.reset_peaks()
        if decision.get("item"):
            self.body = sim.spawn(decision["item"], rng)
        else:
            self.phase = "done"
            self.result = dict(landed="-", ok=None, note=decision["reason"] or "nothing to sort")

    def status(self):
        names = dict(drop="Dropping in", photo="Landed: IR beam -> taking photo", not_sure="Not sure: waiting for a person",
                     door=f"Opening door {self.dec.get('section')}", close="Closing the door",
                     turn="Turning", tip="Tipping", ret="Returning to home", check="Checking which drawer", done="Done")
        s = names.get(self.phase, self.phase)
        if self.phase == "turn":
            s += f" to position {self.move[0]}"
        if self.phase == "tip":
            s += f" {'+' if self.move[1] > 0 else '-'}{self.cfg['servo']['tilt_angle_deg']} deg"
        return s

    def _settled(self, dt_):
        if self.sim.item_speed(self.body) < self.tm["settle_speed_m_s"]:
            self.settled_for += dt_
        else:
            self.settled_for = 0.0
        return self.settled_for >= self.tm["settle_time_s"]

    def update(self, seconds):
        """Advance the physics by `seconds`, moving through the phases."""
        sim, tm, sv = self.sim, self.tm, self.cfg["servo"]
        steps = max(1, int(round(seconds / sim.dt)))
        chunk = 10
        done_steps = 0
        while done_steps < steps and self.phase != "done":
            sim.step(chunk)
            done_steps += chunk
            h = chunk * sim.dt
            self.t_phase += h
            if self.phase == "drop":
                if self._settled(h) or self.t_phase > tm["max_land_wait_s"]:
                    w = sim.where(self.body)
                    if w != "tray":
                        self._finish(w, "missed the tray while dropping" + (" (landed on the closed deck)" if w == "deck" else ""))
                    else:
                        self._go("photo")
            elif self.phase == "photo":
                if self.t_phase >= tm["photo_pause_s"]:
                    if self.dec["section"] is None:
                        self._go("not_sure")
                    else:
                        self.move = sv["section_moves"][self.dec["section"]]
                        if sim.deck:
                            sim.set_door(self.dec["section"], True)
                            self._go("door")
                        else:
                            sim.pan_target = sim.pos_rad[self.move[0]]
                            self._go("turn")
            elif self.phase == "door":
                if sim.door_done(self.dec["section"]) or self.t_phase > 2:
                    sim.pan_target = sim.pos_rad[self.move[0]]
                    self._go("turn")
            elif self.phase == "not_sure":
                if self.t_phase >= tm["not_sure_hold_s"]:
                    sim.park(self.body)
                    self._finish("-", self.dec["reason"] or "not sure", ok=None)
            elif self.phase == "turn":
                if sim.at_target() or self.t_phase > 4:
                    sim.tilt_target = self.move[1] * math.radians(sv["tilt_angle_deg"])
                    self._go("tip")
            elif self.phase == "tip":
                reached = sim.at_target(3.0)
                self.off_tray_for = 0.0 if sim.touching_tray(self.body) else getattr(self, "off_tray_for", 0.0) + h
                if (reached and self.off_tray_for >= 0.3) or \
                        (reached and self.t_phase > tm["tip_hold_s"] + 1.0) or self.t_phase > 5:
                    sim.tilt_target = 0.0
                    self._go("ret")
            elif self.phase == "ret":
                if abs(sim.d.qpos[sim.jt]) < math.radians(2) and sim.pan_target != sim.home:
                    sim.pan_target = sim.home
                if sim.at_target() or self.t_phase > 5:
                    self.settled_for = 0.0
                    if sim.deck:
                        self._go("close")
                    else:
                        self._go("check")
            elif self.phase == "close":
                # only shut the door once the item has dropped below the deck (or after 1.5 s)
                below = sim.item_pos(self.body)[2] < sim.deck_z0 - 0.01 * sim.S
                if (below or self.t_phase > 1.5) and sim.door_target[self.dec["section"]] != 0.0:
                    sim.set_door(self.dec["section"], False)
                if sim.door_target[self.dec["section"]] == 0.0 and (sim.door_done(self.dec["section"]) or self.t_phase > 3.5):
                    self.settled_for = 0.0
                    self._go("check")
            elif self.phase == "check":
                if self._settled(h) or self.t_phase > tm["max_check_wait_s"]:
                    w = sim.where(self.body)
                    note = {"tray": "stuck on the tray (did not slide off)", "elsewhere": "fell outside the drawers",
                            "deck": "fell onto the closed deck (safe: not in a wrong drawer)"}.get(w, "")
                    self._finish(w, note)
        return self.phase

    def _go(self, phase):
        self.phase, self.t_phase = phase, 0.0

    def _finish(self, landed, note, ok="auto"):
        if ok == "auto":
            ok = landed == self.dec["section"]
        self.result = dict(landed=landed, ok=ok, note=note,
                           peak_pan=self.sim.peak[0], peak_tilt=self.sim.peak[1])
        self.phase = "done"


def run_cycle_fast(sim, decision, rng, settle_after=0.5, clear=True):
    """Runs one item at full speed. clear=True removes it afterwards so every test starts from an empty bin."""
    c = SortCycle(sim, decision, rng)
    while c.phase != "done":
        c.update(0.1)
    sim.step(int(settle_after / sim.dt))
    if clear and c.body is not None:
        sim.park(c.body)
        sim.step(50)
    return c.result


# --------------------------------------------------------------------------- results file
FIELDS = ["time", "source", "true_label", "predicted", "confidence", "decision_section", "landed",
          "mechanism_ok", "overall_ok", "note", "peak_pan_torque_nm", "peak_tilt_torque_nm"]


class ResultLog:
    def __init__(self, path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        self.path = path
        self.f = open(path, "w", newline="")
        self.w = csv.DictWriter(self.f, FIELDS)
        self.w.writeheader()
        self.rows = []

    def add(self, source, true_label, dec, res, cfg):
        expected = cfg["classes"].get(true_label, {}).get("section") if true_label else None
        overall = None
        if true_label:
            overall = (res["landed"] == expected) if expected else (dec["section"] is None)
        row = dict(time=dt.datetime.now().strftime("%H:%M:%S"), source=source, true_label=true_label or "",
                   predicted=dec["label"], confidence=f"{dec['conf']:.3f}", decision_section=dec["section"] or "none",
                   landed=res["landed"], mechanism_ok="" if res["ok"] is None else res["ok"],
                   overall_ok="" if overall is None else overall, note=res.get("note", ""),
                   peak_pan_torque_nm=f"{res.get('peak_pan', 0):.3f}", peak_tilt_torque_nm=f"{res.get('peak_tilt', 0):.3f}")
        self.w.writerow(row)
        self.f.flush()
        self.rows.append(row)
        return row


def stamp():
    return dt.datetime.now().strftime("%Y%m%d_%H%M%S")


def runs_dir(cfg):
    """Where result CSVs and videos go: config.json "runs_folder" if that folder exists, else runs/ here.

    On our Mac it is "5 Results and logs/simulation-runs" in the master folder. On a computer
    without that folder (e.g. a fresh copy from GitHub), results still go into runs/.
    """
    folder = os.path.normpath(os.path.join(HERE, cfg.get("runs_folder", "runs")))
    return folder if os.path.isdir(folder) else os.path.join(HERE, "runs")


def list_images(folder):
    out = []
    for root, _, files in os.walk(folder):
        for fn in sorted(files):
            if fn.lower().endswith((".jpg", ".jpeg", ".png", ".bmp", ".webp")):
                p = os.path.join(root, fn)
                rel = os.path.relpath(root, folder)
                out.append((p, None if rel == "." else rel.split(os.sep)[0]))
    return out


# --------------------------------------------------------------------------- rendering
class View:
    def __init__(self, sim, cfg):
        v = cfg["view"]
        self.W, self.H = v["width"], v["height"]
        self.r = mujoco.Renderer(sim.m, self.H, self.W)
        self.cam = mujoco.MjvCamera()
        self.cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        S = cfg.get("bin_scale", 1.0)
        self.cam.lookat[:] = [0, 0, 0.19 * S]
        self.cam.distance, self.cam.azimuth, self.cam.elevation = 0.95 * S, 125, -26
        self.opt = mujoco.MjvOption()
        self.opt.geomgroup[3] = 0
        self.sim = sim

    def frame(self):
        self.r.update_scene(self.sim.d, camera=self.cam, scene_option=self.opt)
        return cv2.cvtColor(self.r.render(), cv2.COLOR_RGB2BGR)


def video_writer(path, fps, size):
    """H.264 (plays everywhere) if this OpenCV build has it, otherwise MPEG-4."""
    for code in ("avc1", "mp4v"):
        w = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*code), fps, size)
        if w.isOpened():
            return w
    raise RuntimeError("Could not open a video writer")


def put(img, text, xy, scale=0.55, color=(30, 30, 30), bold=1):
    cv2.putText(img, text, xy, cv2.FONT_HERSHEY_SIMPLEX, scale, color, bold, cv2.LINE_AA)


def panel(cfg, mode, photo, dec, ranked, cycle, log_rows, recording, msg):
    P = np.full((720, 420, 3), 250, np.uint8)
    put(P, "Bin sorter simulation", (16, 34), 0.8, (20, 20, 20), 2)
    put(P, f"Mode: {mode}", (16, 60), 0.5, (90, 90, 90))
    if recording:
        cv2.circle(P, (396, 28), 8, (0, 0, 220), -1)
    y0 = 76
    if photo is not None:
        th = cv2.resize(photo, (240, 180))
        P[y0:y0 + 180, 16:256] = th
    else:
        cv2.rectangle(P, (16, y0), (256, y0 + 180), (220, 220, 220), -1)
        put(P, "no photo yet", (70, y0 + 95), 0.5, (120, 120, 120))
    y = y0 + 200
    put(P, "AI (decide)", (16, y), 0.6, (20, 20, 20), 2)
    y += 24
    if ranked:
        thr = cfg["confidence_threshold"]
        for lab, p in ranked[:4]:
            put(P, f"{lab[:18]:18s}", (16, y), 0.48)
            cv2.rectangle(P, (190, y - 12), (190 + int(200 * p), y + 2), (70, 140, 230), -1)
            cv2.line(P, (190 + int(200 * thr), y - 15), (190 + int(200 * thr), y + 5), (0, 0, 200), 1)
            put(P, f"{p:.0%}", (360, y), 0.45)
            y += 22
    else:
        put(P, "waiting", (16, y), 0.48, (120, 120, 120))
        y += 22
    y += 6
    if dec:
        if dec["section"]:
            mv = cfg["servo"]["section_moves"][dec["section"]]
            put(P, f"-> Section {dec['section']}  (turn {mv[0]}, tip {'+' if mv[1] > 0 else '-'})", (16, y), 0.55, (0, 110, 0), 2)
        else:
            put(P, dec["reason"][:44], (16, y), 0.5, (0, 0, 180), 1)
    y += 30
    put(P, "Bin (act)", (16, y), 0.6, (20, 20, 20), 2)
    y += 24
    if cycle is not None:
        put(P, cycle.status(), (16, y), 0.5)
        if cycle.result:
            r = cycle.result
            y += 22
            ok = r["ok"]
            col = (0, 130, 0) if ok else ((0, 0, 190) if ok is False else (90, 90, 90))
            put(P, f"Landed: {r['landed']}  {'OK' if ok else ('WRONG' if ok is False else '')}", (16, y), 0.55, col, 2)
            if r.get("note"):
                y += 20
                put(P, r["note"][:46], (16, y), 0.45, (90, 90, 90))
    else:
        put(P, "idle", (16, y), 0.5, (120, 120, 120))
    y = 560
    put(P, "Last results", (16, y), 0.5, (20, 20, 20), 2)
    for row in log_rows[-4:]:
        y += 19
        mark = {"True": "ok", "False": "X"}.get(str(row["mechanism_ok"]), "-")
        put(P, f"{row['predicted'][:12]:12s} {float(row['confidence']):.0%} -> {row['decision_section']:4s} landed {row['landed']:9s} {mark}", (16, y), 0.4)
    put(P, msg[:60], (16, 676), 0.45, (0, 0, 170))
    put(P, "SPACE photo/next  1-4 manual A-D  R record  Q quit", (16, 700), 0.42, (60, 60, 60))
    put(P, "A/D turn view  W/S tilt view  Z/X zoom  V walls", (16, 716), 0.42, (60, 60, 60))
    return P


# --------------------------------------------------------------------------- modes
def manual_decision(cfg, section):
    item = "carton"
    for name, e in cfg["classes"].items():
        if e.get("section") == section and e.get("item"):
            item, label = e["item"], name
            break
    else:
        label = f"manual {section}"
    return dict(label=f"MANUAL: {label}", conf=1.0, section=section, item=item, reason="")


def interactive(args, cfg):
    sim = BinSim(cfg)
    view = View(sim, cfg)
    rng = random.Random(args.seed)
    clf = None
    msg = ""
    if not args.manual:
        try:
            clf = make_classifier(cfg, fallback=True)
            missing = [lab for lab in clf.labels if lab not in cfg["classes"]]
            if missing:
                msg = f"Add to config.json classes: {', '.join(missing)}"
        except Exception as e:
            print(f"\n[!] AI model not loaded: {e}\n    Running in MANUAL mode (keys 1-4).\n")
            msg = "No AI model: manual mode (keys 1-4)"
    cap, images, img_i = None, [], 0
    if args.images:
        images = list_images(args.images)
        if not images:
            sys.exit(f"No images found in {args.images}")
        mode = f"photos from folder ({len(images)})"
    elif clf is not None:
        cap = cv2.VideoCapture(args.camera)
        if not cap.isOpened():
            print("[!] Could not open the webcam. On a Mac: System Settings > Privacy & Security > Camera, "
                  "allow your Terminal / VS Code, then run again.")
            cap = None
        mode = "webcam" if cap else "no webcam"
    else:
        mode = "manual (no AI)"
    if clf is None:
        mode = "manual (no AI)"
    log = ResultLog(os.path.join(runs_dir(cfg), f"results_{stamp()}.csv"))
    win = "Bin sorter simulation"
    cv2.namedWindow(win, cv2.WINDOW_AUTOSIZE)
    photo, dec, ranked, cycle, writer = None, None, None, None, None
    fps = 30
    steps_per_frame = max(1, int(round((1 / fps) / sim.dt)))
    auto_next_at = None
    true_label = None
    source = ""
    while True:
        t0 = time.time()
        live = None
        if cap is not None:
            ok, live = cap.read()
            if not ok:
                live = None
        if cycle is not None and cycle.phase != "done":
            cycle.update(steps_per_frame * sim.dt)
            if cycle.phase == "done":
                log.add(source, true_label, dec, cycle.result, cfg)
                if args.auto and images:
                    auto_next_at = time.time() + 1.0
        else:
            sim.step(steps_per_frame)
        frame = view.frame()
        shown = live if (live is not None and (cycle is None or cycle.phase == "done")) else photo
        side = panel(cfg, mode, shown, dec, ranked, cycle, log.rows, writer is not None, msg)
        out = np.hstack([frame, side])
        cv2.imshow(win, out)
        if writer is not None:
            writer.write(out)
        key = cv2.waitKey(max(1, int(1000 / fps - (time.time() - t0) * 1000))) & 0xFF
        busy = cycle is not None and cycle.phase != "done"
        trigger = key == ord(" ") or (auto_next_at is not None and time.time() >= auto_next_at)
        if key in (ord("q"), 27):
            break
        elif key == ord("a"):
            view.cam.azimuth += 8
        elif key == ord("d"):
            view.cam.azimuth -= 8
        elif key == ord("w"):
            view.cam.elevation = max(-89, view.cam.elevation - 4)
        elif key == ord("s"):
            view.cam.elevation = min(-2, view.cam.elevation + 4)
        elif key == ord("z"):
            view.cam.distance = max(0.3, view.cam.distance * 0.92)
        elif key == ord("x"):
            view.cam.distance = min(8.0, view.cam.distance / 0.92)
        elif key == ord("v"):
            for g in range(sim.m.ngeom):
                if sim.m.geom_rgba[g][3] < 0.99 and sim.m.geom(g).name.startswith("vis_"):
                    a = sim.m.geom_rgba[g][3]
                    sim.m.geom_rgba[g][3] = 0.0 if a > 0.05 else cfg["view"]["wall_opacity"]
        elif key == ord("r"):
            if writer is None:
                path = os.path.join(runs_dir(cfg), f"video_{stamp()}.mp4")
                writer = video_writer(path, fps, (out.shape[1], out.shape[0]))
                msg = f"Recording to {path}"
            else:
                writer.release()
                writer = None
                msg = "Recording saved in the runs folder"
        elif key in (ord("1"), ord("2"), ord("3"), ord("4")) and not busy:
            sec = "ABCD"[key - ord("1")]
            dec = manual_decision(cfg, sec)
            ranked, photo, true_label, source = None, None, None, "manual"
            cycle = SortCycle(sim, dec, rng)
        elif trigger and not busy:
            auto_next_at = None
            if clf is None:
                msg = "No AI model loaded: use keys 1-4"
            elif images:
                if img_i >= len(images):
                    msg = f"All photos done - results saved in {os.path.dirname(log.path)}"
                    if args.auto:
                        break
                    continue
                path, true_label = images[img_i]
                img_i += 1
                photo = cv2.imread(path)
                source = os.path.relpath(path, args.images)
                ranked = clf.predict(photo)
                msg = show_switch(clf, msg)
                dec = decide(cfg, ranked)
                cycle = SortCycle(sim, dec, rng)
            elif live is not None:
                photo, true_label, source = live.copy(), None, "webcam"
                ranked = clf.predict(photo)
                msg = show_switch(clf, msg)
                dec = decide(cfg, ranked)
                cycle = SortCycle(sim, dec, rng)
            else:
                msg = "No webcam image"
    if writer is not None:
        writer.release()
    if cap is not None:
        cap.release()
    cv2.destroyAllWindows()
    print(f"Results saved: {log.path}")


def test_folder(args, cfg):
    clf = make_classifier(cfg)
    images = list_images(args.test)
    if not images or all(t is None for _, t in images):
        sys.exit("Put test photos in sub-folders named after each class, e.g. test/Paper/*.jpg")
    sim = BinSim(cfg)
    rng = random.Random(args.seed)
    log = ResultLog(os.path.join(runs_dir(cfg), f"test_{stamp()}.csv"))
    print(f"Testing {len(images)} photos ...")
    for i, (path, true_label) in enumerate(images, 1):
        ranked = clf.predict(cv2.imread(path))
        dec = decide(cfg, ranked)
        res = run_cycle_fast(sim, dec, rng)
        row = log.add(os.path.relpath(path, args.test), true_label, dec, res, cfg)
        print(f"{i:3d}. {row['source'][:34]:34s} true={true_label or '-':14s} AI={dec['label'][:14]:14s} "
              f"{dec['conf']:.0%}  -> {row['decision_section']:4s} landed {res['landed']:9s} {'OK' if row['overall_ok'] is True else 'X'}")
    summarize(log.rows, clf.labels)
    print(f"\nTest table saved: {log.path}")


def summarize(rows, labels):
    rows = [r for r in rows if r["true_label"]]
    if not rows:
        return
    print("\n=== AI accuracy (is the predicted class right?) ===")
    classes = sorted({r["true_label"] for r in rows} | set(labels))
    for c in classes:
        rs = [r for r in rows if r["true_label"] == c]
        if rs:
            ok = sum(r["predicted"] == c for r in rs)
            print(f"  {c:16s} {ok}/{len(rs)}  ({ok / len(rs):.0%})")
    print("\n=== Confusion table (rows = true class, columns = AI's answer) ===")
    preds = sorted({r["predicted"] for r in rows})
    print("  " + " " * 16 + "".join(f"{p[:10]:>11s}" for p in preds))
    for c in classes:
        rs = [r for r in rows if r["true_label"] == c]
        if rs:
            print(f"  {c:16s}" + "".join(f"{sum(r['predicted'] == p for r in rs):>11d}" for p in preds))
    mech = [r for r in rows if r["mechanism_ok"] in (True, False)]
    if mech:
        ok = sum(r["mechanism_ok"] is True for r in mech)
        print(f"\nMechanism (landed where the AI sent it): {ok}/{len(mech)} ({ok / len(mech):.0%})")
    allok = sum(r["overall_ok"] is True for r in rows)
    print(f"Whole loop (ended in the correct drawer, or correctly held back): {allok}/{len(rows)} ({allok / len(rows):.0%})")


def stress(args, cfg):
    """Physics-only test: every item x every section, N times, random drop position and spin."""
    if args.mass_scale != 1.0:
        for it in cfg["items"].values():
            it["mass"] *= args.mass_scale
    if args.friction is not None:
        for it in cfg["items"].values():
            it["friction"] = args.friction
        cfg["physics"]["tray_friction"] = args.friction
    sim = BinSim(cfg)
    rng = random.Random(args.seed)
    log = ResultLog(os.path.join(runs_dir(cfg), f"stress_{stamp()}.csv"))
    lim = cfg["servo"]
    print(f"Stress test: {args.stress} drops per item per section "
          f"(mass x{args.mass_scale}, friction {'config' if args.friction is None else args.friction})\n")
    print(f"  {'item':9s} {'mass':>7s}" + "".join(f"{s:>7s}" for s in "ABCD") + "   peak tilt torque")
    for name, it in cfg["items"].items():
        cells, peak = [], 0.0
        for sec in "ABCD":
            ok = 0
            for _ in range(args.stress):
                dec = dict(label=name, conf=1.0, section=sec, item=name, reason="")
                res = run_cycle_fast(sim, dec, rng)
                log.add(f"stress:{name}", None, dec, res, cfg)
                ok += res["ok"] is True
                peak = max(peak, res.get("peak_tilt", 0))
            cells.append(f"{ok}/{args.stress}")
        warn = "  <- at servo limit!" if peak >= 0.97 * lim["tilt_torque_nm"] else ""
        print(f"  {name:9s} {it['mass'] * 1000:5.0f} g" + "".join(f"{c:>7s}" for c in cells) +
              f"   {peak:.2f} / {lim['tilt_torque_nm']:.2f} N*m{warn}")
    fails = [r for r in log.rows if r["mechanism_ok"] is False]
    kinds_count = {"wrong drawer": 0, "on the closed deck": 0, "stuck on tray": 0, "elsewhere": 0}
    for r in fails:
        if r["landed"] in "ABCD":
            kinds_count["wrong drawer"] += 1
        elif r["landed"] == "deck":
            kinds_count["on the closed deck"] += 1
        elif r["landed"] == "tray":
            kinds_count["stuck on tray"] += 1
        else:
            kinds_count["elsewhere"] += 1
    total = len(log.rows)
    ok_n = sum(r["mechanism_ok"] is True for r in log.rows)
    design = "deck + doors (v3)" if sim.deck else "tray only (v2)"
    print(f"\nDesign: {design}.  Correct drawer: {ok_n}/{total}.  " +
          ",  ".join(f"{k}: {v}" for k, v in kinds_count.items()))
    if fails:
        print("\nFailures:")
        kinds = {}
        for r in fails:
            k = (r["predicted"], r["decision_section"], r["note"] or f"landed in {r['landed']}")
            kinds[k] = kinds.get(k, 0) + 1
        for (item, sec, note), n in sorted(kinds.items()):
            print(f"  {item:9s} -> {sec}: {note} (x{n})")
    print(f"\nSaved: {log.path}")


def record_demo(args, cfg):
    """Makes a video with no webcam or window: one item into each drawer (manual decisions)."""
    sim = BinSim(cfg)
    view = View(sim, cfg)
    rng = random.Random(args.seed)
    fps = 30
    spf = int(round((1 / fps) / sim.dt))
    out_path = args.record_demo
    writer = None
    rows = []
    for sec in args.demo_order:
        dec = manual_decision(cfg, sec)
        cyc = SortCycle(sim, dec, rng)
        frames_after = 20
        while cyc.phase != "done" or frames_after > 0:
            if cyc.phase != "done":
                cyc.update(spf * sim.dt)
                if cyc.phase == "done":
                    rows.append(dict(predicted=dec["label"].replace("MANUAL: ", ""), confidence="1.0",
                                     decision_section=sec, landed=cyc.result["landed"], mechanism_ok=cyc.result["ok"]))
            else:
                sim.step(spf)
                frames_after -= 1
            view.cam.azimuth += 0.25
            img = np.hstack([view.frame(), panel(cfg, "demo (manual decisions)", None, dec, None, cyc, rows, False, "")])
            if writer is None:
                writer = video_writer(out_path, fps, (img.shape[1], img.shape[0]))
            writer.write(img)
    writer.release()
    print(f"Saved {out_path}:", ", ".join(f"{r['decision_section']}->{r['landed']}" for r in rows))


def main():
    ap = argparse.ArgumentParser(description="Bin sorter simulation (sense -> decide -> act)")
    ap.add_argument("--config", default=os.path.join(HERE, "config.json"))
    ap.add_argument("--camera", type=int, default=0, help="webcam number (default 0)")
    ap.add_argument("--images", help="use photos from this folder instead of the webcam (SPACE = next)")
    ap.add_argument("--auto", action="store_true", help="with --images: run through all photos by itself")
    ap.add_argument("--manual", action="store_true", help="no AI: choose the drawer with keys 1-4")
    ap.add_argument("--test", metavar="FOLDER", help="no window: test every photo in FOLDER/<class>/ and print a test table")
    ap.add_argument("--stress", type=int, metavar="N", help="no window: drop every item into every drawer N times")
    ap.add_argument("--mass-scale", type=float, default=1.0, help="with --stress: multiply all item masses")
    ap.add_argument("--friction", type=float, help="with --stress: override item and tray friction")
    ap.add_argument("--record-demo", metavar="VIDEO.mp4", help="no window: record a demo video, one item per drawer")
    ap.add_argument("--demo-order", default="ACBD")
    ap.add_argument("--design", choices=["deck", "old"], help="deck = v3 (deck + doors), old = v2 (tray only); default from config.json")
    ap.add_argument("--ai", choices=["teachable_machine", "sentisight"], help="which AI decides; default from config.json")
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args()
    cfg = load_config(args.config)
    if args.ai:
        cfg["ai"] = args.ai
    if args.design:
        cfg.setdefault("mechanism", {})["deck_doors"] = args.design == "deck"
    if args.test:
        test_folder(args, cfg)
    elif args.stress:
        stress(args, cfg)
    elif args.record_demo:
        record_demo(args, cfg)
    else:
        interactive(args, cfg)


if __name__ == "__main__":
    main()
