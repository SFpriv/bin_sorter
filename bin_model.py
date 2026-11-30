"""Builds the MuJoCo model (MJCF XML) of the v2 bin sorter.

Collision shapes are simple boxes that match the CAD sizes (MuJoCo turns mesh
collisions into convex hulls, which would fill in the open drawers), and the
CAD meshes in ./meshes are used only for how it looks. Units: metres.
"""
import json
import math
import os

HERE = os.path.dirname(os.path.abspath(__file__))
MESH_DIR = os.path.join(HERE, "meshes")
PARK_X = 8.0  # items wait here, out of view, until they are dropped


def load_parts():
    with open(os.path.join(MESH_DIR, "parts.json")) as f:
        return json.load(f)


def _box(name, center, half, rgba="0.8 0.65 0.45 0", friction=None, extra=""):
    fr = f' friction="{friction} 0.005 0.0001"' if friction is not None else ""
    c = " ".join(f"{v:.5f}" for v in center)
    h = " ".join(f"{v:.5f}" for v in half)
    return f'<geom name="{name}" type="box" pos="{c}" size="{h}" rgba="{rgba}" group="3"{fr} {extra}/>'


def build_xml(cfg):
    P = load_parts()
    d = P["dims"]
    S = cfg.get("bin_scale", 1.0)       # 1.0 = 3D-print size; items are NOT scaled (a can is a can)
    mm = 0.001 * S
    M = S ** 3                          # mechanism masses grow with volume
    W, H, t, R, O = d["W"] * mm, d["H"] * mm, d["t"] * mm, d["R"] * mm, d["O"] * mm
    HD, CX, PIV = d["HD"] * mm, d["CX"] * mm, d["PIVOT_Z"] * mm
    TRAY_Z, TL, TD = d["TRAY_Z"] * mm, d["TL"] * mm, d["TD"] * mm
    fr_tray = cfg["physics"]["tray_friction"]
    fr_bin = cfg["physics"]["bin_friction"]
    servo = cfg["servo"]
    alpha_walls = cfg["view"]["wall_opacity"]

    deck_on = cfg.get("mechanism", {}).get("deck_doors", False)
    assets, world, pan, tilt = [], [], [], []
    doors_vis = {k: [] for k in "ABCD"}

    # ---------- visual meshes from the CAD model ----------
    for name, p in P["parts"].items():
        if name.startswith("Deck/") and not deck_on:
            continue
        mname = name.replace("/", "__").replace(" ", "_").replace("(", "").replace(")", "").replace("+", "and")
        assets.append(f'<mesh name="{mname}" file="{p["file"]}" scale="{mm} {mm} {mm}"/>')
        r, g, b = p["color"][:3]
        a = 1.0
        if "Bin box" in name:
            a = 0.55                      # see-through so you can watch items land inside
        if name in ("Body/Walls",) or name.startswith("Roof/Hopper") or name.startswith("Roof/Locating") \
                or name.startswith("Display/") or name.startswith("Electronics/") or "Front face" in name \
                or "Handle" in name or "Label" in name or "Status LED" in name or name.startswith("Body/Foot"):
            a = alpha_walls
        geom = (f'<geom name="vis_{mname}" type="mesh" mesh="{mname}" rgba="{r:.3f} {g:.3f} {b:.3f} {a:.2f}" '
                f'contype="0" conaffinity="0" group="1" mass="0"/>')
        mv = p["moving"] or ""
        if mv.startswith("door_"):
            doors_vis[mv[-1]].append(geom)
        else:
            {"pan": pan, "tilt": tilt}.get(mv, world).append(geom)

    # ---------- static collision boxes ----------
    world.append(_box("c_floor", (0, 0, t / 2), (W / 2, W / 2, t / 2), friction=fr_bin))
    wz = (t + H) / 2
    wh = (H - t) / 2
    world.append(_box("c_wall_front", (0, W / 2 - t / 2, wz), (W / 2, t / 2, wh)))
    world.append(_box("c_wall_back", (0, -W / 2 + t / 2, wz), (W / 2, t / 2, wh)))
    world.append(_box("c_wall_right", (W / 2 - t / 2, 0, wz), (t / 2, W / 2, wh)))
    world.append(_box("c_wall_left", (-W / 2 + t / 2, 0, wz), (t / 2, W / 2, wh)))
    # dividers (four arms from the post to the walls)
    a0, a1 = 0.012 * S, W / 2 - t
    dz, dh = (t + HD) / 2, (HD - t) / 2
    for s in (-1, 1):
        world.append(_box(f"c_div_x{s:+d}", (s * (a0 + a1) / 2, 0, dz), ((a1 - a0) / 2, t / 2, dh), friction=fr_bin))
        world.append(_box(f"c_div_y{s:+d}", (0, s * (a0 + a1) / 2, dz), (t / 2, (a1 - a0) / 2, dh), friction=fr_bin))
    # fixed mechanism parts
    world.append(_box("c_post", (0, 0, (t + 0.130 * S) / 2), (0.010 * S, 0.010 * S, (0.130 * S - t) / 2)))
    world.append(_box("c_pan_servo", (0, 0, 0.142 * S), (0.021 * S, 0.011 * S, 0.012 * S)))
    world.append(f'<geom name="c_plate" type="cylinder" pos="0 0 {0.155 * S:.4f}" size="{0.048 * S:.4f} {0.001 * S:.4f}" rgba="0 0 0 0" group="3"/>')
    # drawers (closed during the simulation): floor + 4 walls each
    dw = 0.003 * S
    for key, sx, sy in (("A", -1, -1), ("B", 1, -1), ("C", 1, 1), ("D", -1, 1)):
        x0, x1 = sx * CX - 0.075 * S, sx * CX + 0.075 * S
        y0, y1 = sorted((sy * 0.010 * S, sy * (W / 2 - t)))
        z0, z1 = 0.006 * S, 0.126 * S
        cx_, cy_ = (x0 + x1) / 2, (y0 + y1) / 2
        hx, hy = (x1 - x0) / 2, (y1 - y0) / 2
        world.append(_box(f"c_drawer{key}_bottom", (cx_, cy_, z0 + dw / 2), (hx, hy, dw / 2), friction=fr_bin))
        hz = (z1 - z0) / 2
        zc = (z0 + z1) / 2
        world.append(_box(f"c_drawer{key}_x0", (x0 + dw / 2, cy_, zc), (dw / 2, hy, hz)))
        world.append(_box(f"c_drawer{key}_x1", (x1 - dw / 2, cy_, zc), (dw / 2, hy, hz)))
        world.append(_box(f"c_drawer{key}_y0", (cx_, y0 + dw / 2, zc), (hx, dw / 2, hz)))
        world.append(_box(f"c_drawer{key}_y1", (cx_, y1 - dw / 2, zc), (hx, dw / 2, hz)))
    # roof (hopper): four sloping panels
    dd = (W - O) / 2
    L = math.hypot(dd, R)
    ang = math.degrees(math.atan2(dd, R))
    ca, sa = math.cos(math.radians(ang)), math.sin(math.radians(ang))
    mid = (W + O) / 4
    zc = H + R / 2
    for nm, (ux, uy) in (("front", (0, 1)), ("back", (0, -1)), ("right", (1, 0)), ("left", (-1, 0))):
        cxp = ux * (mid - (t / 2) * ca)
        cyp = uy * (mid - (t / 2) * ca)
        czp = zc - (t / 2) * sa
        if uy:  # rotate about x
            eul = f'euler="{uy * ang:.3f} 0 0"'
            half = (W / 2, t / 2, L / 2)
        else:   # rotate about y
            eul = f'euler="0 {-ux * ang:.3f} 0"'
            half = (t / 2, W / 2, L / 2)
        world.append(_box(f"c_hopper_{nm}", (cxp, cyp, czp), half, friction=fr_bin, extra=eul))
    # drop collar
    ct, cz0, cz1 = 0.006 * S, H + R, H + R + 0.022 * S
    czc, chz = (cz0 + cz1) / 2, (cz1 - cz0) / 2
    for s in (-1, 1):
        world.append(_box(f"c_collar_x{s:+d}", (s * (O / 2 - ct / 2), 0, czc), (ct / 2, O / 2, chz)))
        world.append(_box(f"c_collar_y{s:+d}", (0, s * (O / 2 - ct / 2), czc), (O / 2, ct / 2, chz)))

    # ---------- deck + doors (v3 design): one extra layer on the divider tops ----------
    door_bodies, door_acts = [], []
    if deck_on:
        mech = cfg["mechanism"]
        z0, z1 = d["DECK_Z0"] * mm, d["DECK_Z1"] * mm
        din, dout, gap = d["DOOR_IN"] * mm, d["DOOR_OUT"] * mm, d["DOOR_GAP"] * mm
        di = W / 2 - t - 0.0005 * S
        bands = [-di, -dout, -din, din, dout, di]
        zc, hz = (z0 + z1) / 2, (z1 - z0) / 2
        for i in range(5):
            for j in range(5):
                if i in (1, 3) and j in (1, 3):
                    continue                      # door holes
                xa, xb, ya, yb = bands[i], bands[i + 1], bands[j], bands[j + 1]
                if i == 2 and j == 2:             # centre: leave a hole for the turning servo
                    for y_a, y_b in ((0.014 * S, din), (-din, -0.014 * S)):
                        world.append(_box(f"c_deck_c{y_a:+.3f}", (0, (y_a + y_b) / 2, zc), (din, (y_b - y_a) / 2, hz), friction=fr_bin))
                    continue
                world.append(_box(f"c_deck_{i}{j}", ((xa + xb) / 2, (ya + yb) / 2, zc), ((xb - xa) / 2, (yb - ya) / 2, hz), friction=fr_bin))
        for key, sx, sy in (("A", -1, -1), ("B", 1, -1), ("C", 1, 1), ("D", -1, 1)):
            # door motor on the deck by the wall
            world.append(_box(f"c_door{key}_servo", (sx * 0.1585 * S, sy * 0.145 * S, z1 + 0.011 * S), (0.0115 * S, 0.007 * S, 0.011 * S)))
            # the door: closed = flat in its hole; hinge on the bottom outer edge; opens by swinging down
            dc = (din + gap + dout - gap) / 2
            dh = (dout - din - 2 * gap) / 2
            hinge_y = sy * (dout - gap)
            rng = "0 90" if sy > 0 else "-90 0"
            door_bodies.append(
                f'<body name="door_{key}" pos="0 0 0">'
                f'<joint name="door_{key}" type="hinge" axis="1 0 0" pos="0 {hinge_y:.5f} {z0:.5f}" range="{rng}" damping="0.01" armature="0.001"/>'
                + _box(f"c_door{key}", (sx * dc, sy * dc, zc), (dh, dh, hz), friction=fr_bin, extra=f'mass="{0.068 * M:.4f}"')
                + "".join(doors_vis[key]) + '</body>')
            lo, hi = (0, 1.5708) if sy > 0 else (-1.5708, 0)
            door_acts.append(
                f'<position name="door_{key}_servo" joint="door_{key}" kp="{mech["door_stiffness"]}" kv="{mech["door_damping"]}" '
                f'forcelimited="true" forcerange="{-mech["door_torque_nm"]} {mech["door_torque_nm"]}" ctrlrange="{lo} {hi}"/>')

    # ---------- moving: pan body (turns) -> tilt body (tips) ----------
    pan.append(f'<geom name="c_turntable" type="cylinder" pos="0 0 {0.158 * S:.4f}" size="{0.026 * S:.4f} {0.002 * S:.4f}" rgba="0 0 0 0" group="3" mass="{0.02 * M:.4f}"/>')
    pan.append(_box("c_tilt_servo", (0, 0, 0.177 * S), (0.010 * S, 0.020 * S, 0.017 * S), extra=f'mass="{0.06 * M:.4f}"'))
    tilt.append(_box("c_tray", (0, 0, TRAY_Z + 0.002 * S), (TL / 2, TD / 2, 0.002 * S), friction=fr_tray, extra=f'mass="{0.09 * M:.4f}"'))
    tilt.append(_box("c_rail_l", (0, TD / 2 - 0.002 * S, TRAY_Z + 0.007 * S), (TL / 2 - 0.010 * S, 0.002 * S, 0.003 * S), friction=fr_tray, extra=f'mass="{0.005 * M:.4f}"'))
    tilt.append(_box("c_rail_r", (0, -TD / 2 + 0.002 * S, TRAY_Z + 0.007 * S), (TL / 2 - 0.010 * S, 0.002 * S, 0.003 * S), friction=fr_tray, extra=f'mass="{0.005 * M:.4f}"'))
    tilt.append(_box("c_tray_mount", (0, 0, 0.205 * S), (0.006 * S, 0.012 * S, 0.001 * S), extra=f'mass="{0.005 * M:.4f}"'))

    # ---------- items: one body per shape, parked off to the side ----------
    items = []
    for i, (nm, it) in enumerate(cfg["items"].items()):
        size = " ".join(str(v) for v in it["size"])
        rgba = " ".join(str(v) for v in it["rgba"])
        for k in range(cfg.get("copies_per_item", 4)):
            items.append(
                f'<body name="item_{nm}_{k}" pos="{PARK_X + k * 0.25:.2f} {i * 0.25:.2f} 0.2">'
                f'<freejoint name="item_{nm}_{k}_free"/>'
                f'<geom name="item_{nm}_{k}" type="{it["type"]}" size="{size}" mass="{it["mass"]}" rgba="{rgba}" '
                f'friction="{it["friction"]} 0.005 0.0001" condim="4"/></body>')

    pan_kp, tilt_kp = servo["pan_stiffness"], servo["tilt_stiffness"]
    xml = f"""
<mujoco model="bin_sorter_v2">
  <compiler angle="degree" meshdir="{MESH_DIR}"/>
  <option timestep="{cfg['physics']['timestep']}" integrator="implicitfast" gravity="0 0 -9.81"/>
  <visual><global offwidth="1600" offheight="1200"/><quality shadowsize="4096"/>
    <headlight ambient="0.45 0.45 0.45" diffuse="0.5 0.5 0.5"/></visual>
  <default>
    <!-- Contact stiffness: MuJoCo contacts are slightly soft. With the default (0.02 s) a fast-falling flat item
         sinks ~2 cm into the tray, past its own middle, and drops through. A shorter time constant = stiffer. -->
    <geom solref="{cfg['physics'].get('contact_time_s', 0.004)} 1"/>
  </default>
  <asset>
    {''.join(assets)}
    <texture name="sky" type="skybox" builtin="gradient" rgb1="0.86 0.90 0.95" rgb2="0.98 0.98 0.99" width="256" height="256"/>
    <texture name="grid" type="2d" builtin="checker" rgb1="0.93 0.93 0.91" rgb2="0.86 0.86 0.84" width="256" height="256"/>
    <material name="grid" texture="grid" texrepeat="12 12"/>
  </asset>
  <worldbody>
    <light pos="{0.6 * S:.3f} {-0.6 * S:.3f} {1.4 * S:.3f}" dir="-0.4 0.4 -1" diffuse="0.5 0.5 0.5" castshadow="true"/>
    <geom name="ground" type="plane" size="20 20 0.1" pos="0 0 {-0.008 * S:.4f}" material="grid"/>
    {''.join(world)}
    <body name="pan" pos="0 0 0">
      <joint name="pan" type="hinge" axis="0 0 1" pos="0 0 0" range="0 180" damping="0.02" armature="0.002"/>
      {''.join(pan)}
      <body name="tilt" pos="0 0 0">
        <joint name="tilt" type="hinge" axis="0 1 0" pos="0 0 {PIV:.4f}" range="-60 60" damping="0.02" armature="0.002"/>
        {''.join(tilt)}
      </body>
    </body>
    {''.join(door_bodies)}
    {''.join(items)}
  </worldbody>
  <actuator>
    <position name="pan_servo" joint="pan" kp="{pan_kp}" kv="{servo['damping']}" forcelimited="true" forcerange="{-servo['pan_torque_nm']} {servo['pan_torque_nm']}" ctrlrange="0 3.1416"/>
    <position name="tilt_servo" joint="tilt" kp="{tilt_kp}" kv="{servo['damping']}" forcelimited="true" forcerange="{-servo['tilt_torque_nm']} {servo['tilt_torque_nm']}" ctrlrange="-1.05 1.05"/>
    {''.join(door_acts)}
  </actuator>
</mujoco>"""
    return xml


def drawer_bounds(S=1.0):
    """Inside of each drawer, in metres: key -> (x0, x1, y0, y1, ztop). S = bin_scale."""
    d = load_parts()["dims"]
    mm = 0.001 * S
    W, t, CX = d["W"] * mm, d["t"] * mm, d["CX"] * mm
    out = {}
    for key, sx, sy in (("A", -1, -1), ("B", 1, -1), ("C", 1, 1), ("D", -1, 1)):
        x0, x1 = sorted((sx * CX - 0.075 * S, sx * CX + 0.075 * S))
        y0, y1 = sorted((sy * 0.010 * S, sy * (W / 2 - t)))
        out[key] = (x0, x1, y0, y1, 0.130 * S)
    return out
