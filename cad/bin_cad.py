"""Bin sorter v3 - complete box with deck + doors (CadQuery). Run: python bin_cad.py  -> bin-sorter-v3.step Units mm, Z up, +Y = front.
Sections, as seen standing in front of each face: back A (left) B (right), front C (left) D (right).
All sizes are starting guesses; change the numbers at the top and re-run."""
import math
import cadquery as cq

# ---------- main sizes ----------
W, H, t = 360.0, 240.0, 5.0          # footprint, wall top, sheet thickness
R, O = 144.0, 115.0                  # roof rise, top opening (outer)
HD = 140.0                           # divider top (z)
TRAY_Z = 206.0                       # tray underside
POST = 20.0                          # square centre post
# drawer openings (one per section, front wall for C/D, back wall for A/B)
OPEN_W, OPEN_Z0, OPEN_Z1 = 160.0, t, 140.0
CX = 2.5 + (W / 2 - t - 2.5) / 2     # section centre offset (88.75)

def box(x0, x1, y0, y1, z0, z1):
    return cq.Workplane("XY").box(x1 - x0, y1 - y0, z1 - z0, centered=False).translate((x0, y0, z0))

def cyl_z(r, z0, z1, x=0, y=0):
    return cq.Workplane("XY").workplane(offset=z0).center(x, y).circle(r).extrude(z1 - z0)

def cyl_y(r, y0, y1, x, z):
    return cq.Workplane("XZ", origin=(0, y1, 0)).center(x, z).circle(r).extrude(y1 - y0)  # XZ normal is -Y

def slot_x(xc, y0, y1, z0, z1):  # rounded slot through a wall normal to X
    return (cq.Workplane("YZ", origin=(xc - 20, 0, 0)).center((y0 + y1) / 2, (z0 + z1) / 2)
            .slot2D(y1 - y0, z1 - z0).extrude(40))

asm = cq.Assembly(name="BinSorter")
parts = {}  # flat list for checks / renders: name -> (workplane, colour, group)
C = {
    "kraft": cq.Color(0.78, 0.63, 0.42), "kraft_dk": cq.Color(0.62, 0.48, 0.3),
    "A": cq.Color(0.18, 0.43, 0.87), "B": cq.Color(0.91, 0.51, 0.23),
    "C": cq.Color(0.16, 0.62, 0.56), "D": cq.Color(0.56, 0.36, 0.71),
    "black": cq.Color(0.12, 0.12, 0.13), "grey": cq.Color(0.45, 0.45, 0.47),
    "pcb": cq.Color(0.1, 0.45, 0.25), "white": cq.Color(0.92, 0.92, 0.9),
    "glass": cq.Color(0.2, 0.25, 0.32), "rubber": cq.Color(0.2, 0.2, 0.2),
}

def put(group, name, wp, col):
    parts[f"{group}/{name}"] = (wp, col, group)

# ---------- 1. Body ----------
put("Body", "Floor", box(-W / 2, W / 2, -W / 2, W / 2, 0, t), "kraft")
walls = box(-W / 2, W / 2, -W / 2, W / 2, t, H).cut(box(-W / 2 + t, W / 2 - t, -W / 2 + t, W / 2 - t, t - 1, H + 1))
for sx in (-1, 1):
    for sy in (-1, 1):  # drawer openings
        walls = walls.cut(box(sx * CX - OPEN_W / 2, sx * CX + OPEN_W / 2, sy * W / 2 - 10, sy * W / 2 + 10, OPEN_Z0, OPEN_Z1))
        walls = walls.cut(cyl_y(3.2, sy * W / 2 - 10, sy * W / 2 + 10, sx * CX, 160))  # status LED holes
walls = walls.cut(slot_x(-W / 2, -50, 50, 190, 220))                 # left hand-hole
walls = walls.cut(slot_x(W / 2, -50, 50, 190, 220))                  # right hand-hole (above pod)
walls = walls.cut(box(-30, 30, W / 2 - 10, W / 2 + 10, 172, 208))    # display window
walls = walls.cut(box(W / 2 - 10, W / 2 + 10, -15, 15, 110, 130))    # cable pass to electronics pod
put("Body", "Walls", walls, "kraft")
div = box(-W / 2 + t, W / 2 - t, -t / 2, t / 2, t, HD).union(box(-t / 2, t / 2, -W / 2 + t, W / 2 - t, t, HD))
div = div.cut(box(-POST / 2, POST / 2, -POST / 2, POST / 2, 0, HD + 1)).cut(box(-24, 24, -14, 14, 127, HD + 1))  # notch for pan servo
put("Body", "Dividers", div, "kraft_dk")
for sx in (-1, 1):
    for sy in (-1, 1):
        put("Body", f"Foot {'F' if sy > 0 else 'B'}{'R' if sx > 0 else 'L'}", cyl_z(14, -8, 0, sx * (W / 2 - 25), sy * (W / 2 - 25)), "rubber")

# ---------- 2. Roof (lifts off) ----------
outer = cq.Workplane("XY").workplane(offset=H).rect(W, W).workplane(offset=R).rect(O, O).loft()
slope = (W - O) / R
inner = (cq.Workplane("XY").workplane(offset=H - 1).rect(W - 2 * t + slope, W - 2 * t + slope)
         .workplane(offset=R + 2).rect(O - 2 * t - slope, O - 2 * t - slope).loft())
put("Roof", "Hopper", outer.cut(inner), "kraft")
sk = W - 2 * t - 1.0  # locating skirt that drops inside the walls
put("Roof", "Locating skirt", box(-sk / 2, sk / 2, -sk / 2, sk / 2, H - 18, H).cut(box(-sk / 2 + 3, sk / 2 - 3, -sk / 2 + 3, sk / 2 - 3, H - 19, H + 1)), "kraft_dk")
collar = box(-O / 2, O / 2, -O / 2, O / 2, H + R, H + R + 22).cut(box(-O / 2 + 6, O / 2 - 6, -O / 2 + 6, O / 2 - 6, H + R - 1, H + R + 23))
for sx in (-1, 1):
    collar = collar.cut(cq.Workplane("YZ", origin=(sx * O / 2 - 10, 0, 0)).center(0, H + R + 11).circle(2.5).extrude(20))
put("Roof", "Drop collar", collar, "kraft_dk")
put("Roof", "IR emitter", box(O / 2, O / 2 + 12, -10, 10, H + R + 4, H + R + 18), "black")
put("Roof", "IR receiver", box(-O / 2 - 12, -O / 2, -10, 10, H + R + 4, H + R + 18), "black")
put("Roof", "LED light ring", box(-83, 83, -83, 83, 336, 339).cut(box(-64, 64, -64, 64, 335, 340)), "white")
# camera on the back slope, aimed at the tray centre
cam_c, aim = (0.0, -104.0, 296.0), (0.0, 0.0, TRAY_Z + 4)
ang = math.degrees(math.atan2(aim[1] - cam_c[1], cam_c[2] - aim[2]))
cam = box(-13, 13, -13, 13, -6, 6).union(cyl_z(4.5, -12, -6)).rotate((0, 0, 0), (1, 0, 0), ang).translate(cam_c)
put("Roof", "Camera", cam, "black")
put("Roof", "Camera bracket", box(-10, 10, -140, -106, 298, 310).intersect(inner).cut(cam), "grey")

# ---------- 3. Sorting mechanism ----------
# "Turn + tip both ways": the turning (pan) servo only uses two positions 90 deg apart,
# and the tilt servo tips the tray either way. Position 1 (45 deg): +tip -> C, -tip -> A.
# Position 2 (135 deg): +tip -> D, -tip -> B. Standard 180 deg servos are enough.
PIVOT_Z = 200.0                       # tilt axle height
POS = {1: 45.0, 2: 135.0}             # pan positions (deg)
SECTION = {"C": (1, +1), "A": (1, -1), "D": (2, +1), "B": (2, -1)}  # section -> (position, tip direction)
TL, TD = 160.0, 130.0

def tray_local():
    tr = cq.Workplane("XY").workplane(offset=TRAY_Z).rect(TL, TD).extrude(4).edges("|Z").fillet(12)
    tr = tr.union(box(-TL / 2 + 10, TL / 2 - 10, TD / 2 - 4, TD / 2, TRAY_Z + 4, TRAY_Z + 10))
    tr = tr.union(box(-TL / 2 + 10, TL / 2 - 10, -TD / 2, -TD / 2 + 4, TRAY_Z + 4, TRAY_Z + 10))
    return tr

def moving_parts(yaw, tilt):
    """Parts that turn with the pan servo (and the tray, which also tips). tilt>0 tips the +X end down."""
    tip = lambda wp: wp.rotate((0, -1, PIVOT_Z), (0, 1, PIVOT_Z), tilt)
    turn = lambda wp: wp.rotate((0, 0, 0), (0, 0, 1), yaw)
    turntable = cyl_z(26, 156, 160).union(box(18, 36, -2, 2, 156, 160))          # disc + pointer
    return {
        "Turntable + pointer": (turn(turntable), "grey"),
        "Tilt servo": (turn(box(-10, 10, -20, 20, 160, 194)), "black"),
        "Servo horn": (turn(box(-3, 3, -18, -10, 194, 196)), "grey"),
        "Tilt axle": (turn(cq.Workplane("XZ", origin=(0, 18, 0)).center(0, PIVOT_Z).circle(4).extrude(36)), "grey"),
        "Tray mount": (turn(tip(box(-6, 6, -12, 12, 204, TRAY_Z))), "grey"),
        "Tray (open ends)": (turn(tip(tray_local())), "white"),
    }

put("Mechanism", "Centre post", box(-POST / 2, POST / 2, -POST / 2, POST / 2, t, 130), "grey")
put("Mechanism", "Pan servo", box(-21, 21, -11, 11, 130, 154), "black")
plate = cyl_z(48, 154, 156).cut(cyl_z(27, 153, 157))
for p, a in POS.items():
    ca, sa = math.cos(math.radians(a)), math.sin(math.radians(a))
    plate = plate.union(box(-2, 2, -4, 4, 156, 159).rotate((0, 0, 0), (0, 0, 1), a).translate((40 * ca, 40 * sa, 0)))
    try:
        ta = math.radians(a + 15)
        plate = plate.union(cq.Workplane("XY").workplane(offset=156).center(43 * math.cos(ta), 43 * math.sin(ta))
                            .text(str(p), 7, 1, halign="center", valign="center"))
    except Exception as e:
        print("text skipped:", e)
put("Mechanism", "Position plate (marks 1 + 2)", plate, "white")
for name, (wp, col) in moving_parts(POS[1], 0).items():      # rest: Position 1, tray flat
    put("Mechanism", name, wp, col)

# ---------- 4. Drawers ----------
def drawer(sx, sy, key):
    yo = sy * (W / 2)                    # outer face of wall
    yi = yo - sy * t                     # inner face of wall
    ystart = sy * 10.0                   # back of drawer near the centre divider
    y0, y1 = sorted((ystart, yi))
    x0, x1 = sx * CX - 75, sx * CX + 75
    shell = box(x0, x1, y0, y1, 6, 126).cut(box(x0 + 3, x1 - 3, y0 + 3, y1 - 3, 9, 127))
    fy0, fy1 = sorted((yi, yo))
    face = box(sx * CX - 79, sx * CX + 79, fy0, fy1, 6, 139)
    hy0, hy1 = sorted((yo, yo + sy * 22))
    handle = (box(sx * CX - 45, sx * CX - 37, hy0, hy1, 104, 112).union(box(sx * CX + 37, sx * CX + 45, hy0, hy1, 104, 112))
              .union(box(sx * CX - 45, sx * CX + 45, *sorted((yo + sy * 16, yo + sy * 22)), 102, 114)))
    ly0, ly1 = sorted((yo, yo + sy * 1.5))
    label = box(sx * CX - 30, sx * CX + 30, ly0, ly1, 40, 80)
    try:
        txt = (cq.Workplane(cq.Plane(origin=(sx * CX, yo + sy * 1.5, 60), xDir=(-sy, 0, 0), normal=(0, sy, 0)))
               .text(key, 30, 1.2, halign="center", valign="center"))
        label = label.union(txt)
    except Exception as e:
        print("text skipped:", e)
    put(f"Drawer {key}", "Bin box", shell, key)
    put(f"Drawer {key}", "Front face", face, "kraft")
    put(f"Drawer {key}", "Handle", handle, "grey")
    put(f"Drawer {key}", "Label plate", label, key)
    put(f"Drawer {key}", "Status LED", cyl_y(4.5, *sorted((yo, yo + sy * 5)), sx * CX, 160).union(cyl_y(3.0, *sorted((yi, yo)), sx * CX, 160)), key)

drawer(-1, -1, "A"); drawer(1, -1, "B"); drawer(1, 1, "C"); drawer(-1, 1, "D")

# ---------- 5. Front display ----------
put("Display", "Bezel", box(-40, 40, W / 2, W / 2 + 5, 165, 215).cut(box(-30, 30, W / 2 - 1, W / 2 + 6, 172, 208)), "black")
put("Display", "Screen", box(-30, 30, W / 2 + 2, W / 2 + 3, 172, 208), "glass")

# ---------- 6. Electronics pod (right side) ----------
PX0, PX1, PY, PZ0, PZ1 = W / 2, W / 2 + 85, 100.0, 20.0, 155.0
pod = box(PX0, PX1, -PY, PY, PZ0, PZ1).cut(box(PX0 + 3, PX1 - 3, -PY + 3, PY - 3, PZ0 + 3, PZ1 + 1))
pod = pod.cut(box(PX0 - 1, PX0 + 4, -15, 15, 110, 130))                       # cable pass
pod = pod.cut(box(PX1 - 4, PX1 + 1, 40, 52, 30, 38))                          # USB charge port
put("Electronics", "Pod case", pod, "kraft_dk")
lid = box(PX0, PX1, -PY, PY, PZ1, PZ1 + 3)
for i in range(6):
    lid = lid.cut(box(PX0 + 15, PX1 - 15, -60 + i * 24, -60 + i * 24 + 6, PZ1 - 1, PZ1 + 4))
put("Electronics", "Vented lid", lid, "kraft")
put("Electronics", "Power bank", box(PX0 + 6, PX0 + 76, -70, 70, PZ0 + 3, PZ0 + 25), "white")
put("Electronics", "Controller board", box(PX1 - 7, PX1 - 5.4, -43, 43, 70, 126), "pcb")
for yy in (-38, 38):
    for zz in (75, 121):
        put("Electronics", f"Standoff {yy} {zz}", box(PX1 - 5.4, PX1 - 3, yy - 2.5, yy + 2.5, zz - 2.5, zz + 2.5), "grey")

# ---------- 7. Deck + doors (v3): one extra layer, same outer size ----------
# A plate rests on the divider tops and covers all four drawers. Each drawer has a door in the deck.
# Only the target drawer's door opens, so an item that falls off the tray early lands on the closed deck,
# never in the wrong drawer. Doors are hinged on their outer edge and swing DOWN into the drawer.
DECK_Z0, DECK_Z1 = HD, HD + t            # 140 -> 145 mm, sitting on the dividers
DOOR_IN, DOOR_OUT = 26.0, 145.0          # door hole spans 26..145 mm from the centre lines, in x and y
DOOR_GAP = 1.0
DOOR_OPEN_DEG = 85.0
di = W / 2 - t - 0.5
deck = box(-di, di, -di, di, DECK_Z0, DECK_Z1)
for sx in (-1, 1):
    for sy in (-1, 1):
        x0, x1 = sorted((sx * DOOR_IN, sx * DOOR_OUT))
        y0, y1 = sorted((sy * DOOR_IN, sy * DOOR_OUT))
        deck = deck.cut(box(x0, x1, y0, y1, DECK_Z0 - 1, DECK_Z1 + 1))
deck = deck.cut(box(-24, 24, -14, 14, DECK_Z0 - 1, DECK_Z1 + 1))     # hole for the turning servo
put("Deck", "Deck plate", deck, "kraft_dk")
SECTION_XY = {"A": (-1, -1), "B": (1, -1), "C": (1, 1), "D": (-1, 1)}

def door_parts(key, angle_deg=0.0):
    """Door flap for one drawer. angle 0 = closed; DOOR_OPEN_DEG = hanging down into the drawer."""
    sx, sy = SECTION_XY[key]
    x0, x1 = sorted((sx * (DOOR_IN + DOOR_GAP), sx * (DOOR_OUT - DOOR_GAP)))
    y0, y1 = sorted((sy * (DOOR_IN + DOOR_GAP), sy * (DOOR_OUT - DOOR_GAP)))
    flap = box(x0, x1, y0, y1, DECK_Z0, DECK_Z1)
    # hinge on the door's bottom outer edge, so the door swings down without touching the deck
    hinge_y, hinge_z = sy * (DOOR_OUT - DOOR_GAP), DECK_Z0
    # rotating about +x by +angle swings the inner edge down when the hinge is on the +y side
    return flap.rotate((0, hinge_y, hinge_z), (1, hinge_y, hinge_z), sy * angle_deg)

def door_servo(key):
    sx, sy = SECTION_XY[key]
    x0, x1 = sorted((sx * 147.0, sx * 170.0))
    y0, y1 = sorted((sy * 138.0, sy * 152.0))
    body = box(x0, x1, y0, y1, DECK_Z1, DECK_Z1 + 22)
    hz = DECK_Z0
    hy = sy * (DOOR_OUT - DOOR_GAP)
    xa, xb = sorted((sx * (DOOR_OUT - DOOR_GAP), sx * 147.0))
    horn = cq.Workplane("YZ", origin=(xa, 0, 0)).center(hy, hz).circle(2.0).extrude(xb - xa)
    return body, horn

for key, (sx, sy) in SECTION_XY.items():   # bearing hole in the deck for each hinge pin
    xa, xb = sorted((sx * 140.0, sx * 150.0))
    deck = deck.cut(cq.Workplane("YZ", origin=(xa, 0, 0)).center(sy * (DOOR_OUT - DOOR_GAP), DECK_Z0).circle(2.3).extrude(xb - xa))
put("Deck", "Deck plate", deck, "kraft_dk")
for key in "ABCD":
    put("Deck", f"Door {key}", door_parts(key, 0.0), key)
    body, horn = door_servo(key)
    put("Deck", f"Door {key} servo", body, "black")
    put("Deck", f"Door {key} hinge", horn, "grey")

# ---------- build assembly ----------
groups = {}
for full, (wp, col, g) in parts.items():
    if g not in groups:
        groups[g] = cq.Assembly(name=g)
    groups[g].add(wp, name=full.split("/", 1)[1], color=C[col])
for g, sub in groups.items():
    asm.add(sub, name=g)

if __name__ == "__main__":
    import warnings; warnings.filterwarnings("ignore")
    asm.save("bin-sorter-v3.step")
    print("parts:", len(parts), "groups:", list(groups))
