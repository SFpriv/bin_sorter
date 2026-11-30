"""Re-exports the simulation meshes (../meshes/*.stl + parts.json) from bin_cad.py. Run from this folder:
    pip install cadquery
    python export_sim_meshes.py
"""
import warnings; warnings.filterwarnings("ignore")
import io, contextlib, json, os
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "meshes")
os.makedirs(OUT, exist_ok=True)
with contextlib.redirect_stdout(io.StringIO()):
    import bin_cad as m
import cadquery as cq
MOV=("Turntable","Tilt servo","Servo horn","Tilt axle","Tray mount","Tray (open")
out={}
def fn(n): return n.replace("/","__").replace(" ","_").replace("(","").replace(")","").replace("+","and")+".stl"
for n,(wp,col,g) in m.parts.items():
    if any(k in n for k in MOV): continue
    f=fn(n); cq.exporters.export(wp,os.path.join(OUT, f),tolerance=0.3,angularTolerance=0.3)
    mv=None
    if n.startswith("Deck/Door ") and not n.endswith(("servo","hinge")):
        mv="door_"+n.split()[-1]           # Deck/Door A -> door_A
    out[n]={"file":f,"color":list(m.C[col].toTuple()),"group":g,"moving":mv}
for k,(wp,col) in m.moving_parts(0,0).items():
    n="Mechanism/"+k; f=fn(n)
    cq.exporters.export(wp,os.path.join(OUT, f),tolerance=0.3,angularTolerance=0.3)
    out[n]={"file":f,"color":list(m.C[col].toTuple()),"group":"Mechanism","moving":"tilt" if k in ("Tray mount","Tray (open ends)") else "pan"}
dims=dict(W=m.W,H=m.H,t=m.t,R=m.R,O=m.O,HD=m.HD,TRAY_Z=m.TRAY_Z,POST=m.POST,CX=m.CX,PIVOT_Z=m.PIVOT_Z,TL=m.TL,TD=m.TD,POS=m.POS,SECTION=m.SECTION,
          DECK_Z0=m.DECK_Z0,DECK_Z1=m.DECK_Z1,DOOR_IN=m.DOOR_IN,DOOR_OUT=m.DOOR_OUT,DOOR_GAP=m.DOOR_GAP)
json.dump({"parts":out,"dims":dims},open(os.path.join(OUT, "parts.json"),"w"),indent=1)
print(len(out),"meshes")
