# CAD files

| File | What it is |
|---|---|
| `bin-sorter-v3.step` | The full bin for Fusion 360 (File → Open). 67 parts in named groups. Units: mm |
| `bin-sorter-v3.stl` | The same bin as one mesh (for viewing / slicing parts) |
| `bin_cad.py` | The CadQuery script that builds the bin. All sizes are at the top |
| `export_sim_meshes.py` | Re-exports `../meshes/` so the simulation matches the CAD |

To rebuild after changing sizes (needs `pip install cadquery`):

```bash
cd cad
python bin_cad.py            # writes bin-sorter-v3.step
python export_sim_meshes.py  # updates ../meshes for the simulation
```

If you edit the bin in Fusion instead, the simulation won't know: its sizes come from `../meshes/parts.json`.
