# ArUco marker target for the turntable

A cap that fits over the turntable platter (ComXim MT200RUWSL20), plus 12 plug-in posts. Each post
carries one paper ArUco marker (DICT_4X4_50, IDs 10–21) on a face tilted 40° outward. The markers sit
at three heights, so the marker set is no longer coplanar. All parts come from one parametric script.

## Files

| File | What it is |
|---|---|
| `make_target.py` | the generator; rerun it to rebuild everything below |
| `base.stl` | the cap: 3 mm plate with a 6 mm skirt, exported **in print orientation** (plate top on the bed) |
| `post_<id>.stl`, `posts_all.stl` | the posts, one per file or all 12 on one plate, **in print orientation** (lying on a side) |
| `preview_assembled.stl` | the base with the posts in place, in the marker frame (for viewing only) |
| `marker_layout.txt` | `id x y z` of every marker centre. **Choose this file as "Marker layout" in the ODM module.** |
| `marker_corners.txt` | the 4 corners of every marker, in ArUco order (TL, TR, BR, BL) |
| `markers_print.pdf` | the markers at true scale (one set and one spare set), with a 100 mm scale bar |
| `preview.png` | the assembled target from 30° and 10° elevation, and from the top |
| `fit_test_rings.stl`, `fit_ring_<d>.stl` | skirt-only rings for testing the platter fit |

Marker frame: the origin is the platter centre on the top surface of the plate, with z up and x pointing
towards post 10. IDs increase counter-clockwise, seen from above. Units are mm.

## 1. Fit test (print these first)

The fit-test rings have inner diameters of 197.4, 197.7 and 198.0 mm. Each ring has its diameter
engraved on the flange. Each ring is about 203 mm across, so only one fits on a bed at a time; print them
one after another (`fit_ring_<d>.stl`). Print them as exported, flange down, without supports.

**Use the ring that slips on snugly with no play.** Then regenerate with
`--platter <that inner diameter - clearance>`. With the default clearance of 0.4, for example:

    python3 make_target.py --platter 197.3     # the 197.7 ring fitted

## 2. Regenerate

    pip install manifold3d trimesh matplotlib opencv-contrib-python
    python3 make_target.py --platter 197.2            # defaults shown below
    python3 make_target.py --fit-test                 # the fit-test rings only
    python3 make_target.py --help                     # all parameters

Every run rewrites all outputs and checks them again: all STLs must be watertight. The run also reads
the pocket floors back from the assembled mesh and compares them with `marker_layout.txt`.

Main parameters and their defaults:

| Parameter | Default | Meaning |
|---|---|---|
| `--platter` | 197.2 | platter diameter |
| `--clearance` | 0.4 | diametral clearance (skirt ID = platter + clearance = 197.6) |
| `--wall`, `--skirt-depth`, `--plate` | 2.4, 6, 3 | skirt wall, skirt depth, plate thickness |
| `--n-posts`, `--post-radius` | 12, 82 | number of posts, radius of the face centres |
| `--heights` | 8 20 32 | height of each **face centre** above the plate, cycled over the posts |
| `--tilt` | 40 | face tilt from horizontal (the face points outward and up) |
| `--marker`, `--margin` | 12, 2 | black square side (including the black border), white margin on each side |
| `--pocket-depth`, `--pocket-clearance`, `--paper` | 0.6, 0.3, 0.1 | marker pocket (16.3 mm floor) and paper thickness |
| `--socket`, `--socket-depth`, `--peg-clearance` | 8, 2.5, 0.15 | keyed post sockets |
| `--first-id` / `--ids` | 10 | marker IDs |

## 3. Print

- **Base:** print as exported, with the plate top on the bed and the skirt growing up. No supports
  are needed. The socket floors are 8 mm bridges. The ID numbers next to the sockets are engraved into
  the bed face. Use 0.2 mm layers, at least 3 perimeters and 15–20 % infill. Use a brim if your bed
  warps large flat parts. Outer diameter: 202.4 mm. That fits 220, 235 and 256 mm beds, and also
  250×210 mm beds.
- **Posts:** print as exported, lying on their side with the engraved ID facing up. Nothing overhangs
  more than 45°, so no supports are needed. The peg's key face is a 45° slope, and the marker pocket
  has 45° walls. Use 0.15–0.2 mm layers and at least 4 perimeters.
- PLA or PETG. Use a matte colour that contrasts with the specimens.

## 4. Assemble

1. Push each post into the socket with the same number. The number is engraved on the plate, outside
   each socket. The socket has one sloped wall that matches the peg, so a post fits only one way, with
   its marker face pointing outward. Glue is optional.
2. Print `markers_print.pdf` at 100 % ("Actual size"). Check that the scale bar measures 100 mm.
   Use matte paper.
3. Cut on the grey lines. Each marker is 16 mm, a 12 mm black square with a 2 mm white margin. Stick
   each marker flat into the pocket of the post with the same ID, using a glue stick or thin
   double-sided tape. **The "▲ top" edge goes to the high edge of the face, towards the centre.**
4. Put the cap on the platter. In the ODM module, choose `marker_layout.txt` as "Marker layout".

The skirt stops the cap from shifting. Only friction stops it from rotating, but the specimen and the
markers both sit on the cap, so rotation of the cap on the platter does not affect scaling. If it
bothers you, put a few small pieces of double-sided tape under the plate.
