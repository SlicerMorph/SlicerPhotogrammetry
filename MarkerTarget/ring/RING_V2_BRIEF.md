# Marker ring, version 2: design brief

Design and make print files for a new marker target for a photogrammetry turntable. Start from the attached
`make_marker_ring.py` (not an older copy: this one has two geometry fixes). Keep it one parametric script.

## What it is for

A specimen sits in the middle of a turntable and turns; two fixed cameras photograph it. The markers turn with the
specimen and give the 3D model its size. In version 1, sticks standing on the rim passed in front of the specimen.
Version 2 has no sticks: every marker is level with or **below** the surface the specimen stands on, so nothing can pass
in front of it.

Cameras: T6 looks down at about 35 degrees. T7 is almost level (about 3 degrees above the ring).

## Frame

Origin at the platter centre on the ring's TOP surface, z up, mm. Azimuth is counter-clockwise seen from above.

## Parts

**1. Riser.** Lifts everything so the hanging markers clear the turntable base and its cable plug.
- Bottom: grips the 198.0 mm platter like the version 1 ring does (same skirt and leaf springs).
- Top: a 198.0 mm disc, so the version 1 ring also fits on it. Matte black; the specimen stands on it.
- Height (`--lift`): 35 mm. Stiff, level and centred to within 0.2 mm; no wobble.

**2. Ring.** As version 1 (3 mm plate, 68 mm opening radius, same grip), without rim holes and sticks.
- The 16 flat markers stay exactly as they are: IDs 0-15, 12 mm, radius 90 mm, z = 0.
- New: a 12-sided skirt hanging from the rim, with flat faces centred at azimuth 15, 45, 75 ... 345 degrees, about
  108 mm from the axis. It must not touch the riser.
- The plate must not stick out past the faces by more than 1 mm, or it hides the markers from T6.

**3. Twelve marker panels**, one per skirt face, facing straight outward. Each has two 10 mm markers:

| Marker | IDs, counter-clockwise from the 15 degree face | Centre height | Sideways |
|---|---|---|---|
| upper | 30-41 | z = -12 | 12 mm clockwise of the face centre |
| lower | 70-81 | z = -24 | 12 mm counter-clockwise of it |

- Suggested: print the panels flat, markers on the bed, and fix them into pockets in the skirt. Number each panel and
  its pocket, and shape them so a panel cannot go in upside down.
- The lowest edge must stay above z = -33 (5 mm above the platter).

**4. Raised platform for small specimens** (removable). In close-ups T6 sees only the far and side parts of the main
ring, so this platform brings markers next to the specimen, at two heights, without anything standing in front of it.
- Stands in the ring's opening on the platter (or on the riser; both are at z = -3). Top surface at z = +25
  (`--platform-height`; keep it adjustable from 20 to 30).
- 12-sided block, side faces 45 mm from the axis, centred at azimuth 0, 30, 60 ... 330 degrees. Below the ring's
  surface it widens to a foot that fits the 68 mm opening with no more than 0.15 mm of play.
- A key lets it go in only one way round. Stiff, level, no wobble: the specimen stands on it.
- Top: 10 flat markers, 7 mm, IDs 82-91, at radius 39.5 mm, evenly spaced from azimuth 0. The middle (33 mm radius) is
  free for the specimen, matte black.
- Sides: 12 markers, 8 mm, IDs 55-66, one per face, facing outward, centre 8 mm below the top (z = +17). The top must
  not stick out past the faces.
- When used with this platform, the main ring must stay in place: its markers, 25 mm lower, are part of the check.

## Markers

- `DICT_4X4_100`. Clear margin around every marker of at least one cell (1/6 of its size).
- Flat markers: top edge points away from the centre. Hanging and side markers: top edge points up (+z).
- Markers must read correctly from outside, **not mirrored**. For a hanging or side marker at azimuth a, seen from outside, up is
  (0, 0, 1) and right is (-sin a, cos a, 0).
- Matte filament, strong contrast. A neutral body (black, with white or light markers) is preferred: the orange test
  print seems to tint the underside of the bone. Light on black is what the script calls `--inverted`.
- Final marker positions within 0.2 mm of the design.

## Deliver

1. STL files (body and inlay for each part), in print orientation, for a 256 mm bed.
2. `ring_v2.json` with the design positions, in the style of `slots.json`: name `turntable_ring_v2`, `dictionary`,
   `inverted`, and for **every** marker its `id`, `part`, `size`, `centre`, `normal` and `up`.
3. A preview image from 35 degrees and from 3 degrees elevation.

## Check before printing

- All meshes watertight; no parts intersect; nothing above z = 0 except the raised platform, and nothing above its top.
- Render the assembled STLs from 35 degrees at several azimuths and run OpenCV's ArUco detector: every ID must be read,
  at the position `ring_v2.json` gives. This catches mirrored or swapped markers.

## Measure first

- Platter diameter (198.0 mm is an estimate; use the version 1 fit result).
- Height of the turntable platter above its base, and how far the base and cable plug stick out.

## Print in this order

1. Riser: check fit and wobble.
2. Raised platform: check fit in the version 1 ring and wobble. It can be used there right away, without the riser.
3. One ring sector or one panel with its pocket: check fit and that a phone photo of the markers can be decoded.
4. Everything else.
