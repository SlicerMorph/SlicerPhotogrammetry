# Automatic GCPs from the marker ring: design for implementation

For the agent that will implement this in SlicerPhotogrammetry. Written 2026-12-24 against the working tree of
branch `new_masking` (HEAD `8eb1b7a` plus uncommitted edits in `ODM/`). Paths are relative to
`/home/maga/SlicerPhotogrammetry` unless absolute.

Statements marked **[measured]** were tested on the empty-plate photos. **[proposed]** values are starting points
that still need data.

## 1. Goal

The user puts any sticks in any holes of the ring, photographs, and runs ImageMasking. Without typing anything:

1. ImageMasking finds the ring and works out which stick is in which hole and which way it faces.
2. It says, per set, whether that set can scale the model, and if not, why.
3. The ODM module writes `gcp_list.txt` for the chosen set from **design** coordinates.
4. After the run, the finished cameras are checked against the ring: scale, height and handedness.

Decisions already made by Murat; do not reopen them:

- One set supplies the scale, normally T6. T7 looks along the plate, sees no flat marker, and does not need to.
- The sticks go into the GCP file. Flat markers alone are coplanar: they cannot reveal a vertical stretch, nor a
  mirrored model (seen on UWBM_82710).
- Markers stay visible in the masked photos and are left out of the masks.
- The UI must explain itself. If a control needs instruction text, change the control.

## 2. The target

Files: `MarkerTarget/ring/slots.json` (geometry) and `make_marker_ring.py` (generator).

- 16 flat markers, IDs 0-15, 12 mm, radius 90 mm, z = 0. Permanent.
- 12 rim holes at radius 104.5 mm, spaced unevenly on purpose (30 degrees, shifted by up to 2).
- 5 double-sided sticks: front IDs 20-24, back IDs 50-54, marker centres at 10, 20, 30, 40, 50 mm. The ID gives the height.
- Dictionary `DICT_4X4_100`. The default `DICT_4X4_50` cannot see the back IDs. IDs 0-49 are the same in both.
- The final print is light blue on black, i.e. **inverted** markers. The orange/blue test print is not inverted.

Two errors in the design files:

1. **`slots.json` has front and back swapped.** In `stick_to_world`, the matrix `L2H` has determinant -1, so it
   mirrors the stick. A normally seated stick has its front ID on the **-v** side of the hole axis, not +v. Used as
   written, every stick marker is 2 mm off. Fix: third column of `L2H` = `(0, -1, 0)`, and swap the signs in the
   `stick_marker_centre` text. Only the preview and `slots.json` are affected; the printed parts are correct.
2. **The tang is not a key.** It is a plain rectangle set 0.5 mm off the axis, so a stick also fits turned by
   180 degrees. It then sits 1.0 mm further out, with front and back exchanged. Both cases must be handled.
   `tang_offset` (0.5) is missing from `slots.json`; add it.

The original generator is on Murat's Mac, so tell him about both fixes.

## 3. Prototype to start from

`ODM/ODMLib/markerring.py` (untracked, no Slicer dependency): `Ring`, `detect`, `locate`, `identify`. On the 72
photos in `MarkerTarget/EMPTY_PLATE/s1_T6` it finds all 5 sticks **[measured]**:

| Stick | Hole | Facing | Distance from design, front / back (mm) | Photos, front / back |
|---|---|---|---|---|
| 20/50 | O9 | normal | 0.30 / 0.76 | 17 / 5 |
| 21/51 | O10 | normal | 0.45 / 0.33 | 12 / 10 |
| 22/52 | O7 | normal | 0.59 / 0.42 | 11 / 10 |
| 23/53 | O4 | **turned** | 0.36 / 0.33 | 7 / 7 |
| 24/54 | O1 | normal | 0.80 / 0.84 | 5 / 3 |

The next hole is always at least 44 mm away, so the hole is never ambiguous.

How it works, and what must be kept:

- **Ring first.** A RANSAC homography from the design to the photo keeps only markers that fit the ring. This also
  rejects another target with the same IDs (the paper ring uses 0-9) and false detections.
- **Square pixels.** The camera is calibrated from the flat markers with fx = fy and a fixed principal point, from
  several starting focal lengths. With fx and fy free, heights came out 1.7 times too large **[measured]**.
- **Corners from lines fitted to the edges.** On the flat markers the median residual fell from 2.3 to 0.5 px
  compared with `CORNER_REFINE_SUBPIX` **[measured]**.
- **Facing from the marker's normal**, not from position: the two facings are only about 2 mm apart.
- **Design coordinates out.** The measured position only chooses the hole and facing. Never write it to the GCP
  file: that would hide the errors the GCPs are there to catch.

### Changes needed before it is used

1. **Move it** to `ImageMasking/ImageMaskingLib/markerring.py`. ODM imports it from there for sets masked by other
   modules. Do not keep two copies.
2. **Take an image array, not a path.** `cv2.imread` applies EXIF rotation; ImageMasking's `Image.open` does not. On
   a rotated photo the marker positions would not match the mask or the masked JPG. Use the same array as the mask.
3. **Cheaper detection.** One pass on one colour channel at half size, corners refined at full size (section 4).
4. **One bad stick must not stop the set.** `identify` now raises `RingError` when a stick is off. Leave that stick
   out and report it. Fail only when the ring itself does not fit (section 5).
5. **Return numbers, not only text**, so the UI and the later check can use them.

## 4. Detection

Cost and yield on 36 T6 photos, one thread each **[measured]**. Reference = everything the prototype found.

| Setting | s/photo | Flat markers | Stick markers |
|---|---|---|---|
| Current module: grayscale, OpenCV defaults (inverted search on, `DICT_4X4_100`) | 0.36 | 357/778 | 0/45 |
| Prototype: red + gray, two blurs, full size | 2.38 | 777/778 | 45/45 |
| **Red, half size, window 3-53 step 10** | **0.16** | 771/778 | 43/45 |

Use the last setting, plus `detectInvertedMarker = True` and `minMarkerPerimeterRate = 0.01`.

**Choose the channel per set; do not hard-code red.** On 8 evenly spaced photos, count the target's markers in R, G, B
and gray, and use the best for the whole set. Red wins clearly for orange/blue (177 against 142 in gray). For black
with light blue the channels are about equal (799/737/759/775), but that was measured on *recoloured* photos, not a
real print. Record the chosen channel in `markers.json`.

Skip the refinement of quads that are not on the target.

## 5. Per-set validation (in ImageMasking)

| Check | Rule | If it fails |
|---|---|---|
| Ring recognised | at least 3 flat markers fit in at least 3 photos | `none` |
| Flat coverage **[proposed]** | at least 6 flat markers seen in 3+ photos, spanning at least 180 degrees | `none` |
| Calibration | refined reprojection error; the prototype gave 2.1 px RMS on good photos | record; no threshold yet |
| Stick position | within 2.0 mm of a seat, normal within 30 degrees | leave the stick out, warn |
| Two sides of a stick | same hole, same facing | leave the stick out, warn |
| One stick per hole | - | leave both out, warn |
| Stick photos | at least 3 consistent photos per face | leave the face out |
| Wrong design **[proposed]** | more than half of the sticks fail the position check | `none`: "does not match the ring design" |
| Height control **[proposed]** | at least 2 sticks whose heights differ by at least 20 mm | `flat_only` |

Status of a set:

- `ready`: flat markers and height control.
- `flat_only`: scale is possible, but height and handedness are not checked. Allowed, with a warning.
- `none`: cannot give scale. This is **normal for T7** and must not look like an error.

Messages say what to do, e.g. "Stick 23 is 9.9 mm from the nearest hole position: push it in fully".

## 6. Wiring into ImageMasking

### Order of work

Today `run_set` detects markers inside `write()`, one photo at a time, after SAM 2. The sticks can only be identified
from the whole set, so make markers a step of their own **before** propagation:

```
worker.main
  for each set:  markers = markerstep.run(set)     # CPU, thread pool; before SAM 2 is loaded
                 write markers.json; emit(type="markers", set, status, summary, warnings)
  load SAM 2
  for each set:  run_set(..., markers)             # write() looks up this photo's markers
```

Problems with the ring then show within seconds, not after the masking. At 0.16 s per photo, a 180-photo set needs
about 30 CPU-seconds before refinement, i.e. a few seconds on 8 threads.

### Edits

| Where | Change |
|---|---|
| `ImageMaskingLib/markerring.py` | moved prototype with the changes of section 3 |
| `Resources/MarkerTargets/turntable_ring.json` | corrected `slots.json`; add it to `CMakeLists.txt` with the new script |
| `engine.MarkerMasker` | same detector settings and channel choice for **all** dictionaries; keep the interface used by the preview |
| `engine.run_set` / `write()` | take marker quads from the step above instead of detecting; no second detection |
| `worker.py` | the marker step, its events, and a job option `markers_only` |
| `ImageMasking.py`, `arucoCombo` | first entry and default "Turntable ring"; the plain dictionaries stay below it for other targets |
| `ImageMasking.py`, set list | the result per set, e.g. "Ring found, 5 sticks", "Ring found, no usable sticks", "No scale markers" |
| `detectWorkMarkers` (preview) | must use the same detector, or the preview will differ from the result |

### What is cut out of the mask

- Cut out only markers **detected in that photo** and accepted as part of the target. Do not cut out projected marker
  positions: a stick behind the specimen is hidden, and the cut would go through the specimen.
- With `DICT_4X4_100` and inverted search, false detections do occur (ID 92 in 10 photos, ID 62 in 7, with the
  heavier prototype search **[measured]**). Cutting them out would remove specimen, so for the ring use accepted
  markers only. Keep the present handling of undecoded candidates for the plain dictionaries, and for the ring only
  where a candidate matches a flat marker's projected position.
- **Stick shafts are not covered.** A near-side stick can cross in front of the specimen. Look at this on the first
  specimen before adding anything. If it matters: the specimen stands inside the ring, so sticks nearer to the camera
  than the ring's centre are always in front, and their projected outline can be cut out safely.

### Do not force everything to be masked again

`ENGINE_VERSION` is part of `set_signature`; raising it re-runs SAM 2 on every finished set. Leave it, and give markers
their own signature: detector version, photo names with size and time, SHA-1 of the target file, dictionary. If only
that signature is out of date, run the marker step alone and rewrite `markers.json`; masks stay as they are.

### `markers.json`, version 2

`images` keeps its present form, so the current `scale.saved_detections` can still read the file.

```json
{
 "version": 2,
 "dictionary": "DICT_4X4_100",
 "signature": "...",
 "channel": "red",
 "images": {"photo.jpg": {"0": [[x, y], [x, y], [x, y], [x, y]]}},
 "target": {
  "name": "turntable_ring", "sha1": "...", "status": "ready",
  "layout": {"0": [0.0, 90.0, 0.0], "20": [-26.25, -101.15, 10.0]},
  "sticks": [{"id": 20, "hole": "O9", "turned": false, "error_mm": 0.30, "photos": 17}],
  "warnings": [], "reason": null,
  "calibration": {"focal_px": 11148, "rms_px": 2.1}
 }
}
```

For the ring, `images` holds accepted observations only, and `layout` holds design coordinates (mm). `target` is absent
for plain dictionaries.

## 7. Wiring into the ODM module

`gcp_list.txt` is still written here, because the set that gives the scale is chosen here.

| Where | Change |
|---|---|
| `scale.py` | `saved_target(folder)` returns the `target` block or None |
| `prepareScaleGCP` | layout = the saved target's layout if there is one, else the layout file as now. The rest (`gcp_observations`, `summary`, `write_gcp`) stays |
| `updateScaleControls` | hide "Marker layout" when the set has its own layout |
| `refreshScaleSets` | show the status: "s1_T6 - ring, 5 sticks", "s1_T7 - no scale markers". Preselect the `ready` set with the most observations; the user can change it |
| fallback for other masking modules | run `ImageMaskingLib.markerring` on the photos; if there is no ring, use the present dictionary choice |

Keep the true-scale header in `write_gcp` (`WGS84 UTM 31N`, easting 679754). It fixes the 0.34 % scale error.

### GCP weights: test before choosing

OpenSfM's defaults, read from the installed image, are `gcp_horizontal_sd 0.01` and `gcp_vertical_sd 0.1`. ODM reads our
mm as metres, so these act as 0.01 mm and 0.1 mm. That is the wrong way round for the sticks: they are there for
height, and their position along the rim is their least accurate direction (up to 0.8 mm, against 0.24 mm in height)
**[measured]**. The influence is limited by `gcp_global_weight 0.01`, so the effect is unknown.

On one specimen on this ring, with everything else equal, compare: (A) flat markers only; (B) all markers, default
weights; (C) all markers, `gcp_horizontal_sd` and `gcp_vertical_sd` both 0.3. The `ODM_EXTRA_OSFM_CONFIG` patch can set
them. Judge by section 8 with one stick left out of the GCP file at a time, not by the residuals of the GCPs
themselves. Until then use B.

## 8. Check after reconstruction

This is the check that catches a stretched or mirrored model. It needs no change on the server: the downloaded
`cameras.json` and `odm_report/shots.geojson` contain lens and poses. First confirm the rotation and translation
conventions by reprojecting a known marker.

1. Triangulate every marker of the scale set from the final cameras, using the observations in `markers.json`.
2. Fit the design layout with a similarity transform (rotation, translation, scale) on the **flat** markers only.
3. Report, with **[proposed]** limits:

| Quantity | Meaning | Good | Fail |
|---|---|---|---|
| Scale - 1 | size error | below 0.2 % | above 0.5 % |
| Stick height error against height (slope) | vertical stretch | below 1 % | above 2 % |
| Sticks on the correct side of the plate | handedness | all | any on the wrong side |
| Largest stick residual | stick moved, wrong seat | below 1.5 mm | above 3 mm |

Between the two limits: warn. Coplanar points fit a mirrored model equally well, so handedness must be read from the
sticks after the flat-marker fit. A mirrored model puts the 50 mm marker about 100 mm from its place, so this verdict
is clear. It is independent of `mirrorguard.py` and does not replace it.

Write the result to the task record (`writeTaskRecord`) and show one line in the log, e.g. "Scale check passed: size
+0.03 %, height +0.2 %, 5 sticks". On failure, show a message box, keep the files, and do not rescale silently.

Markers used as GCPs are not independent evidence. The section 7 experiment must leave sticks out.

## 9. Tests

Run these outside Murat's Slicer session: plain Python or a separate Slicer instance.

1. **Empty plate, T6:** all 5 sticks in the holes and facings of section 3; status `ready`; all 16 flat markers.
2. **Empty plate, T7:** status `none`, no error shown.
3. **Paper ring in the picture:** the empty-plate photos already contain it, with the same IDs 0-9. None of its markers
   may appear in `images`.
4. **Refusals:** swapped stick IDs, one wrong ID, no flat markers, two sticks assigned to one hole. The prototype was
   run on the first three and refused each; the last is untested.
5. **Fewer photos:** with every 2nd photo the prototype loses faces 24 and 50 but assigns the rest correctly; with every
   4th it keeps three faces, all correct. Missing is acceptable; wrong is not.
6. **EXIF rotation:** a photo with an orientation tag gives corners that match the mask.
7. **Regression, paper ring:** `TRIAL1/s1_T6` with the plain dictionary finds at least as many markers as now, and
   the masks do not change outside marker areas.
8. **Finished sets:** opening an already masked folder does not trigger SAM 2 again.
9. **Inverted print:** a real black/light-blue part, before the full ring is relied on.
10. **Post-run check:** a synthetic mirrored model, and one stretched by 3 % in height, must both fail.

## 10. Order of implementation

1. Correct the target file, move `markerring.py`, make the section 3 changes. Tests 1-6.
2. Marker step in the worker, `markers.json` v2, UI. Tests 7-8.
3. ODM scale panel. After this, automatic GCPs work end to end.
4. Post-run check. Test 10.
5. With the first specimen on the ring: GCP weights, stick shafts in masks, and all **[proposed]** limits.

Not known yet: whether the sticks improve a real model, how well the final colours are read, and how much a specimen
hides the sticks. The 50 mm stick has the least margin (3 to 5 photos per face without a specimen).

Before editing, check `git status` and file times: another session has uncommitted work in `ODM/ODM.py`,
`ODM/ODMLib/scale.py`, `ODM/CMakeLists.txt` and `docs/ODM.md`.
