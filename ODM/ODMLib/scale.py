"""Scale from ArUco markers of one image set (no Slicer dependency).

A model is scaled by the markers of a single set (one acquisition): the markers
must stay fixed relative to the specimen in every photo that is used, which is
not the case across sets when the specimen is turned over on a turntable or
moved between poses. The markers of the chosen set become ODM ground control
points (GCPs); those of all other sets are ignored.

Marker positions come from ImageMasking (markers.json, saved per set while
masking, from the original photos) or, for folders from other masking modules,
are detected here on the masked images.

With a known target (the turntable ring), markers.json also holds the target's
layout in design coordinates and what the set can be used for ('target'), so
nothing has to be typed or chosen. The code that reads such a target lives in
ImageMasking (ImageMaskingLib/markerring.py); it is used from there, not copied.
"""

import json
import os
import time

PHOTO_EXTENSIONS = (".jpg", ".jpeg", ".png", ".tif", ".tiff")
MARKERS_FILE = "markers.json"  # written by ImageMasking in each set folder
GCP_FILE = "gcp_list.txt"
DEFAULT_DICTIONARY = "DICT_4X4_50"
# Folders that never hold photos to reconstruct: ImageMasking's state (_imagemasking),
# hidden folders, and downloaded results (WebODM_<task>).
SKIP_PREFIXES = (".", "_", "WebODM_")


def is_mask(filename):
    return os.path.splitext(filename)[0].lower().endswith("_mask")


def is_photo(filename):
    return filename.lower().endswith(PHOTO_EXTENSIONS) and not is_mask(filename)


def skipped(dirname):
    return dirname.startswith(SKIP_PREFIXES)


def upload_files(input_folder, limit_seconds=None):
    """(photos, masks) under input_folder, leaving out skipped folders. With `limit_seconds`,
    raises TimeoutError when the folder is too large to be searched in that time."""
    photos, masks = [], []
    start = time.monotonic()
    for root, dirs, files in os.walk(input_folder):
        if limit_seconds is not None and time.monotonic() - start > limit_seconds:
            raise TimeoutError("this folder is very large; choose the folder with the masked images")
        dirs[:] = sorted(d for d in dirs if not skipped(d))
        for fn in sorted(files):
            if not fn.lower().endswith(PHOTO_EXTENSIONS):
                continue
            (masks if is_mask(fn) else photos).append(os.path.join(root, fn))
    return photos, masks


def photos_in(folder):
    return sorted(f for f in os.listdir(folder) if is_photo(f) and os.path.isfile(os.path.join(folder, f)))


def find_sets(input_folder):
    """{set name: folder}: sub-folders holding photos; the folder itself if none does."""
    sets = {}
    if not input_folder or not os.path.isdir(input_folder):
        return sets
    for name in sorted(os.listdir(input_folder)):
        p = os.path.join(input_folder, name)
        if os.path.isdir(p) and not skipped(name) and photos_in(p):
            sets[name] = p
    if not sets and photos_in(input_folder):
        sets[os.path.basename(os.path.normpath(input_folder))] = input_folder
    return sets


def read_layout(path):
    """{marker id: (x, y, z)} from a file with one 'id x y z' line per marker."""
    layout = {}
    with open(path) as f:
        for n, line in enumerate(f, 1):
            line = line.split("#", 1)[0].replace(",", " ").strip()
            if not line:
                continue
            parts = line.split()
            try:
                layout[int(parts[0])] = tuple(float(v) for v in parts[1:4])
                if len(parts) < 4:
                    raise ValueError
            except ValueError:
                raise ValueError(f"{os.path.basename(path)}, line {n}: expected 'id x y z', got '{line}'")
    if not layout:
        raise ValueError(f"{os.path.basename(path)} lists no markers")
    return layout


def saved_detections(set_folder):
    """{photo: {id: 4x2 corners}} from ImageMasking's markers.json, or None if there is none."""
    p = os.path.join(set_folder, MARKERS_FILE)
    if not os.path.isfile(p):
        return None
    with open(p) as f:
        data = json.load(f)
    return {fn: {int(i): c for i, c in ids.items()} for fn, ids in data.get("images", {}).items()}


def saved_markers(set_folder):
    """The whole markers.json of a set, or None."""
    p = os.path.join(set_folder, MARKERS_FILE)
    if not os.path.isfile(p):
        return None
    try:
        with open(p) as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def saved_target(set_folder):
    """The 'target' block of a set's markers.json (a known target such as the turntable ring
    was read while masking), or None."""
    data = saved_markers(set_folder)
    return (data or {}).get("target") or None


def target_layout(target):
    """{marker id: (x, y, z)} in design coordinates (mm); empty if the set cannot give scale."""
    return {int(i): tuple(float(v) for v in p) for i, p in (target.get("layout") or {}).items()}


def target_sticks(target):
    """How many sticks of the target were identified in the set."""
    return len({s.get("stick", s["id"]) for s in target.get("sticks", [])})


def scale_set(targets):
    """The ONE set that gives the scale, of {set name: target block or None}, or None: the first
    by name that is ready, else the first that gives scale without a height check. The same rule
    as ImageMasking's markerring.scale_set, which writes gcp_coord.txt for that set."""
    for status in ("ready", "flat_only"):
        for name in sorted(targets):
            target = targets[name] or {}
            if target.get("status") == status and target.get("layout"):
                return name
    return None


def target_text(target):
    """What a set's target can do, for a set list."""
    if target.get("status") == "none":
        return "no scale markers"
    n = target_sticks(target)
    if n == 0:
        return "ring, no usable sticks"
    text = f"ring, {n} stick{'s' if n != 1 else ''}"
    return text if target.get("status") == "ready" else text + " (too few to check height)"


def markerring():
    """ImageMasking's markerring module, or None if it cannot be loaded. In an installed
    extension both modules' libraries sit side by side; in a source tree ImageMasking/ is next
    to ODM/."""
    import importlib
    import sys
    here = os.path.dirname(os.path.abspath(__file__))
    for extra in (None, os.path.dirname(here), os.path.join(os.path.dirname(os.path.dirname(here)), "ImageMasking")):
        if extra and extra not in sys.path and os.path.isdir(os.path.join(extra, "ImageMaskingLib")):
            sys.path.append(extra)
        try:
            return importlib.import_module("ImageMaskingLib.markerring")
        except ImportError:
            continue
    return None


def known_targets(module):
    """[target file] of the targets ImageMasking knows (Resources/MarkerTargets/*.json)."""
    folder = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(module.__file__))), "Resources", "MarkerTargets")
    if not os.path.isdir(folder):
        return []
    return [os.path.join(folder, f) for f in sorted(os.listdir(folder)) if f.lower().endswith(".json")]


def find_target(set_folder, progress=None, should_stop=None, workers=8):
    """Look for a known target in a set that was not masked with ImageMasking.

    Returns the markers of the set (as in markers.json, saved there as well) when a target is
    found that can give scale; False when none is; None when stopped or when the photos cannot
    be searched (OpenCV with ArUco support missing)."""
    module = markerring()
    if module is None:
        return False
    try:
        import cv2
        cv2.aruco.ArucoDetector  # noqa: B018
    except (ImportError, AttributeError):
        return False
    files = photos_in(set_folder)
    for path in known_targets(module):
        result = module.scan_set(set_folder, files, None, module.Ring(path), workers=workers,
                                 progress=progress, should_stop=should_stop)
        if result is None:
            return None
        if result["target"]["status"] != "none":
            try:
                module.write_markers(os.path.join(set_folder, MARKERS_FILE), result)
            except OSError:
                pass
            return {k: v for k, v in result.items() if not k.startswith("_")}
    return False


def detect(set_folder, dictionary=DEFAULT_DICTIONARY, progress=None):
    """Detect markers on the photos of a set (for folders not masked by ImageMasking)."""
    import cv2
    import numpy as np
    ad = cv2.aruco
    params = ad.DetectorParameters()
    params.cornerRefinementMethod = ad.CORNER_REFINE_SUBPIX
    detector = ad.ArucoDetector(ad.getPredefinedDictionary(getattr(ad, dictionary)), params)
    files = photos_in(set_folder)
    found = {}
    for k, fn in enumerate(files):
        gray = cv2.imread(os.path.join(set_folder, fn), cv2.IMREAD_GRAYSCALE)
        if gray is not None:
            corners, ids, _ = detector.detectMarkers(gray)
            if ids is not None and len(ids):
                found[fn] = {int(i): c.reshape(4, 2).tolist() for c, i in zip(corners, np.asarray(ids).ravel())}
        if progress and progress(k + 1, len(files)) is False:
            return None
    return found


def centre(corners):
    """Marker centre as the intersection of its diagonals (exact under perspective)."""
    (x1, y1), (x2, y2), (x3, y3), (x4, y4) = [tuple(map(float, c)) for c in corners]
    # diagonals 1-3 and 2-4
    d = (x1 - x3) * (y2 - y4) - (y1 - y3) * (x2 - x4)
    if abs(d) < 1e-9:
        return sum(c[0] for c in corners) / 4.0, sum(c[1] for c in corners) / 4.0
    a, b = x1 * y3 - y1 * x3, x2 * y4 - y2 * x4
    return (a * (x2 - x4) - (x1 - x3) * b) / d, (a * (y2 - y4) - (y1 - y3) * b) / d


def gcp_observations(detections, layout):
    """[(x, y, z, px, py, photo, id)] for every detected marker listed in the layout."""
    rows = []
    for fn in sorted(detections):
        for mid, corners in sorted(detections[fn].items()):
            if mid in layout:
                px, py = centre(corners)
                rows.append((*layout[mid], px, py, fn, mid))
    return rows


def summary(rows, min_photos=3):
    """(usable marker ids, photos with markers, {id: photo count}). A marker is usable when
    it is seen in at least `min_photos` photos."""
    per = {}
    for *_, fn, mid in rows:
        per.setdefault(mid, set()).add(fn)
    counts = {mid: len(v) for mid, v in sorted(per.items())}
    usable = [mid for mid, c in counts.items() if c >= min_photos]
    return usable, len({r[5] for r in rows}), counts


# Where the marker layout is put on the map. ODM takes GCP coordinates as map coordinates and
# turns them back into distances on the ground, so the map projection's local scale ends up in
# the model: with 'EPSG:3857' around the origin, models came out 0.34% too small. In UTM zone
# 31N the scale is exactly 1 at this easting, and this close to the equator north is up.
_TRUE_SCALE_HEADER = "WGS84 UTM 31N"
_TRUE_SCALE_EASTING, _TRUE_SCALE_NORTHING = 679754.0, 10000.0


def write_gcp(path, rows):
    """ODM GCP file. Marker coordinates are given in the layout's units (normally mm); ODM
    reads them as metres on a map, so the model comes out in those units. The layout is moved
    (not scaled or turned) to the place described above; the model's origin is arbitrary anyway."""
    xs = [r[0] for r in rows]
    ys = [r[1] for r in rows]
    cx = round((min(xs) + max(xs)) / 2.0)
    cy = round((min(ys) + max(ys)) / 2.0)
    with open(path, "w") as f:
        f.write(_TRUE_SCALE_HEADER + "\n")
        for x, y, z, px, py, fn, mid in rows:
            f.write(f"{x - cx + _TRUE_SCALE_EASTING!r} {y - cy + _TRUE_SCALE_NORTHING!r} {z} "
                    f"{px:.2f} {py:.2f} {fn} {mid}\n")
    return path
