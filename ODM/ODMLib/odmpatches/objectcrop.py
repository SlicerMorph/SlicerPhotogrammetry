#!/usr/bin/env python3
"""objectcrop.py: OpenMVS is given only the part of each undistorted photo that holds the object
(mounted at /code/opendm/objectcrop.py; no Slicer dependency, no ODM or OpenSfM import).

Why: OpenMVS keeps a depth map of the WHOLE frame for every photo (depth, normal, confidence, views: 24 bytes per
depth pixel on disk, twice while the geometric passes run, 28 in memory when the maps are merged), whatever the mask
says. A skull on a turntable fills 4-22% of the frame, so most of that is empty: 55 of the 57 GB a 576-photo session
left on disk were depth maps, and merging them held 71 GB (measured).

What: when the scene is written for OpenMVS, every photo that has a mask is cut to the rectangle around its mask
(plus a margin), its mask is cut the same way, and it gets a camera of its own whose principal point is moved by the
rectangle's corner. An undistorted photo is a pinhole image, so this is exact: no pixel is resampled, focal length
and pose stay as they are. Texturing still reads the whole undistorted photos.

Rectangles are per photo (the object's outline changes with every rotation; a rectangle per set would have to hold
the widest view). Two things are kept the same as without the cut:
  * the scale of the depth maps. OpenMVS halves a photo --resolution-level times but not below --min-resolution on
    its longer side. The cut photos are smaller, so --min-resolution is lowered to the value at which every photo is
    still reduced exactly as many times as its whole photo would have been (min_resolution in the record), and cut
    photos are widened where that is needed for such a value to exist (plan()).
  * the pixel grid. Corners and sizes are multiples of 16, so the reduced images of a cut photo are the same pixels
    as the matching part of the whole photo's.
Photos without a mask, with an empty mask, or whose rectangle is 90% of the frame or more are passed whole.

Measured (2026-12-24, 32 threads, one GPU, 120 GB limit, --optimize-disk-space; whole photos -> cut photos):
  mountain beaver 320 photos   rectangles 10% of the frames   working folder 57 -> 6 GB    memory 40 -> 31 GB   22 -> 13 min
  mountain beaver 576 photos   10%                            102 -> 12 GB                 71 -> 35 GB          39 -> 23 min
  primate 360 photos           44%                            87 -> 39 GB                  68 -> 46 GB          45 -> 35 min
  primate 720 photos           44%                            (not run whole) -> 84 GB     -> 88 GB             -> 71 min
The models differ from the whole-photo models by no more than two whole-photo runs differ from each other (median
surface distance 0.005-0.009 mm); distance to microCT (two beavers) and tooth-row scores are unchanged. One thing does
change: OpenMVS picks each photo's neighbour photos partly by how much of the frame their common points cover, so with
cut photos it keeps more neighbours (8 instead of 6-7 on the beaver photos) and fuses 0.4-6% fewer points.

Environment:
  ODM_OBJECT_CROP=0            switch off (ODM's scene of whole photos)
  ODM_OBJECT_CROP_MARGIN=64    margin around the mask in photo pixels (the matching window at the coarsest scale
                               reaches about 40)
Set by the openmvs stage for the export step: ODM_OBJECT_CROP_LEVEL (resolution level of the depth maps),
ODM_OBJECT_CROP_MIN_RESOLUTION (the stage's --min-resolution), ODM_OBJECT_CROP_PROCESSES.
"""
import json, os, sys, time

ALIGN = 16
MIN_SIDE = 320            # a cut photo is never smaller than this on either side
WHOLE_SHARE = 0.90        # rectangles of this share of the frame or more are not worth a copy
RECORD = "objectcrop.json"
FOLDER = "crop"


def log(*a):
    print("[object crop]", *a, flush=True)


def enabled():
    return os.environ.get("ODM_OBJECT_CROP", "1").strip() != "0"


def margin():
    try:
        return max(0, int(os.environ.get("ODM_OBJECT_CROP_MARGIN", "64")))
    except ValueError:
        return 64


# ---------------------------------------------------------------- OpenMVS's own level rule
def used_level(long_side, level, min_resolution):
    """Level OpenMVS really uses for a photo (Image8U::computeMaxResolution): the asked one, unless the photo would
    then be smaller than min_resolution; then the deepest level that keeps it at least that large."""
    if level <= 0 or (long_side >> level) >= min_resolution:
        return max(0, level)
    l = 0
    while (long_side >> (l + 1)) >= min_resolution:
        l += 1
    return l


# ---------------------------------------------------------------- rectangles
def _span(lo, hi, full, want):
    """[start, length) inside [0, full) that holds [lo, hi), is at least `want` long and sits on the ALIGN grid."""
    length = max(hi - lo, want)
    length = min(full, -(-length // ALIGN) * ALIGN)
    start = lo - (length - (hi - lo)) // 2
    start = max(0, min(start, full - length))
    start = (start // ALIGN) * ALIGN
    if start + length < hi:                       # rounding the start down uncovered the far end
        length = min(full - start, -(-(hi - start) // ALIGN) * ALIGN)
    return int(start), int(length)


def plan(photos, level, min_resolution, pad=None):
    """photos: {id: {'size': (W, H), 'box': (x0, y0, x1, y1) of the mask or None}}.
    Returns ({id: (x0, y0, w, h) or None}, min_resolution to give OpenMVS).

    For every photo the level OpenMVS uses must be the one it would use for the whole photo. With L the longer side
    of the whole photo, c that of the cut one and j = used_level(L): a photo that is reduced fewer times than asked
    (j < level) needs  (c >> j) >= m > (c >> (j + 1)),  any other needs  (c >> level) >= m.  m is taken from the
    largest photo of the first kind; smaller ones are widened until the left-hand condition holds."""
    pad = margin() if pad is None else pad
    rects = {}
    for k, p in photos.items():
        W, H = p["size"]
        if not p.get("box"):
            rects[k] = None
            continue
        x0, y0, x1, y1 = p["box"]
        x0, y0, x1, y1 = max(0, x0 - pad), max(0, y0 - pad), min(W, x1 + pad), min(H, y1 + pad)
        sx, w = _span(x0, x1, W, MIN_SIDE)
        sy, h = _span(y0, y1, H, MIN_SIDE)
        rects[k] = None if w * h >= WHOLE_SHARE * W * H else [sx, sy, w, h, x0, y0, x1, y1]

    def long_side(k):
        return max(rects[k][2:4]) if rects[k] else max(photos[k]["size"])

    limited = {k: used_level(max(p["size"]), level, min_resolution) for k, p in photos.items()}
    limited = {k: j for k, j in limited.items() if j < level}
    if limited:
        m = max((long_side(k) >> (j + 1)) + 1 for k, j in limited.items())
    else:
        m = max(1, min([min_resolution] + [long_side(k) >> level for k in photos]))
    for k, r in rects.items():
        if not r:
            continue
        need = m << (limited[k] if k in limited else level)
        if max(r[2:4]) < need:                    # widen the longer side, or the other if the frame is too short there
            W, H = photos[k]["size"]
            if (r[2] >= r[3] and W >= need) or H < need:
                r[0], r[2] = _span(r[4], r[6], W, need)
            else:
                r[1], r[3] = _span(r[5], r[7], H, need)
    out = {}
    for k, r in rects.items():
        W, H = photos[k]["size"]
        out[k] = None if not r or r[2] * r[3] >= WHOLE_SHARE * W * H else tuple(r[:4])
    # every photo must come out at its own level; if rounding broke that for one of them, cut nothing
    for k, p in photos.items():
        L = max(p["size"]); c = max(out[k][2:4]) if out[k] else L
        if used_level(c, level, m) != used_level(L, level, min_resolution):
            log("levels cannot be kept for %s (%d of %d pixels); photos are passed whole" % (k, c, L))
            return {k: None for k in photos}, min_resolution
    if not any(out.values()):
        return out, min_resolution
    return out, int(m)


# ---------------------------------------------------------------- files
def _box(args):
    key, mask_path, W, H = args
    import cv2
    m = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE) if mask_path and os.path.isfile(mask_path) else None
    if m is None or m.shape[:2] != (H, W):
        return key, None, 0
    import numpy as np
    rows = np.flatnonzero(m.any(axis=1)); cols = np.flatnonzero(m.any(axis=0))
    if not len(rows):
        return key, None, 0
    return key, (int(cols[0]), int(rows[0]), int(cols[-1]) + 1, int(rows[-1]) + 1), int(np.count_nonzero(m))


def _cut(args):
    image_path, mask_path, rect, image_out, mask_out, W, H = args
    import cv2
    x0, y0, w, h = rect
    im = cv2.imread(image_path, cv2.IMREAD_UNCHANGED)
    m = cv2.imread(mask_path, cv2.IMREAD_UNCHANGED)
    if im is None or m is None or im.shape[:2] != (H, W) or m.shape[:2] != (H, W):
        return False
    return bool(cv2.imwrite(image_out, im[y0:y0 + h, x0:x0 + w]) and cv2.imwrite(mask_out, m[y0:y0 + h, x0:x0 + w]))


def prepare(shots, openmvs_dir, processes=None):
    """shots: {shot id: (undistorted image path, undistorted mask path or '', width, height)}.
    Cuts the photos and returns {shot id: (image path, mask path, (x0, y0, w, h))} for those that were cut.
    Writes the record (RECORD) either way, so the openmvs stage knows what OpenMVS is given."""
    import multiprocessing
    Pool = multiprocessing.get_context("fork").Pool
    t0 = time.time()
    level = int(os.environ.get("ODM_OBJECT_CROP_LEVEL", "1"))
    min_resolution = int(os.environ.get("ODM_OBJECT_CROP_MIN_RESOLUTION", "640"))
    processes = max(1, int(processes or os.environ.get("ODM_OBJECT_CROP_PROCESSES", "8")))
    keys = sorted(shots)
    with Pool(processes) as pool:
        boxes = pool.map(_box, [(k, shots[k][1], int(shots[k][2]), int(shots[k][3])) for k in keys], chunksize=4)
        photos = {k: {"size": (int(shots[k][2]), int(shots[k][3])), "box": box} for k, box, _n in boxes}
        counts = {k: n for k, _box_, n in boxes}
        rects, m = plan(photos, level, min_resolution)
        images = os.path.join(openmvs_dir, FOLDER, "images"); masks = os.path.join(openmvs_dir, FOLDER, "masks")
        os.makedirs(images, exist_ok=True); os.makedirs(masks, exist_ok=True)
        jobs, names = [], {}
        for i, k in enumerate(keys):
            if rects[k]:
                stem = "%05d" % i
                ext = os.path.splitext(shots[k][0])[1].lower() or ".tif"
                names[k] = (os.path.join(images, stem + ext), os.path.join(masks, stem + ".png"))
                jobs.append((shots[k][0], shots[k][1], rects[k]) + names[k] + photos[k]["size"])
        done = pool.map(_cut, jobs, chunksize=2) if jobs else []
    if not all(done):
        log("%d photo(s) could not be cut; photos are passed whole" % (len(done) - sum(done)))
        rects = {k: None for k in keys}; m = min_resolution; names = {}
    full = sum(p["size"][0] * p["size"][1] for p in photos.values())
    kept = sum((rects[k][2] * rects[k][3]) if rects[k] else photos[k]["size"][0] * photos[k]["size"][1] for k in keys)
    record = {
        "level": level, "min_resolution_asked": min_resolution, "min_resolution": m, "margin": margin(),
        "photos": len(keys), "cut": sum(1 for k in keys if rects[k]), "pixels_whole": full, "pixels_given": kept,
        "mask_pixels": sum(counts.values()), "masks_dir": masks if names else "",
        "sizes": {k: (list(rects[k][2:4]) if rects[k] else list(photos[k]["size"])) for k in keys},
        "rects": {k: list(rects[k]) for k in keys if rects[k]},
    }
    with open(os.path.join(openmvs_dir, RECORD), "w") as f:
        json.dump(record, f)
    log("%d of %d photos cut to the rectangle around their mask: %.3g -> %.3g pixels (%.0f%% of the frames), "
        "--min-resolution %d -> %d, %.0f s" % (record["cut"], len(keys), full, kept, 100.0 * kept / max(1, full),
                                               min_resolution, m, time.time() - t0))
    return {k: names[k] + (rects[k],) for k in names}


# ---------------------------------------------------------------- the openmvs stage's side
def before_export(level, min_resolution, processes):
    """Tell the export step (a separate process) how the depth maps will be made."""
    os.environ["ODM_OBJECT_CROP_LEVEL"] = str(int(level))
    os.environ["ODM_OBJECT_CROP_MIN_RESOLUTION"] = str(int(min_resolution))
    os.environ["ODM_OBJECT_CROP_PROCESSES"] = str(int(processes))


def record(openmvs_dir):
    """What the export step wrote, or None (switched off, nothing cut, or the scene is an older one)."""
    try:
        with open(os.path.join(openmvs_dir, RECORD)) as f:
            r = json.load(f)
        return r if r.get("cut") else None
    except (IOError, ValueError):
        return None


def scene_usable(openmvs_dir):
    """False when the scene file on disk points at cut photos that are no longer there (deleted with the depth maps
    by --optimize-disk-space in a run that did not finish the stage); the scene is then written again."""
    rec = record(openmvs_dir)
    return not rec or not rec.get("masks_dir") or os.path.isdir(rec["masks_dir"])


def min_resolution(rec, asked):
    return int(rec["min_resolution"]) if rec else asked


class _Size(object):
    def __init__(self, width, height):
        self.width, self.height = int(width), int(height)


def sizes(rec, photos):
    """Stand-ins for ODM's photo list with the sizes OpenMVS is given (for the memory rules)."""
    return [_Size(w, h) for w, h in rec["sizes"].values()] if rec else photos


def masks_dir(rec, whole):
    return rec["masks_dir"] if rec and rec.get("masks_dir") else whole


def clean(openmvs_dir):
    import shutil
    shutil.rmtree(os.path.join(openmvs_dir, FOLDER), ignore_errors=True)


if __name__ == "__main__":
    # python3 objectcrop.py plan <masks folder> <level> <min resolution>   -> what would be cut (no files written)
    if len(sys.argv) >= 5 and sys.argv[1] == "plan":
        import cv2
        d = sys.argv[2]; ph = {}
        for fn in sorted(os.listdir(d)):
            mm = cv2.imread(os.path.join(d, fn), cv2.IMREAD_GRAYSCALE)
            if mm is None:
                continue
            k, box, n = _box((fn, os.path.join(d, fn), mm.shape[1], mm.shape[0]))
            ph[k] = {"size": (mm.shape[1], mm.shape[0]), "box": box}
        r, m = plan(ph, int(sys.argv[3]), int(sys.argv[4]))
        full = sum(p["size"][0] * p["size"][1] for p in ph.values())
        kept = sum(r[k][2] * r[k][3] if r[k] else ph[k]["size"][0] * ph[k]["size"][1] for k in ph)
        print(json.dumps({"photos": len(ph), "cut": sum(1 for v in r.values() if v), "share": kept / max(1, full), "min_resolution": m}))
