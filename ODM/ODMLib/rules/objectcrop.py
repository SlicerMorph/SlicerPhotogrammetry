#!/usr/bin/env python3
# Also built into the NodeODM image (SlicerMorph/photogrammetry-nodeodm).
# Licence to be decided before publication: used_level() restates a rule of OpenMVS (AGPL-3.0).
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

The frame is the undistorted photo AS IT WAS WRITTEN, not the camera's size: ODM may undistort at a smaller size
(its ground-sampling rule; 2026-12-25: 6000 x 4000 photos were written at 3000 x 2000, the masks no longer matched the
camera sizes, nothing was cut and nothing said so; the depth maps of whole photos then filled a 100 GB drive). Every
photo's size is read from its file, the rectangle and the principal point are in that frame, and whenever photos are
not cut the log says how many and why.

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
def image_size(path):
    """(width, height) of an image file as written; the header only where that is possible."""
    try:
        from PIL import Image
        Image.MAX_IMAGE_PIXELS = None
        with Image.open(path) as im:
            return int(im.size[0]), int(im.size[1])
    except Exception:
        try:
            import cv2
            im = cv2.imread(path, cv2.IMREAD_UNCHANGED)
            return (int(im.shape[1]), int(im.shape[0])) if im is not None else None
        except Exception:
            return None


def _box(args):
    """(key, size of the photo as written, box around its mask or None, mask pixels, why there is no box)."""
    key, image_path, mask_path = args
    size = image_size(image_path)
    if size is None:
        return key, None, None, 0, "photo not readable"
    if not mask_path or not os.path.isfile(mask_path):
        return key, size, None, 0, "no mask"
    import cv2
    m = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
    if m is None:
        return key, size, None, 0, "mask not readable"
    if (m.shape[1], m.shape[0]) != size:
        return key, size, None, 0, "mask of another size than its photo (%d x %d against %d x %d)" % (m.shape[1], m.shape[0], size[0], size[1])
    import numpy as np
    rows = np.flatnonzero(m.any(axis=1)); cols = np.flatnonzero(m.any(axis=0))
    if not len(rows):
        return key, size, None, 0, "empty mask"
    return key, size, (int(cols[0]), int(rows[0]), int(cols[-1]) + 1, int(rows[-1]) + 1), int(np.count_nonzero(m)), ""


def _cut(args):
    """Write the rectangle of a photo (and of its mask, when it has one), reduced to `out_size` when that is smaller
    (area averaging for the photo; a mask pixel is kept when most of what it covers was kept)."""
    image_path, mask_path, rect, image_out, mask_out, W, H = args[:7]
    out_size = args[7] if len(args) > 7 else None
    import cv2
    x0, y0, w, h = rect[:4]
    im = cv2.imread(image_path, cv2.IMREAD_UNCHANGED)
    if im is None or im.shape[:2] != (H, W):
        return False
    im = im[y0:y0 + h, x0:x0 + w]
    small = out_size and tuple(out_size) != (w, h)
    if small:
        im = cv2.resize(im, tuple(out_size), interpolation=cv2.INTER_AREA)
    if not cv2.imwrite(image_out, im):
        return False
    if not mask_path:
        return True
    m = cv2.imread(mask_path, cv2.IMREAD_UNCHANGED)
    if m is None or m.shape[:2] != (H, W):
        return False
    m = m[y0:y0 + h, x0:x0 + w]
    if small:
        top = int(m.max()) or 255
        m = cv2.resize(m, tuple(out_size), interpolation=cv2.INTER_AREA)
        m = ((m.astype("float32") * 2 >= top) * top).astype("uint8")
    return bool(cv2.imwrite(mask_out, m))


def _fit(keys, photos, rects, counts, level, min_resolution, openmvs_dir):
    """(scale for the cut photos, the plan it comes from or None). 1.0 unless the task was given a disk or memory
    budget (fitbudget.py) that it does not fit at full detail."""
    try:
        import importlib.util
        spec = importlib.util.spec_from_file_location("sp_fitbudget", os.path.join(os.path.dirname(os.path.abspath(__file__)), "fitbudget.py"))
        fb = importlib.util.module_from_spec(spec); spec.loader.exec_module(fb)
    except Exception:
        return 1.0, None
    disk_gb, memory_gb = fb.budgets()
    if disk_gb is None and memory_gb is None:
        return 1.0, None
    n = len(keys); whole = [photos[k]["size"][0] * photos[k]["size"][1] for k in keys]
    given = [(rects[k][2] * rects[k][3]) if rects[k] else photos[k]["size"][0] * photos[k]["size"][1] for k in keys]
    objects = sum(counts.values())
    project = os.path.abspath(os.path.join(openmvs_dir, "..", "..", ".."))
    stored = 0
    try:
        for fn in os.listdir(os.path.join(project, "images")):
            stored += os.path.getsize(os.path.join(project, "images", fn))
    except OSError:
        pass
    P = fb.plan(n, sum(whole) / 1e6 / n, max(whole) / 1e6, (objects / float(sum(whole))) if objects else None,
                sum(given) / 1e6 / n, (objects / float(sum(given))) if objects else None, level, disk_gb, memory_gb, stored / 2.0 ** 30,
                int(os.environ.get("ODM_OBJECT_CROP_MESH_SIZE", "3000000")), int(os.environ.get("ODM_OBJECT_CROP_PROCESSES", "8")))
    scale = float(P["scale"])
    if disk_gb is not None:                       # what is on disk already is known here; the plan only estimates it
        try:
            import subprocess
            used = int(subprocess.run(["du", "-sk", project], capture_output=True, text=True, timeout=900).stdout.split()[0]) / 2.0 ** 20
            # per unit of scale^2: the two sets of depth maps and the cut copies of the photos
            grows = (fb.DISK_BYTES_PER_DEPTH_PIXEL_MEASURED / 4.0 ** level + fb.DISK_BYTES_PER_CUT_PIXEL) * sum(given) / 2.0 ** 30
            room = fb.DISK_SHARE_MEASURED * disk_gb - used
            measured = 1.0 if grows <= room else max(fb.SCALE_FLOOR, int(((room / grows) ** 0.5 if room > 0 else 0.0) * 1000) / 1000.0)
            if abs(measured - scale) > 0.0005:
                P = fb.plan(n, sum(whole) / 1e6 / n, max(whole) / 1e6, (objects / float(sum(whole))) if objects else None,
                            sum(given) / 1e6 / n, (objects / float(sum(given))) if objects else None, level, disk_gb, memory_gb, stored / 2.0 ** 30,
                            int(os.environ.get("ODM_OBJECT_CROP_MESH_SIZE", "3000000")), int(os.environ.get("ODM_OBJECT_CROP_PROCESSES", "8")),
                            disk_scale=measured)
                P["why"].append("the working folder holds %.1f GB now and the depth maps add about %.0f GB at full size, so %.0f%% is what fits %.4g GB "
                                "(the estimate made before the task, without that measurement, was %.0f%%)"
                                % (used, grows, 100 * P["scale"], disk_gb, 100 * scale))
                if used + grows * fb.SCALE_FLOOR ** 2 > disk_gb:
                    P["cannot"].append("disk: %.1f GB are in the working folder already and the depth maps need about %.0f GB even at %.0f%%"
                                       % (used, grows * fb.SCALE_FLOOR ** 2, 100 * fb.SCALE_FLOOR))
                scale = float(P["scale"])
        except Exception:
            pass
    if scale < 1.0 and any(used_level(max(photos[k]["size"]), level, min_resolution) < level for k in keys):
        log("WARNING: the task does not fit its budget at full detail, but these photos are too small to be reduced further; nothing is reduced")
        scale = 1.0
    P["scale"] = scale; P["cell_factor"] = 1.0 / scale
    return scale, P




def prepare(shots, openmvs_dir, processes=None):
    """shots: {shot id: (undistorted image path, undistorted mask path or '', camera width, camera height)}.
    Cuts the photos and returns {shot id: (image path, mask path, (x0, y0, w, h), (W, H))} for those that were cut;
    the rectangle is in the frame of the undistorted photo as written, whose size is (W, H).
    Writes the record (RECORD) either way, so the openmvs stage knows what OpenMVS is given."""
    import multiprocessing
    Pool = multiprocessing.get_context("fork").Pool
    t0 = time.time()
    level = int(os.environ.get("ODM_OBJECT_CROP_LEVEL", "1"))
    min_resolution = int(os.environ.get("ODM_OBJECT_CROP_MIN_RESOLUTION", "640"))
    processes = max(1, int(processes or os.environ.get("ODM_OBJECT_CROP_PROCESSES", "8")))
    keys = sorted(shots)
    with Pool(processes) as pool:
        boxes = pool.map(_box, [(k, shots[k][0], shots[k][1]) for k in keys], chunksize=4)
        unreadable = [k for k, size, _b, _n, _w in boxes if size is None]
        why = {k: w for k, _s, _b, _n, w in boxes if w}
        # a photo that cannot be read keeps its camera's size in the books and is passed as it is
        photos = {k: {"size": size or (int(shots[k][2]), int(shots[k][3])), "box": box} for k, size, box, _n, _w in boxes}
        counts = {k: n for k, _s, _b, n, _w in boxes}
        rects, m = plan(photos, level, min_resolution)
        scale, fit = _fit(keys, photos, rects, counts, level, min_resolution, openmvs_dir)
        if scale < 1.0:                           # every photo is then written again, cut or not
            for k in keys:
                if not rects[k] and k not in unreadable:
                    rects[k] = [0, 0, photos[k]["size"][0], photos[k]["size"][1]]
        out_sizes = {k: (max(1, int(round(rects[k][2] * scale))), max(1, int(round(rects[k][3] * scale)))) for k in keys if rects[k]}
        if scale < 1.0:
            m = max(1, min([m] + [max(out_sizes[k]) >> level for k in out_sizes]))
        for k in keys:
            if not rects[k] and k not in why:
                why[k] = "rectangle of %d%% of the frame or more, or levels could not be kept" % round(100 * WHOLE_SHARE)
        images = os.path.join(openmvs_dir, FOLDER, "images"); masks = os.path.join(openmvs_dir, FOLDER, "masks")
        os.makedirs(images, exist_ok=True); os.makedirs(masks, exist_ok=True)
        jobs, names = [], {}
        for i, k in enumerate(keys):
            if rects[k]:
                stem = "%05d" % i
                ext = os.path.splitext(shots[k][0])[1].lower() or ".tif"
                has_mask = bool(shots[k][1]) and os.path.isfile(shots[k][1])
                names[k] = (os.path.join(images, stem + ext), os.path.join(masks, stem + ".png") if has_mask else "")
                jobs.append((shots[k][0], shots[k][1] if has_mask else "", rects[k]) + names[k] + tuple(photos[k]["size"]) + (out_sizes[k],))
        done = pool.map(_cut, jobs, chunksize=2) if jobs else []
    if not all(done):
        log("WARNING: %d photo(s) could not be cut (file not readable or not of the size read before); all photos are passed whole" % (len(done) - sum(done)))
        rects = {k: None for k in keys}; m = min_resolution; names = {}; scale = 1.0; out_sizes = {}
        why = {k: why.get(k) or "cutting failed for some photos" for k in keys}
    full = sum(p["size"][0] * p["size"][1] for p in photos.values())
    kept = sum((out_sizes[k][0] * out_sizes[k][1]) if rects[k] else photos[k]["size"][0] * photos[k]["size"][1] for k in keys)
    record = {
        "level": level, "min_resolution_asked": min_resolution, "min_resolution": m, "margin": margin(),
        "photos": len(keys), "cut": sum(1 for k in keys if rects[k]), "pixels_whole": full, "pixels_given": kept,
        "mask_pixels": sum(counts.values()), "masks_dir": masks if names else "",
        "sizes": {k: (list(out_sizes[k]) if rects[k] else list(photos[k]["size"])) for k in keys},
        "scale": scale, "fit": fit,
        "rects": {k: list(rects[k]) for k in keys if rects[k]},
        "whole": {k: list(photos[k]["size"]) for k in keys},
    }
    with open(os.path.join(openmvs_dir, RECORD), "w") as f:
        json.dump(record, f)
    log("%d of %d photos cut to the rectangle around their mask: %.3g -> %.3g pixels (%.0f%% of the frames), "
        "--min-resolution %d -> %d, %.0f s" % (record["cut"], len(keys), full, kept, 100.0 * kept / max(1, full),
                                               min_resolution, m, time.time() - t0))
    if fit and (fit.get("why") or fit.get("cannot")):
        if scale < 1.0:
            log("the task was given a budget it does not fit at full detail: the cut photos are written at %.3f of their size, "
                "so the depth maps hold %.0f%% of the pixels and the mesh cell is %.2f x as large; texturing uses the whole photos"
                % (scale, 100 * scale ** 2, 1.0 / scale))
        for line in fit.get("why", []):
            log("fit: " + line)
        for line in fit.get("cannot", []):
            log("WARNING: the budget cannot be met: " + line)
    # the frame the photos were written in, when it is not the cameras'
    other = sorted({(tuple(photos[k]["size"]), (int(shots[k][2]), int(shots[k][3]))) for k in keys if tuple(photos[k]["size"]) != (int(shots[k][2]), int(shots[k][3]))})
    if other:
        log("the photos were undistorted at another size than the cameras' (%s); rectangles and principal points are in the frame as written"
            % "; ".join("%d x %d for %d x %d" % (a[0], a[1], b[0], b[1]) for a, b in other[:4]))
    # photos passed whole: how many and why (never silently)
    if record["cut"] < len(keys):
        tally = {}
        for k in keys:
            if not rects[k]: tally[why.get(k, "unknown")] = tally.get(why.get(k, "unknown"), 0) + 1
        msg = "; ".join("%d: %s" % (n, w) for w, n in sorted(tally.items(), key=lambda kv: -kv[1]))
        if record["cut"] == 0:
            log("WARNING: no photo was cut, so depth maps are made for whole photos (%.3g pixels: about %.0f GB of working space at this level, and memory to match). Reasons: %s"
                % (full, 2 * 24.0 * full / 4 ** max(0, level) / 2 ** 30, msg))
        else:
            log("%d photo(s) passed whole: %s" % (len(keys) - record["cut"], msg))
    return {k: names[k] + (tuple(rects[k][:4]), tuple(photos[k]["size"]), tuple(out_sizes[k])) for k in names}


# ---------------------------------------------------------------- the openmvs stage's side
def before_export(level, min_resolution, processes, mesh_size=None):
    """Tell the export step (a separate process) how the depth maps will be made."""
    if mesh_size:
        os.environ["ODM_OBJECT_CROP_MESH_SIZE"] = str(int(mesh_size))
    os.environ["ODM_OBJECT_CROP_LEVEL"] = str(int(level))
    os.environ["ODM_OBJECT_CROP_MIN_RESOLUTION"] = str(int(min_resolution))
    os.environ["ODM_OBJECT_CROP_PROCESSES"] = str(int(processes))


def written(openmvs_dir):
    """The export step's record whether or not anything was cut, or None (switched off, or an older scene)."""
    try:
        with open(os.path.join(openmvs_dir, RECORD)) as f:
            return json.load(f)
    except (IOError, ValueError):
        return None


def record(openmvs_dir):
    """What the export step wrote, or None (switched off, nothing cut, or the scene is an older one)."""
    r = written(openmvs_dir)
    return r if r and r.get("cut") else None


def scene_usable(openmvs_dir):
    """False when the scene file on disk points at cut photos that are no longer there (deleted with the depth maps
    by --optimize-disk-space in a run that did not finish the stage); the scene is then written again."""
    rec = record(openmvs_dir)
    return not rec or not rec.get("masks_dir") or os.path.isdir(rec["masks_dir"])


def scale(openmvs_dir):
    """Scale at which the photos were given to OpenMVS (1.0 unless a budget made them smaller)."""
    r = written(openmvs_dir)
    try:
        return float(r.get("scale", 1.0)) if r else 1.0
    except (TypeError, ValueError):
        return 1.0


def min_resolution(rec, asked):
    return int(rec["min_resolution"]) if rec else asked


class _Size(object):
    def __init__(self, width, height):
        self.width, self.height = int(width), int(height)


def sizes(openmvs_dir, photos, undistorted_max=None):
    """Stand-ins for ODM's photo list with the sizes OpenMVS is given (for the memory rules): the cut photos and the
    whole ones as they were written. Without a record (switched off), ODM's list reduced the way undistortion reduces
    photos: the longer side to undistorted_max at most."""
    rec = written(openmvs_dir)
    if rec and rec.get("sizes"):
        return [_Size(w, h) for w, h in rec["sizes"].values()]
    out = []
    for p in photos:
        s = min(1.0, float(undistorted_max) / max(p.width, p.height)) if undistorted_max else 1.0
        out.append(_Size(round(p.width * s), round(p.height * s)))
    return out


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
            k, _size, box, n, _why = _box((fn, os.path.join(d, fn), os.path.join(d, fn)))
            ph[k] = {"size": (mm.shape[1], mm.shape[0]), "box": box}
        r, m = plan(ph, int(sys.argv[3]), int(sys.argv[4]))
        full = sum(p["size"][0] * p["size"][1] for p in ph.values())
        kept = sum(r[k][2] * r[k][3] if r[k] else ph[k]["size"][0] * ph[k]["size"][1] for k in ph)
        print(json.dumps({"photos": len(ph), "cut": sum(1 for v in r.values() if v), "share": kept / max(1, full), "min_resolution": m}))
