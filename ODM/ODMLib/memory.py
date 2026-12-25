"""Expected peak memory of a reconstruction, worked out from the photos before the task is sent (no Slicer dependency).

The numbers come from the rules the pipeline itself applies during the run (odmpatches/threadcap.py and
odmpatches/fusemem.py are loaded from here, so the two cannot drift apart). Four steps can hold the peak:

  feature detection   about 1.1 GB per worker, 35 GB at most (measured 13-35 GB with 16-128 threads, 16-24 MP photos)
  undistortion        0.032 GB x megapixels x worker processes
  depth maps          max(10, 0.0025 x photos x megapixels) + 0.028 x megapixels x threads   (an upper envelope)
  merging depth maps  every depth map is loaded at once: 28 bytes per depth pixel plus the points; independent of threads
  texturing           15 GB + 16 bytes x faces x photos + 0.010 GB x megapixels x threads

The depth-map and merge steps work on each photo cut to the rectangle around its mask (odmpatches/objectcrop.py; the
rectangles are worked out here with the same function), so their megapixels are those of the rectangles. Feature
detection, undistortion and texturing use the whole photos.

On a node with a known amount of memory the pipeline lowers the thread counts so that the first two stay inside 70% of
it and texturing inside 80%, and merges the depth maps in groups when one pass would not fit in 70%.

Checked against finished runs (2026-12-24, 32 threads, peak of the whole run and the step that held it):
  mountain beaver, 320 photos of 16 MP     estimate 35 GB (features)    measured 31 GB (features)
  mountain beaver, 576 photos of 16 MP     estimate 35 GB (features)    measured 35 GB (features)
  primate, 360 photos of 21 MP             estimate 55 GB (texturing)   measured 46 GB (texturing)
  primate, 720 photos of 21 MP             estimate 87 GB (texturing)   measured 88 GB (texturing)
Merge step alone, estimate against measured: 9 -> 7, 13 -> 11, 42 -> 40, 81 -> 78 GB.
Not measured: photos without masks, pc-quality below ultra (taken to scale with the number of depth pixels), nodes with
less than 115 GB. The face count is not known before the run; it is taken from the object's size in the photos
(1.25 and 1.31 faces per object pixel on the two setups; 1.4 is used, and ODM's own limit of 2 x mesh-size caps it).

Disk space while the task runs (measured on the cloud node, 2026-12-25, working folder sampled every 30 s):
  photos as uploaded  +  4 MB per megapixel of object per photo (undistorted and cut copies)
                      +  46 bytes per depth-map pixel inside the rectangles (two sets exist while they are refined)
That sum against the measured peak:
  mountain beaver 320 photos   6.2 GB    measured 6.7 GB
  mountain beaver 576 photos   10.0 and 9.3 GB (two sessions)   measured 11.2 and 10.5 GB
  mountain beaver 416 photos   8.3 GB    measured 6.0 GB
  primate 360 photos           41.7 GB   measured 42 GB (39 GB on the workstation)
  primate 720 photos           83.3 GB   measured 84 GB (workstation, one merge), 92 GB (node, merge in groups)
It is up to 13% under the measured peak, so 12.5% is added on top (Murat's reading of these numbers, 2026-12-25);
with it the estimate is at or above every measured peak. The peak is in the depth-map step; everything but the
model is deleted afterwards. Merging in groups keeps extra copies: one measurement, 9% more.
"""
import importlib.util
import os

HERE = os.path.dirname(os.path.abspath(__file__))

# ODM's depth maps are 1/2 of the photo's side at ultra, 1/4 at high, ...
RESOLUTION_LEVEL = {"ultra": 1, "high": 2, "medium": 3, "low": 4, "lowest": 5}
FACES_PER_OBJECT_PIXEL = 1.4
UNMASKED_SHARE = 0.5          # what the pipeline assumes when there are no masks
WARN_SHARE_OF_INSTALLED = 0.9
MIN_THREADS = 4
FEATURES_GB_PER_WORKER = 1.1
FEATURES_GB_MOST = 35.0
DISK_BYTES_PER_DEPTH_PIXEL = 46.0
DISK_MB_PER_OBJECT_MEGAPIXEL = 4.0
DISK_IN_GROUPS = 1.09
DISK_MARGIN = 1.125        # the sum below came out up to 13% under the measured peak (beaver sessions)

_rules = {}


def rules(name):
    """threadcap or fusemem, as mounted into the container."""
    if name not in _rules:
        spec = importlib.util.spec_from_file_location("odmpatches_" + name, os.path.join(HERE, "odmpatches", name + ".py"))
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        _rules[name] = module
    return _rules[name]


def survey(photos, masks, photo_sample=24, mask_sample=12):
    """Photo count, megapixels, and for a sample of the masks their size, the box around the object and the number
    of object pixels. Returns None when no photo can be read."""
    from PIL import Image

    def spread(files, n):
        return files[::max(1, len(files) // n)][:n + 1]

    sizes = []
    for path in spread(photos, photo_sample):
        try:
            with Image.open(path) as im:
                sizes.append(im.size[0] * im.size[1] / 1e6)
        except Exception:
            pass
    if not sizes:
        return None
    samples = []
    if masks:
        import numpy
        step = 8
        for path in spread(masks, mask_sample):
            try:
                with Image.open(path) as im:
                    size = im.size
                    on = numpy.asarray(im.convert("L"))[::step, ::step] > 0
            except Exception:
                continue
            rows, cols = numpy.flatnonzero(on.any(axis=1)), numpy.flatnonzero(on.any(axis=0))
            box = None
            if len(rows):
                box = (int(cols[0]) * step, int(rows[0]) * step,
                       min(size[0], (int(cols[-1]) + 1) * step), min(size[1], (int(rows[-1]) + 1) * step))
            samples.append({"size": size, "box": box, "object": float(on.sum()) * step * step})
    share = None
    if samples:
        share = sum(m["object"] for m in samples) / sum(m["size"][0] * m["size"][1] for m in samples)
    stored = 0
    for path in list(photos) + list(masks or []):
        try:
            stored += os.path.getsize(path)
        except OSError:
            pass
    return {
        "photos": len(photos),
        "stored_gb": stored / 2.0 ** 30,
        "megapixels": sum(sizes) / len(sizes),
        "megapixels_max": max(sizes),
        "share": share,
        "masks": samples,
    }


def cut_photos(found, level):
    """(megapixels, object share) of the photos as the depth-map step gets them: cut to the rectangle around the mask
    by odmpatches/objectcrop.py. Whole photos when there are no masks."""
    samples = found.get("masks") or []
    if not samples:
        return found["megapixels"], found["share"]
    crop = rules("objectcrop")
    rects, _ = crop.plan({i: {"size": m["size"], "box": m["box"]} for i, m in enumerate(samples)},
                         level, 640 if level <= 3 else 320)
    pixels = [(rects[i][2] * rects[i][3]) if rects[i] else m["size"][0] * m["size"][1] for i, m in enumerate(samples)]
    return sum(pixels) / len(pixels) / 1e6, sum(m["object"] for m in samples) / sum(pixels)


def estimate(found, threads, pc_quality="ultra", mesh_size=3000000, node_gb=None):
    """Expected peak in GB and the step that holds it.

    found: survey() result. node_gb: memory installed on the node, when known; the thread counts and the merge are
    then limited the way the pipeline will limit them."""
    cap, fuse = rules("threadcap"), rules("fusemem")
    n, mp, mp_max = found["photos"], found["megapixels"], found["megapixels_max"]
    masked = found["share"] is not None
    share = found["share"] if masked else UNMASKED_SHARE
    level = RESOLUTION_LEVEL.get(str(pc_quality), 1)
    mp_cut, share_cut = cut_photos(found, level)
    if share_cut is None:
        share_cut = UNMASKED_SHARE
    depth_scale = 4.0 ** (1 - level)          # depth pixels compared with ultra
    threads = max(1, int(threads))

    # feature detection
    features = min(FEATURES_GB_MOST, FEATURES_GB_PER_WORKER * threads)

    # undistortion
    workers = cap.undistort_workers(mp, node_gb, threads) if node_gb else threads
    undistortion = cap.UNDISTORT_PER_MP_WORKER * mp * workers

    # depth maps
    base = max(cap.BASE_MIN, cap.BASE_PER_PHOTO_MP * n * mp_cut * depth_scale)
    per_thread = cap.DENSE_PER_MP_THREAD * mp_cut * depth_scale
    dense_threads = threads
    if node_gb:
        dense_threads = max(1, min(threads, max(cap.FLOOR, int((cap.SHARE * node_gb - base) / per_thread))))
    depth_maps = base + per_thread * dense_threads

    # merging the depth maps
    pixels = n * mp_cut * 1e6 / 4.0 ** level
    one_pass = 1.05 * (fuse.FIXED_BYTES + pixels * (fuse.BYTES_PER_DEPTH_PIXEL
                       + fuse.BYTES_PER_POINT * fuse.POINTS_PER_VALID_PIXEL * share_cut)) / 2 ** 30
    in_groups = bool(node_gb) and one_pass > 0.70 * node_gb
    merging = 0.70 * node_gb if in_groups else one_pass

    # texturing
    faces = 2.0 * int(mesh_size)              # ODM's own upper limit
    if masked:
        # the mesh cell follows the depth-map pixel, so each quality step down quarters the faces (not measured)
        faces = min(faces, FACES_PER_OBJECT_PIXEL * share * mp * 1e6 * depth_scale)
    texture_base = fuse.TEX_FIXED_GB + fuse.TEX_BYTES_PER_FACE_PHOTO * faces * n / 2 ** 30
    texture_per_thread = fuse.TEX_GB_PER_THREAD_PER_MEGAPIXEL * mp_max
    texture_threads = threads
    if node_gb:
        texture_threads = int(max(1, min(threads, (0.80 * node_gb - texture_base) // texture_per_thread)))
    texturing = texture_base + texture_per_thread * texture_threads

    steps = {"feature detection": features, "undistortion": undistortion, "depth maps": depth_maps,
             "merging the depth maps": merging, "texturing": texturing}
    step = max(steps, key=steps.get)
    return {"peak_gb": steps[step], "step": step, "steps": steps, "one_pass_gb": one_pass, "in_groups": in_groups,
            "threads": threads, "masked": masked}


def disk(found, pc_quality="ultra", in_groups=False):
    """Expected peak size in GB of the task's working folder on the node."""
    level = RESOLUTION_LEVEL.get(str(pc_quality), 1)
    mp_cut, _ = cut_photos(found, level)
    n, mp = found["photos"], found["megapixels"]
    share = found["share"] if found["share"] is not None else UNMASKED_SHARE
    depth_maps = DISK_BYTES_PER_DEPTH_PIXEL * n * mp_cut * 1e6 / 4.0 ** level / 2 ** 30
    if in_groups:
        depth_maps *= DISK_IN_GROUPS
    return DISK_MARGIN * (found.get("stored_gb", 0.0) + DISK_MB_PER_OBJECT_MEGAPIXEL * n * mp * share / 1024.0
                          + depth_maps)


def disk_summary(need_gb, free_gb=None, where=None):
    """One line for the panel."""
    text = "about %.0f GB while the task runs" % need_gb
    if free_gb is not None:
        text += "; %.0f GB free%s" % (free_gb, " in " + where if where else " on the node")
    return text


def disk_warning(found, need_gb, pc_quality, free_gb, where=None):
    """Text of the question asked before a task that may fill the disk, or None."""
    if free_gb is None or need_gb <= free_gb:
        return None
    lines = ["This task is expected to need about %.0f GB of disk space while it runs." % need_gb,
             "%s has %.0f GB free." % (where or "The node's data folder", free_gb),
             "If the disk fills up, the task fails partway and no model is produced."]
    order = ["ultra", "high", "medium", "low", "lowest"]
    lower = order[order.index(str(pc_quality)) + 1:] if str(pc_quality) in order else []
    for quality in lower:
        need = disk(found, quality)
        if need <= free_gb:
            lines.append("With pc-quality %s it would need about %.0f GB, which fits; the mesh is then coarser "
                         "(each step down doubles the size of its smallest detail)." % (quality, need))
            break
    else:
        lines.append("Fewer photos, or more free space, are needed for it to fit.")
    lines.append("Send the task anyway?")
    return "\n\n".join(lines)


def exceeds(est, installed_gb, free_gb):
    """Why the estimate is a concern on this node: 'installed', 'free' or None."""
    if installed_gb and est["peak_gb"] > WARN_SHARE_OF_INSTALLED * installed_gb:
        return "installed"
    if free_gb and est["peak_gb"] > free_gb:
        return "free"
    return None


def threads_that_fit(found, threads, pc_quality, mesh_size, installed_gb, free_gb):
    """Largest thread count below `threads` whose estimate is no concern, or None."""
    for t in range(int(threads) - 1, MIN_THREADS - 1, -1):
        if not exceeds(estimate(found, t, pc_quality, mesh_size, installed_gb), installed_gb, free_gb):
            return t
    return None


def node_text(installed_gb, free_gb):
    if not installed_gb:
        return ""
    return "the node has %.0f GB installed, %.0f GB free now" % (installed_gb, free_gb or 0)


def summary(est, installed_gb=None, free_gb=None):
    """One line for the panel."""
    text = "about %.0f GB at the peak (%s)" % (est["peak_gb"], est["step"])
    if installed_gb:
        text += "; " + node_text(installed_gb, free_gb)
    else:
        text += "; node not reachable, so its memory is not known"
    if est["in_groups"]:
        text += ". Depth maps are merged in groups to fit, which takes longer"
    if not est["masked"]:
        text += ". No masks found: rough estimate"
    return text


def warning(found, est, pc_quality, mesh_size, installed_gb, free_gb):
    """Text of the question asked before a task that may run out of memory, or None."""
    why = exceeds(est, installed_gb, free_gb)
    if not why:
        return None
    lines = ["This task is expected to need about %.0f GB of memory at its peak (%s)." % (est["peak_gb"], est["step"])]
    if why == "installed":
        lines.append("The node has %.0f GB installed." % installed_gb)
    else:
        lines.append("The node has %.0f GB installed, but only %.0f GB is free right now; other programs are "
                     "using the rest." % (installed_gb, free_gb))
    lines.append("If memory runs out, the task is stopped partway and no model is produced.")
    fit = threads_that_fit(found, est["threads"], pc_quality, mesh_size, installed_gb, free_gb)
    if fit:
        lower = estimate(found, fit, pc_quality, mesh_size, installed_gb)
        lines.append("With max-concurrency %d the expected peak is about %.0f GB, which fits (the task takes longer)."
                     % (fit, lower["peak_gb"]))
    else:
        lines.append("A lower max-concurrency is not enough. Fewer photos, a lower pc-quality or a smaller mesh-size "
                     "lower the need; otherwise the task needs a node with more memory.")
    lines.append("Send the task anyway?")
    return "\n\n".join(lines)


def physical_cores():
    """Processor cores of this computer (not hardware threads)."""
    try:
        import psutil
        n = psutil.cpu_count(logical=False)
        if n:
            return int(n)
    except Exception:
        pass
    try:
        cores = set()
        package = core = None
        for line in open("/proc/cpuinfo"):
            if line.startswith("physical id"):
                package = line.split(":")[1].strip()
            elif line.startswith("core id"):
                core = line.split(":")[1].strip()
            elif not line.strip():
                if core is not None:
                    cores.add((package, core))
                package = core = None
        if cores:
            return len(cores)
    except Exception:
        pass
    return os.cpu_count() or 16
