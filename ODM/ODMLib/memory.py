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
model is deleted afterwards. Merging in groups keeps extra copies only when the photos have no masks (one
measurement, 9% more); photos cut to their mask are not cut a second time.

Limits ("Use memory and disk more efficiently for large datasets"): a task may be given a disk and a memory limit
(the task options fit-disk-gb / fit-memory-gb). What it then gives up is worked out by odmpatches/fitbudget.py,
the rule the task itself applies, loaded from here: texture before geometry, geometry by the smallest factor.
estimate() and disk() follow that plan when limits are given. Measured on the cloud node, primate, 720 photos
(full detail 85.6 GB memory, 89.6 GB disk, 97.6 min):
  disk 60, memory 100   depth maps at 82%                              62.0 GB, 59.1 GB, 0.81 x the time
  disk 90, memory 60    depth maps at 96%, texture from 450 photos     49.5 GB, 78.8 GB, 1.02 x
  disk 45, memory 50    depth maps at 68%, texture from 687 photos     42.5 GB, 42.2 GB, 0.77 x
Those three are the stages from the depth maps on. The whole task, photos to model, same node (2026-12-26):
  disk 60, memory 60    depth maps at 80%, texture from 656 photos     51.6 GB, 55.8 GB, 73 min, 0.010 mm from full detail
  disk 88, memory 103   depth maps at 98% (the limits offered there)   85.0 GB, 79.5 GB, 97 min, 0.006 mm
and from the module to a node on the workstation: mountain beaver, 576 photos, disk 9, memory 22: depth maps at
82%, texture from 497 photos, folder 6.4 GB, limited steps 13 GB (feature detection 22 GB), 27 min, 0.014 mm.
The plan made here, before the task, is an estimate: the task measures its own folder and decides then (primate,
disk 60: plan 75%, task 82%; mountain beaver 576 photos, disk 9, sent from the module: plan 82%, task 82%, with
32 masks sampled; with 12 the plan said 87%).
"""
import importlib.util
import os
import re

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
DISK_IN_GROUPS = 1.09      # only without masks
SWITCH = "Use memory and disk more efficiently for large datasets"   # the panel's name for the limits
LIMIT_SHARE_OF_INSTALLED = 0.9   # limits offered for a node: this share of its memory, and of the free disk space
LIMIT_SHARE_OF_FREE_DISK = 0.9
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


def survey(photos, masks, photo_sample=24, mask_sample=32):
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


def fit(found, threads, pc_quality="ultra", mesh_size=3000000, disk_gb=None, memory_gb=None):
    """What a task with these limits gives up, and what it is then expected to need: the plan of
    odmpatches/fitbudget.py (scale, cell_factor, texture_photos, merge_in_groups, changed, fits, cannot, why)."""
    level = RESOLUTION_LEVEL.get(str(pc_quality), 1)
    mp_cut, share_cut = cut_photos(found, level)
    return rules("fitbudget").plan(found["photos"], found["megapixels"], found["megapixels_max"], found["share"],
                                   mp_cut, share_cut, level, disk_gb or None, memory_gb or None,
                                   found.get("stored_gb", 0.0), int(mesh_size), max(1, int(threads)))


def changes(est, plain):
    """The settings a task with limits runs with that differ from the same task without limits, one per line,
    each with its default. est, plain: estimate() with and without the limits."""
    lines = []
    if est["scale"] < 1.0:
        # polygons: from the expected face counts; without masks those are not known, and follow the depth pixels
        polygons = est["faces"] / plain["faces"] if est["masked"] and plain["faces"] else est["scale"] ** 2
        lines.append("Depth maps: %.0f%% size, mesh: %.0f%% of the polygons (default 100%%)"
                     % (100 * est["scale"], 100 * polygons))
    if est["texture_photos"] < est["photos"]:
        lines.append("Texture: from %d photos (default all %d)" % (est["texture_photos"], est["photos"]))
    if est["dense_threads"] != plain["dense_threads"]:
        lines.append("Depth-map threads: %d (default %d)" % (est["dense_threads"], plain["dense_threads"]))
    if est["texture_threads"] != plain["texture_threads"]:
        lines.append("Texturing threads: %d (default %d)" % (est["texture_threads"], plain["texture_threads"]))
    if est["in_groups"] != plain["in_groups"]:
        lines.append("Depth maps merged: %s (default %s)" % (("in groups", "at once") if est["in_groups"] else ("at once", "in groups")))
    return lines


def fit_summary(est, plain):
    """Lines for the panel: what the limits change from the defaults for these photos."""
    plan = est["plan"]
    lines = []
    if plan and plan["cannot"]:
        needs = []
        for reason in plan["cannot"]:                     # "disk: about 35 GB are needed even with ..."
            gb = re.search(r"about (\d+) GB", reason)
            needs.append("%s GB %s" % (gb.group(1), reason.split(":")[0]) if gb else reason)
        lines.append("Does not fit: needs %s at minimum." % " and ".join(needs))
    lines += changes(est, plain)
    return "\n".join(lines) or "Nothing."


def fit_tooltip(plan):
    """The longer account behind fit_summary()."""
    if not plan:
        return ""
    lines = list(plan["why"]) or ["These photos fit the limits as they are."]
    if plan["scale"] < 1.0:
        lines.append("The smallest detail of the mesh is about %.2f x larger than at full resolution." % plan["cell_factor"])
    lines.append("Texture is reduced before the mesh. The task takes about as long as without limits, or less.")
    return "\n".join(line[0].upper() + line[1:] for line in lines)


def limits_for_node(installed_gb, disk_free_gb):
    """(memory limit, disk limit) in whole GB offered for a node; 0 where the node's figure is not known."""
    return (int(LIMIT_SHARE_OF_INSTALLED * installed_gb) if installed_gb else 0,
            int(LIMIT_SHARE_OF_FREE_DISK * disk_free_gb) if disk_free_gb else 0)


def estimate(found, threads, pc_quality="ultra", mesh_size=3000000, node_gb=None, limits=None):
    """Expected peak in GB and the step that holds it.

    found: survey() result. node_gb: memory installed on the node, when known; the thread counts and the merge are
    then limited the way the pipeline will limit them. limits: (disk GB, memory GB) the task is given, 0 or None
    for none; the estimate is then that of the task as fit() plans it, and the plan is returned under 'plan'."""
    cap, fuse = rules("threadcap"), rules("fusemem")
    plan = None
    if limits and (limits[0] or limits[1]):
        plan = fit(found, threads, pc_quality, mesh_size, limits[0], limits[1])
    scale2 = plan["scale"] ** 2 if plan else 1.0
    # memory the task's own rules may use, in place of the shares of the node's memory
    rule_gb = rules("fitbudget").RULE_SHARE * limits[1] if plan and limits[1] else None
    n, mp, mp_max = found["photos"], found["megapixels"], found["megapixels_max"]
    masked = found["share"] is not None
    share = found["share"] if masked else UNMASKED_SHARE
    level = RESOLUTION_LEVEL.get(str(pc_quality), 1)
    mp_cut, share_cut = cut_photos(found, level)
    if share_cut is None:
        share_cut = UNMASKED_SHARE
    depth_scale = 4.0 ** (1 - level) * scale2  # depth pixels compared with ultra at full size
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
    dense_gb = rule_gb or (cap.SHARE * node_gb if node_gb else None)
    if dense_gb:
        dense_threads = max(1, min(threads, max(cap.FLOOR, int((dense_gb - base) / per_thread))))
    depth_maps = base + per_thread * dense_threads

    # merging the depth maps
    pixels = n * mp_cut * 1e6 / 4.0 ** level * scale2
    one_pass = 1.05 * (fuse.FIXED_BYTES + pixels * (fuse.BYTES_PER_DEPTH_PIXEL
                       + fuse.BYTES_PER_POINT * fuse.POINTS_PER_VALID_PIXEL * share_cut)) / 2 ** 30
    merge_gb = rule_gb or (0.70 * node_gb if node_gb else None)
    in_groups = bool(merge_gb) and one_pass > merge_gb
    merging = merge_gb if in_groups else one_pass

    # texturing
    faces = 2.0 * int(mesh_size)              # ODM's own upper limit
    if masked:
        # the mesh cell follows the depth-map pixel, so each quality step down quarters the faces (not measured)
        faces = min(faces, FACES_PER_OBJECT_PIXEL * share * mp * 1e6 * depth_scale)
    texture_photos = plan["texture_photos"] if plan else n
    texture_base = fuse.TEX_FIXED_GB + fuse.TEX_BYTES_PER_FACE_PHOTO * faces * texture_photos / 2 ** 30
    texture_per_thread = fuse.TEX_GB_PER_THREAD_PER_MEGAPIXEL * mp_max
    texture_threads = threads
    texture_gb = rule_gb or (0.80 * node_gb if node_gb else None)
    if texture_gb:
        texture_threads = int(max(1, min(threads, (texture_gb - texture_base) // texture_per_thread)))
    texturing = texture_base + texture_per_thread * texture_threads

    steps = {"feature detection": features, "undistortion": undistortion, "depth maps": depth_maps,
             "merging the depth maps": merging, "texturing": texturing}
    step = max(steps, key=steps.get)
    return {"peak_gb": steps[step], "step": step, "steps": steps, "one_pass_gb": one_pass, "in_groups": in_groups,
            "threads": threads, "masked": masked, "plan": plan,
            # the settings the pipeline arrives at (changes() compares them with those of a task without limits)
            "scale": plan["scale"] if plan else 1.0, "photos": n, "texture_photos": texture_photos, "faces": faces,
            "dense_threads": dense_threads, "texture_threads": texture_threads}


def disk(found, pc_quality="ultra", in_groups=False, scale=1.0):
    """Expected peak size in GB of the task's working folder on the node. scale: that of the depth maps when the
    task is given limits (fit()), 1.0 otherwise."""
    level = RESOLUTION_LEVEL.get(str(pc_quality), 1)
    mp_cut, _ = cut_photos(found, level)
    n, mp = found["photos"], found["megapixels"]
    share = found["share"] if found["share"] is not None else UNMASKED_SHARE
    depth_maps = DISK_BYTES_PER_DEPTH_PIXEL * n * mp_cut * 1e6 / 4.0 ** level / 2 ** 30 * scale ** 2
    if in_groups and not found.get("masks"):
        depth_maps *= DISK_IN_GROUPS
    return DISK_MARGIN * (found.get("stored_gb", 0.0) + DISK_MB_PER_OBJECT_MEGAPIXEL * n * mp * share / 1024.0
                          + depth_maps)


def disk_summary(need_gb, free_gb=None, where=None, limit_gb=None):
    """One line for the panel."""
    text = "%.0f GB needed" % need_gb
    if free_gb is not None:
        text += ", %.0f GB free" % free_gb
    return text + "."


def disk_tooltip(free_gb=None, where=None, limit_gb=None):
    lines = ["Largest size of the task's working folder; all but the model is deleted when the task ends."]
    if limit_gb:
        lines.append("Limit: %.0f GB." % limit_gb)
    lines.append("Free space is that of %s." % where if free_gb is not None and where
                 else "The free space of a node on another computer is not known.")
    return "\n".join(lines)


def disk_warning(found, need_gb, pc_quality, free_gb, where=None, limited=False):
    """Text of the question asked before a task that may fill the disk, or None. limited: the task is given
    limits already (otherwise that is what is suggested, when it would make the task fit)."""
    if free_gb is None or need_gb <= free_gb:
        return None
    lines = ["The task needs about %.0f GB of disk space; %.0f GB is free. It may fail partway." % (need_gb, free_gb)]
    plan = None if limited else fit(found, MIN_THREADS, pc_quality, disk_gb=LIMIT_SHARE_OF_FREE_DISK * free_gb)
    order = ["ultra", "high", "medium", "low", "lowest"]
    lower = order[order.index(str(pc_quality)) + 1:] if str(pc_quality) in order else []
    if plan and plan["fits"]:
        lines.append("\"%s\" would make it fit, with the mesh at %.0f%% resolution." % (SWITCH, 100 * plan["scale"]))
    else:
        for quality in lower:
            need = disk(found, quality)
            if need <= free_gb:
                lines.append("pc-quality %s would fit (%.0f GB), with a coarser mesh." % (quality, need))
                break
        else:
            lines.append("It needs fewer photos or more free space.")
    lines.append("Send the task anyway?")
    return "\n\n".join(lines)


def exceeds(est, installed_gb, free_gb):
    """Why the estimate is a concern on this node: 'installed', 'free' or None."""
    if installed_gb and est["peak_gb"] > WARN_SHARE_OF_INSTALLED * installed_gb:
        return "installed"
    if free_gb and est["peak_gb"] > free_gb:
        return "free"
    return None


def threads_that_fit(found, threads, pc_quality, mesh_size, installed_gb, free_gb, limits=None):
    """Largest thread count below `threads` whose estimate is no concern, or None."""
    for t in range(int(threads) - 1, MIN_THREADS - 1, -1):
        if not exceeds(estimate(found, t, pc_quality, mesh_size, installed_gb, limits), installed_gb, free_gb):
            return t
    return None


UNLIMITED_STEPS = ("feature detection", "undistortion")     # a memory limit does not reduce these; fewer threads do


def summary(est, installed_gb=None, free_gb=None, limit_gb=None):
    """One line for the panel."""
    text = "%.0f GB needed" % est["peak_gb"]
    text += ", %.0f GB free." % free_gb if installed_gb and free_gb is not None else ". Node not reachable."
    if limit_gb and est["peak_gb"] > limit_gb:
        text += " Over the %.0f GB limit" % limit_gb
        text += ": lower max-concurrency." if est["step"] in UNLIMITED_STEPS else "."
    if not est["masked"]:
        text += " No masks: rough estimate."
    return text


def memory_tooltip(est, installed_gb=None, limit_gb=None):
    lines = ["Peak of the task, reached in: %s." % est["step"]]
    if installed_gb:
        lines.append("The node has %.0f GB installed." % installed_gb)
    if limit_gb:
        lines.append("Limit: %.0f GB. It does not reduce feature detection and undistortion; fewer threads do." % limit_gb)
    if est["in_groups"]:
        lines.append("The depth maps are merged in groups to fit.")
    return "\n".join(lines)


def warning(found, est, pc_quality, mesh_size, installed_gb, free_gb, limits=None):
    """Text of the question asked before a task that may run out of memory, or None."""
    why = exceeds(est, installed_gb, free_gb)
    if not why:
        return None
    have = "the node has %.0f GB" % installed_gb if why == "installed" else "only %.0f GB is free on the node" % free_gb
    lines = ["The task needs about %.0f GB of memory (%s); %s. It may fail partway." % (est["peak_gb"], est["step"], have)]
    fewer = threads_that_fit(found, est["threads"], pc_quality, mesh_size, installed_gb, free_gb, limits)
    if fewer:
        lower = estimate(found, fewer, pc_quality, mesh_size, installed_gb, limits)
        lines.append("max-concurrency %d would fit (%.0f GB) and take longer." % (fewer, lower["peak_gb"]))
    elif not limits:
        lines.append("\"%s\" may make it fit." % SWITCH)
    else:
        lines.append("It needs fewer photos or a node with more memory.")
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
