"""Expected peak memory of a reconstruction, worked out from the photos before the task is sent (no Slicer dependency).

Every step needs a part set by the data and a part per thread, and the task's peak is the largest step:

    GB = MARGIN x (data part + per-thread part x threads)

    step                     data part (GB)               per thread (GB)   what lowers it
    undistortion             0                            0.032 x MP        fewer threads
    feature detection        11                           0.4               fewer threads
    depth maps               4 + 20.7 x M                 0                 smaller depth maps
    merging the depth maps   0.6 + 9.2 x M                0                 smaller depth maps
    texturing                5.3 + 1.12 x T + 18.5 x M    0                 texture from fewer photos (T, M of those)
    texturing, its buffers   9.6                          0.012 x MP        fewer threads

    T    gigapixels of all the photos sent
    M    gigapixels inside the masks, at the depth maps' share of the pixels: all of them at pc-quality ultra, 1/4 at
         high, ..., times scale^2 when the task is given limits
    MP   megapixels of the largest photo

The table is STEPS below. It was fitted on the 25 runs of memory_runs.json (2026-12-30/31: six specimens, 120-720
photos of 16-24 MP, masks over 5-27% of the photo, 4-64 threads, pc-quality ultra and high, mesh-size 3,000,000);
`python3 memory.py` prints the estimate against each. Without a margin it is 3.7 GB (root mean square) from the
measured peak, at most 6.6 GB under and 9.2 GB over; the same run twice measured 85.2 and 87.9 GB. MARGIN adds 10%
(Murat, 2026-12-31): with it the estimate is above every measured peak but one (tibia, pc-quality high: 27 against
31 GB).
What the table does not explain or cover:
  - the tibia's undistortion workers held 24-33 GB where every other 24 MP session held 21-25 GB; cause not known;
  - feature detection is an upper edge, not a fit (7.6-23.4 GB at 32 threads); runs of 2026-12-24 on the cloud node
    measured 31 and 35 GB there for the mountain beaver, which these runs did not reproduce (14-23 GB);
  - the buffers of texturing come from one session (mountain beaver, 4-64 threads); with 720 photos texturing was
    the same at 32 and 64 threads (87.9 and 86.3 GB);
  - photos without masks (M is then taken as half of T), a mesh-size other than 3,000,000, more than 64 threads.

Threads: threads_to_use() lowers the thread count, never below MIN_THREADS, as far as the steps that grow with
threads need it to fit the memory the node has installed (or the memory limit). A step whose data part alone does
not fit is not helped by threads; that takes the limits below. 64 threads instead of 32 made a task 3-4% faster
(720 photos: 73.0 against 76.3 min; 320 photos: 14.2 against 14.7 min), 16 instead of 32 took 29% longer.

The node sets its own thread counts, merges the depth maps in groups and plans the limits with the rules built
into its image (rules/threadcap.py, rules/fusemem.py and rules/fitbudget.py, loaded from here so the two cannot
drift apart): undistortion and the depth maps inside 70% of the node's memory, texturing inside 80%, the merge in
groups when one pass would not fit in 70%. Those rules still hold the formulas of 2026-12-24 (texturing as
15 GB + 16 bytes x faces x photos + 0.010 GB x megapixels x threads, 8-19 GB above the texturing measured in these
runs), so the node gives up somewhat more than it has to. estimate() takes the thread counts, the merge and the
plan from them and the memory from the table.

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
(the task options fit-disk-gb / fit-memory-gb). What it then gives up is worked out by rules/fitbudget.py,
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
MIN_THREADS = 8            # threads_to_use() never goes below this; what still does not fit takes the limits
MARGIN = 1.10              # on every step
# GB = MARGIN x (fixed + per_total x T + per_inside x M + (per_thread + per_thread_mp x MP) x threads); see the top
STEPS = (
    # step                     fixed  per_total  per_inside  per_thread  per_thread_mp
    ("undistortion",             0.0,      0.0,        0.0,        0.0,          0.032),
    ("feature detection",       11.0,      0.0,        0.0,        0.4,          0.0),
    ("depth maps",               4.0,      0.0,       20.7,        0.0,          0.0),
    ("merging the depth maps",   0.6,      0.0,        9.2,        0.0,          0.0),
    ("texturing",                5.3,      1.12,      18.5,        0.0,          0.0),
    ("texturing",                9.6,      0.0,        0.0,        0.0,          0.012),    # its per-thread buffers
)
DISK_BYTES_PER_DEPTH_PIXEL = 46.0
DISK_MB_PER_OBJECT_MEGAPIXEL = 4.0
DISK_IN_GROUPS = 1.09      # only without masks
SWITCH = "Use memory and disk more efficiently for large datasets"   # the panel's name for the limits
LIMIT_SHARE_OF_INSTALLED = 0.9   # limits offered for a node: this share of its memory, and of the free disk space
LIMIT_SHARE_OF_FREE_DISK = 0.9
DISK_MARGIN = 1.125        # the sum below came out up to 13% under the measured peak (beaver sessions)

_rules = {}


def rules(name):
    """A file of ODMLib/rules (threadcap, fusemem, ...), as the node has it."""
    if name not in _rules:
        spec = importlib.util.spec_from_file_location("odmrules_" + name, os.path.join(HERE, "rules", name + ".py"))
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
    by rules/objectcrop.py. Whole photos when there are no masks."""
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
    rules/fitbudget.py (scale, cell_factor, texture_photos, merge_in_groups, changed, fits, cannot, why)."""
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
    for none; the estimate is then that of the task as fit() plans it, and the plan is returned under 'plan'.
    'rows' holds every row of STEPS with its data part, its part per thread and its total, margin included."""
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

    # what the node's own rules will do: thread counts, the merge in groups (see the top)
    workers = cap.undistort_workers(mp_max, node_gb, threads) if node_gb else threads
    base = max(cap.BASE_MIN, cap.BASE_PER_PHOTO_MP * n * mp_cut * depth_scale)
    per_thread = cap.DENSE_PER_MP_THREAD * mp_cut * depth_scale
    dense_threads = threads
    dense_gb = rule_gb or (cap.SHARE * node_gb if node_gb else None)
    if dense_gb:
        dense_threads = max(1, min(threads, max(cap.FLOOR, int((dense_gb - base) / per_thread))))
    pixels = n * mp_cut * 1e6 / 4.0 ** level * scale2
    one_pass = 1.05 * (fuse.FIXED_BYTES + pixels * (fuse.BYTES_PER_DEPTH_PIXEL
                       + fuse.BYTES_PER_POINT * fuse.POINTS_PER_VALID_PIXEL * share_cut)) / 2 ** 30
    merge_gb = rule_gb or (0.70 * node_gb if node_gb else None)
    in_groups = bool(merge_gb) and one_pass > merge_gb
    faces = 2.0 * int(mesh_size)              # ODM's own upper limit
    if masked:
        # the mesh cell follows the depth-map pixel, so each quality step down quarters the faces
        faces = min(faces, FACES_PER_OBJECT_PIXEL * share * mp * 1e6 * depth_scale)
    texture_photos = plan["texture_photos"] if plan else n
    texture_base = fuse.TEX_FIXED_GB + fuse.TEX_BYTES_PER_FACE_PHOTO * faces * texture_photos / 2 ** 30
    texture_per_thread = fuse.TEX_GB_PER_THREAD_PER_MEGAPIXEL * mp_max
    texture_threads = threads
    texture_gb = rule_gb or (0.80 * node_gb if node_gb else None)
    if texture_gb:
        texture_threads = int(max(1, min(threads, (texture_gb - texture_base) // texture_per_thread)))

    # the memory of each step, from the table
    total = n * mp / 1000.0                       # T
    inside = total * share * depth_scale          # M
    used = {"undistortion": workers, "texturing": texture_threads}
    rows = []
    for name, fixed, per_total, per_inside, per_thread, per_thread_mp in STEPS:
        data = per_total * total + per_inside * inside
        if name == "texturing":
            data *= texture_photos / float(n)
        data = MARGIN * (fixed + data)
        each = MARGIN * (per_thread + per_thread_mp * mp_max)
        gb = data + each * used.get(name, threads)
        if name == "merging the depth maps" and in_groups:
            gb = min(gb, merge_gb)
        rows.append({"step": name, "data_gb": data, "per_thread_gb": each, "gb": gb})
    steps = {}
    for row in rows:
        steps[row["step"]] = max(steps.get(row["step"], 0.0), row["gb"])
    step = max(steps, key=steps.get)
    return {"peak_gb": steps[step], "step": step, "steps": steps, "rows": rows, "one_pass_gb": one_pass,
            "in_groups": in_groups, "threads": threads, "threads_set": threads, "masked": masked, "plan": plan,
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


def threads_to_use(found, threads, pc_quality="ultra", mesh_size=3000000, installed_gb=None, limits=None):
    """The thread count a task is sent with: `threads`, lowered as far as the steps that grow with threads need it
    to fit WARN_SHARE_OF_INSTALLED of the node's memory and the memory limit, never below MIN_THREADS. The memory
    free at the moment is not counted: a task may wait in the queue behind the one that holds it."""
    threads = max(1, int(threads))
    room = [gb for gb in (WARN_SHARE_OF_INSTALLED * installed_gb if installed_gb else None,
                          limits[1] if limits and limits[1] else None) if gb]
    if not room or threads <= MIN_THREADS:
        return threads
    use = threads
    for row in estimate(found, threads, pc_quality, mesh_size, installed_gb, limits)["rows"]:
        if row["per_thread_gb"] > 0 and row["gb"] > min(room):
            use = min(use, int((min(room) - row["data_gb"]) / row["per_thread_gb"]))
    return max(MIN_THREADS, use)


def for_node(found, threads, pc_quality="ultra", mesh_size=3000000, installed_gb=None, limits=None):
    """estimate() of the task as it is sent: with the thread count of threads_to_use(). 'threads_set' holds the
    count that was asked for."""
    est = estimate(found, threads_to_use(found, threads, pc_quality, mesh_size, installed_gb, limits),
                   pc_quality, mesh_size, installed_gb, limits)
    est["threads_set"] = max(1, int(threads))
    return est


def summary(est, installed_gb=None, free_gb=None, limit_gb=None):
    """One line for the panel."""
    text = "%.0f GB needed" % est["peak_gb"]
    text += ", %.0f GB free." % free_gb if installed_gb and free_gb is not None else ". Node not reachable."
    if est["threads"] < est["threads_set"]:
        text += " Threads: %d of %d, to fit." % (est["threads"], est["threads_set"])
    if limit_gb and est["peak_gb"] > limit_gb:
        text += " Over the %.0f GB limit." % limit_gb
    if not est["masked"]:
        text += " No masks: rough estimate."
    return text


def memory_tooltip(est, installed_gb=None, limit_gb=None):
    lines = ["Peak of the task, reached in: %s." % est["step"]]
    if installed_gb:
        lines.append("The node has %.0f GB installed." % installed_gb)
    if limit_gb:
        lines.append("Limit: %.0f GB." % limit_gb)
    if est["threads"] < est["threads_set"]:
        lines.append("%d threads are used instead of %d: with more, a step that grows with threads would not fit. "
                     "Never fewer than %d." % (est["threads"], est["threads_set"], MIN_THREADS))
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
    elif max(est["rows"], key=lambda row: row["gb"])["per_thread_gb"] > 0:    # a step that only fewer threads lower
        lines.append("Fewer than %d threads are not used. It needs a node with more memory." % MIN_THREADS)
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


def check_runs():
    """[(run, threads, measured GB, estimated GB, step of the estimate)] for the runs the table was fitted on."""
    import json
    with open(os.path.join(HERE, "memory_runs.json")) as f:
        runs = json.load(f)["runs"]
    out = []
    for r in runs:
        est = estimate(dict(r["found"], masks=[], stored_gb=0.0), r["threads"], r["pc_quality"])
        out.append((r["run"], r["threads"], r["peak_gb"], est["peak_gb"], est["step"]))
    return out


if __name__ == "__main__":
    for row in check_runs():
        print("%-32s %3d threads   measured %5.1f GB   estimate %5.1f GB (%s)   %+5.1f" % (row + (row[3] - row[2],)))
