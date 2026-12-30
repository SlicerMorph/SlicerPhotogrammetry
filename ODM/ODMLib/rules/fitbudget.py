#!/usr/bin/env python3
# SPDX-License-Identifier: BSD-2-Clause
# Copyright (c) 2024-2026, SlicerMorph Project
# Also built into the NodeODM image (SlicerMorph/photogrammetry-nodeodm).
"""fitbudget.py: make a task fit a disk budget and a memory budget with the smallest loss
(mounted at /code/opendm/fitbudget.py; pure Python, no ODM, OpenSfM, Docker or numpy needed, so the module can call
plan() before a task is sent). The mechanism behind "Use memory and disk more efficiently for large datasets".

The budgets are the task options --fit-disk-gb / --fit-memory-gb (ODM_FIT_DISK_GB / ODM_FIT_MEMORY_GB in ODM's
environment). Without them nothing here does anything.

What is given up, in this order (texture before geometry, geometry by the smallest factor that is needed):
  1. time: fewer threads in the depth-map call and in texturing, and the depth maps merged in groups (the pipeline's
     existing rules, here given the memory budget instead of the machine's memory);
  2. texture: texturing's memory is 15 GB + 16 bytes x faces x photos (+ threads). When that is over the memory
     budget, texrecon is given a thinned list of the photos, spread evenly around the object (thin()); geometry is
     untouched. Never fewer than TEXTURE_MIN_SHARE of the photos;
  3. geometry: the cut photos that the object crop writes for OpenMVS are written at a scale s <= 1. Depth-map
     pixels, their two sets on disk, the memory of the merge and, through the mesh cell, the faces all follow s^2;
     the mesh cell grows by 1/s. Texturing still reads the whole photos. s is the largest value at which the
     working folder fits the disk budget and (after 2.) texturing fits the memory budget. Never below SCALE_FLOOR:
     under it the plan says what cannot be met.

Rules used (the same as ODMLib/memory.py and the pipeline's helpers; all measured, see there):
  working folder  = 1.125 x (photos as stored + 4 MB per megapixel of object per photo + 46 bytes per depth pixel)
  texturing       = 15 GB + 16 bytes x faces x photos + 0.010 GB x megapixels x threads
  faces           = 1.4 per object pixel of one photo at depth-map scale, at most 2 x mesh-size
  depth-map call  = max(10, 0.0025 x photos x megapixels) + 0.028 x megapixels x threads   (megapixels of the cut photos)
  merge           = 1.05 x (3 GB + depth pixels x (28 + 40 x object share)); over budget it is done in groups
The rules are given RULE_SHARE of the memory budget; the rest is for what they do not count.

Measured (cloud node, 32 threads, 2026-12-25/26; the stages from the depth maps to texturing, same cameras):
  primate 720 photos, no budget (other run)        cell 0.077 mm, 5.7 M faces, memory 86 GB, folder 90 GB
  disk 60 GB, memory 100 GB (estimate only)        scale 0.74: cell 0.104 mm, 3.1 M faces, memory 53 GB, folder 49 GB, 34 min;
                                                   model 0.011 mm (median) / 0.07 mm (95%) from full detail
  disk 90 GB, memory 60 GB                         scale 0.96, texture from 450 of 720 photos, merge in 2 groups: memory 50 GB,
                                                   folder 79 GB, 62 min; model 0.006 / 0.037 mm from full detail (two full
                                                   runs differ by 0.008 / 0.05), texture of tooth rows and braincase the same
  mountain beaver 576 photos, disk 8.7 GB          scale 0.79: cell 0.154 instead of 0.122 mm, folder 8.2 GB; model 0.015 / 0.13 mm
  mountain beaver 576 photos, memory 22 GB         texture from 330 of 576 photos: texturing 10 GB instead of 20, texture the same
With TEXTURE_THREADS = 4 the 720-photo texturing took 32 min, with 16 (and 37 fewer photos) 14 min.
Not measured: texture from fewer than 57% of the photos (the floor is TEXTURE_MIN_SHARE = 50%); scales under 0.74.
"""
import math, os

SCALE_FLOOR = 0.5
TEXTURE_MIN_SHARE = 0.5
RULE_SHARE = 0.9
MIN_THREADS = 4
TEXTURE_THREADS = 16         # texturing keeps at least this many threads (fewer photos instead): with 4 it took twice as long
DISK_MARGIN = 1.125
DISK_BYTES_PER_DEPTH_PIXEL = 46.0
DISK_MB_PER_OBJECT_MEGAPIXEL = 4.0
DISK_BYTES_PER_CUT_PIXEL = 0.65     # the cut copies of the photos and masks (measured: 3.7 GB for 6.1e9 pixels)
DISK_SHARE_MEASURED = 0.95          # inside the task the folder's size is measured, not estimated: 5% is kept free
DISK_BYTES_PER_DEPTH_PIXEL_MEASURED = 49.0   # two sets of depth maps at their peak, without a margin (measured 46-49)
FACES_PER_OBJECT_PIXEL = 1.4
TEX_FIXED_GB = 15.0
TEX_BYTES_PER_FACE_PHOTO = 16.0
TEX_GB_PER_THREAD_PER_MEGAPIXEL = 0.010
DENSE_BASE_MIN = 10.0
DENSE_BASE_PER_PHOTO_MP = 0.0025
DENSE_PER_MP_THREAD = 0.028
MERGE_FIXED_GB = 3.0
MERGE_BYTES_PER_DEPTH_PIXEL = 28.0
MERGE_BYTES_PER_OBJECT_DEPTH_PIXEL = 40.0
GB = 2.0 ** 30


def budgets():
    """(disk GB, memory GB) the task was given; None where no limit was given."""
    def num(name):
        v = os.environ.get(name, "").strip()
        try:
            return float(v) if v and float(v) > 0 else None
        except ValueError:
            return None
    return num("ODM_FIT_DISK_GB"), num("ODM_FIT_MEMORY_GB")


def apply_memory_budget():
    """Give the pipeline's own memory rules the task's memory budget in place of the machine's memory: the depth-map
    thread cap, the merge (in groups when it does not fit) and the texturing thread cap. A value that is set
    already is left alone. Returns the memory the rules may use, or None."""
    _disk, memory = budgets()
    if memory is None:
        return None
    for name in ("ODM_DENSE_MEMORY_GB", "ODM_FUSE_MEMORY_GB", "ODM_TEXTURE_MEMORY_GB"):
        if not os.environ.get(name, "").strip():
            os.environ[name] = "%.2f" % (RULE_SHARE * memory)
    return RULE_SHARE * memory


def _faces(share, megapixels, level, scale, mesh_size):
    return min(2.0 * mesh_size, FACES_PER_OBJECT_PIXEL * share * megapixels * 1e6 * 4.0 ** (1 - level) * scale ** 2)


def working_folder_gb(photos, megapixels, share, cut_megapixels, level, scale, stored_gb):
    depth = DISK_BYTES_PER_DEPTH_PIXEL * photos * cut_megapixels * 1e6 / 4.0 ** level * scale ** 2 / GB
    return DISK_MARGIN * (stored_gb + DISK_MB_PER_OBJECT_MEGAPIXEL * photos * megapixels * share / 1024.0 + depth)


def texturing_gb(faces, photos, megapixels_max, threads):
    return TEX_FIXED_GB + TEX_BYTES_PER_FACE_PHOTO * faces * photos / GB + TEX_GB_PER_THREAD_PER_MEGAPIXEL * megapixels_max * threads


def plan(photos, megapixels, megapixels_max, share, cut_megapixels, cut_share, level=1, disk_gb=None, memory_gb=None,
         stored_gb=0.0, mesh_size=3000000, threads=32, disk_scale=None):
    """What a task will give up to fit its budgets, and what it is then expected to need.

    photos: number of photos; megapixels / megapixels_max: mean and largest size of the whole photos;
    share: part of a whole photo the masks keep; cut_megapixels: mean size of the photos cut to the rectangle around
    their mask (whole photos when there are no masks); cut_share: part of a cut photo the mask keeps;
    level: 1 for pc-quality ultra, 2 high, 3 medium, ...; stored_gb: photos and masks as stored.
    disk_scale: the scale the disk budget allows, when the caller knows it better (objectcrop.py, inside the task,
    measures what the working folder holds instead of estimating it; the scale is then usually a little larger).
    Returns scale (1.0 = full detail), texture_photos (how many photos texturing uses), cell_factor (mesh cell against
    full detail), expected disk_gb and memory per step, fits, and in 'why' the sentences that say what was done."""
    share = 0.5 if share is None else share
    cut_share = share if cut_share is None else cut_share
    why = []; cannot = []
    rule_gb = None if memory_gb is None else RULE_SHARE * memory_gb
    disk_at = lambda s: working_folder_gb(photos, megapixels, share, cut_megapixels, level, s, stored_gb)
    scale = 1.0
    # --- disk: only the depth maps can give
    if disk_gb is not None and (disk_at(1.0) > disk_gb if disk_scale is None else disk_scale < 1.0):
        fixed = disk_at(0.0)
        s2 = (disk_gb - fixed) / (disk_at(1.0) - fixed)
        s = (math.sqrt(s2) if s2 > 0 else 0.0) if disk_scale is None else float(disk_scale)
        scale = max(SCALE_FLOOR, math.floor(s * 1000) / 1000.0)
        why.append("depth maps at %.0f%% of full size so that the working folder fits %.4g GB (about %.0f GB at full size)"
                   % (100 * scale, disk_gb, disk_at(1.0)))
        if s < SCALE_FLOOR:
            cannot.append("disk: about %.0f GB are needed even with the depth maps at %.0f%%" % (disk_at(SCALE_FLOOR), 100 * SCALE_FLOOR))
    # --- memory: texture first, then geometry
    texture_photos = photos
    per_thread = TEX_GB_PER_THREAD_PER_MEGAPIXEL * megapixels_max
    if rule_gb is not None:
        base = lambda s, n: TEX_FIXED_GB + TEX_BYTES_PER_FACE_PHOTO * _faces(share, megapixels, level, s, mesh_size) * n / GB
        tex_threads_kept = min(threads, TEXTURE_THREADS)
        room = rule_gb - tex_threads_kept * per_thread
        floor_n = int(math.ceil(TEXTURE_MIN_SHARE * photos))
        per_photo = TEX_BYTES_PER_FACE_PHOTO * _faces(share, megapixels, level, scale, mesh_size) / GB
        if base(scale, photos) > room and (room - TEX_FIXED_GB) // per_photo < floor_n:
            tex_threads_kept = min(threads, MIN_THREADS)                # time is given up before geometry
            room = rule_gb - tex_threads_kept * per_thread
        if base(scale, photos) > room:
            n = int((room - TEX_FIXED_GB) // per_photo) if room > TEX_FIXED_GB else 0
            texture_photos = max(floor_n, min(photos, n))
            why.append("texture from %d of the %d photos, spread evenly around the object, so that texturing fits %.4g GB of memory "
                       "(about %.0f GB with all photos)" % (texture_photos, photos, memory_gb, base(scale, photos) + tex_threads_kept * per_thread))
            if base(scale, texture_photos) > room:                      # still over: geometry gives the rest
                lo, hi = 0.0, scale
                for _ in range(40):
                    mid = (lo + hi) / 2.0
                    if base(mid, texture_photos) <= room: lo = mid
                    else: hi = mid
                s = math.floor(lo * 1000) / 1000.0
                if s < SCALE_FLOOR:
                    cannot.append("memory: texturing needs about %.0f GB even with half of the photos and the depth maps at %.0f%%"
                                  % (base(SCALE_FLOOR, texture_photos) + tex_threads_kept * per_thread, 100 * SCALE_FLOOR))
                scale = max(SCALE_FLOOR, s)
                why.append("depth maps at %.0f%% of full size so that texturing fits %.4g GB of memory with %d photos"
                           % (100 * scale, memory_gb, texture_photos))
        dense_floor = max(DENSE_BASE_MIN, DENSE_BASE_PER_PHOTO_MP * photos * cut_megapixels * scale ** 2 * 4.0 ** (1 - level)) \
            + DENSE_PER_MP_THREAD * cut_megapixels * scale ** 2 * 4.0 ** (1 - level) * MIN_THREADS
        if dense_floor > rule_gb:
            cannot.append("memory: the depth-map call needs about %.0f GB with %d threads" % (dense_floor, MIN_THREADS))
    # --- what the task is then expected to need
    faces = _faces(share, megapixels, level, scale, mesh_size)
    tex_threads = threads
    if rule_gb is not None:
        tex_threads = int(max(1, min(threads, (rule_gb - (texturing_gb(faces, texture_photos, megapixels_max, 0))) // per_thread)))
    depth_px = photos * cut_megapixels * 1e6 / 4.0 ** level * scale ** 2
    merge = 1.05 * (MERGE_FIXED_GB + depth_px * (MERGE_BYTES_PER_DEPTH_PIXEL + MERGE_BYTES_PER_OBJECT_DEPTH_PIXEL * cut_share) / GB)
    in_groups = rule_gb is not None and merge > rule_gb
    if in_groups:
        why.append("depth maps merged in groups so that the merge fits %.4g GB of memory (about %.0f GB at once); this takes longer"
                   % (memory_gb, merge))
    return dict(scale=scale, cell_factor=1.0 / scale, texture_photos=texture_photos, photos=photos,
                disk_gb=disk_at(scale), disk_full_gb=disk_at(1.0),
                faces=faces, texturing_gb=texturing_gb(faces, texture_photos, megapixels_max, tex_threads), texturing_threads=tex_threads,
                texturing_full_gb=texturing_gb(_faces(share, megapixels, level, 1.0, mesh_size), photos, megapixels_max, threads),
                merge_gb=min(merge, rule_gb) if in_groups else merge, merge_in_groups=in_groups,
                fits=not cannot, cannot=cannot, why=why, changed=bool(scale < 1.0 or texture_photos < photos))


# ---------------------------------------------------------------- texture from fewer photos
def thin(centres, n):
    """Indices of n of the cameras, spread as evenly as their positions allow (each next one is the camera farthest
    from those already taken, starting from the one farthest from the middle). centres: list of (x, y, z)."""
    m = len(centres)
    if n >= m:
        return list(range(m))
    c = [sum(p[k] for p in centres) / m for k in range(3)]
    d2 = lambda a, b: (a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2
    first = max(range(m), key=lambda i: d2(centres[i], c))
    taken = [first]; near = [d2(p, centres[first]) for p in centres]
    while len(taken) < n:
        i = max(range(m), key=lambda j: near[j]); taken.append(i)
        for j in range(m):
            v = d2(centres[j], centres[i])
            if v < near[j]: near[j] = v
    return sorted(taken)


def thin_nvm(nvm, out, n):
    """Write an NVM file with n of the cameras of <nvm> (same folder, so the photo paths still hold) and no points.
    Returns how many cameras it holds."""
    with open(nvm) as f:
        lines = f.read().split("\n")
    k = next(i for i, l in enumerate(lines) if l.strip() and l.strip() != "NVM_V3" and not l.startswith("NVM_V3"))
    count = int(lines[k].split()[0]); cams = [l for l in lines[k + 1:k + 1 + count] if l.strip()]
    centres = []
    for l in cams:
        p = l.split()                                         # name focal qw qx qy qz cx cy cz radial 0
        centres.append((float(p[-5]), float(p[-4]), float(p[-3])))
    keep = thin(centres, n)
    with open(out, "w") as f:
        f.write("NVM_V3\n\n%d\n" % len(keep))
        for i in keep:
            f.write(cams[i] + "\n")
        f.write("\n0\n")
    return len(keep)


def ply_faces(path):
    with open(path, "rb") as f:
        for _ in range(60):
            l = f.readline().decode("ascii", "replace").strip()
            if l.startswith("element face"): return int(l.split()[-1])
            if l == "end_header": break
    return 0


def texture_cameras(nvm, model, photos, undistorted_max=None, log=None):
    """(camera list for texrecon, photo list for the texturing thread rule).
    The camera list is <nvm> itself, or a thinned copy beside it when texturing with every photo would not fit the
    memory budget (the mesh is made by now, so its real face count is used). photos: ODM's photo list."""
    say = (lambda m: log.ODM_INFO("[fit budget] " + m)) if log else (lambda m: print("[fit budget] " + m, flush=True))
    try:
        _disk, memory = budgets()
        if memory is None:
            return nvm, photos
        with open(nvm) as f:
            head = f.read(4096).split("\n")
        n_all = int(next(l for l in head if l.strip() and not l.startswith("NVM_V3")).split()[0])
        megapixels_max = max(p.width * p.height * (min(1.0, float(undistorted_max) / max(p.width, p.height)) ** 2 if undistorted_max else 1.0)
                             for p in photos) / 1e6
        faces = ply_faces(model); rule_gb = RULE_SHARE * memory
        per_photo = TEX_BYTES_PER_FACE_PHOTO * faces / GB
        per_thread = TEX_GB_PER_THREAD_PER_MEGAPIXEL * megapixels_max
        room = rule_gb - TEX_FIXED_GB - min(TEXTURE_THREADS, os.cpu_count() or TEXTURE_THREADS) * per_thread
        if not faces or per_photo * n_all <= room:
            return nvm, photos
        if room // per_photo < math.ceil(TEXTURE_MIN_SHARE * n_all):      # few threads before fewer than half of the photos
            room = rule_gb - TEX_FIXED_GB - MIN_THREADS * per_thread
            if per_photo * n_all <= room:
                return nvm, photos
        n = max(int(math.ceil(TEXTURE_MIN_SHARE * n_all)), int(room // per_photo) if room > 0 else 0)
        out = os.path.join(os.path.dirname(os.path.abspath(nvm)), "reconstruction_texture.nvm")
        kept = thin_nvm(nvm, out, min(n_all, n))
        say("texture from %d of the %d photos, spread evenly around the object: %d faces x %d photos would need about %.0f GB of memory, "
            "the task may use %.0f GB; geometry is not changed" % (kept, n_all, faces, n_all, TEX_FIXED_GB + per_photo * n_all, memory))
        if per_photo * kept > room:
            say("WARNING: texturing is still expected to need about %.0f GB with %d photos" % (TEX_FIXED_GB + per_photo * kept, kept))
        return out, list(photos)[:kept]
    except Exception as e:
        say("WARNING: could not thin the photos for texturing (%s); all are used" % e)
        return nvm, photos
