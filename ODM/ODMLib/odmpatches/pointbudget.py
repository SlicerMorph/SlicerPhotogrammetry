"""SlicerPhotogrammetry point budget: hand PoissonRecon one weighted point per mesh cell instead of every fused point.

The fused dense cloud holds several points per mesh cell (about 5 per cell-sized voxel on every session measured,
whatever the specimen, because the cell is tied to the depth-map pixel and the points come from depth-map pixels).
PoissonRecon reads and sorts all of them although its finest cell cannot resolve them apart. Here the points that
fall in the same voxel (side = FRACTION x the finest Poisson cell) and whose normals point into the same octant are
replaced by their average position, normal and colour, and the number of points merged is kept as that point's
weight (the normal's length, used by PoissonRecon --confidence 1), so the total weight of every piece of surface is
what it was. The two faces of a thin wall are never merged (different normal octants).

It runs AFTER ODM's point filter (FPCFilter) on purpose: that filter judges a point by the distances to its
neighbours, and on voxel-averaged points it lets near-surface floaters through (measured: mesh visibly rougher).

Nothing here is specimen specific: the voxel is a fraction of the cell PoissonRecon is about to use.

Environment: ODM_POINT_BUDGET = voxel side as a fraction of the finest Poisson cell (default 1.0; 0 switches it off).
"""
import os, math, time
import numpy as np

ENV = "ODM_POINT_BUDGET"
DEFAULT_FRACTION = 1.0
POISSON_SCALE = 1.1          # PoissonRecon's default --scale
MIN_POINTS = 2000000         # below this the reduction saves nothing worth the extra file
CHUNK = 4000000

_T = {"char": "i1", "int8": "i1", "uchar": "u1", "uint8": "u1", "short": "i2", "int16": "i2", "ushort": "u2",
      "uint16": "u2", "int": "i4", "int32": "i4", "uint": "u4", "uint32": "u4", "float": "f4", "float32": "f4",
      "double": "f8", "float64": "f8"}
_N = {"i1": "char", "u1": "uchar", "i2": "short", "u2": "ushort", "i4": "int", "u4": "uint", "f4": "float", "f8": "double"}


def open_ply(path):
    """Memory-map the vertices of a binary little-endian PLY that holds vertices only."""
    with open(path, "rb") as f:
        props, n, in_vertex, fmt, other = [], 0, False, None, False
        while True:
            line = f.readline().decode("ascii", "replace").strip()
            if line.startswith("format"): fmt = line.split()[1]
            elif line.startswith("element"):
                in_vertex = line.split()[1] == "vertex"
                if in_vertex: n = int(line.split()[2])
                elif int(line.split()[2]) > 0: other = True
            elif line.startswith("property") and in_vertex:
                p = line.split(); props.append((p[-1], "<" + _T[p[1]]))
            elif line == "end_header": break
            elif line == "": raise ValueError("no PLY header")
        offset = f.tell()
    if fmt != "binary_little_endian" or n == 0 or other: raise ValueError("unsupported PLY (%s, %d vertices)" % (fmt, n))
    return np.memmap(path, dtype=np.dtype(props), mode="r", offset=offset, shape=(n,))


def _header(dtype, n, size=0):
    """PLY header; with size, padded to exactly that many bytes (inside the comment line)."""
    def make(pad):
        h = "ply\nformat binary_little_endian 1.0\ncomment SlicerPhotogrammetry point budget%s\nelement vertex %d\n" % (" " * pad, n)
        for name in dtype.names: h += "property %s %s\n" % (_N[dtype[name].str[1:]], name)
        return (h + "end_header\n").encode()
    h = make(0)
    return make(size - len(h)) if size > len(h) else h


# ---- workers (forked; they read the globals set by reduce)
_G = {}


def _bbox(se):
    c = _G["v"][se[0]:se[1]]
    return [float(c[k].min()) for k in "xyz"], [float(c[k].max()) for k in "xyz"]


def _keys(se):
    """Voxel key (with the normal's octant) and slab number of every point of one stretch of the file."""
    s, e = se; c = _G["v"][s:e]; lo, voxel, ax, per = _G["lo"], _G["voxel"], _G["axes"], _G["per_slab"]
    k = np.zeros(e - s, np.int64); first = None
    for a in ax:                                   # the longest axis first: slabs are stretches of it
        i = np.floor((c["xyz"[a]].astype(np.float64) - lo[a]) / voxel).astype(np.int64)
        if first is None: first = i
        k = (k << 20) | i
    k = (k << 3) | ((c["nx"] < 0).astype(np.int64) << 2) | ((c["ny"] < 0).astype(np.int64) << 1) | (c["nz"] < 0).astype(np.int64)
    _G["key"][s:e] = k; slab = (first // per).astype(np.uint16); _G["slab"][s:e] = slab
    return np.bincount(slab, minlength=_G["slabs"])


def _slab(ab):
    """All points of one slab -> one weighted point per voxel and octant."""
    a, b = ab
    if a == b: return np.empty(0, _G["v"].dtype)
    idx = np.sort(np.asarray(_G["order"][a:b])); rec = _G["v"][idx]; key = np.asarray(_G["key"])[idx]; del idx
    o = np.argsort(key, kind="stable"); key = key[o]
    start = np.flatnonzero(np.concatenate(([True], key[1:] != key[:-1]))); del key
    cnt = np.diff(np.concatenate((start, [b - a]))).astype(np.float64); out = np.empty(len(start), rec.dtype); mean = {}
    for name in rec.dtype.names:
        col = rec[name][o].astype(np.float64)
        if name == "views": out[name] = np.maximum.reduceat(col, start)
        else: mean[name] = np.add.reduceat(col, start) / cnt
    l = np.sqrt(mean["nx"] ** 2 + mean["ny"] ** 2 + mean["nz"] ** 2); l[l == 0] = 1.0
    w = cnt * _G["nfac"] / l                       # normal length = number of points merged, in PoissonRecon's units
    for name in mean:
        m = mean[name] * w if name in ("nx", "ny", "nz") else mean[name]
        out[name] = np.round(m) if rec.dtype[name].kind in "ui" else m
    return out


def reduce(src, dst, voxel, nfac, workers=1, log=None):
    """Write dst: one point per occupied voxel and normal octant, normal length = points merged x nfac. Returns (n in, n out)."""
    import multiprocessing as mp
    v = open_ply(src); n = len(v)
    for k in ("x", "y", "z", "nx", "ny", "nz"):
        if k not in v.dtype.names: raise ValueError("point cloud has no %s" % k)
    workers = max(1, min(int(workers), 32, n // CHUNK + 1)); tmp = dst + ".tmp"
    spans = [(s, min(n, s + CHUNK)) for s in range(0, n, CHUNK)]
    _G.clear(); _G.update(v=v)
    ctx = mp.get_context("fork")
    with ctx.Pool(workers) as pool: bb = pool.map(_bbox, spans)
    lo = np.min([b[0] for b in bb], 0); hi = np.max([b[1] for b in bb], 0)
    nvox = np.floor((hi - lo) / voxel).astype(np.int64) + 1
    if nvox.max() >= 1 << 20: raise ValueError("voxel too small for this cloud (%d voxels on the longest side)" % nvox.max())
    axes = [int(a) for a in np.argsort(-nvox)]; slabs = int(min(4 * workers, nvox[axes[0]], 60000)); per = int(math.ceil(nvox[axes[0]] / float(slabs)))
    slabs = int(math.ceil(nvox[axes[0]] / float(per)))
    try:
        key = np.lib.format.open_memmap(tmp + ".key", mode="w+", dtype=np.int64, shape=(n,))
        slab = np.lib.format.open_memmap(tmp + ".slab", mode="w+", dtype=np.uint16, shape=(n,))
        _G.update(lo=lo, voxel=float(voxel), axes=axes, per_slab=per, slabs=slabs, key=key, slab=slab, nfac=float(nfac))
        with ctx.Pool(workers) as pool: hist = np.sum(pool.map(_keys, spans), 0)
        order = np.lib.format.open_memmap(tmp + ".order", mode="w+", dtype=np.int64, shape=(n,))
        order[:] = np.argsort(slab, kind="stable")           # 16-bit keys: radix sort
        _G.update(order=order); ends = np.cumsum(hist); starts = ends - hist
        m = 0
        with ctx.Pool(workers) as pool, open(dst, "wb") as f:
            room = len(_header(v.dtype, n)); f.write(b" " * room)           # room for the header, written below with the true count
            for part in pool.imap(_slab, list(zip(starts.tolist(), ends.tolist()))):
                part.tofile(f); m += len(part)
        with open(dst, "r+b") as f: f.write(_header(v.dtype, m, room))
    finally:
        _G.clear()
        for s in (".key", ".slab", ".order"):
            try: os.remove(tmp + s)
            except OSError: pass
    return n, m


def prepare(in_ply, out_ply, depth, scale, threads, log):
    """For mesh.screened_poisson_reconstruction: (point file, --scale, extra PoissonRecon arguments), or None to leave its call as it is."""
    try:
        f = float(os.environ.get(ENV, DEFAULT_FRACTION))
        if f <= 0:
            log.ODM_INFO("Point budget: %s=%s, PoissonRecon gets every point" % (ENV, f)); return None
        t0 = time.time(); v = open_ply(in_ply); n = len(v)
        if n < MIN_POINTS or "nx" not in v.dtype.names: return None
        lo = np.full(3, np.inf); hi = np.full(3, -np.inf)
        for s in range(0, n, 20000000):
            c = v[s:s + 20000000]
            for i, k in enumerate("xyz"): lo[i] = min(lo[i], float(c[k].min())); hi[i] = max(hi[i], float(c[k].max()))
        longest = float((hi - lo).max()); del v
        cell = (scale if scale else POISSON_SCALE) * longest / 2 ** int(depth)      # the finest cell PoissonRecon would use on these points
        # PoissonRecon maps the points into a unit cube of side (scale x longest side) and multiplies the normals by that side,
        # so a normal written with length w / (cell x 2^depth) arrives with length w
        n_in, n_out = reduce(in_ply, out_ply, f * cell, 1.0 / (cell * 2 ** int(depth)), threads)
        r = open_ply(out_ply); lo = np.array([float(r[k].min()) for k in "xyz"]); hi = np.array([float(r[k].max()) for k in "xyz"]); del r
        new_scale = cell * 2 ** int(depth) / float((hi - lo).max())                   # same finest cell on the reduced points
        log.ODM_INFO("Point budget: %d -> %d points for PoissonRecon (%.1f per voxel of %.5g = %s x the mesh cell %.5g), weights kept as "
                     "normal length, %.0f s" % (n_in, n_out, n_in / float(max(1, n_out)), f * cell, f, cell, time.time() - t0))
        return out_ply, new_scale, "--confidence 1 "
    except Exception as ex:
        log.ODM_WARNING("Point budget: not applied (%s); PoissonRecon gets every point" % ex)
        try: os.remove(out_ply)
        except OSError: pass
        return None
