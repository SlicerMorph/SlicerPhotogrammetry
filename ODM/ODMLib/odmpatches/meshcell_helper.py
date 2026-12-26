"""Mesh cell size from the photos' own resolution (mounted into ODM as /code/opendm/meshcell.py).

ODM meshes the dense points with PoissonRecon at a fixed octree depth, so the finest
mesh cell is (longest side of the point cloud x 1.1) / 2^depth, whatever the photos can
resolve. On close-range specimen photos that cell is several times finer than the noise
of the dense points; the mesh then wraps the noise into crumpled flaps, which texturing
drops as unseen, leaving speckles.

The dense points come from depth maps, and their noise is about one depth-map pixel
projected onto the object. So the finest cell is set to

    cell = c x (size of one depth-map pixel on the object)

computed from the reconstruction itself: for every camera, the distance to the surface it
faces (median depth of the dense points that are inside its frame and turned towards it),
divided by its focal length in pixels, times the depth-map downscale of --pc-quality.
Cameras differ (distance, lens, sensor); every part of the surface holds points from all
of them, and the mesh has to tolerate the noisier ones, so the summary is the 75th
percentile over cameras, each weighted by how many points it faces: it follows the
coarser group as soon as that group contributes a quarter of the views, and ignores a
handful of distant overview shots.

--mesh-octree-depth stays the upper limit: the cell is never made finer than it allows.
c comes from the environment variable ODM_MESH_CELL_DEPTH_PIXELS (default below; 0 turns
this off). Anything missing or unexpected -> stock behaviour, with a warning in the log.
"""
import json, math, os
import numpy as np

DEFAULT_C = 1.25         # 1.25 reproduced the hand-set cells on TRIAL1 and UWBM_82710; 1.0 left slightly more crumpling
ENV = "ODM_MESH_CELL_DEPTH_PIXELS"
POISSON_SCALE = 1.1          # PoissonRecon's default --scale (cube side / longest side of the points)
SAMPLE = 300000              # dense points used to find each camera's distance
MIN_POINTS = 200             # a camera facing fewer sample points than this is not used
QUANTILE = 0.75

_T = {"char": "i1", "int8": "i1", "uchar": "u1", "uint8": "u1", "short": "i2", "int16": "i2", "ushort": "u2",
      "uint16": "u2", "int": "i4", "int32": "i4", "uint": "u4", "uint32": "u4", "float": "f4", "float32": "f4",
      "double": "f8", "float64": "f8"}


def _open_ply(path):
    """Memory-map the vertices of a binary little-endian PLY."""
    with open(path, "rb") as f:
        props, n, in_vertex, fmt = [], 0, False, None
        while True:
            line = f.readline().decode("ascii", "replace").strip()
            if line.startswith("format"): fmt = line.split()[1]
            elif line.startswith("element"):
                in_vertex = line.split()[1] == "vertex"
                if in_vertex: n = int(line.split()[2])
            elif line.startswith("property") and in_vertex:
                p = line.split(); props.append((p[-1], "<" + _T[p[1]]))
            elif line == "end_header": break
            elif line == "": raise ValueError("no PLY header")
        offset = f.tell()
    if fmt != "binary_little_endian" or n == 0: raise ValueError("unsupported PLY (%s, %d vertices)" % (fmt, n))
    return np.memmap(path, dtype=np.dtype(props), mode="r", offset=offset, shape=(n,))


def _rotation(rv):
    rv = np.asarray(rv, float); a = np.linalg.norm(rv)
    if a < 1e-12: return np.eye(3)
    k = rv / a; K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + math.sin(a) * K + (1 - math.cos(a)) * K @ K


def estimate(point_cloud, undistorted_reconstruction, resolution_level, undistorted_max=None):
    """Depth-map pixel size on the object and longest side of the point cloud, in reconstruction units.
    undistorted_max: longer side the photos were undistorted to. The cameras in the file keep their original size,
    and the resolution level counts halvings of the undistorted photo, so a photo written at half size and used at
    level 0 has depth-map pixels twice the camera's (2026-12-25: without this the cell came out half as large)."""
    v = _open_ply(point_cloud); n = len(v)
    lo, hi = np.full(3, np.inf), np.full(3, -np.inf)
    for s in range(0, n, 20000000):
        c = v[s:s + 20000000]
        for i, k in enumerate("xyz"):
            lo[i] = min(lo[i], float(c[k].min())); hi[i] = max(hi[i], float(c[k].max()))
    longest = float((hi - lo).max())
    sub = v[::max(1, n // SAMPLE)]
    P = np.stack([sub["x"], sub["y"], sub["z"]], 1).astype(float)
    names = v.dtype.names
    N = np.stack([sub["nx"], sub["ny"], sub["nz"]], 1).astype(float) if "nx" in names else None
    rec = json.load(open(undistorted_reconstruction))
    rec = rec[0] if isinstance(rec, list) else rec
    px, wt, groups = [], [], {}
    for shot in rec["shots"].values():
        cam = rec["cameras"][shot["camera"]]
        if cam.get("projection_type", "perspective") not in ("perspective", "brown", "simple_radial", "radial"): continue
        size = float(max(cam["width"], cam["height"])); focal = float(cam.get("focal", cam.get("focal_x", 0))) * size
        if focal <= 0: continue
        written = min(size, float(undistorted_max)) if undistorted_max else size          # longer side of the undistorted photo
        R = _rotation(shot["rotation"]); X = P @ R.T + np.asarray(shot["translation"], float)
        z = X[:, 2]; ok = z > 0
        u = focal * X[:, 0] / np.where(ok, z, 1); w = focal * X[:, 1] / np.where(ok, z, 1)
        ok &= (np.abs(u) < cam["width"] / 2.0) & (np.abs(w) < cam["height"] / 2.0)
        if N is not None: ok &= ((N @ R.T) * X).sum(1) < 0        # surface turned towards this camera
        if ok.sum() < MIN_POINTS: continue
        p = float(np.median(z[ok])) / (focal * written / size) * 2 ** resolution_level
        px.append(p); wt.append(int(ok.sum())); groups.setdefault(shot["camera"], []).append(p)
    if len(px) < 3: raise ValueError("only %d cameras face the dense points" % len(px))
    px, wt = np.array(px), np.array(wt, float); o = np.argsort(px); cw = np.cumsum(wt[o]) / wt.sum()
    pixel = float(px[o][min(np.searchsorted(cw, QUANTILE), len(px) - 1)])
    return dict(pixel=pixel, longest=longest, cameras=len(px), points=n,
                per_camera_model={k: (len(g), float(np.median(g))) for k, g in groups.items()},
                pixel_min=float(px.min()), pixel_median=float(np.median(px)), pixel_max=float(px.max()))


def depth_and_scale(longest, cell, stock_depth):
    """PoissonRecon --depth and --scale giving this finest cell; (stock_depth, None) if stock is already coarser."""
    stock_cell = longest * POISSON_SCALE / 2 ** stock_depth
    if cell <= stock_cell: return stock_depth, None, stock_cell
    depth = int(math.ceil(math.log(POISSON_SCALE * longest / cell, 2) - 1e-9))
    return depth, cell * 2 ** depth / longest, stock_cell


def _written_note(outputs, umax):
    """Says so when ODM undistorted the photos at a smaller size than the cameras'."""
    try:
        full = max(max(p.width, p.height) for p in outputs["reconstruction"].photos)
        return " as undistorted, which is at %d of their %d pixels" % (umax, full) if umax < full else ""
    except Exception:
        return ""


def choose(tree, args, outputs, stock_depth, log):
    """(depth, scale) for mesh.screened_poisson_reconstruction; scale None means stock."""
    try:
        c = float(os.environ.get(ENV, DEFAULT_C))
        if c <= 0:
            log.ODM_INFO("Mesh cell: %s=%s, using --mesh-octree-depth %s as is" % (ENV, c, stock_depth)); return stock_depth, None
        from opendm.utils import get_depthmap_resolution
        dres = get_depthmap_resolution(args, outputs["reconstruction"].photos); umax = outputs["undist_image_max_size"]
        level = 0 if umax <= dres else int(round(math.log(umax / float(dres)) / math.log(2)))
        e = estimate(tree.filtered_point_cloud, os.path.join(tree.opensfm, "undistorted", "reconstruction.json"), level, umax)
        fit = 1.0                                   # < 1 when the task's budget made the photos for the depth maps smaller (fitbudget.py)
        try:
            from opendm import objectcrop
            fit = min(1.0, max(0.05, float(objectcrop.scale(tree.openmvs))))
        except Exception:
            pass
        if fit < 1.0:
            log.ODM_INFO("Mesh cell: the depth maps were made at %.0f%% of full size to fit the task's budget, so one depth-map pixel on the object is "
                         "%.5g units and the cell %.5g instead of %.5g" % (100 * fit, e["pixel"] / fit, c * e["pixel"] / fit, c * e["pixel"]))
            e["pixel"] = e["pixel"] / fit
        cell = c * e["pixel"]; depth, scale, stock_cell = depth_and_scale(e["longest"], cell, stock_depth)
        log.ODM_INFO("Mesh cell: one depth-map pixel on the object is %.5g units (75th percentile of %d cameras, range %.5g-%.5g; "
                     "depth maps at 1/%d of the photos%s; by camera model: %s)" % (e["pixel"], e["cameras"], e["pixel_min"], e["pixel_max"],
                     2 ** level, _written_note(outputs, umax), "; ".join("%s: %d cameras, median %.5g" % (k, g[0], g[1]) for k, g in e["per_camera_model"].items())))
        if scale is None:
            log.ODM_INFO("Mesh cell: wanted %.5g (%s x pixel) but --mesh-octree-depth %d already gives %.5g; keeping it" % (cell, c, stock_depth, stock_cell))
        else:
            log.ODM_INFO("Mesh cell: %.5g units (%s x pixel) instead of %.5g from --mesh-octree-depth %d; PoissonRecon --depth %d --scale %.4f "
                         "(longest side of the points %.5g)" % (cell, c, stock_cell, stock_depth, depth, scale, e["longest"]))
        return depth, scale
    except Exception as ex:
        log.ODM_WARNING("Mesh cell: could not derive it from the reconstruction (%s); using --mesh-octree-depth %s as is" % (ex, stock_depth))
        return stock_depth, None
