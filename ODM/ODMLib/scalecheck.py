"""Check a finished reconstruction against the scale markers (numpy only, no Slicer dependency).

The markers of the set that gave the scale are triangulated from the FINAL cameras of the
reconstruction (opensfm/reconstruction.json in the downloaded results) and compared with the
target's design:

  size          a similarity transform (rotation, translation, scale) is fitted on the flat
                markers; its scale says how much too large or small the model is;
  height        the sticks are not part of that fit: how their heights come out against the
                design shows a model stretched along the turntable axis;
  handedness    flat markers are coplanar and fit a mirrored model just as well, so which side
                of the plate the sticks come out on is what shows a mirrored model;
  stick moved   the largest distance of a stick marker from its design position.

Markers that were used as ground control points are not independent evidence of the model's
accuracy; the check is there to catch a stretched, mirrored or wrongly scaled model.
"""

import json

import numpy as np

# Limits, as fractions and mm. Starting points that still need data (AUTO_GCP_DESIGN.md, section 8).
SCALE_GOOD, SCALE_FAIL = 0.002, 0.005        # |size error|
HEIGHT_GOOD, HEIGHT_FAIL = 0.01, 0.02        # |stick height error against height|
RESIDUAL_GOOD_MM, RESIDUAL_FAIL_MM = 1.5, 3.0  # largest stick residual
MIN_VIEWS = 3            # photos a marker must be seen in to be triangulated
MIN_FIT_MARKERS = 3      # flat markers needed for the similarity fit
MIN_HEIGHT_MM = 5.0      # a marker this far off the flat markers' plane counts for height and side

PASSED, WARNING, FAILED, NOT_POSSIBLE = "passed", "warning", "failed", "not_possible"


# ------------------------------------------------------------------------------ cameras
def _rodrigues(r):
    r = np.asarray(r, float)
    a = np.linalg.norm(r)
    if a < 1e-12:
        return np.eye(3)
    k = r / a
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(a) * K + (1 - np.cos(a)) * (K @ K)


class Camera:
    """One OpenSfM camera ('perspective' or 'brown'); pixel <-> ray in the camera frame."""

    def __init__(self, d):
        self.type = d["projection_type"]
        if self.type not in ("perspective", "brown"):
            raise ValueError(f"camera model '{self.type}' is not supported by the scale check")
        self.w, self.h = float(d["width"]), float(d["height"])
        self.size = max(self.w, self.h)
        if self.type == "perspective":
            self.fx = self.fy = float(d["focal"])
            self.cx = self.cy = 0.0
            self.k = (float(d.get("k1", 0.0)), float(d.get("k2", 0.0)), 0.0)
            self.p = (0.0, 0.0)
        else:
            self.fx, self.fy = float(d["focal_x"]), float(d["focal_y"])
            self.cx, self.cy = float(d.get("c_x", 0.0)), float(d.get("c_y", 0.0))
            self.k = (float(d.get("k1", 0.0)), float(d.get("k2", 0.0)), float(d.get("k3", 0.0)))
            self.p = (float(d.get("p1", 0.0)), float(d.get("p2", 0.0)))

    def _distort(self, x, y):
        r2 = x * x + y * y
        radial = 1 + r2 * (self.k[0] + r2 * (self.k[1] + r2 * self.k[2]))
        p1, p2 = self.p
        return (x * radial + 2 * p1 * x * y + p2 * (r2 + 2 * x * x),
                y * radial + p1 * (r2 + 2 * y * y) + 2 * p2 * x * y)

    def project(self, X):
        """Pixel of a point given in the camera frame."""
        xd, yd = self._distort(X[0] / X[2], X[1] / X[2])
        return np.array([(self.fx * xd + self.cx) * self.size - 0.5 + self.w / 2.0,
                         (self.fy * yd + self.cy) * self.size - 0.5 + self.h / 2.0])

    def ray(self, pixel):
        """Direction in the camera frame (z = 1) of a pixel."""
        xd = ((pixel[0] + 0.5 - self.w / 2.0) / self.size - self.cx) / self.fx
        yd = ((pixel[1] + 0.5 - self.h / 2.0) / self.size - self.cy) / self.fy
        x, y = xd, yd
        for _ in range(30):     # undo the lens distortion
            dx, dy = self._distort(x, y)
            x, y = x - (dx - xd), y - (dy - yd)
        return np.array([x, y, 1.0])


def read_reconstruction(path):
    """({photo: (R, t, Camera)}) of the largest reconstruction in an OpenSfM reconstruction.json:
    a point X of the model is at R X + t in the camera's frame."""
    with open(path) as f:
        recs = json.load(f)
    rec = max(recs, key=lambda r: len(r.get("shots", {})))
    cameras = {name: Camera(c) for name, c in rec["cameras"].items()}
    return {name: (_rodrigues(s["rotation"]), np.asarray(s["translation"], float), cameras[s["camera"]])
            for name, s in rec["shots"].items()}


# ------------------------------------------------------------------------------ markers
def marker_centre(corners):
    """Centre of a marker as the intersection of its diagonals (exact under perspective)."""
    (x1, y1), (x2, y2), (x3, y3), (x4, y4) = [tuple(map(float, c)) for c in corners]
    d = (x1 - x3) * (y2 - y4) - (y1 - y3) * (x2 - x4)
    if abs(d) < 1e-9:
        return np.array([(x1 + x2 + x3 + x4) / 4.0, (y1 + y2 + y3 + y4) / 4.0])
    a, b = x1 * y3 - y1 * x3, x2 * y4 - y2 * x4
    return np.array([(a * (x2 - x4) - (x1 - x3) * b) / d, (a * (y2 - y4) - (y1 - y3) * b) / d])


def observations(images):
    """{marker id: [(photo, pixel of its centre)]} from the 'images' of markers.json."""
    obs = {}
    for photo, markers in images.items():
        for mid, corners in markers.items():
            obs.setdefault(int(mid), []).append((photo, marker_centre(corners)))
    return obs


def triangulate(views, shots):
    """(point in the model, reprojection errors in px of the views used) from [(photo, pixel)],
    or (None, []) when fewer than MIN_VIEWS photos of the reconstruction see it. A view that
    disagrees with the others (a misread marker) is dropped."""
    rays = []
    for photo, px in views:
        if photo in shots:
            R, t, cam = shots[photo]
            d = R.T @ cam.ray(px)
            rays.append((photo, np.asarray(px, float), -R.T @ t, d / np.linalg.norm(d)))
    while len(rays) >= MIN_VIEWS:
        A, b = np.zeros((3, 3)), np.zeros(3)
        for _, _, c, d in rays:
            M = np.eye(3) - np.outer(d, d)
            A += M
            b += M @ c
        X = np.linalg.solve(A, b)
        err = []
        for photo, px, _, _ in rays:
            R, t, cam = shots[photo]
            xc = R @ X + t
            err.append(np.linalg.norm(cam.project(xc) - px) if xc[2] > 0 else np.inf)
        err = np.array(err)
        typical = np.median(err)
        worst = int(np.argmax(err))
        if len(rays) > MIN_VIEWS and err[worst] > max(4.0 * typical, 0.002 * shots[rays[0][0]][2].size):
            rays.pop(worst)
            continue
        return X, err
    return None, []


def similarity(src, dst):
    """(scale, R, t) with dst ~ scale * R @ src + t, R a rotation (never a mirror)."""
    src, dst = np.asarray(src, float), np.asarray(dst, float)
    ms, md = src.mean(0), dst.mean(0)
    a, b = src - ms, dst - md
    U, S, Vt = np.linalg.svd(b.T @ a / len(src))
    D = np.diag([1.0, 1.0, np.sign(np.linalg.det(U @ Vt))])
    R = U @ D @ Vt
    s = float(np.trace(np.diag(S) @ D) / (a ** 2).sum() * len(src))
    return s, R, md - s * R @ ms


# -------------------------------------------------------------------------------- check
def check(images, layout, shots, height_ids=None, stick_of=None):
    """Compare the reconstruction's cameras with the markers.

    images      'images' of the scale set's markers.json ({photo: {id: corners}})
    layout      {id: (x, y, z)} design positions, in mm
    shots       read_reconstruction(...)
    height_ids  ids that are NOT used for the fit and check height and handedness (the sticks);
                None: every marker is used for the fit and only the size is checked.
    stick_of    {marker id: its stick}, so that the two sides of a stick are counted once

    Returns a dict: status (passed / warning / failed / not_possible), message (one line),
    and the numbers: size_error, height_error, wrong_side (ids), largest_residual_mm, sticks,
    flat_markers, residuals_mm {id: mm}, reprojection_px.
    """
    layout = {int(i): np.asarray(p, float) for i, p in layout.items()}
    height_ids = {int(i) for i in (height_ids or ())}
    found, reproj = {}, []
    for mid, views in observations(images).items():
        if mid in layout:
            X, err = triangulate(views, shots)
            if X is not None:
                found[mid] = X
                reproj += [e for e in err if np.isfinite(e)]
    fit = sorted(i for i in found if i not in height_ids)
    out = {"status": NOT_POSSIBLE, "flat_markers": len(fit), "sticks": 0, "size_error": None, "height_error": None,
           "wrong_side": [], "largest_residual_mm": None, "residuals_mm": {},
           "reprojection_px": round(float(np.median(reproj)), 2) if reproj else None}
    if len(fit) < MIN_FIT_MARKERS:
        out["message"] = (f"Scale check not possible: only {len(fit)} of the scale markers could be located "
                          "from the final cameras.")
        return out
    s, R, t = similarity([found[i] for i in fit], [layout[i] for i in fit])
    placed = {i: s * R @ found[i] + t for i in found}
    out["size_error"] = 1.0 / s - 1.0           # the model is this much too large (+) or small (-)
    out["flat_residual_mm"] = round(float(np.sqrt(np.mean([np.sum((placed[i] - layout[i]) ** 2) for i in fit]))), 3)

    # the flat markers' plane, from the design: height is measured along its normal
    P = np.array([layout[i] for i in fit])
    normal = np.linalg.svd(P - P.mean(0))[2][-1]
    high = [i for i in sorted(found) if i in height_ids and abs((layout[i] - P.mean(0)) @ normal) >= MIN_HEIGHT_MM]
    sticks = [i for i in sorted(found) if i in height_ids]
    out["sticks"] = len(sticks)
    out["residuals_mm"] = {i: round(float(np.linalg.norm(placed[i] - layout[i])), 2) for i in sticks}
    verdict, parts = PASSED, [f"size {100 * out['size_error']:+.2f} %"]

    def worse(level):
        nonlocal verdict
        if level == FAILED or (level == WARNING and verdict == PASSED):
            verdict = level

    e = abs(out["size_error"])
    worse(FAILED if e > SCALE_FAIL else WARNING if e > SCALE_GOOD else PASSED)
    if high:
        want = np.array([(layout[i] - P.mean(0)) @ normal for i in high])
        got = np.array([(placed[i] - P.mean(0)) @ normal for i in high])
        out["wrong_side"] = [i for i, w, g in zip(high, want, got) if np.sign(w) != np.sign(g)]
        if out["wrong_side"]:
            worse(FAILED)
            parts.append("the sticks are on the wrong side of the plate: the model is mirrored")
        else:
            out["height_error"] = float(want @ got / (want @ want) - 1.0)
            h = abs(out["height_error"])
            worse(FAILED if h > HEIGHT_FAIL else WARNING if h > HEIGHT_GOOD else PASSED)
            parts.append(f"height {100 * out['height_error']:+.1f} %")
            out["largest_residual_mm"] = max(out["residuals_mm"].values())
            r = out["largest_residual_mm"]
            worse(FAILED if r > RESIDUAL_FAIL_MM else WARNING if r > RESIDUAL_GOOD_MM else PASSED)
            if r > RESIDUAL_GOOD_MM:
                worst = max(out["residuals_mm"], key=out["residuals_mm"].get)
                parts.append(f"marker {worst} is {r:.1f} mm from its place")
        n = len({(stick_of or {}).get(i, i) for i in high})
        parts.append(f"{n} stick{'s' if n != 1 else ''}")
    else:
        parts.append("height and handedness not checked (no sticks)")
    out["status"] = verdict
    word = {PASSED: "passed", WARNING: "needs a look", FAILED: "FAILED"}[verdict]
    out["message"] = f"Scale check {word}: " + ", ".join(parts)
    return out


def check_files(markers_path, reconstruction_path):
    """`check` for a set's markers.json (with a target) and a downloaded reconstruction.json."""
    with open(markers_path) as f:
        markers = json.load(f)
    target = markers.get("target") or {}
    layout = target.get("layout") or {}
    sticks = {s["id"]: s.get("stick", s["id"]) for s in target.get("sticks", [])}
    return check(markers.get("images", {}), layout, read_reconstruction(reconstruction_path), list(sticks), sticks)
