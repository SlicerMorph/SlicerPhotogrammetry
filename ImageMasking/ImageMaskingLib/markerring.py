"""Scale markers of one image set (no Slicer dependency).

Two kinds of target are read:

* a plain ArUco dictionary: every decoded marker is reported; where the markers are in space
  is told to the ODM module by a layout file;
* a marker ring with plug-in sticks (a target file such as Resources/MarkerTargets/
  turntable_ring.json, written by MarkerTarget/ring/make_marker_ring.py). The ring's flat
  markers have fixed positions. Sticks can go in any rim hole, facing either way. From the
  photos of ONE set this module
    1. detects the markers (dark-on-light or light-on-dark),
    2. keeps the flat markers that fit the ring (another target with the same ids does not),
    3. calibrates the camera and locates the ring in each photo from the flat markers,
    4. triangulates each stick marker in the ring's frame, and
    5. matches it to a hole and a facing direction.
  The layout it returns holds DESIGN coordinates: the triangulated positions only decide
  which hole and facing it is, so errors of the photos cannot leak into the ground control
  points.

Frame and hole geometry come from the target file. A stick seated normally has its FRONT id
on the -v side of the hole axis. The tang is a plain rectangle, 'tang_offset' off the axis,
so a stick also fits turned by 180 degrees: then its front id is on the +v side and the
whole stick sits 2 * tang_offset further out.

Photos are read the way ImageMasking reads them for the masks (PIL, no EXIF rotation), so
marker corners, masks and masked images share one pixel grid.
"""

import hashlib
import json
import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np

DETECTOR_VERSION = 1   # part of the marker signature: raise it when detection changes
MARKERS_VERSION = 2    # of markers.json

# Detection: on one colour channel, at half size and again at about a third (0.05-0.08 s per
# pass on 18 megapixels); corners are then refined at full size. The second, smaller pass
# reads oblique and slightly blurred stick markers that the first misses (empty plate, 72
# photos: 91 of the 93 stick markers a four-pass full-size search finds, against 83).
DETECT_SCALES = (0.5, 0.35)
CHANNELS = ("gray", "red", "green", "blue")   # on a tie the earlier one is used
CHANNEL_SAMPLE = 8     # photos, evenly spaced, on which the channel of a set is chosen

MIN_PHOTOS = 3         # a marker counts when it is seen in this many photos
# Plain dictionaries have no design to test a detection against, so a decoded marker is kept
# only if it agrees with the others (the search for light-on-dark markers and at reduced
# sizes also decodes patterns on a specimen now and then; cutting those out of a mask would
# cut into the specimen):
RARE_ID_SHARE = 0.1    # its id is seen in MIN_PHOTOS photos and in this share of the photos the most-seen id is in,
SIZE_RANGE = (0.5, 2.0)  # its size is within this range of the photo's median marker size,
#                        and it has the polarity (dark-on-light or light-on-dark) of most markers of the set.
MAX_ERROR_MM = 2.0     # a stick marker further than this from every seat is left out
NOT_SEATED_MM = 10.0   # up to this far, a stick is taken to be in a hole but not pushed in
MAX_ANGLE_DEG = 30.0   # largest angle between a marker's measured and designed facing
CALIBRATION_PHOTOS = 48  # the camera is calibrated on at most this many photos of the set

# Starting points that still need data from specimens on the ring (AUTO_GCP_DESIGN.md, section 5).
MIN_FLAT_MARKERS = 6          # flat markers seen in MIN_PHOTOS photos ...
MIN_FLAT_SPAN_DEG = 180.0     # ... spread over at least this much of the ring, for a set to give scale
MAX_FAILED_STICK_SHARE = 0.5  # more sticks than this off their seats: not this ring design
MIN_HEIGHT_STICKS = 2         # height is checked by at least this many sticks ...
MIN_HEIGHT_RANGE_MM = 20.0    # ... whose heights differ by at least this much

STATUS_READY, STATUS_FLAT_ONLY, STATUS_NONE = "ready", "flat_only", "none"


class Ring:
    """A marker ring design read from its target file."""

    def __init__(self, path):
        with open(path, "rb") as f:
            raw = f.read()
        d = json.loads(raw.decode("utf-8"))
        self.path = path
        self.name = d.get("name") or os.path.splitext(os.path.basename(path))[0]
        self.sha1 = hashlib.sha1(raw).hexdigest()
        self.dictionary = d["dictionary"]
        self.flat, self.flat_centre, self.flat_azimuth = {}, {}, {}
        h = d["flat_marker_size"] / 2.0
        for m in d["flat_markers"]:
            c = np.array(m["centre"], float)
            up = c / np.linalg.norm(c)
            right = np.cross(up, [0, 0, 1.0])
            self.flat[m["id"]] = np.array([c - h * right + h * up, c + h * right + h * up,
                                           c + h * right - h * up, c - h * right - h * up])
            self.flat_centre[m["id"]] = c
            self.flat_azimuth[m["id"]] = float(np.degrees(np.arctan2(c[1], c[0])) % 360.0)
        self.size = d["stick_marker_size"]
        half, shift = d["stick_thickness"] / 2.0, 2 * d.get("tang_offset", 0.5)
        self.seats = {}     # marker id -> [(hole, turned, centre, normal)]
        self.partner = {}   # front id -> back id
        self.stick_of = {}  # marker id -> front id of its stick
        self.height = {}    # marker id -> height of the marker centre above the ring
        for s in d["sticks"]:
            self.partner[s["front_id"]] = s["back_id"]
            for mid, front in ((s["front_id"], True), (s["back_id"], False)):
                self.stick_of[mid] = s["front_id"]
                self.height[mid] = float(s["height"])
                seats = self.seats.setdefault(mid, [])
                for hole in d["rim_holes"]:
                    u, v = (np.array(hole[k] + [0.0]) for k in "uv")
                    axis = np.array(hole["axis_xy"] + [float(s["height"])])
                    for turned in (False, True):
                        n = v if front == turned else -v
                        seats.append((hole["id"], turned, axis + turned * shift * u + half * n, n))
        self.ids = set(self.flat) | set(self.seats)


# ------------------------------------------------------------------------------ photos
def load_rgb(path):
    """The photo as ImageMasking reads it for the mask: RGB, as stored (no EXIF rotation)."""
    from PIL import Image
    return np.asarray(Image.open(path).convert("RGB"))


def channel_image(rgb, channel):
    """One uint8 channel of an RGB array ('gray', 'red', 'green' or 'blue')."""
    import cv2
    if rgb.ndim == 2:
        return rgb
    if channel == "gray":
        return cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    return np.ascontiguousarray(rgb[:, :, ("red", "green", "blue").index(channel)])


def marker_signature(folder, files, dictionary, ring=None):
    """Changes when the photos, the target or the detector change (not when masks do)."""
    photos = []
    for fn in files:
        st = os.stat(os.path.join(folder, fn))
        photos.append((fn, st.st_size, int(st.st_mtime)))
    payload = {"detector": DETECTOR_VERSION, "photos": photos, "dictionary": dictionary,
               "target": ring.sha1 if ring is not None else None}
    return hashlib.sha1(json.dumps(payload, sort_keys=True).encode()).hexdigest()


# --------------------------------------------------------------------------- detection
def _detector(dictionary):
    import cv2
    ad = cv2.aruco
    p = ad.DetectorParameters()
    p.detectInvertedMarker = True       # light markers on a dark print are found as well
    p.minMarkerPerimeterRate = 0.01
    p.adaptiveThreshWinSizeMin = 3
    p.adaptiveThreshWinSizeMax = 53
    p.adaptiveThreshWinSizeStep = 10
    return ad.ArucoDetector(ad.getPredefinedDictionary(getattr(ad, dictionary)), p)


def find(img, dictionary, scales=DETECT_SCALES):
    """([(id, 4x2 corners)], [undecoded 4x2 candidates]) at the resolution of `img`.
    The search runs on the image reduced by each of `scales`; a marker found at several
    scales is reported once, from the first. Corners are not refined."""
    import cv2
    detector = _detector(dictionary)
    found, candidates = [], []
    for k, scale in enumerate(scales):
        small = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1 else img

        def full(c):
            c = np.asarray(c, np.float64).reshape(4, 2)
            return (c + 0.5) / scale - 0.5 if scale < 1 else c

        corners, ids, rejected = detector.detectMarkers(small)
        for c, i in zip(corners, [] if ids is None else np.asarray(ids).ravel()):
            q, i = full(c), int(i)
            if not any(j == i and np.linalg.norm(p.mean(0) - q.mean(0)) < 0.5 * _side(q) for j, p in found):
                found.append((i, q))
        if k == 0:
            candidates = [full(r) for r in rejected]
    return found, candidates


def refine_at(img, quad):
    """`refine` on the part of a uint8 image around one marker."""
    import cv2
    q = np.asarray(quad, float)
    pad = int(max(24, 0.25 * _side(q)))
    x0, y0 = np.maximum(np.floor(q.min(0)).astype(int) - pad, 0)
    x1, y1 = np.ceil(q.max(0)).astype(int) + pad
    part = img[y0:y1, x0:x1]
    if part.size == 0:
        return None
    r = refine(cv2.GaussianBlur(part, (0, 0), 1.0).astype(np.float32), q - [x0, y0])
    return None if r is None else r + [x0, y0]


def refine(soft, quad):
    """Corners as intersections of lines fitted to the four edges, or None. Works for either
    polarity. Markedly better than corner refinement on printed, slightly blurred markers
    (median residual on the ring's flat markers 0.5 px against 2.3 px)."""
    import cv2
    x = np.asarray(quad, float)
    for frac, lo, hi in ((.07, 4, 14), (.05, 3, 10)):
        lines = []
        for i in range(4):
            a, b = x[i], x[(i + 1) % 4]
            side = np.linalg.norm(b - a)
            if side < 12:
                return None
            t = (b - a) / side
            n = np.array([t[1], -t[0]])
            base = a + np.linspace(.12, .88, 40)[:, None] * (b - a)
            s = np.arange(-np.clip(side * frac, lo, hi), np.clip(side * frac, lo, hi) + .01, .5)
            p = (base[:, None] + s[None, :, None] * n).astype(np.float32)
            g = np.gradient(cv2.remap(soft, p[..., 0], p[..., 1], cv2.INTER_LINEAR), axis=1)
            g = np.clip(g if g.sum() > 0 else -g, 0, None)
            peak = g.max(1)
            g[g < .3 * peak[:, None]] = 0
            q = base + ((g * s).sum(1) / (g.sum(1) + 1e-9))[:, None] * n
            keep = peak > .4 * np.median(peak)
            for _ in range(3):
                if keep.sum() < 12:
                    return None
                mu = q[keep].mean(0)
                v = np.linalg.svd(q[keep] - mu)[2]
                r = np.abs((q - mu) @ v[1])
                keep &= r < max(.6, 3.7 * np.median(r[keep]))
            lines.append((mu, v[0]))
        y = []
        for i in range(4):
            (p, a), (q, b) = lines[i - 1], lines[i]
            m = np.c_[a, -b]
            if abs(np.linalg.det(m)) < .05:
                return None
            y.append(p + np.linalg.solve(m, q - p)[0] * a)
        y = np.array(y)
        if np.abs(y - x).max() > 20:
            return None
        x = y
    return x


def _side(quad):
    q = np.asarray(quad, float)
    return float(np.mean(np.linalg.norm(q - np.roll(q, -1, axis=0), axis=1)))


def _area(quad):
    import cv2
    return float(cv2.contourArea(np.asarray(quad, np.float32)))


def _marker_like(img, quads, rejected):
    """Undecoded candidates that look like the decoded markers: similar size, convex and
    strongly two-toned. Oblique or blurred markers often fail decoding but are still markers."""
    import cv2
    if not quads:
        return []
    areas = [_area(q) for q in quads]
    amin, amax = 0.4 * min(areas), 2.5 * max(areas)
    out = []
    for q in rejected:
        q = np.asarray(q, np.float32)
        if not (amin <= cv2.contourArea(q) <= amax) or not cv2.isContourConvex(q.astype(np.int32)):
            continue
        x0, y0 = np.floor(q.min(0)).astype(int)
        x1, y1 = np.ceil(q.max(0)).astype(int)
        roi = img[max(y0, 0):y1 + 1, max(x0, 0):x1 + 1]
        if roi.size == 0:
            continue
        sub = np.zeros(roi.shape, np.uint8)
        cv2.fillConvexPoly(sub, (q - [max(x0, 0), max(y0, 0)]).astype(np.int32), 1)
        px = roi[sub > 0]
        if px.size and (px < 70).mean() > 0.15 and (px > 170).mean() > 0.15:
            out.append(q.astype(np.float64))
    return out


def _polarity(img, quad):
    """+1 for a dark marker on a light ground, -1 for a light marker on a dark ground: the
    marker's border ring against the quiet zone just outside it."""
    import cv2
    q = np.asarray(quad, np.float64)
    c = q.mean(0)
    pad = int(0.5 * _side(q)) + 2
    x0, y0 = np.maximum(np.floor(q.min(0)).astype(int) - pad, 0)
    x1, y1 = np.ceil(q.max(0)).astype(int) + pad
    part = img[y0:y1, x0:x1]
    if part.size == 0:
        return 0

    def band(outer, inner):
        m = np.zeros(part.shape[:2], np.uint8)
        cv2.fillConvexPoly(m, np.round(c + (q - c) * outer - [x0, y0]).astype(np.int32), 1)
        cv2.fillConvexPoly(m, np.round(c + (q - c) * inner - [x0, y0]).astype(np.int32), 0)
        return part[m > 0]

    border, ground = band(0.95, 0.72), band(1.40, 1.10)
    if border.size == 0 or ground.size == 0:
        return 0
    return 1 if float(border.mean()) < float(ground.mean()) else -1


def _consistent_sizes(items):
    """Of [(id, quad, ...)], those whose size fits the photo's median marker size."""
    if len(items) < 3:
        return items
    sides = [_side(it[1]) for it in items]
    med = float(np.median(sides))
    return [it for it, s in zip(items, sides) if SIZE_RANGE[0] * med <= s <= SIZE_RANGE[1] * med]


def _fit_ring(found, ring):
    """(homography design->photo, {id: corners}) of the flat markers that belong to the ring.
    Markers of another flat target with the same ids, and false detections, do not fit the
    ring's homography and are left out. Tolerances are fractions of the marker's size in the
    photo, so they hold for any camera and distance."""
    import cv2
    flats = [(i, q) for i, q in found if i in ring.flat]
    if len(flats) < 3:
        return None, {}
    X = np.vstack([ring.flat[i][:, :2] for i, _ in flats])
    x = np.vstack([q for _, q in flats])
    side = float(np.median([_side(q) for _, q in flats]))
    H, _ = cv2.findHomography(X, x, cv2.RANSAC, max(3.0, 0.04 * side))
    if H is None:
        return None, {}
    out = {}
    for i, q in flats:
        e = np.linalg.norm(cv2.perspectiveTransform(ring.flat[i][None, :, :2], H)[0] - q, axis=1).max()
        if e < max(4.0, 0.06 * _side(q)) and (i not in out or e < out[i][0]):
            out[i] = (e, q)
    if len(out) < 3:
        return None, {}
    return H, {i: q for i, (e, q) in out.items()}


def read_photo(rgb, channel, dictionary, ring=None, scales=DETECT_SCALES, refine_corners=True):
    """Markers of one photo.

    Plain dictionary: {'decoded': {id: corners}, 'cut': [quads], 'size': (w, h)}; 'cut' also
    holds undecoded candidates that look like markers.
    Ring: {'flats': {id: corners}, 'sticks': [(id, corners)], 'extra': [quads], 'size': (w, h)}.
    'flats' fit the ring; 'sticks' are every decoded stick id (the set decides which are real);
    'extra' are undecoded candidates where the ring has a flat marker.
    """
    import cv2
    img = channel_image(rgb, channel)
    size = (img.shape[1], img.shape[0])
    found, rejected = find(img, dictionary, scales)

    def better(q):
        return refine_at(img, q) if refine_corners else q

    if ring is None:
        marks = []
        for i, q in found:
            r = better(q)
            marks.append((i, q if r is None else r, _polarity(img, q)))
        # 'marks' is what was decoded; 'decoded' and 'cut' what is kept of it by this photo alone
        # (scan_set applies the rules that need the whole set and builds them again)
        return dict(_plain_result(img, marks, rejected), marks=marks, rejected=rejected, size=size)

    H, fit = _fit_ring(found, ring)
    flats = {}
    for i, q in fit.items():
        r = better(q)
        if r is not None:
            flats[i] = r
    sticks = []
    for i, q in found:
        if i in ring.seats:
            r = better(q)
            if r is not None:
                sticks.append((i, r))
    extra = []
    if H is not None and rejected:
        missing = [i for i in ring.flat if i not in flats]
        if missing:
            where = cv2.perspectiveTransform(np.array([ring.flat[i][:, :2] for i in missing]), H)
            for q in rejected:
                for w in where:
                    s = _side(w)
                    if s > 0 and np.linalg.norm(q.mean(0) - w.mean(0)) < 0.35 * s and 0.4 < _area(q) / max(_area(w), 1e-9) < 2.5:
                        extra.append(np.asarray(q, np.float64))
                        break
    return {"flats": flats, "sticks": sticks, "extra": extra, "size": size}


def _plain_result(img, marks, rejected, polarity=None, ids=None):
    """{'decoded', 'cut'} of a plain-dictionary photo from its decoded [(id, quad, polarity)]:
    markers of the wanted polarity (default: the photo's majority) and ids, of consistent size,
    plus undecoded candidates that look like them."""
    if polarity is None:
        polarity = 1 if sum(p for *_, p in marks) >= 0 else -1
    keep = _consistent_sizes([m for m in marks if m[2] in (polarity, 0) and (ids is None or m[0] in ids)])
    decoded = {i: q for i, q, _ in keep}
    quads = list(decoded.values())
    return {"decoded": decoded, "cut": quads + (_marker_like(img, quads, rejected) if img is not None else [])}


def count_target(rgb, channel, dictionary, ring=None, scales=DETECT_SCALES):
    """How many markers of the target one channel shows (used to choose a set's channel)."""
    r = read_photo(rgb, channel, dictionary, ring, scales, refine_corners=False)
    return len(r["decoded"]) if ring is None else len(r["flats"]) + len(r["sticks"])


def choose_channel(arrays, dictionary, ring=None, scales=DETECT_SCALES):
    """(channel, {channel: count}) over a few photos of a set. Coloured prints can have the
    same grey value in both colours, so the best single channel is used for the whole set."""
    counts = {c: sum(count_target(a, c, dictionary, ring, scales) for a in arrays) for c in CHANNELS}
    return max(CHANNELS, key=lambda c: counts[c]), counts


# ---------------------------------------------------------------------------- geometry
def _locate(photos, ring):
    """Camera matrix, distortion, {photo: (rvec, tvec)}, calibration RMS (px). `photos` is
    {photo: read_photo result}; badly read flat markers are removed from it. Raises
    ValueError when the ring cannot be located."""
    import cv2
    names = [f for f, r in photos.items() if len(r["flats"]) >= 3]
    if len(names) < MIN_PHOTOS:
        raise ValueError("ring_not_seen")
    size = photos[names[0]]["size"]
    names = [f for f in names if photos[f]["size"] == size]
    # Coplanar markers seen at one tilt cannot tell fx from fy (heights came out 1.7 times too
    # large), so the pixels are taken as square. The focal length is found from several starts.
    flags = (cv2.CALIB_USE_INTRINSIC_GUESS | cv2.CALIB_FIX_ASPECT_RATIO | cv2.CALIB_FIX_PRINCIPAL_POINT
             | cv2.CALIB_ZERO_TANGENT_DIST | cv2.CALIB_FIX_K2 | cv2.CALIB_FIX_K3)

    def points(n):
        ids = sorted(photos[n]["flats"])
        return (np.vstack([ring.flat[i] for i in ids]).astype(np.float32),
                np.vstack([photos[n]["flats"][i] for i in ids]).astype(np.float32))

    def calibrate(use, f, extra=0):
        X, x = zip(*(points(n) for n in use))
        K0 = np.array([[f, 0, (size[0] - 1) / 2.0], [0, f, (size[1] - 1) / 2.0], [0, 0, 1]])
        return cv2.calibrateCamera(list(X), list(x), size, K0, np.zeros(5), flags=flags | extra)

    def spread(k):
        return [names[i] for i in sorted(set(np.linspace(0, len(names) - 1, min(k, len(names))).round().astype(int)))]

    focal = min((calibrate(spread(12), k * max(size), cv2.CALIB_FIX_K1) for k in (0.8, 1.5, 3, 6)),
                key=lambda r: r[0])[1][0, 0]
    rms = K = dist = poses = None
    for _ in range(2):
        rms, K, dist, _, _ = calibrate(spread(CALIBRATION_PHOTOS), focal)
        focal = K[0, 0]
        poses, errors = {}, {}
        for n in list(names):
            X, x = points(n)
            ok, r, t = cv2.solvePnP(X, x, K, dist, flags=cv2.SOLVEPNP_ITERATIVE)
            if not ok:
                names.remove(n)
                continue
            poses[n] = (r, t)
            for i, q in photos[n]["flats"].items():
                p = cv2.projectPoints(ring.flat[i], r, t, K, dist)[0][:, 0]
                errors[n, i] = float(np.linalg.norm(p - q, axis=1).max())
        # Drop badly read markers, then calibrate once more. What is normal is taken from the
        # set itself: a printed ring is accurate to about 0.1 mm, which is several pixels.
        typical = float(np.median(list(errors.values()))) if errors else 0.0
        for (n, i), e in errors.items():
            flats = photos[n]["flats"]
            if e > max(3.0 * typical, 0.015 * _side(flats[i])) and len(flats) > 3:
                del flats[i]
        if len(names) < MIN_PHOTOS:
            raise ValueError("ring_not_seen")
    return K, dist, poses, float(rms)


def _triangulate(obs, K, dist):
    """Corners (4x3) and the photos used, from [(photo, pose, corners)], dropping bad views."""
    import cv2
    P = [np.c_[cv2.Rodrigues(r)[0], t] for _, (r, t), _ in obs]
    U = [cv2.undistortPoints(np.asarray(q, float).reshape(-1, 1, 2), K, dist)[:, 0] for *_, q in obs]
    limit = max(3.0, 0.05 * float(np.mean([_side(q) for *_, q in obs])))
    keep = list(range(len(obs)))
    while len(keep) >= MIN_PHOTOS:
        X = []
        for c in range(4):
            A = np.vstack([[U[k][c, 0] * P[k][2] - P[k][0], U[k][c, 1] * P[k][2] - P[k][1]] for k in keep])
            v = np.linalg.svd(A)[2][-1]
            X.append(v[:3] / v[3])
        X = np.array(X)
        err = [np.linalg.norm(cv2.projectPoints(X, *obs[k][1], K, dist)[0][:, 0] - obs[k][2], axis=1).max() for k in keep]
        worst = int(np.argmax(err))
        if err[worst] < limit:
            return X, [obs[k][0] for k in keep]
        keep.pop(worst)
    return None, []


def _span_deg(azimuths):
    """Part of the circle covered by the given directions: 360 minus the largest empty gap."""
    a = np.sort(np.asarray(azimuths, float) % 360.0)
    if len(a) < 2:
        return 0.0
    return 360.0 - float(np.max(np.diff(np.r_[a, a[0] + 360.0])))


def _none(ring, reason, warnings=(), calibration=None):
    return {"name": ring.name, "sha1": ring.sha1, "status": STATUS_NONE, "layout": {}, "sticks": [],
            "left_out": [], "warnings": list(warnings), "reason": reason, "calibration": calibration}


def identify(photos, ring):
    """The ring in one set. `photos` is {photo: read_photo result for the ring}.

    Returns (target, images, cut):
      target  the 'target' block of markers.json (status, layout in design coordinates, sticks,
              left-out sticks with reasons, warnings, reason, calibration)
      images  {photo: {id: corners}}: the observations that may be used as ground control
      cut     {photo: [corners]}: what is to be left out of that photo's mask
    One bad stick never fails the set: it is left out and reported.
    """
    cut = {f: [] for f in photos}
    try:
        K, dist, poses, rms = _locate(photos, ring)
    except ValueError:
        return _none(ring, "No flat marker of the ring was recognised in at least "
                           f"{MIN_PHOTOS} photos."), {}, cut
    except Exception as e:   # a calibration that cannot be computed is a set without scale, not a crash
        return _none(ring, f"The ring could not be located in the photos ({e})."), {}, cut
    calibration = {"focal_px": round(float(K[0, 0]), 1), "rms_px": round(rms, 2), "photos": len(poses)}
    images = {f: {i: q for i, q in photos[f]["flats"].items()} for f in poses}
    for f in poses:
        cut[f] = list(photos[f]["flats"].values()) + list(photos[f]["extra"])

    seen = {}
    for f in poses:
        for i in photos[f]["flats"]:
            seen[i] = seen.get(i, 0) + 1
    flat_ids = sorted(i for i, n in seen.items() if n >= MIN_PHOTOS)
    span = _span_deg([ring.flat_azimuth[i] for i in flat_ids])
    if len(flat_ids) < MIN_FLAT_MARKERS or span < MIN_FLAT_SPAN_DEG:
        target = _none(ring, f"Only {len(flat_ids)} of the ring's {len(ring.flat)} flat markers are seen "
                             f"(covering {span:.0f} degrees of the ring); {MIN_FLAT_MARKERS} markers over "
                             f"{MIN_FLAT_SPAN_DEG:.0f} degrees are needed for scale.", calibration=calibration)
        return target, {}, cut
    layout = {i: [round(float(v), 4) for v in ring.flat_centre[i]] for i in flat_ids}
    for f in images:
        images[f] = {i: q for i, q in images[f].items() if i in layout}

    # --- sticks: each face on its own first
    faces, left_out, warnings = {}, [], []
    misplaced = set()

    warned = set()

    def leave(mid, reason, warn=None):
        stick = ring.stick_of[mid]
        left_out.append({"id": mid, "stick": stick, "reason": reason})
        if warn and stick not in warned:     # one line per stick, not one per side
            warned.add(stick)
            warnings.append(warn)

    for mid, seats in sorted(ring.seats.items()):
        obs = [(f, poses[f], q) for f in poses for i, q in photos[f]["sticks"] if i == mid]
        if not obs:
            continue
        stick = ring.stick_of[mid]
        X, used = _triangulate(obs, K, dist)
        if X is None:
            leave(mid, f"read in fewer than {MIN_PHOTOS} consistent photos")
            continue
        for f, _, q in obs:      # a real marker of this target: never part of the specimen
            if f in used:
                cut[f].append(q)
        n = np.cross(X[3] - X[0], X[1] - X[0])
        n /= np.linalg.norm(n)
        c = X.mean(0)
        ok = [s for s in seats if s[3] @ n > np.cos(np.radians(MAX_ANGLE_DEG))]
        hole, turned, centre, _ = min(ok or seats, key=lambda s: np.linalg.norm(s[2] - c))
        e = float(np.linalg.norm(centre - c))
        if not ok:
            misplaced.add(stick)
            leave(mid, "does not face along the rim",
                  f"Stick {stick} does not face along the rim: seat it in a rim hole")
            continue
        if e > MAX_ERROR_MM:
            misplaced.add(stick)
            leave(mid, f"{e:.1f} mm from the nearest hole position",
                  f"Stick {stick} is {e:.0f} mm from the nearest hole position: "
                  + ("push it in fully" if e <= NOT_SEATED_MM else "it does not fit this ring design"))
            continue
        faces[mid] = {"id": mid, "stick": stick, "hole": hole, "turned": bool(turned), "height": ring.height[mid],
                      "error_mm": round(e, 2), "photos": len(used), "_centre": centre, "_used": set(used),
                      "_obs": {f: q for f, _, q in obs}}

    # --- the two sides of a stick must agree; one stick per hole
    def drop_stick(stick, reason, warn):
        for mid in [m for m in faces if faces[m]["stick"] == stick]:
            del faces[mid]
            left_out.append({"id": mid, "stick": stick, "reason": reason})
        if warn not in warnings:
            warnings.append(warn)

    for a, b in ring.partner.items():
        if a in faces and b in faces and (faces[a]["hole"], faces[a]["turned"]) != (faces[b]["hole"], faces[b]["turned"]):
            drop_stick(a, "its two sides were found in different places",
                       f"Stick {a}: its two sides ({a} and {b}) were found in holes {faces[a]['hole']} and "
                       f"{faces[b]['hole']}; it is left out")
    by_hole = {}
    for s in faces.values():
        by_hole.setdefault(s["hole"], set()).add(s["stick"])
    for hole, sticks in sorted(by_hole.items()):
        if len(sticks) > 1:
            both = f"Sticks {' and '.join(str(s) for s in sorted(sticks))} were both found in hole {hole}; they are left out"
            for stick in sorted(sticks):
                drop_stick(stick, f"another stick was found in the same hole ({hole})", both)

    seen_sticks = {ring.stick_of[m] for m in list(faces) + [x["id"] for x in left_out]}
    if seen_sticks and len(misplaced) > MAX_FAILED_STICK_SHARE * len(seen_sticks):
        target = _none(ring, "The sticks do not match the ring design "
                             f"({len(misplaced)} of {len(seen_sticks)} are not where a hole is).",
                       warnings, calibration)
        target["left_out"] = left_out
        return target, {}, cut

    for mid, s in sorted(faces.items()):
        layout[mid] = [round(float(v), 4) for v in s["_centre"]]
        for f in s["_used"]:
            images[f][mid] = s["_obs"][f]
    sticks = [{k: v for k, v in s.items() if not k.startswith("_")} for _, s in sorted(faces.items())]
    heights = sorted({s["height"] for s in sticks})
    n_sticks = len({s["stick"] for s in sticks})
    height_control = n_sticks >= MIN_HEIGHT_STICKS and bool(heights) and heights[-1] - heights[0] >= MIN_HEIGHT_RANGE_MM
    if not height_control:
        warnings.append("Height and handedness of the model cannot be checked from this set: "
                        + ("no stick was read" if not sticks else
                           f"{MIN_HEIGHT_STICKS} sticks whose heights differ by {MIN_HEIGHT_RANGE_MM:.0f} mm are needed"))
    target = {"name": ring.name, "sha1": ring.sha1,
              "status": STATUS_READY if height_control else STATUS_FLAT_ONLY,
              "layout": {str(i): layout[i] for i in sorted(layout)}, "sticks": sticks, "left_out": left_out,
              "warnings": warnings, "reason": None, "calibration": calibration}
    return target, images, cut


# ------------------------------------------------------------------------- one image set
def scan_set(folder, files, dictionary, ring=None, workers=8, progress=None, should_stop=None, load=load_rgb):
    """Read the markers of one set.

    Returns the content of markers.json (version, dictionary, signature, channel, images and,
    for a ring, target) plus two keys that are not saved: '_cut' {photo: [corners]} (what to
    leave out of each mask) and '_counts' {photo: (decoded, all)}. None if stopped.
    `load(path)` must return the photo as an RGB array on the pixel grid of the masks.
    """
    if ring is not None:
        dictionary = ring.dictionary
    paths = {fn: os.path.join(folder, fn) for fn in files}
    n = len(files)
    sample = [files[i] for i in sorted(set(np.linspace(0, n - 1, min(CHANNEL_SAMPLE, n)).round().astype(int)))] if n else []

    def count(fn):
        rgb = load(paths[fn])
        return {c: count_target(rgb, c, dictionary, ring) for c in CHANNELS}

    done = [0]

    def one(fn):
        if should_stop and should_stop():
            return fn, None
        r = read_photo(load(paths[fn]), channel, dictionary, ring)
        done[0] += 1
        if progress:
            progress(done[0], n)
        return fn, r

    with ThreadPoolExecutor(max(1, workers)) as ex:
        per = list(ex.map(count, sample))
        counts = {c: sum(p[c] for p in per) for c in CHANNELS}
        channel = max(CHANNELS, key=lambda c: counts[c])
        photos = dict(ex.map(one, files))
    if any(r is None for r in photos.values()):
        return None

    out = {"version": MARKERS_VERSION, "dictionary": dictionary,
           "signature": marker_signature(folder, files, dictionary, ring),
           "channel": channel, "channel_counts": counts}
    if ring is None:
        # what only the whole set can tell: the print's polarity, and which ids are really there
        polarity = 1 if sum(p for r in photos.values() for *_, p in r["marks"]) >= 0 else -1
        seen = {}
        for r in photos.values():
            for i in {m[0] for m in r["marks"] if m[2] in (polarity, 0)}:
                seen[i] = seen.get(i, 0) + 1
        ids = {i for i, k in seen.items() if k >= max(MIN_PHOTOS, RARE_ID_SHARE * max(seen.values()))}
        images, out["_cut"], out["_counts"] = {}, {}, {}
        for f, r in photos.items():
            kept = _plain_result(None, r["marks"], (), polarity, ids)
            # undecoded candidates were judged against this photo's own markers; keep those still alike
            sides = [_side(q) for q in kept["decoded"].values()]
            extra = [q for q in r["cut"][len(r["decoded"]):]
                     if sides and SIZE_RANGE[0] * min(sides) <= _side(q) <= SIZE_RANGE[1] * max(sides)]
            if kept["decoded"]:
                images[f] = kept["decoded"]
            out["_cut"][f] = list(kept["decoded"].values()) + extra
            out["_counts"][f] = (len(kept["decoded"]), len(out["_cut"][f]))
    else:
        target, images, cut = identify(photos, ring)
        out["target"] = target
        out["_cut"] = cut
        out["_counts"] = {f: (len(images.get(f, {})), len(cut[f])) for f in photos}
    out["images"] = {f: {str(i): np.round(np.asarray(q, float), 2).tolist() for i, q in sorted(images[f].items())}
                     for f in sorted(images) if images[f]}
    return out


def write_markers(path, result):
    """Save a scan_set result as markers.json (keys starting with '_' are not saved)."""
    with open(path, "w") as f:
        json.dump({k: v for k, v in result.items() if not k.startswith("_")}, f)


def read_markers(path):
    """markers.json as a dict, or None."""
    if not os.path.isfile(path):
        return None
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def scale_set(sets):
    """The ONE set that gives the scale, of {name: markers.json content}, or None: the first by
    name that is ready, else the first that gives scale without a height check. The specimen is
    turned over between sets while the ring stays, so ring positions of two sets contradict
    each other. (ODMLib/scale.py scale_set applies the same rule.)"""
    for status in (STATUS_READY, STATUS_FLAT_ONLY):
        for name in sorted(sets):
            target = (sets[name] or {}).get("target") or {}
            if target.get("status") == status and target.get("layout"):
                return name
    return None


def layout_text(markers):
    """The set's marker positions as a marker layout file: one 'id x y z' line (mm) per marker.
    Empty when no known target was read or it cannot give scale."""
    layout = ((markers or {}).get("target") or {}).get("layout") or {}
    return "".join(f"{i} {x:.4f} {y:.4f} {z:.4f}\n"
                   for i, (x, y, z) in sorted((int(i), p) for i, p in layout.items()))


def write_layout(path, markers, previous=None):
    """Write `layout_text` to `path`; True if written. When there is no layout, a file left by
    the `previous` markers of the set is removed (it no longer holds); any other file is kept."""
    text = layout_text(markers)
    if text:
        with open(path, "w") as f:
            f.write(text)
        return True
    old = layout_text(previous)
    if old and os.path.isfile(path):
        with open(path) as f:
            same = f.read() == old
        if same:
            os.remove(path)
    return False


def summary(markers):
    """One line saying what a set's markers can do, for a set list."""
    if not markers:
        return "not read yet"
    target = markers.get("target")
    images = markers.get("images", {})
    if target is None:
        ids = {i for m in images.values() for i in m}
        return (f"{len(ids)} marker{'s' if len(ids) != 1 else ''} in {len(images)} photo{'s' if len(images) != 1 else ''}"
                if ids else "No scale markers")
    if target["status"] == STATUS_NONE:
        return "No scale markers"
    n = len({s["stick"] for s in target["sticks"]})
    if n == 0:
        return "Ring found, no usable sticks"
    text = f"Ring found, {n} stick{'s' if n != 1 else ''}"
    return text if target["status"] == STATUS_READY else text + " (too few to check height)"
