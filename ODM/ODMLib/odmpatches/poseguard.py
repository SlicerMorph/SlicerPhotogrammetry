#!/usr/bin/env python3
"""Pose guard: stops a run whose camera placement holds the specimen twice (poses joined in the wrong frame) or has
badly misplaced cameras. Runs inside the ODM container after camera placement (mounted as /code/opendm/poseguard.py and
called from the patched /code/opendm/osfm.py), or by hand:   python3 poseguard.py <opensfm folder>

Needs no reference model and no knowledge of which photos belong to which set or pose.

Test 1, second rigid body. A feature track is one physical spot followed through many photos. The placement keeps the
observations that agree with the spot's reconstructed position and silently drops the rest. Here the dropped
observations of every track are triangulated by themselves. A mismatch does not triangulate; a spot the cameras really
saw somewhere else does (a "double spot"). When many double spots are related to their first positions by ONE rigid
motion, the scene holds a second rigid body. If its spots lie inside the photo masks, it is the specimen itself, placed
twice: the run is stopped. If they lie outside the masks, something other than the specimen (markers, turntable) gave
features to camera placement: a warning, since that is how wrong joins start (run with ODM_MASK_FEATURES=1).
Test 2, misplaced cameras. In a sound placement every camera keeps most of its observations. Cameras that drop more
than 30% of theirs are counted.
Test 3, photos left out. Photos that are not in the main placement (not placed, or placed in a separate partial
placement) are counted: a model built from part of the photos, or from partial placements glued together, is stopped.

Test 5, single photos that contradict the placement. Two measures per camera, both against what the OTHER cameras fix:
  * of the points it sees that two or more other cameras agree on, the share it agrees with (a sound placement: 0.83
    or more for every one of 39,740 cameras in 381 real placements, median 0.98);
  * the share of the placement's points that fall inside the photo's own mask (0.95 or more for all 39,772, median
    1.00; needs masks).
  A camera is contradicted when it agrees with under half of the first (the block join's own rule for a sound
  resection), or when under 90% of the specimen's points fall inside its mask. The seven grossly misplaced cameras of
  those placements (2 to 5 skull sizes off) read 0.35-0.84 and 0.45-0.75. Cameras off by 5-18% of the skull size read
  like sound ones on both and are NOT found. The block join places such cameras again or takes them out
  (blockjoin.settle_contradicted); here they are counted and named.

Test 4, weak joins (warning only). OpenSfM adds photos one at a time; a photo is accepted when as few as 10 of the
points it shares with the placement agree. When the first photo of a re-posed set comes in on a minority of its
candidates, the whole set behind it hangs on that one photo. Such photos are counted from OpenSfM's own report.

Sizes are relative to the scene (share of the size of the sparse point cloud), so no units or scale are needed.
Environment: ODM_POSE_GUARD=0 off, =warn report only (never stop).
Exit code 0 ok or warning, 4 stopped. Result: <opensfm>/reports/pose_guard.json and "[pose guard]" lines in the log."""
import sys, os, json, collections
import numpy as np
sys.path.insert(0, "/code/SuperBuild/install/bin/opensfm")

THR = 0.004            # reprojection threshold in normalised image units (OpenSfM's robust matching threshold)
TOL = 0.01             # spots follow "one rigid motion" within 1% of the scene size
MIN_SPOTS = 25         # a second body needs at least this many spots ...
MIN_ROT, MIN_SHIFT = 20.0, 0.10   # ... moved by at least 20 degrees or 10% of the scene size
CAM_DROP = 0.30        # a camera is "misplaced" when it drops more than this share of its observations
MAX_BAD_CAMS = 0.01    # stop when 1% of the cameras or more (at least 3) are misplaced
MIN_PLACED = 0.90      # stop when the main placement holds less than 90% of the photos
AGREE_MIN = 0.50       # a camera must agree with at least half of the points it sees that other cameras agree on ...
SUPPORT_MIN = 30       # ... judged when there are at least this many such points (3 x OpenSfM's minimum for a resection)
MASK_MIN = 0.90        # ... and at least this share of the placement's points must fall inside its own mask


def kabsch(A, B):
    ma, mb = A.mean(0), B.mean(0)
    U, s, Vt = np.linalg.svd((B - mb).T @ (A - ma))
    D = np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))])
    R = U @ D @ Vt
    return R, mb - R @ ma


def find_bodies(A, B, ext, min_spots=8, max_bodies=6, seeds=400, seed=0):
    """Groups of double spots (first positions A, second positions B) that follow one rigid motion, largest first.
    Spots displaced by less than 2 x tolerance are ignored (noisy views of the same spot)."""
    tol = TOL * ext
    rng = np.random.default_rng(seed)
    disp = np.linalg.norm(B - A, axis=1)
    left = disp > 2 * tol
    out = []
    while len(out) < max_bodies and left.sum() >= min_spots:
        cand = np.nonzero(left)[0]
        Ac, Bc = A[cand], B[cand]
        best = None
        for s in rng.choice(len(cand), min(seeds, len(cand)), replace=False):
            da = np.linalg.norm(Ac - Ac[s], axis=1)      # a rigid motion keeps distances
            db = np.linalg.norm(Bc - Bc[s], axis=1)
            P = np.nonzero((np.abs(da - db) < tol) & (da > 5 * tol))[0]
            if len(P) < min_spots - 1:
                continue
            for j in rng.choice(P, min(6, len(P)), replace=False):
                dja = np.linalg.norm(Ac[P] - Ac[j], axis=1)
                djb = np.linalg.norm(Bc[P] - Bc[j], axis=1)
                Q = P[(np.abs(dja - djb) < tol) & (dja > 5 * tol)]
                if len(Q) < 1:
                    continue
                idx = [s, j, rng.choice(Q)]
                if np.linalg.matrix_rank(Ac[idx] - Ac[idx].mean(0), tol=tol) < 2:
                    continue
                R, t = kabsch(Ac[idx], Bc[idx])
                inl = np.linalg.norm(Ac @ R.T + t - Bc, axis=1) < tol
                if best is None or inl.sum() > best.sum():
                    best = inl
        if best is None or best.sum() < min_spots:
            break
        for _ in range(3):
            R, t = kabsch(Ac[best], Bc[best])
            best = np.linalg.norm(Ac @ R.T + t - Bc, axis=1) < tol
        if best.sum() < min_spots:
            break
        sel = cand[best]
        out.append(dict(spots=int(len(sel)), index=sel,
                        rotation_deg=float(np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1)))),
                        median_shift_share_of_scene=float(np.median(disp[sel]) / ext),
                        extent_share_of_scene=float(np.linalg.norm(np.percentile(A[sel], 97.5, axis=0) - np.percentile(A[sel], 2.5, axis=0)) / ext)))
        left[sel] = False
    return out


def mask_files(path):
    """{photo: mask file} from OpenSfM's mask_list.txt (written by ODM when the photos have masks)."""
    out = {}
    p = os.path.join(path, "mask_list.txt")
    if os.path.isfile(p):
        for line in open(p):
            parts = line.split()
            if len(parts) >= 2:
                out[parts[0]] = parts[1]
    return out


def analyse(rec, tm, masks):
    import cv2
    ids = list(rec.points.keys())
    idx = {t: i for i, t in enumerate(ids)}
    X = np.array([rec.points[t].coordinates for t in ids])
    ext = float(np.linalg.norm(np.percentile(X, 97.5, axis=0) - np.percentile(X, 2.5, axis=0)))
    rej = collections.defaultdict(list)
    n_obs = n_rej = 0
    cam = {}
    for sid, shot in rec.shots.items():
        ob = tm.get_shot_observations(sid)
        tt = [t for t in ob if t in idx]
        if not tt:
            continue
        ii = np.array([idx[t] for t in tt])
        p = np.array([ob[t].point for t in tt])
        bad = np.linalg.norm(shot.project_many(X[ii]) - p, axis=1) >= THR
        n_obs += len(tt)
        n_rej += int(bad.sum())
        cam[sid] = (len(tt), int(bad.sum()))
        if not bad.any():
            continue
        Rw = shot.pose.get_rotation_matrix().T
        o = shot.pose.get_origin()
        bw = shot.camera.pixel_bearing_many(p[bad]) @ Rw.T
        off = np.zeros(int(bad.sum()), bool)
        mf = masks.get(sid)
        if mf and os.path.isfile(mf):
            m = cv2.imread(mf, 0)
            if m is not None and m.max() > 0:
                h, w = m.shape
                s = max(w, h)
                x = np.clip(np.round(p[bad, 0] * s + w / 2 - 0.5).astype(int), 0, w - 1)
                y = np.clip(np.round(p[bad, 1] * s + h / 2 - 0.5).astype(int), 0, h - 1)
                off = m[y, x] <= m.max() / 2.0
        for k, i in enumerate(ii[bad]):
            rej[i].append((o, bw[k], sid, bool(off[k])))
    dbl = []
    for i, L in rej.items():
        if len({l[2] for l in L}) < 2:
            continue
        O = np.array([l[0] for l in L])
        Bv = np.array([l[1] for l in L])
        A = np.zeros((3, 3))
        b = np.zeros(3)
        for o, v in zip(O, Bv):
            P = np.eye(3) - np.outer(v, v)
            A += P
            b += P @ o
        if np.linalg.cond(A) > 1e6:
            continue
        Y = np.linalg.solve(A, b)
        dirs = Y - O
        dist = np.linalg.norm(dirs, axis=1)
        if (np.einsum("ij,ij->i", dirs, Bv) <= 0).any():
            continue
        ang = np.arccos(np.clip(np.einsum("ij,ij->i", dirs / dist[:, None], Bv), -1, 1))
        good = ang < THR / 2
        if good.sum() < 2 or good.sum() < 0.6 * len(L):
            continue
        Bg = Bv[good]
        if np.degrees(np.arccos(np.clip((Bg @ Bg.T).min(), -1, 1))) < 1.5:
            continue
        dbl.append((i, Y, float(np.mean([l[3] for l in L]))))
    cs = np.array([v[1] / max(v[0], 1) for v in cam.values()])
    out = dict(cameras=len(rec.shots), points=len(ids), observations=n_obs, dropped_share=n_rej / max(n_obs, 1), double_spots=len(dbl),
               cameras_over_30pct_dropped=int((cs > CAM_DROP).sum()), worst_camera_dropped_share=float(cs.max()) if len(cs) else 0.0,
               median_camera_dropped_share=float(np.median(cs)) if len(cs) else 0.0, cameras_without_points=int(len(rec.shots) - len(cam)), bodies=[])
    if len(dbl) >= 8:
        A0 = X[np.array([x[0] for x in dbl])]
        B0 = np.array([x[1] for x in dbl])
        for bd in find_bodies(A0, B0, ext):
            sel = bd.pop("index")
            bd["off_specimen_share"] = float(np.mean([dbl[k][2] > 0.5 for k in sel]))
            out["bodies"].append(bd)
    big = [b for b in out["bodies"] if b["spots"] >= MIN_SPOTS and (b["rotation_deg"] >= MIN_ROT or b["median_shift_share_of_scene"] >= MIN_SHIFT)]
    bad_cams = out["cameras_over_30pct_dropped"]
    if any(b["off_specimen_share"] < 0.5 for b in big):
        out["verdict"] = "specimen placed twice"
    elif bad_cams >= max(3, MAX_BAD_CAMS * len(rec.shots)):
        out["verdict"] = "misplaced cameras"
    elif big:
        out["verdict"] = "second body off the specimen"
    else:
        out["verdict"] = "ok"
    return out


def camera_checks(rec, tm, masks, sample=4000, threads=8):
    """Per camera: {'seen', 'agree', 'supported', 'agree_supported', 'in_mask'} (see Test 5). `masks`: {photo: file}."""
    import cv2
    from concurrent.futures import ThreadPoolExecutor
    ids = list(rec.points.keys()); idx = {t: i for i, t in enumerate(ids)}
    if not ids: return {}
    X = np.array([rec.points[t].coordinates for t in ids]); cams = sorted(rec.shots)
    obs, agr = {}, {}; nag = np.zeros(len(ids), np.int32)
    for c in cams:
        ob = tm.get_shot_observations(c); tt = [t for t in ob if t in idx]
        ii = np.array([idx[t] for t in tt], int); p = np.array([ob[t].point for t in tt]).reshape(-1, 2)
        e = np.linalg.norm(rec.shots[c].project_many(X[ii]) - p, axis=1) if len(ii) else np.zeros(0)
        obs[c] = ii; agr[c] = e < THR; np.add.at(nag, ii[agr[c]], 1)
    Xs = X[::max(1, len(X) // sample)]

    def in_mask(c):
        f = masks.get(c)
        if not f or not os.path.isfile(f): return None
        m = cv2.imread(f, cv2.IMREAD_REDUCED_GRAYSCALE_4)
        if m is None or m.max() == 0: return None
        h, w = m.shape; s = max(w, h); k = max(3, int(round(THR * s)) | 1)          # the reprojection threshold as a margin
        m = cv2.dilate(m, np.ones((k, k), np.uint8)); shot = rec.shots[c]
        Y = shot.pose.transform_many(Xs); p = shot.project_many(Xs)
        x = np.round(p[:, 0] * s + w / 2 - 0.5).astype(int); y = np.round(p[:, 1] * s + h / 2 - 0.5).astype(int)
        ok = (Y[:, 2] > 0) & (x >= 0) & (x < w) & (y >= 0) & (y < h); ins = np.zeros(len(Xs), bool); ins[ok] = m[y[ok], x[ok]] > m.max() / 2.0
        return float(ins.mean())

    with ThreadPoolExecutor(max(1, threads)) as ex: inside = dict(zip(cams, ex.map(in_mask, cams)))
    out = {}
    for c in cams:
        sup = (nag[obs[c]] - agr[c]) >= 2                              # points two or more OTHER cameras agree on
        out[c] = dict(seen=int(len(obs[c])), agree=float(agr[c].mean()) if len(obs[c]) else None, supported=int(sup.sum()),
                      agree_supported=float(agr[c][sup].mean()) if sup.any() else None, in_mask=inside[c])
    return out


def contradicted(checks):
    """{photo: why} for the cameras whose own observations or own mask contradict the placement."""
    out = {}
    for c, v in checks.items():
        why = []
        if v["supported"] >= SUPPORT_MIN and v["agree_supported"] is not None and v["agree_supported"] < AGREE_MIN:
            why.append("agrees with %.0f%% of the %d points it sees that other cameras agree on" % (100 * v["agree_supported"], v["supported"]))
        if v["in_mask"] is not None and v["in_mask"] < MASK_MIN:
            why.append("%.0f%% of the specimen's points fall inside its mask" % (100 * v["in_mask"]))
        if why: out[c] = "; ".join(why)
    return out


def weak_joins(path):
    """Photos added to a placement with under 50 agreeing points or with under half of their candidate points agreeing
    (from <opensfm>/reports/reconstruction.json). Returns None when the report has no such data."""
    try:
        rep = json.load(open(os.path.join(path, "reports", "reconstruction.json")))
        rows = []
        for r in rep.get("reconstructions", []):
            for st in r.get("grow", {}).get("steps", []):
                q = st.get("resection")
                if q and q.get("num_common_points"):
                    rows.append((q["num_inliers"], q["num_common_points"], (q.get("shots") or st.get("images") or ["?"])[0]))
        if not rows:
            return None
        weak = [x for x in rows if x[0] < 50 or x[0] < 0.5 * x[1]]
        return dict(photos_added=len(rows), weak=len(weak), fewest_agreeing=min(x[0] for x in rows),
                    lowest_share=min(x[0] / x[1] for x in rows), weak_photos=[dict(photo=x[2], agreeing=x[0], candidates=x[1]) for x in weak[:20]])
    except Exception:
        return None


def main(path):
    mode = os.environ.get("ODM_POSE_GUARD", "1")
    if mode == "0":
        return 0
    from opensfm import dataset
    d = dataset.DataSet(path)
    recs = d.load_reconstruction()
    tm = d.load_tracks_manager()
    masks = mask_files(path)
    res = [analyse(r, tm, masks) for r in recs if len(r.shots) >= 10]
    odd = {}
    try:
        if recs and len(recs[0].shots) >= 10: odd = contradicted(camera_checks(recs[0], tm, masks))
    except Exception as e:
        print("[pose guard] the single-camera test could not be made (%s)" % e)
    stop = False
    try:
        n_photos = len(d.images())
    except Exception:
        n_photos = sum(len(r.shots) for r in recs)
    sizes = sorted((len(r.shots) for r in recs), reverse=True)
    placed_main = sizes[0] if sizes else 0
    summary = dict(photos=n_photos, placements=len(recs), cameras_per_placement=sizes, main_placement_share=placed_main / max(n_photos, 1))
    print("[pose guard] %d photos, %d placement(s) with %s cameras" % (n_photos, len(recs), sizes))
    wj = weak_joins(path)
    summary["weak_joins"] = wj
    if wj and wj["weak"]:
        print("[pose guard] WARNING: %d photo(s) were added on weak support (fewest agreeing points %d, lowest share %.0f%% of the candidates). Photo sets are tied to each other by few shared features; such joins can come out wrong from one run to the next."
              % (wj["weak"], wj["fewest_agreeing"], 100 * wj["lowest_share"]))
    if placed_main < MIN_PLACED * n_photos:
        print("[pose guard] Only %d of %d photos are in the main placement. The photo sets were not joined into one model (too few features shared between them)." % (placed_main, n_photos))
        stop = True
    try:                                   # what the block join did about such photos
        bj = (json.load(open(os.path.join(path, "reports", "reconstruction.json"))).get("block_join") or {}).get("contradicted") or []
    except Exception:
        bj = []
    out = [b["photo"] for b in bj if b.get("outcome") == "taken out"]; again = [b["photo"] for b in bj if b.get("outcome") == "placed again"]
    if again: print("[pose guard] %d photo(s) contradicted the finished placement and were placed again from the points the other cameras agree on: %s" % (len(again), ", ".join(again)))
    if out: print("[pose guard] %d photo(s) contradicted the finished placement, could not be placed soundly and are NOT in it (the model is built without them): %s" % (len(out), ", ".join(out)))
    if odd: print("[pose guard] WARNING: %d photo(s) in the placement contradict it: %s" % (len(odd), "; ".join("%s (%s)" % (c, w) for c, w in sorted(odd.items())[:10])))
    summary["contradicted_in_placement"] = odd; summary["contradicted_handled"] = bj
    for k, r in enumerate(res):
        print("[pose guard] placement %d (%d cameras): %d spots, %.1f%% of observations dropped, %d double spots, %d cameras drop over 30%% of theirs (worst %.0f%%) -> %s"
              % (k, r["cameras"], r["points"], 100 * r["dropped_share"], r["double_spots"], r["cameras_over_30pct_dropped"], 100 * r["worst_camera_dropped_share"], r["verdict"]))
        for b in r["bodies"]:
            if b["spots"] >= MIN_SPOTS:
                print("[pose guard]    %d spots follow one rigid motion: rotation %.0f deg, shift %.0f%% of the scene size, %.0f%% of them outside the masks"
                      % (b["spots"], b["rotation_deg"], 100 * b["median_shift_share_of_scene"], 100 * b["off_specimen_share"]))
        if r["verdict"] == "specimen placed twice":
            print("[pose guard] The cameras see part of the specimen in two places. Photo sets of different poses were joined in the wrong frame; the model would hold the specimen twice.")
            stop = True
        elif r["verdict"] == "misplaced cameras":
            print("[pose guard] Many cameras contradict most of what they see: part of the photos is placed wrongly.")
            stop = True
        elif r["verdict"] == "second body off the specimen":
            print("[pose guard] WARNING: features outside the specimen masks (markers, turntable) took part in camera placement and move relative to the specimen. This run came out right, but this is how poses get joined wrongly. Run with ODM_MASK_FEATURES=1.")
    try:
        os.makedirs(os.path.join(path, "reports"), exist_ok=True)
        json.dump(dict(summary=summary, placements=res), open(os.path.join(path, "reports", "pose_guard.json"), "w"), indent=1)
    except OSError:
        pass
    if stop and mode != "warn":
        print("[pose guard] Run stopped. The rejected placement is kept as reconstruction.json for inspection.")
        return 4
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
