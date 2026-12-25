"""Guard against the mirror-image (depth-reversed) camera placement. Runs inside the ODM container.

Why: a specimen that fills a small part of the frame is seen almost orthographically, and an orthographic view cannot
tell a shape from its depth-reversed twin. OpenSfM starts from two neighbouring photos, where the two twins explain the
matches equally well (e.g. 380 against 381 inliers), so which one it starts from is a coin toss; the rest of the
cameras then follow the start. The wrong twin still places every camera, but explains the feature tracks several
times worse and gives a mirror-image model.

What this does: once a few dozen cameras around the start pair are placed, the real perspective cameras can tell
the twins apart. Both the small reconstruction and its twin are given the same short re-optimisation and are scored
on how well they explain the run's own feature tracks; the better one is kept and the remaining cameras are added
to it. The finished placement is tested the same way on a group of cameras, and the run stops if it fails.
No threshold is tied to a specimen: the verdict is the ratio between the two twins measured in the same run.

A test that cannot tell is never read as a pass (2026-12-24: a mirrored start whose twin could not be fitted was
taken for "ok", the lens then bent to fit it, the finished placement tested "undecided", and the task went on to
a crash in texturing 40 minutes later):
  * The twin is first triangulated afresh from its mirrored cameras; when that loses most of the points, it is fitted
    again starting from the mirrored points themselves. If it still cannot be fitted the verdict is "undecided".
  * An undecided start is put aside and the next start photos are tried (ODM_MIRROR_GUARD_STARTS, default 4, per
    block). Only when none can be told apart does the placement go on, from the start that explains its tracks best.
  * A finished placement that does not test "ok" is placed once more from other start photos; if that one does not
    test "ok" either, the task stops with a [mirror guard] STOPPED line (ODM_MIRROR_GUARD_ACCEPT_UNTESTED=1 lets
    a placement through that could not be told from its twin; one that tests "mirrored" is never let through).

  mirrorguard.py reconstruct <opensfm dir>     guarded replacement for 'opensfm reconstruct' (incremental only)
  mirrorguard.py check <opensfm dir>           test an existing reconstruction.json; exit code 3 if mirrored
Settings (environment): ODM_MIRROR_GUARD_SHOTS (cameras used for a test, default 40), ODM_MIRROR_GUARD=0 disables.
Diagnostics: ODM_MIRROR_GUARD_TRIAL_ONLY=1 reports the start and stops; ODM_MIRROR_GUARD_NO_SWITCH=1 tests but does not correct;
  ODM_MIRROR_GUARD_FIRST_PAIR="a.jpg,b.jpg" puts that pair first among the start candidates;
  ODM_MIRROR_GUARD_TWIN_START=n builds the first n starts from the depth-reversed twin of their two cameras (the other
  outcome of the start's coin toss); ODM_MIRROR_GUARD_FAIL_TWIN=n makes the twin's fit fail in the first n tests.
"""
import sys, os, json, time, copy, logging
import numpy as np, cv2
sys.path.insert(0, "/code/SuperBuild/install/bin/opensfm")
from opensfm import dataset, io, tracking, reconstruction as orec

logger = logging.getLogger("mirrorguard")
DECISIVE = 0.7        # one twin's median residual must be below 0.7x the other's to count as a clear verdict
K_DEFAULT = 40
STARTS_DEFAULT = 4    # start pairs tried for one block before going on from a start that could not be tested
SKIP_STARTS = set()   # start pairs that are not used again (those of a placement that failed its final test)
STATE = None          # (save, restore) of a caller's own running state, so that a start that is put aside leaves no trace in it
_diag = dict(twin_start=0, fail_twin=0)   # counters of the diagnostic switches

def _obs_by_track(tm, shots):
    obs = {}
    for s in shots:
        for t, o in tm.get_shot_observations(s).items(): obs.setdefault(t, []).append((s, o.point))
    return obs

def track_stats(rec, tm, nsample=4000, seed=0):
    """How well the cameras explain the run's own tracks: every track seen by 3+ placed cameras is triangulated from
    all its observations (no outlier rejection) and reprojected."""
    obs = {t: v for t, v in _obs_by_track(tm, rec.shots).items() if len(v) >= 3}; ids = sorted(obs)
    if not ids: return dict(shots=len(rec.shots), tracks=0, median_px=float("inf"), over5px=1.0)
    rng = np.random.default_rng(seed); sel = [ids[i] for i in rng.choice(len(ids), min(nsample, len(ids)), replace=False)]
    pose = {sid: (s.pose.get_rotation_matrix(), s.pose.translation, s.pose.get_origin(), s.camera) for sid, s in rec.shots.items()}; res = []
    for t in sel:
        A = np.zeros((3, 3)); b = np.zeros(3)
        for s, p in obs[t]:
            R, tr, C, cam = pose[s]; d = R.T @ cam.pixel_bearing(p); Q = np.eye(3) - np.outer(d, d); A += Q; b += Q @ C
        X = np.linalg.solve(A + 1e-12 * np.eye(3), b)
        for s, p in obs[t]:
            R, tr, C, cam = pose[s]; Y = R @ X + tr
            res.append(float(np.linalg.norm(cam.project(Y) - p)) * max(cam.width, cam.height) if Y[2] > 0 else np.inf)
    res = np.array(res)
    return dict(shots=len(rec.shots), tracks=len(ids), median_px=float(np.median(res)), over5px=float((res > 5).mean()))

def _subset_json(j, shots):
    k = {a: b for a, b in j.items() if a not in ("shots", "points", "rig_instances")}; k = copy.deepcopy(k)
    k["shots"] = {s: copy.deepcopy(v) for s, v in j["shots"].items() if s in shots}; k["points"] = {}
    ri = j.get("rig_instances") or {}
    if isinstance(ri, dict): k["rig_instances"] = {a: copy.deepcopy(b) for a, b in ri.items() if set(b["rig_camera_ids"]) <= set(shots)}
    else: k["rig_instances"] = [copy.deepcopy(b) for b in ri if set(b["rig_camera_ids"]) <= set(shots)]
    return k

def _twin_json(j):
    """Depth-reversed twin: X' = M(X-c)+c, R' = D R M, t' = D t + 2 zbar e_z + D R c - R' c  (M, D reflections in z)."""
    r = copy.deepcopy(j); X = np.array([p["coordinates"] for p in r["points"].values()]); c = np.median(X, 0); D = np.diag([1., 1., -1.]); M = np.diag([1., 1., -1.])
    for p in r["points"].values(): p["coordinates"] = (M @ (np.array(p["coordinates"]) - c) + c).tolist()
    for s in r["shots"].values():
        R = cv2.Rodrigues(np.array(s["rotation"], float))[0]; t = np.array(s["translation"], float); zbar = np.median((X @ R.T + t)[:, 2])
        R2 = D @ R @ M; t2 = D @ t + np.array([0, 0, 2 * zbar]) + D @ R @ c - R2 @ c
        s["rotation"] = cv2.Rodrigues(R2)[0].ravel().tolist(); s["translation"] = t2.tolist()
    ri = r.get("rig_instances") or {}
    for i in (ri.values() if isinstance(ri, dict) else ri):
        ids = list(i["rig_camera_ids"].keys())
        if len(ids) == 1 and ids[0] in r["shots"]: i["rotation"] = r["shots"][ids[0]]["rotation"]; i["translation"] = r["shots"][ids[0]]["translation"]
    return r

def _refit(data, tm, j, cfg, rounds, seeded=False, afresh=True):
    """seeded=True: the points of j are kept for a first adjustment in which cameras and points move together,
    before everything is triangulated afresh (afresh=False: they are kept). Used for a twin whose mirrored cameras
    alone do not triangulate."""
    rec = io.reconstructions_from_json([j])[0]; cp = data.load_camera_models(); rc = data.load_rig_cameras()
    if seeded:
        for t in list(rec.points):
            for s, o in tm.get_track_observations(t).items():
                if s in rec.shots: rec.add_observation(s, t, o)
        if len(rec.points) >= 20: orec.bundle(rec, cp, rc, None, cfg)
    if not afresh: return rec
    orec.retriangulate(tm, rec, cfg)
    for _ in range(rounds):
        if len(rec.points) < 20: break
        orec.bundle(rec, cp, rc, None, cfg); orec.retriangulate(tm, rec, cfg)
    return rec

def twin_verdict(data, tm, j, rounds=2):
    """Give a reconstruction (as json, any points ignored) and its twin the same short re-optimisation and compare."""
    cfg = dict(data.config); cfg["optimize_camera_parameters"] = False; cfg["bundle_use_gcp"] = False; cfg["bundle_use_gps"] = False
    j0 = _subset_json(j, set(j["shots"])); A = _refit(data, tm, j0, cfg, rounds)
    if len(A.points) < 20: return dict(verdict="undecided", reason="too few points", original=None, twin=None, ratio=None), A, None
    twin = _twin_json(io.reconstructions_to_json([A])[0]); fail = _diag["fail_twin"] < int(os.environ.get("ODM_MIRROR_GUARD_FAIL_TWIN", 0)); _diag["fail_twin"] += 1
    lost = lambda r: r is None or len(r.points) < len(A.points) // 2      # both twins triangulate the same tracks when both are fitted
    B = None if fail else _refit(data, tm, twin, cfg, rounds); fit = "afresh"
    if lost(B) and not fail: B = _refit(data, tm, twin, cfg, rounds, seeded=True); fit = "from the mirrored points"
    sa = track_stats(A, tm); sb = track_stats(B, tm) if B is not None else dict(shots=len(A.shots), tracks=0, median_px=float("inf"), over5px=1.0)
    if lost(B) or not np.isfinite(sb["median_px"]) or not np.isfinite(sa["median_px"]) or sa["median_px"] <= 0:
        # No twin to compare with is no evidence that the placement as built is the right one.
        return dict(verdict="undecided", reason="the twin could not be fitted", original=sa, twin=sb, ratio=None, twin_fit=fit), A, B
    ratio = sb["median_px"] / sa["median_px"]
    verdict = "ok" if ratio > 1 / DECISIVE else ("mirrored" if ratio < DECISIVE else "undecided")
    return dict(verdict=verdict, original=sa, twin=sb, ratio=ratio, twin_fit=fit), A, B

def _numbers(v):
    """The two residuals of a verdict, for the log."""
    if not v.get("original"): return v.get("reason") or "not testable"
    if v.get("ratio") is None: return "as built %.2f px, %s" % (v["original"]["median_px"], v.get("reason"))
    return "as built %.2f px, twin %.2f px (ratio %.2f)" % (v["original"]["median_px"], v["twin"]["median_px"], v["ratio"])

def _neighbours(common, have, pool, k):
    score = {}
    for (a, b), v in common.items():
        n = len(v[0])
        if a in have and b in pool: score[b] = score.get(b, 0) + n
        elif b in have and a in pool: score[a] = score.get(a, 0) + n
    return [x for x, _ in sorted(score.items(), key=lambda kv: -kv[1])[:k]]

def _say(m):
    logger.info(m); print("[mirror guard] " + m, flush=True)

def _first_pair(pairs):
    """Diagnostic: ODM_MIRROR_GUARD_FIRST_PAIR="a.jpg,b.jpg" puts that pair first."""
    want = [x.strip() for x in os.environ.get("ODM_MIRROR_GUARD_FIRST_PAIR", "").split(",") if x.strip()]
    if len(want) != 2: return pairs
    hit = [p for p in pairs if set(p) == set(want)]
    return hit + [p for p in pairs if set(p) != set(want)] if hit else pairs

def guarded_incremental(data, tm, K):
    """OpenSfM's incremental_reconstruction with the twin test after the first K cameras of each reconstruction.
    A start that the test cannot tell from its twin is put aside and the next start pair is tried."""
    report = {}; chrono = orec.Chronometer(); images = tm.get_shot_ids(); data.init_reference(images); remaining = set(images)
    gcp = data.load_ground_control_points(); common = tracking.all_common_tracks_with_features(tm); recs = []
    pairs = _first_pair(orec.compute_image_pairs(common, data)); chrono.lap("compute_image_pairs"); report["num_candidate_image_pairs"] = len(pairs); report["reconstructions"] = []
    starts = max(1, int(os.environ.get("ODM_MIRROR_GUARD_STARTS", STARTS_DEFAULT))); aside = []     # untestable starts of the block being started

    def best_of(aside):
        """Of starts that could not be tested, the reconstruction (as built, or its twin where one was fitted) that
        explains its own tracks best. A comparison inside the run; the finished placement is tested again."""
        cand = []
        for rec, v, B, rr in aside:
            if v.get("original"): cand.append((v["original"]["median_px"], len(cand), rec, rr, "as built"))
            if B is not None and v.get("twin") and np.isfinite(v["twin"]["median_px"]) and v["twin"]["tracks"]: cand.append((v["twin"]["median_px"], len(cand), B, rr, "twin"))
        return min(cand) if cand else (float("inf"), 0, aside[-1][0], aside[-1][3], "as built")

    def grow(rec, rr):
        nonlocal recs
        rec, rr["grow"] = orec.grow_reconstruction(data, tm, rec, remaining, gcp)
        recs.append(rec); recs = sorted(recs, key=lambda x: -len(x.shots))

    for im1, im2 in pairs:
        if frozenset((im1, im2)) in SKIP_STARTS: continue
        if im1 in remaining and im2 in remaining:
            rr = dict(start_pair=[im1, im2]); report["reconstructions"].append(rr); _, p1, p2 = common[im1, im2]
            mark = STATE[0]() if STATE else None
            rec, rr["bootstrap"] = orec.bootstrap_reconstruction(data, tm, im1, im2, p1, p2)
            if not rec: continue
            if _diag["twin_start"] < int(os.environ.get("ODM_MIRROR_GUARD_TWIN_START", 0)):          # diagnostic: the other outcome of the coin toss
                _diag["twin_start"] += 1; c0 = dict(data.config); c0["optimize_camera_parameters"] = False; c0["bundle_use_gcp"] = False; c0["bundle_use_gps"] = False
                rec = _refit(data, tm, _twin_json(io.reconstructions_to_json([rec])[0]), c0, 0, seeded=True, afresh=False)
            remaining -= set(rec.shots)
            trial = set(_neighbours(common, set(rec.shots), remaining, max(K - len(rec.shots), 0)))
            if len(trial) >= 6:
                # The lens stays at its starting values for these first cameras: a free lens bends to fit a mirrored
                # start (the focal length runs away), after which neither twin fits and the test cannot decide.
                free_lens = data.config.get("optimize_camera_parameters", True); data.config["optimize_camera_parameters"] = False
                try: rec, _ = orec.grow_reconstruction(data, tm, rec, set(trial), [])
                except Exception as e:                                  # a start OpenSfM cannot grow is no start
                    _say("start %s + %s could not be grown (%s: %s); trying other start photos" % (im1, im2, type(e).__name__, e))
                    remaining |= set(rec.shots) | {im1, im2}; rr["mirror_guard"] = dict(verdict="failed", reason=str(e))
                    if STATE: STATE[1](mark)
                    continue
                finally: data.config["optimize_camera_parameters"] = free_lens
                remaining -= set(rec.shots); t0 = time.time()
                v, A, B = twin_verdict(data, tm, io.reconstructions_to_json([rec])[0])
                rr["mirror_guard"] = dict(v, shots=len(rec.shots), seconds=time.time() - t0)
                _say("start %s + %s, %d cameras: %s -> %s" % (im1, im2, len(rec.shots), _numbers(v), v["verdict"]))
                if os.environ.get("ODM_MIRROR_GUARD_TRIAL_ONLY"):      # diagnostic: report the start and stop
                    c = np.median([p.coordinates for p in A.points.values()], 0); o = [A.shots[x].pose.get_origin() - c for x in (im1, im2) if x in A.shots]
                    ang = float(np.degrees(np.arccos(np.clip(o[0] @ o[1] / np.linalg.norm(o[0]) / np.linalg.norm(o[1]), -1, 1)))) if len(o) == 2 else None
                    print(json.dumps(dict(pair=[im1, im2], common=len(p1), two_view=rr["bootstrap"].get("two_view_reconstruction"), angle_deg=ang, shots=len(rec.shots), verdict=v["verdict"], ratio=v["ratio"], built=v["original"]["median_px"] if v["original"] else None, twin=v["twin"]["median_px"] if v["twin"] else None)), flush=True); raise SystemExit(0)
                if v["verdict"] == "mirrored" and os.environ.get("ODM_MIRROR_GUARD_NO_SWITCH"):   # diagnostic: lets the final test be exercised
                    _say("the start was the mirror image; NOT switching (ODM_MIRROR_GUARD_NO_SWITCH is set)")
                elif v["verdict"] == "mirrored":
                    _say("the start was the mirror image; continuing from its twin"); rec = B
                elif v["verdict"] == "undecided":
                    # No verdict is not a pass: this start is put aside and the next start photos are tried.
                    aside.append((rec, v, B, rr)); remaining |= set(rec.shots)
                    if STATE: STATE[1](mark)
                    if len(aside) < starts:
                        rr["mirror_guard"]["put_aside"] = True
                        _say("this start cannot be told from its mirror image; trying other start photos (%d of %d)" % (len(aside) + 1, starts)); continue
                    _, _, rec, rr, which = best_of(aside); remaining -= set(rec.shots); rr["mirror_guard"]["chosen_untested"] = which
                    _say("none of %d starts could be told from its mirror image; continuing from the one that explains its tracks best (%s + %s, %s). The finished placement is tested again"
                         % (len(aside), rr["start_pair"][0], rr["start_pair"][1], which))
            aside = []                                                 # this block has its start (also when it is too small to be tested)
            grow(rec, rr)
    if aside:                                                          # the candidates ran out while starts were being tried
        _, _, rec, rr, which = best_of(aside); remaining -= set(rec.shots); rr["mirror_guard"]["chosen_untested"] = which
        _say("no start of this block could be told from its mirror image (%d tried); continuing from the one that explains its tracks best (%s + %s, %s). The finished placement is tested again"
             % (len(aside), rr["start_pair"][0], rr["start_pair"][1], which))
        grow(rec, rr)
    for k, r in enumerate(recs): logger.info("Reconstruction {}: {} images, {} points".format(k, len(r.shots), len(r.points)))
    chrono.lap("compute_reconstructions"); report["wall_times"] = dict(chrono.lap_times()); report["not_reconstructed_images"] = list(remaining)
    return report, recs

def starts_used(report):
    """Every start pair a placement tried (used or put aside)."""
    return {frozenset(r["start_pair"]) for r in report.get("reconstructions", []) if r.get("start_pair")}

def final_check(data, tm, rec, K):
    """Twin test on K well-connected cameras of a finished reconstruction."""
    j = io.reconstructions_to_json([rec])[0]; common = tracking.all_common_tracks_with_features(tm)
    cnt = {}
    for p in rec.points.values():
        for s in p.get_observations(): cnt[s.id] = cnt.get(s.id, 0) + 1
    seed = max(cnt, key=cnt.get) if cnt else next(iter(rec.shots)); have = {seed}; pool = set(rec.shots) - have
    while len(have) < min(K, len(rec.shots)):
        nb = _neighbours(common, have, pool, max(1, (K - len(have)) // 2))
        if not nb: break
        have |= set(nb); pool -= set(nb)
    v, A, B = twin_verdict(data, tm, _subset_json(j, have)); v["shots"] = len(have); return v

def final_checks(data, tm, recs, K):
    """Twin test of every finished placement of 8 or more cameras; one log line each."""
    checks = []
    for i, rec in enumerate(recs):
        if len(rec.shots) < 8: continue
        v = final_check(data, tm, rec, K); checks.append(dict(v, reconstruction=i))
        _say("finished placement %d (%d cameras), tested on %d: %s -> %s" % (i, len(rec.shots), v["shots"], _numbers(v), v["verdict"]))
    return checks

def failed(checks):
    """Placements whose final test is not a clear pass."""
    return [c for c in checks if c["verdict"] != "ok"]

def conclude(d, checks):
    """Exit code after the last final test: 0, or 3 with a STOPPED line and the placement moved out of the way."""
    bad = failed(checks)
    if not bad: return 0
    mirrored = [c for c in bad if c["verdict"] == "mirrored"]
    if not mirrored and os.environ.get("ODM_MIRROR_GUARD_ACCEPT_UNTESTED") == "1":
        _say("WARNING: the finished placement could not be told from its mirror image and is used as it is (ODM_MIRROR_GUARD_ACCEPT_UNTESTED=1). Check the model's handedness and shape."); return 0
    src = os.path.join(d, "reconstruction.json")
    if mirrored:
        if os.path.exists(src): os.replace(src, os.path.join(d, "reconstruction_MIRRORED.json"))
        print("[mirror guard] STOPPED: the camera placement is a mirror image of the specimen and could not be corrected. "
              "The model would come out mirrored. The rejected placement was kept as reconstruction_MIRRORED.json.", flush=True); return 3
    if os.path.exists(src): os.replace(src, os.path.join(d, "reconstruction_UNTESTED.json"))
    print("[mirror guard] STOPPED: the camera placement could not be told from its mirror image (%s), also after the cameras were placed "
          "again from other start photos. A placement like this is usually a mirrored one that the lens was bent to fit, and gives a wrong "
          "model. The rejected placement was kept as reconstruction_UNTESTED.json." % _numbers(bad[0]), flush=True); return 3

def retry_note(checks):
    SKIP = failed(checks)[0]
    _say("the finished placement does not pass the twin test (%s -> %s); placing the cameras again from other start photos" % (_numbers(SKIP), SKIP["verdict"]))

def main():
    mode, d = sys.argv[1:3]; K = int(os.environ.get("ODM_MIRROR_GUARD_SHOTS", K_DEFAULT)); logging.basicConfig(format="%(asctime)s %(levelname)s: %(message)s", level=logging.INFO)
    data = dataset.DataSet(d); tm = data.load_tracks_manager()
    if mode == "reconstruct":
        if data.config.get("reconstruction_algorithm", "incremental") != "incremental" or os.environ.get("ODM_MIRROR_GUARD", "1") == "0":
            from opensfm.actions import reconstruct; reconstruct.run_dataset(data); return 0
        report, recs = guarded_incremental(data, tm, K)
        data.save_reconstruction(recs); checks = final_checks(data, tm, recs, K)
        if failed(checks) and not os.environ.get("ODM_MIRROR_GUARD_NO_SWITCH"):
            # A finished placement that is not clearly the right twin is not built upon: once more, from other start photos.
            retry_note(checks); SKIP_STARTS.update(starts_used(report)); first = checks
            report, recs = guarded_incremental(data, tm, K); data.save_reconstruction(recs); checks = final_checks(data, tm, recs, K); report["mirror_guard_first_attempt"] = first
        report["mirror_guard_final"] = checks; data.save_report(io.json_dumps(report), "reconstruction.json")
        return conclude(d, checks)
    if mode == "check":
        rec = max(data.load_reconstruction(), key=lambda r: len(r.shots)); t0 = time.time(); v = final_check(data, tm, rec, K); v["seconds"] = time.time() - t0; v["all_shots"] = len(rec.shots); print(json.dumps(v), flush=True)
        return 3 if v["verdict"] == "mirrored" else 0
    raise SystemExit("usage: mirrorguard.py reconstruct|check <opensfm dir>")

if __name__ == "__main__":
    sys.exit(main())
