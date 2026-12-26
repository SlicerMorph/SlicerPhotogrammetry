"""Block join: camera placement that never hangs a re-posed photo set on one weakly supported photo.
Runs inside the ODM container, in place of 'mirrorguard.py reconstruct' (which it uses for every block).

Why: OpenSfM adds photos one at a time and accepts a photo when as few as 10 of the points it shares with the
placement agree. When the specimen is turned over between photo sets, the first photo of the other pose comes in on a
few dozen points, a minority of its candidates, and every other photo of that pose then follows it. The same input
comes out right or wrong from run to run.

What this does instead
  1. Blocks. A photo joins the growing placement only on a SOUND resection: at least half of its candidate points
     agree, and their number is not far below what the photos added so far came in on (see sound_rule). Photos that
     fail are left alone; when nothing more can be added soundly, a new block is started from the photos that are
     left. Every block starts through the mirror guard, so every block is tested against its mirror twin.
     Blocks are found from the data: no file names, no knowledge of sets or poses, any number of blocks.
  2. Links. Two blocks are registered with ALL the feature tracks that both reconstructed (3D to 3D similarity,
     RANSAC), each block having its own scale. A link is accepted when enough tracks agree with one motion and no
     other motion (including a mirrored one) explains a comparable number. A block that shares tracks with the main
     block but does not fit it is tested once more as its mirror twin, and replaced by the twin if that fits.
     The motion is looked for among pairs of tracks that agree on the scale between the blocks, so that it is found
     also when only a few percent of the shared tracks follow it (see _guided; any turn, any scale). An agreeing
     track must also agree with the motion fitted without it, and the link must place the whole block, not only the
     shared patch, accurately enough for the joint adjustment (see link); its accuracy is printed with it.
  3. One placement. The linked blocks are put in one frame, every track is triangulated again from all the cameras
     that agree on it (OpenSfM's own retriangulation, so tracks seen in both poses now tie them), and the whole is
     bundle adjusted. Photos that are in no block are then offered again, first by the sound rule and last by
     OpenSfM's stock rule.
  Blocks that cannot be linked stay separate placements and are reported: an honest partial result, not a guess.

  blockjoin.py reconstruct <opensfm dir>
  4. Feature budget. If blocks of 8 or more photos stay unlinked, the session's poses are not tied by enough tracks at
     the current number of features per photo. The helper then detects twice as many features, matches again and
     places again (at most up to 4 times the starting budget), because the tracks between poses come from the small
     features that a larger budget adds. Sessions whose blocks link at the starting budget pay nothing.
     The same is done when more than a tenth of the photos are outside the placement (a pose that fell apart into
     single photos leaves no unlinked block), and the attempt that placed the most photos is the one kept.
  5. Single photos that contradict the finished placement (their own observations, or their own mask) are placed
     again from the points the other cameras agree on, or taken out and named (settle_contradicted).
Environment: ODM_BLOCK_JOIN=0 -> plain guarded reconstruction (mirrorguard.py reconstruct).
             ODM_BLOCK_JOIN_ESCALATE=0 -> never raise the feature budget (unlinked blocks are reported and kept apart).
             ODM_BLOCK_JOIN_REL_SUPPORT (diagnostic; default 0.15): a higher value splits the session into more blocks.
             ODM_BLOCK_JOIN_SETTLE=0 -> photos that contradict the finished placement are left as placed (the pose guard names them);
             =remove -> they are taken out without an attempt to place them again.
             ODM_BLOCK_JOIN_STRAY=<photo> (diagnostic): that photo's camera is moved to the far side of the specimen first.
             ODM_BLOCK_JOIN_PERTURB="degrees,scale percent[,seed]" (diagnostic): the link is turned and scaled about its
             agreeing tracks before the joint adjustment, to see what the adjustment repairs.
Report: reports/reconstruction.json gets a 'block_join' entry; lines start with [block join].
"""
import sys, os, json, time, copy, logging, shutil
import numpy as np
sys.path.insert(0, "/code/SuperBuild/install/bin/opensfm"); sys.path.insert(0, "/code/opendm"); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from opensfm import dataset, io, multiview, pygeometry, rig, reconstruction as orec, align as oalign
import mirrorguard as mg

logger = logging.getLogger("blockjoin")
MIN_SHARE = 0.5          # a sound resection: at least half of the candidate points agree ...
REL_SUPPORT = float(os.environ.get("ODM_BLOCK_JOIN_REL_SUPPORT", 0.15))   # ... and their number is at least 15% of the median support of the photos added so far
ABS_FLOOR = 30           # ... and never under 3 times OpenSfM's own minimum of 10 (used until 10 photos are in)
LINK_MIN = 30            # tracks that must agree with one motion to link two blocks
LINK_DOMINANCE = 3.0     # ... and at least this many times the tracks that agree with the best other motion
MIRROR_DOMINANCE = 1.5   # ... and this many times the tracks that agree with the best mirrored motion (a mirrored motion always
                         #     explains the near-coplanar part of the agreeing tracks, so it is never zero)
MAX_ESCALATION = 4       # the feature budget is doubled at most up to this multiple of the starting budget
MAX_LOOSE = 0.10         # single photos may be added by OpenSfM's stock rule only if they are at most this share of the session
MIN_BLOCK = 8            # smaller blocks are dissolved into single photos (the mirror guard cannot test them either)

def _say(m):
    logger.info(m); print("[block join] " + m, flush=True)

class Sound:
    active = False; support = []; rejected = 0
    @classmethod
    def need(cls, stock_min):
        if not cls.active: return stock_min, 0.0
        n = ABS_FLOOR if len(cls.support) < 10 else max(ABS_FLOOR, REL_SUPPORT * float(np.median(cls.support)))
        return max(stock_min, n), MIN_SHARE

def sound_resect(data, tracks_manager, reconstruction, shot_id, threshold, min_inliers):
    """OpenSfM's resect() with the acceptance rule replaced by Sound.need(); everything else is the original."""
    rig_assignments = rig.rig_assignments_per_image(data.load_rig_assignments())
    camera = reconstruction.cameras[data.load_exif(shot_id)["camera"]]
    bs, Xs, ids = [], [], []
    for track, obs in tracks_manager.get_shot_observations(shot_id).items():
        if track in reconstruction.points:
            bs.append(camera.pixel_bearing(obs.point)); Xs.append(reconstruction.points[track].coordinates); ids.append(track)
    bs = np.array(bs); Xs = np.array(Xs)
    if len(bs) < 5: return False, set(), {"num_common_points": len(bs)}
    T = multiview.absolute_pose_ransac(bs, Xs, threshold, 1000, 0.999)
    R = T[:, :3]; t = T[:, 3]
    rb = R.T.dot((Xs - t).T).T; rb /= np.linalg.norm(rb, axis=1)[:, np.newaxis]
    inliers = np.linalg.norm(rb - bs, axis=1) < threshold; ninliers = int(sum(inliers))
    need, share = Sound.need(min_inliers)
    ok = ninliers >= need and ninliers >= share * len(bs)
    orec.logger.info("{} resection inliers: {} / {}{}".format(shot_id, ninliers, len(bs), "" if ok or not Sound.active else "  (not sound: left for another block)"))
    report = {"num_common_points": len(bs), "num_inliers": ninliers}
    if not ok:
        if Sound.active and ninliers >= min_inliers: Sound.rejected += 1
        return False, set(), report
    R = T[:, :3].T; t = -R.dot(T[:, 3])
    new_shots = orec.add_shot(data, reconstruction, rig_assignments, shot_id, pygeometry.Pose(R, t))
    if shot_id in rig_assignments: orec.triangulate_shot_features(tracks_manager, reconstruction, new_shots, data.config)
    for i, s in enumerate(inliers):
        if s: orec.add_observation_to_reconstruction(tracks_manager, reconstruction, shot_id, ids[i])
    if Sound.active: Sound.support.append(ninliers)
    report["shots"] = list(new_shots); return True, new_shots, report

# ---------- registration of two blocks on their shared tracks ----------
def _sim(a, b, mirror=False):
    """b ~ k R a + t (least squares). mirror=True forces an improper R (a reflection)."""
    ma, mb = a.mean(0), b.mean(0); U, s, Vt = np.linalg.svd((b - mb).T @ (a - ma) / len(a)); d = np.sign(np.linalg.det(U @ Vt))
    D = np.diag([1, 1, -d if mirror else d]); R = U @ D @ Vt; k = np.trace(np.diag(s) @ D) / ((a - ma) ** 2).sum(1).mean(); return k, R, mb - k * R @ ma

def _spread(p):
    """Size of a point set that a few stray points do not change: median distance from the median point."""
    return float(np.median(np.linalg.norm(p - np.median(p, 0), axis=0 if p.ndim == 1 else 1)))

# Sampling. A motion that only a small share of the shared tracks follow is not met by drawing three tracks at random
# (at 5% an all-true triple comes once in 8000 draws). A similarity keeps the ratios of distances, so two tracks i, j
# fix the scale between the blocks, and every other track l of the same motion must show that scale in its distances to
# both: |dA(i,l) - k dB(i,l)| <= 2 tol (1 + dA(i,l) / dA(i,j)), which follows from each of the points being within tol
# of the motion. Pairs are drawn at random; a pair of the motion is known by the number of tracks that pass.
LINK_CONFIDENCE = 0.99          # chance that at least one drawn pair lies in a motion of the wanted size
GUIDE_FLOOR = 0.001             # tightest agreement tested, as a share of the scene size (the floor register() also uses) ...
GUIDE_STEP = 2.0                # ... then twice as loose each time, up to the tolerance asked for
GUIDE_MAX_POINTS = 5000         # distances between all shared tracks are held: 2 x n x n x 4 bytes (200 MB at 5000)
GUIDE_MAX_WORK = 2.5e9          # pairs x tracks looked at in one search (about 30 s); fewer pairs are drawn beyond that
GUIDE_VERIFY = 40               # pairs per tolerance whose motion is fitted and counted on all tracks
GUIDE_OFF = 1.15                # a pair's count is compared with its count at a scale this factor off (chance agreement only)

def _pairs_needed(n, least):
    """Pairs to draw so that, with LINK_CONFIDENCE, one has both tracks in a motion followed by `least` of n tracks."""
    q = least * (least - 1.0) / (n * (n - 1.0))
    return 1 if q >= 1 else int(np.ceil(np.log(1 - LINK_CONFIDENCE) / np.log1p(-q)))

def _guided(pa, pb, tol, ext, rng, least, offer, enough):
    """Offers candidate motions as track indices (i, j, tracks that show the pair's scale to both i and j), the
    tightest agreement first; stops loosening once enough() says a motion of the wanted size has been found."""
    n = len(pa); least = max(3, least)
    if n < 6: return dict(pairs=0, confidence=0.0)
    da = np.linalg.norm(pa[:, None, :].astype(np.float32) - pa[None, :, :].astype(np.float32), axis=2)
    db = np.linalg.norm(pb[:, None, :].astype(np.float32) - pb[None, :, :].astype(np.float32), axis=2)
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = da / db; inv_db = 1.0 / db; inv_da = 1.0 / da
    np.fill_diagonal(ratio, np.nan); np.fill_diagonal(inv_db, 0); del db, da
    levels = []; t = min(tol, GUIDE_FLOOR * ext)
    while True:
        levels.append(t)
        if t >= tol: break
        t = min(tol, t * GUIDE_STEP)
    thr = np.array([2 * t for t in levels], np.float32)
    want = _pairs_needed(n, least); T = int(max(1, min(want, GUIDE_MAX_WORK / n)))
    q = min(1.0, least * (least - 1.0) / (n * (n - 1.0))); confidence = float(1 - (1 - q) ** T)
    I = rng.integers(0, n, T); J = rng.integers(0, n - 1, T); J = J + (J >= I); step = max(8, int(2e5 // n))

    def misfit(i, j, off=1.0):
        """Per pair and track: by how much the track's distances to i and to j miss the pair's scale (x off), as a
        multiple of what one unit of tolerance allows."""
        k = (ratio[i, j] * off)[:, None]; base = inv_da[i, j][:, None]; ri = ratio[i]; rj = ratio[j]
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.maximum(np.abs(ri - k) / (inv_db[i] + ri * base), np.abs(rj - k) / (inv_db[j] + rj * base))

    on = np.zeros((len(levels), T), np.int32)
    for s in range(0, T, step):
        u = misfit(I[s:s + step], J[s:s + step])
        for a in range(len(levels)): on[a, s:s + step] = (u <= thr[a]).sum(1)
    floor = max(2, least // 2); tried = 0
    for a in range(len(levels)):
        c = np.nonzero(on[a] >= floor)[0]
        if len(c) > max(GUIDE_VERIFY, T // 10): c = c[np.argsort(-on[a, c])[:max(GUIDE_VERIFY, T // 10)]]
        if not len(c): continue
        off = np.zeros(len(c))
        for s in range(0, len(c), step):                              # the same pairs at a wrong scale: chance agreement only
            ii, jj = I[c[s:s + step]], J[c[s:s + step]]
            off[s:s + step] = ((misfit(ii, jj, GUIDE_OFF) <= thr[a]).sum(1) + (misfit(ii, jj, 1 / GUIDE_OFF) <= thr[a]).sum(1)) / 2.0
        excess = on[a, c] - off; order = np.argsort(-excess)[:GUIDE_VERIFY]
        for o in order:
            if excess[o] < floor: break
            i, j = int(I[c[o]]), int(J[c[o]]); u = misfit(np.array([i]), np.array([j]))[0]
            offer(i, j, np.nonzero(u <= thr[a])[0]); tried += 1
        if enough(): break
    return dict(pairs=T, pairs_wanted=want, confidence=confidence, levels=a + 1, fitted=tried)

def _ransac(pa, pb, tol, mirror, rng, use=None, trials=4000, least=None, ext=None, info=None, guide=True):
    """Largest set of tracks that agree with one similarity (a mirrored one if mirror) to within tol.
    least: the smallest motion that matters to the caller; it sets how many pairs the guided search draws."""
    idx = np.arange(len(pa)) if use is None else np.nonzero(use)[0]; best = np.zeros(len(pa), bool); least = least if least else LINK_MIN
    if len(idx) < 4: return best
    # The blocks' units are unrelated: one may be scaled by the markers (millimetres) and the other not, so the scale
    # between them can be any number. A sample is judged against the ratio of the two point sets' own sizes instead.
    sa, sb = _spread(pa[idx]), _spread(pb[idx]); k0 = sa / sb if sa > 0 and sb > 0 else 1.0

    def offer(s):
        nonlocal best
        if len(s) < 3 or np.linalg.matrix_rank(pb[s] - pb[s].mean(0), tol=1e-12) < 2: return
        k, R, t = _sim(pb[s], pa[s], mirror)
        if not (0.02 < k / k0 < 50): return
        inl = np.linalg.norm(k * pb @ R.T + t - pa, axis=1) < tol
        if use is not None: inl &= use
        if inl.sum() > best.sum(): best = inl

    # 1. guided by the scale that pairs of tracks agree on
    sub = idx if len(idx) <= GUIDE_MAX_POINTS else rng.choice(idx, GUIDE_MAX_POINTS, replace=False)

    def candidate(i, j, members):
        offer(sub[np.r_[i, j, members]])
        for l in (members if len(members) <= 6 else rng.choice(members, 6, replace=False)): offer(sub[[i, j, l]])

    if guide:
        g = _guided(pa[sub], pb[sub], tol, ext if ext else sa * 4, rng, least, candidate, lambda: best.sum() >= least)
        if info is not None: info.update(g, tracks=len(sub))
    # 2. three tracks at random, as before; no more draws than the best set so far makes worth while
    done = 0
    while done < trials:
        w = max(best.sum(), 3) / float(len(idx)); need = np.log(1 - LINK_CONFIDENCE) / np.log1p(-min(w ** 3, 1 - 1e-12))
        if done >= need: break
        offer(rng.choice(idx, 3, replace=False)); done += 1
    for _ in range(5):
        if best.sum() < 4: break
        k, R, t = _sim(pb[best], pa[best], mirror); inl = np.linalg.norm(k * pb @ R.T + t - pa, axis=1) < tol
        if use is not None: inl &= use
        best = inl
    return best

def _left_out_residuals(pa, pb, inl, mirror=False):
    """For every agreeing track: its distance from the motion fitted to all the OTHER agreeing tracks."""
    a = pb[inl].astype(float); b = pa[inl].astype(float); m = len(a)
    Sa, Sb = a.sum(0), b.sum(0); Sba = b.T @ a; Saa = (a * a).sum()
    ma = (Sa - a) / (m - 1); mb = (Sb - b) / (m - 1)                                   # means without track i
    C = (Sba[None] - b[:, :, None] * a[:, None, :]) / (m - 1) - mb[:, :, None] * ma[:, None, :]
    var = (Saa - (a * a).sum(1)) / (m - 1) - (ma * ma).sum(1)
    U, s, Vt = np.linalg.svd(C); d = np.sign(np.linalg.det(U @ Vt)); d = -d if mirror else d
    D = np.ones((m, 3)); D[:, 2] = d; R = (U * D[:, None, :]) @ Vt; k = (s * D).sum(1) / var
    t = mb - k[:, None] * np.einsum("nij,nj->ni", R, ma)
    return np.linalg.norm(k[:, None] * np.einsum("nij,nj->ni", R, a) + t - b, axis=1)

def _corroborated(pa, pb, inl, tol, mirror=False):
    """Agreeing tracks that also agree with the motion fitted without them. A false track far from all the others is
    fitted to, so its own residual is small; left out, it lies wherever chance put it (2026-12-25: one such track
    turned a link carried by a small patch by 7.5 degrees)."""
    inl = inl.copy()
    for _ in range(10):
        if inl.sum() < 6: break
        r = _left_out_residuals(pa, pb, inl, mirror); ids = np.nonzero(inl)[0]
        if not (r >= tol).any(): break
        inl[ids[r >= tol]] = False
    return inl

def _placement_sd(q, r, where):
    """How well the fitted motion places points `where` (in the main block's frame): 1 sd of their position, from the
    agreeing tracks' residuals r at positions q. A similarity fitted to tracks in a small patch holds the patch and
    lets the far side of the block swing: position, rotation and scale each add their share."""
    m = len(q); dof = 3 * m - 7
    if dof <= 0: return np.full(len(where), np.inf)
    s2 = float((r ** 2).sum()) / dof; c = q.mean(0); p = q - c; rr = (p * p).sum()
    inertia = rr * np.eye(3) - p.T @ p
    rot = s2 * np.linalg.pinv(inertia, rcond=1e-9, hermitian=True); w = where - c; ww = (w * w).sum(1)
    turn = ww * np.trace(rot) - np.einsum("ni,ij,nj->n", w, rot, w)
    return np.sqrt(np.maximum(3 * s2 / m + turn + s2 * ww / rr if rr > 0 else np.inf, 0))

def register(pa, pb, ext, seed=0, whole=None):
    """Similarity taking block B's points onto block A's. Returns the fit and how alone it stands.
    whole: all of block B's points (its own frame), over which the link's accuracy is given."""
    rng = np.random.default_rng(seed); tol0 = 0.01 * ext; info = {}
    inl = _ransac(pa, pb, tol0, False, rng, least=LINK_MIN, ext=ext, info=info)
    if inl.sum() < 4: return dict(shared=len(pa), agree=int(inl.sum()), other=0, mirrored=0, tol=tol0 / ext, search=info)
    k, R, t = _sim(pb[inl], pa[inl]); r = np.linalg.norm(k * pb @ R.T + t - pa, axis=1)
    tol = min(tol0, max(4 * 1.4826 * float(np.median(r[inl])), 0.001 * ext))        # tighten to the blocks' own agreement
    inl = r < tol
    for _ in range(5):
        if inl.sum() < 4: break
        k, R, t = _sim(pb[inl], pa[inl]); r = np.linalg.norm(k * pb @ R.T + t - pa, axis=1); inl = r < tol
    lone = 0
    if inl.sum() >= 6:                                                # every agreeing track must be borne out by the others
        kept = _corroborated(pa, pb, inl, tol); lone = int(inl.sum() - kept.sum())
        if lone and kept.sum() >= 4:
            k, R, t = _sim(pb[kept], pa[kept]); r = np.linalg.norm(k * pb @ R.T + t - pa, axis=1); inl = kept
    n_agree = int(inl.sum())
    # The two rivals are searched as hard as the link they could overturn: another motion counts from agree / LINK_DOMINANCE
    # tracks on, a mirrored one from agree / MIRROR_DOMINANCE (or from LINK_MIN, when it could itself be the verdict).
    can_link = n_agree >= LINK_MIN
    other = _ransac(pa, pb, tol, False, rng, use=~(r < tol), least=int(n_agree // LINK_DOMINANCE) + 1, ext=ext, guide=can_link)   # best other proper motion among the rest
    mir = _ransac(pa, pb, tol, True, rng, least=int(np.ceil(n_agree / MIRROR_DOMINANCE)) if can_link else LINK_MIN, ext=ext)       # best mirrored motion among all
    f = dict(shared=len(pa), agree=n_agree, other=int(other.sum()), mirrored=int(mir.sum()), tol=tol / ext, k=float(k), R=R, t=t,
             resid=float(np.median(r[inl]) / ext) if inl.sum() else None, lone=lone, search=info)
    if n_agree >= 4:
        where = k * (pb if whole is None else whole) @ R.T + t; sd = _placement_sd(k * pb[inl] @ R.T + t, r[inl], where)
        f["far"] = float(np.percentile(sd, 97.5) / ext)               # 1 sd of where the far side of block B lands, in scene sizes
        f["centre"] = (k * pb[inl] @ R.T + t).mean(0)
    return f

def _perturbed(f, PB, ext):
    """Diagnostic (ODM_BLOCK_JOIN_PERTURB="degrees,scale percent[,seed]"): the link turned and scaled about the centre of
    its agreeing tracks, as an inaccurate link carried by a small patch would be. Shows what the joint adjustment repairs."""
    v = [float(x) for x in os.environ["ODM_BLOCK_JOIN_PERTURB"].split(",")]; deg, pct, seed = v[0], (v[1] if len(v) > 1 else 0.0), int(v[2]) if len(v) > 2 else 0
    ax = np.random.default_rng(seed).normal(size=3); ax /= np.linalg.norm(ax); a = np.radians(deg); K = np.array([[0, -ax[2], ax[1]], [ax[2], 0, -ax[0]], [-ax[1], ax[0], 0]])
    Rp = np.eye(3) + np.sin(a) * K + (1 - np.cos(a)) * K @ K; sc = 1 + pct / 100.0; c = f["centre"]
    where = f["k"] * np.array(list(PB.values())) @ f["R"].T + f["t"]; moved = c + sc * (where - c) @ Rp.T
    g = dict(f); g["k"] = sc * f["k"]; g["R"] = Rp @ f["R"]; g["t"] = c + sc * Rp @ (f["t"] - c)
    _say("DIAGNOSTIC: the link is turned by %.2f degrees and scaled by %+.2f%% about its agreeing tracks; this moves the far side of the block by %.3f%% of the scene size (97.5th percentile; median %.3f%%)"
         % (deg, pct, 100 * np.percentile(np.linalg.norm(moved - where, axis=1), 97.5) / ext, 100 * np.median(np.linalg.norm(moved - where, axis=1)) / ext))
    return g

def _points(rec): return {t: np.array(p.coordinates) for t, p in rec.points.items()}

def _centres(rec): return np.array([s.pose.get_origin() for s in rec.shots.values()])

def _extent(P):
    X = np.array(list(P.values())); return float(np.linalg.norm(np.percentile(X, 97.5, axis=0) - np.percentile(X, 2.5, axis=0)))

LINK_SD = 3.0               # a link is trusted where 3 sd of its placement stay inside what the joint adjustment can use

def link(PA, PB, ext, cameras=None, angle=None):
    """cameras: block B's camera centres (its own frame); angle: OpenSfM's triangulation threshold (radians).
    With both given, a link must also be accurate enough for the joint adjustment that follows it: a track seen from
    both blocks ties them only if its rays still meet within `angle`, that is if the link misplaces the point by less
    than angle x its distance from the cameras. A link whose far side is placed more loosely than that (LINK_SD sd)
    would leave the far side untied, so it counts as not linked and the next feature budget is tried."""
    ids = [t for t in PB if t in PA]
    if len(ids) < 6: return dict(shared=len(ids), agree=0, other=0, mirrored=0, verdict="too few shared tracks")
    whole = np.array(list(PB.values()))
    f = register(np.array([PA[t] for t in ids]), np.array([PB[t] for t in ids]), ext, whole=whole)
    if f["agree"] >= LINK_MIN and f["agree"] >= LINK_DOMINANCE * f["other"] and f["agree"] >= MIRROR_DOMINANCE * f["mirrored"]: f["verdict"] = "linked"
    elif f["mirrored"] >= LINK_MIN and f["mirrored"] >= MIRROR_DOMINANCE * f["agree"]: f["verdict"] = "mirrored"
    else: f["verdict"] = "not linked"
    if cameras is not None and angle and "far" in f:
        depth = float(np.median(np.linalg.norm(np.asarray(cameras) - np.median(whole, 0), axis=1)))
        f["reach"] = angle * f["k"] * depth / ext                   # misplacement that shared tracks still tie, in scene sizes
        if f["verdict"] == "linked" and LINK_SD * f["far"] > f["reach"]: f["verdict"] = "not linked"; f["loose"] = True
    return f

def _fmt(f):
    m = "%d shared tracks, %d agree with one motion (best other motion %d, best mirrored %d)" % (f["shared"], f["agree"], f["other"], f["mirrored"])
    if f.get("loose"): m += "; these do not hold the whole block: its far side would be placed only to within %.2f%% of the scene size (%g sd), and tracks seen from both blocks tie them only up to %.2f%%" % (100 * LINK_SD * f["far"], LINK_SD, 100 * f["reach"])
    return m

def _drop_orphans(rec):
    """Points that fewer than two cameras still see."""
    gone = [p.id for p in rec.points.values() if len(p.get_observations()) < 2]
    for t in gone: rec.remove_point(t)
    return len(gone)

def _displaced(main, name):
    """Diagnostic (ODM_BLOCK_JOIN_STRAY=<photo>): that photo's camera is moved to the other side of the specimen, still
    looking at it, before the single-camera test. With ODM_BLOCK_JOIN_SETTLE=0 it stays there (what a stray does to a model)."""
    if name not in main.shots: _say("DIAGNOSTIC: %s is not in the placement" % name); return
    X = np.array([p.coordinates for p in main.points.values()]); c = np.median(X, 0); shot = main.shots[name]
    R = shot.pose.get_rotation_matrix(); t = shot.pose.translation; u = R.T @ np.array([0.0, 1.0, 0.0]); Q = 2 * np.outer(u, u) - np.eye(3)      # half a turn about the camera's up axis through the points
    o = shot.pose.get_origin(); pose = pygeometry.Pose(); pose.set_rotation_matrix(R @ Q); pose.translation = R @ (c - Q @ c) + t; shot.pose = pose
    _say("DIAGNOSTIC: %s was moved by %.0f%% of the scene size before the single-camera test" % (name, 100 * np.linalg.norm(shot.pose.get_origin() - o) / _extent(_points(main))))

def settle_contradicted(data, tm, main, bj, gcp=None):
    """A camera whose own observations or own mask contradict the finished placement does not stay in it as it is
    (poseguard.py, Test 5: found in real photo sets, single cameras 2 to 5 skull sizes off after a resection that
    counted as sound). Such a camera is taken out with the points only it held, placed again by the sound rule against
    the points the other cameras agree on, and kept only if it then passes the same test; otherwise the placement
    goes on without it, and it is named. More than MAX_LOOSE of the cameras failing is not single misplaced photos:
    nothing is changed then and the pose guard reports them."""
    bj["contradicted"] = []
    if os.environ.get("ODM_BLOCK_JOIN_STRAY"): _displaced(main, os.environ["ODM_BLOCK_JOIN_STRAY"])
    if os.environ.get("ODM_BLOCK_JOIN_SETTLE", "1") == "0": return main
    try:
        import poseguard as pg
        masks = pg.mask_files(data.data_path); odd = pg.contradicted(pg.camera_checks(main, tm, masks))
    except Exception as e:
        logger.warning("the single-camera test could not be made: %s" % e); return main
    if not odd: return main
    if len(odd) > MAX_LOOSE * len(main.shots):
        _say("WARNING: %d of %d photos contradict the finished placement (%s ...). That is more than single misplaced photos; the placement is left as it is"
             % (len(odd), len(main.shots), "; ".join("%s: %s" % (c, w) for c, w in sorted(odd.items())[:3])))
        bj["contradicted"] = [dict(photo=c, why=w, outcome="left as placed") for c, w in sorted(odd.items())]; return main
    names = sorted(odd); _say("%d photo(s) contradict the finished placement: %s" % (len(names), "; ".join("%s (%s)" % (c, odd[c]) for c in names)))
    cp = data.load_camera_models(); rc = data.load_rig_cameras(); threshold = data.config["resection_threshold"]; min_inliers = data.config["resection_min_inliers"]
    for c in names: main.remove_shot(c)
    _drop_orphans(main); again = []; keep = orec.resect; Sound.active = True
    try:
        for c in names:                                               # placed again from the points the others agree on, by the sound rule
            if os.environ.get("ODM_BLOCK_JOIN_SETTLE") == "remove": break
            ok, new_shots, _r = sound_resect(data, tm, main, c, threshold, min_inliers)
            if ok:
                orec.bundle_shot_poses(main, new_shots, cp, rc, data.config); orec.triangulate_shot_features(tm, main, new_shots, data.config); again.append(c)
    finally:
        Sound.active = False; orec.resect = keep
    still = {}
    if again:
        if os.environ.get("ODM_BLOCK_JOIN_SETTLE_BUNDLE", "1") != "0":       # the placement and the photos placed again adjust to each other
            orec.bundle(main, cp, rc, gcp, data.config); orec.align_reconstruction(main, gcp, data.config)      # adjusted and laid on the markers, as a placement ends
        try: still = pg.contradicted({c: v for c, v in pg.camera_checks(main, tm, masks).items() if c in again})
        except Exception as e: logger.warning("the single-camera test could not be repeated: %s" % e); still = {c: "not testable" for c in again}
        for c in still: main.remove_shot(c)
        if still: _drop_orphans(main)
    for c in names:
        if c in again and c not in still:
            _say("%s was placed again from the points the other cameras agree on and now fits them" % c); bj["contradicted"].append(dict(photo=c, why=odd[c], outcome="placed again"))
        else:
            _say("%s could not be placed soundly (%s) and is left out of the placement; the model is built without it"
                 % (c, "placed again, it still contradicts it: " + still[c] if c in still else "no attempt: ODM_BLOCK_JOIN_SETTLE=remove" if os.environ.get("ODM_BLOCK_JOIN_SETTLE") == "remove"
                    else "no sound resection against the other cameras' points"))
            bj["contradicted"].append(dict(photo=c, why=odd[c], outcome="taken out"))
    return main

def block_join(data, tm, K):
    t_start = time.time(); stock_resect = orec.resect; orec.resect = sound_resect; Sound.active = True; Sound.support = []; Sound.rejected = 0
    # A start the mirror guard puts aside must leave no trace in what the sound rule compares new photos with.
    mg.STATE = (lambda: (list(Sound.support), Sound.rejected), lambda m: (Sound.support.__setitem__(slice(None), m[0]), setattr(Sound, "rejected", m[1])))
    try: report, recs = mg.guarded_incremental(data, tm, K)
    finally: Sound.active = False; mg.STATE = None
    bj = report["block_join"] = dict(blocks=[len(r.shots) for r in recs], unsound_resections_refused=Sound.rejected, links=[], seconds_blocks=time.time() - t_start)
    gcp = data.load_ground_control_points(); all_images = set(tm.get_shot_ids())
    _say("blocks placed by sound resections only: %s photos (of %d); %d weakly supported additions were refused" % (" + ".join(str(len(r.shots)) for r in recs) or "none", len(all_images), Sound.rejected))
    if not recs: orec.resect = stock_resect; return report, recs
    blocks = [r for r in recs if len(r.shots) >= MIN_BLOCK] or recs[:1]
    main = blocks[0]; others = blocks[1:]; merged_any = False; t0 = time.time(); groups = []
    if others:
        PA = _points(main); ext = _extent(PA); groups.append(set(main.shots)); J = io.reconstructions_to_json([main])[0]; J["points"] = {}; cfg = dict(data.config); pending = list(others); progress = True; twin_tried = set()
        while pending and progress:
            progress = False
            for B in sorted(pending, key=lambda b: -len(set(b.points) & set(PA))):
                f = link(PA, _points(B), ext, _centres(B), cfg.get("triangulation_threshold"))
                if f["verdict"] != "linked" and not f.get("loose") and f["shared"] >= LINK_MIN and id(B) not in twin_tried:
                    # A block that is the mirror image of the specimen (a mirrored start the guard did not catch) shares its
                    # tracks with the main block but fits it badly or only through a reflection: test its twin once.
                    twin_tried.add(id(B)); _say("block of %d photos does not fit the main block as placed (%s; best fit %s); testing its mirror twin" % (len(B.shots), _fmt(f), "is a mirrored motion" if f["verdict"] == "mirrored" else "is too weak"))
                    c2 = dict(cfg); c2["optimize_camera_parameters"] = False; c2["bundle_use_gcp"] = False; c2["bundle_use_gps"] = False
                    B2 = mg._refit(data, tm, mg._twin_json(io.reconstructions_to_json([B])[0]), c2, 2); f2 = link(PA, _points(B2), ext, _centres(B2), cfg.get("triangulation_threshold")); f2["twin_used"] = True
                    if f2["verdict"] == "linked": pending[[id(x) for x in pending].index(id(B))] = B2; twin_tried.add(id(B2)); B = B2; f = f2; _say("the twin fits: the block was a mirror image and is replaced by its twin")
                    else: f["verdict"] = "not linked"
                f["photos"] = len(B.shots); bj["links"].append({a: b for a, b in f.items() if a not in ("R", "t", "centre", "search")})
                if f["verdict"] != "linked":
                    _say("block of %d photos NOT linked to the main block: %s" % (len(B.shots), _fmt(f))); continue
                _say("block of %d photos linked to the main block: %s; residual %.3f%% of the scene size, scale between blocks %.4f; the link places the far side of the block to within %.3f%% of the scene size (1 sd%s)%s"
                     % (len(B.shots), _fmt(f), 100 * f["resid"], f["k"], 100 * f["far"], "; tracks seen from both blocks tie them up to %.2f%%" % (100 * f["reach"]) if f.get("reach") else "",
                        "; %d agreeing track(s) not borne out by the others were left out" % f["lone"] if f.get("lone") else ""))
                if os.environ.get("ODM_BLOCK_JOIN_PERTURB"): f = _perturbed(f, _points(B), ext)
                groups.append(set(B.shots)); oalign.apply_similarity(B, f["k"], f["R"], f["t"]); JB = io.reconstructions_to_json([B])[0]
                J["shots"].update(JB["shots"]); J["rig_instances"].update(JB["rig_instances"])
                for c, v in JB["cameras"].items(): J["cameras"].setdefault(c, v)
                for c, v in (JB.get("rig_cameras") or {}).items(): J.setdefault("rig_cameras", {}).setdefault(c, v)
                for t, x in _points(B).items(): PA.setdefault(t, x)
                pending = [x for x in pending if x is not B]; progress = True; merged_any = True; break
        if merged_any:
            main = io.reconstructions_from_json([J])[0]; cp = data.load_camera_models(); rc = data.load_rig_cameras()
            orec.retriangulate(tm, main, data.config); orec.bundle(main, cp, rc, None, data.config); orec.retriangulate(tm, main, data.config)
        others = pending
    bj["seconds_link"] = time.time() - t0; t0 = time.time()
    kept = [b for b in others]; in_blocks = set(main.shots) | {s for b in kept for s in b.shots}; loose = all_images - in_blocks; n_loose = len(loose)
    if merged_any or loose:                                                         # one block and no loose photo: the placement is OpenSfM's own, nothing to add
        orec.resect = sound_resect; Sound.active = True
        try: main, g1 = orec.grow_reconstruction(data, tm, main, loose, gcp)      # also the final alignment and bundle adjustment
        finally: Sound.active = False
    after_sound = len(loose)
    if loose and len(loose) <= MAX_LOOSE * len(all_images):                         # last resort for a few single photos: OpenSfM's stock rule
        orec.resect = stock_resect; main, g2 = orec.grow_reconstruction(data, tm, main, loose, gcp)
    elif loose:                                                                     # many photos without a sound resection: never hang them on weak ones
        _say("WARNING: %d photos (over %d%% of the session) have no sound resection; they are left out rather than added on weak support" % (len(loose), round(100 * MAX_LOOSE)))
    orec.resect = stock_resect
    bj.update(seconds_final=time.time() - t0, loose_photos=n_loose, loose_added_soundly=n_loose - after_sound, loose_added_by_stock_rule=after_sound - len(loose), left_out=len(loose),
              unlinked_blocks=[len(b.shots) for b in kept], final_main=len(main.shots))
    if merged_any:
        try:
            bj["join_quality"] = block_offsets(main, tm, groups)
            for q in bj["join_quality"]:
                if "median" in q: _say("after the joint adjustment the block of %d photos sits on the others to within %.4f%% of the scene size (median over %d tracks seen from both sides; %.4f%% at most)" % (q["photos"], 100 * q["median"], q["tracks"], 100 * q["max"]))
                else: _say("after the joint adjustment only %d tracks are seen from both the block of %d photos and the others: too few to measure how they sit on each other" % (q["tracks"], q["photos"]))
        except Exception as e: logger.warning("join quality could not be measured: %s" % e)
    if n_loose: _say("%d photos were in no block: %d added by the sound rule, %d by OpenSfM's stock rule, %d left out" % (n_loose, n_loose - after_sound, after_sound - len(loose), len(loose)))
    if kept: _say("WARNING: %d block(s) could not be linked and stay separate placements: %s photos. The session's poses are not tied by enough agreeing tracks." % (len(kept), ", ".join(str(len(b.shots)) for b in kept)))
    main = settle_contradicted(data, tm, main, bj, gcp)
    _say("one placement of %d photos from %d block(s)" % (len(main.shots), len(blocks) - len(kept)) if not kept else "main placement holds %d of %d photos" % (len(main.shots), len(all_images)))
    report["not_reconstructed_images"] = sorted(all_images - set(main.shots) - {s for b in kept for s in b.shots})
    return report, sorted([main] + kept, key=lambda r: -len(r.shots))

def block_offsets(rec, tm, groups, thr=0.004):
    """How well do the linked blocks sit on each other in the finished placement? For each block, the tracks kept in two
    or more of its photos and in two or more photos of the other blocks are triangulated from each side alone, and the
    rigid motion between the two clouds is fitted. A perfect join gives no motion. Returned as a share of the scene size."""
    import collections
    ids = list(rec.points.keys()); idx = {t: i for i, t in enumerate(ids)}; X = np.array([rec.points[t].coordinates for t in ids]); gid = {s: k for k, g in enumerate(groups) for s in g}
    ext = float(np.linalg.norm(np.percentile(X, 97.5, axis=0) - np.percentile(X, 2.5, axis=0))); obs = collections.defaultdict(list)
    for sid, shot in rec.shots.items():
        if sid not in gid: continue
        ob = tm.get_shot_observations(sid); tt = [t for t in ob if t in idx]
        if not tt: continue
        ii = np.array([idx[t] for t in tt]); p = np.array([ob[t].point for t in tt]); e = np.linalg.norm(shot.project_many(X[ii]) - p, axis=1)
        Rw = shot.pose.get_rotation_matrix().T; o = shot.pose.get_origin(); bw = shot.camera.pixel_bearing_many(p) @ Rw.T
        for k in np.nonzero(e < thr)[0]: obs[ii[k]].append((gid[sid], o, bw[k]))
    def tri(L):
        O = np.array([l[1] for l in L]); V = np.array([l[2] for l in L])
        if np.degrees(np.arccos(np.clip((V @ V.T).min(), -1, 1))) < 3: return None
        A = np.zeros((3, 3)); b = np.zeros(3)
        for o, v in zip(O, V): P = np.eye(3) - np.outer(v, v); A += P; b += P @ o
        return np.linalg.solve(A, b)
    def kabsch(A, B):
        ma, mb = A.mean(0), B.mean(0); U, s_, Vt = np.linalg.svd((B - mb).T @ (A - ma)); D = np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))]); R = U @ D @ Vt; return R, mb - R @ ma
    out = []
    for g in range(len(groups)):
        if len(groups) == 2 and g == 0: continue                     # with two blocks, one comparison says it all
        P1, P2 = [], []
        for L in obs.values():
            a1 = [l for l in L if l[0] == g]; a2 = [l for l in L if l[0] != g]
            if len(a1) < 2 or len(a2) < 2: continue
            y1, y2 = tri(a1), tri(a2)
            if y1 is not None and y2 is not None: P1.append(y1); P2.append(y2)
        if len(P1) < 20: out.append(dict(photos=len(groups[g]), tracks=len(P1))); continue
        P1 = np.array(P1); P2 = np.array(P2); keep = np.ones(len(P1), bool)
        for _ in range(5):
            R, t = kabsch(P1[keep], P2[keep]); r = np.linalg.norm(P1 @ R.T + t - P2, axis=1); keep = r < max(3 * 1.4826 * np.median(r[keep]), 1e-12) + np.median(r[keep])
        mv = np.linalg.norm(P1 @ R.T + t - P1, axis=1) / ext
        out.append(dict(photos=len(groups[g]), tracks=int(len(P1)), median=float(np.median(mv)), max=float(np.percentile(mv, 99))))
    return out

def _budget(d):
    for l in open(os.path.join(d, "config.yaml")):
        if l.startswith("feature_min_frames:"): return int(float(l.split(":")[1]))
    return None

def _rematch(d, budget):
    """Detect features again with a larger budget, match and build tracks (OpenSfM's own commands on the same folder)."""
    import shutil, subprocess
    p = os.path.join(d, "config.yaml"); lines = [l for l in open(p).read().split("\n") if not l.startswith("feature_min_frames:")]; open(p + ".new", "w").write("\n".join([l for l in lines if l] + ["feature_min_frames: %d" % budget]) + "\n"); os.replace(p + ".new", p)
    for x in ("features", "matches"): shutil.rmtree(os.path.join(d, x), ignore_errors=True)
    for x in ("tracks.csv", "reconstruction.json"):
        if os.path.exists(os.path.join(d, x)): os.remove(os.path.join(d, x))
    for cmd in ("detect_features", "match_features", "create_tracks"):
        subprocess.run(["/code/SuperBuild/install/bin/opensfm/bin/opensfm", cmd, d], check=True, stdout=subprocess.DEVNULL if os.environ.get("ODM_BLOCK_JOIN_QUIET") else None)

def main():
    mode, d = sys.argv[1:3]; K = int(os.environ.get("ODM_MIRROR_GUARD_SHOTS", mg.K_DEFAULT)); logging.basicConfig(format="%(asctime)s %(levelname)s: %(message)s", level=logging.INFO)
    if mode != "reconstruct": raise SystemExit("usage: blockjoin.py reconstruct <opensfm dir>")
    data = dataset.DataSet(d)
    if os.environ.get("ODM_BLOCK_JOIN", "1") == "0" or data.config.get("reconstruction_algorithm", "incremental") != "incremental" or os.environ.get("ODM_MIRROR_GUARD", "1") == "0":
        sys.argv = ["mirrorguard.py", "reconstruct", d]; return mg.main()
    first_budget = None; history = []; attempts = []; n_photos = len(data.images())

    def placed(rs): return len(rs[0].shots) if rs else 0

    while True:
        tm = data.load_tracks_manager(); report, recs = block_join(data, tm, K); bj = report["block_join"]; budget = _budget(d)
        if first_budget is None: first_budget = budget
        history.append(dict(feature_budget=budget, blocks=bj["blocks"], unlinked_blocks=bj.get("unlinked_blocks", []), links=bj["links"], placed=placed(recs))); bj["feature_budget_history"] = history
        # A placement is complete when its blocks are linked and no more than MAX_LOOSE of the photos are outside it (what the
        # pose guard accepts). Anything less asks for more features: a pose that falls apart into single photos or small
        # blocks leaves no "unlinked block" behind, and was never tried again (17 of 21 failures in thinned real sets).
        short = placed(recs) < (1 - MAX_LOOSE) * n_photos
        if not (bj.get("unlinked_blocks") or short) or os.environ.get("ODM_BLOCK_JOIN_ESCALATE", "1") == "0" or budget is None or budget * 2 > first_budget * MAX_ESCALATION: break
        # The feature budget follows what the session shows: blocks that share too few agreeing tracks to be linked get
        # more (smaller) features, which is where the tracks between poses come from. Whole session, twice the budget.
        if bj.get("unlinked_blocks"): _say("the blocks are not tied by enough agreeing tracks at %d features per photo: detecting %d features per photo and matching again" % (budget, 2 * budget))
        else: _say("only %d of %d photos are in the placement at %d features per photo: detecting %d features per photo and matching again" % (placed(recs), n_photos, budget, 2 * budget))
        kept_tracks = os.path.join(d, "tracks_at_%d.csv" % budget)                # the tracks belong to the placement made from them
        try: shutil.copyfile(os.path.join(d, "tracks.csv"), kept_tracks)
        except OSError: kept_tracks = None
        attempts.append((budget, report, recs, kept_tracks))
        t0 = time.time()
        try: _rematch(d, 2 * budget)
        except Exception as e:                                             # e.g. feature detection killed for memory: the placement in hand is the result
            _say("WARNING: features at %d per photo could not be made (%s: %s); the placement made at %d features per photo is kept" % (2 * budget, type(e).__name__, str(e)[:120], budget))
            if kept_tracks: shutil.copyfile(kept_tracks, os.path.join(d, "tracks.csv"))
            attempts.pop(); data = dataset.DataSet(d); tm = data.load_tracks_manager(); bj["rematch_failed_at"] = 2 * budget; break
        data = dataset.DataSet(d); _say("features, matching and tracks at the larger budget took %.1f minutes" % ((time.time() - t0) / 60))
    # More features do not always place more photos. The attempt that placed most is the result (the earlier one on a tie).
    best = max(attempts, key=lambda a: (placed(a[2]), -a[0])) if attempts else None
    if best and best[3] and (placed(best[2]), -len(best[1]["block_join"].get("unlinked_blocks", []))) > (placed(recs), -len(bj.get("unlinked_blocks", []))):
        _say("%d features per photo placed %d photos, %d features per photo only %d: the placement made at %d is kept" % (best[0], placed(best[2]), budget, placed(recs), best[0]))
        shutil.copyfile(best[3], os.path.join(d, "tracks.csv")); report, recs = best[1], best[2]; report["block_join"]["feature_budget_history"] = history
        report["block_join"]["kept_feature_budget"] = best[0]; data = dataset.DataSet(d); tm = data.load_tracks_manager()
    for a in attempts:
        if a[3] and os.path.exists(a[3]): os.remove(a[3])
    data.save_reconstruction(recs); checks = mg.final_checks(data, tm, recs, K)
    if mg.failed(checks) and not os.environ.get("ODM_MIRROR_GUARD_NO_SWITCH"):
        # A finished placement that is not clearly the right twin is not built upon: once more, from other start photos
        # (every start pair of the failed attempt is left out), at the feature budget reached.
        mg.retry_note(checks); mg.SKIP_STARTS.update(mg.starts_used(report)); first = checks
        tm = data.load_tracks_manager(); report, recs = block_join(data, tm, K); report["block_join"]["feature_budget_history"] = history
        data.save_reconstruction(recs); checks = mg.final_checks(data, tm, recs, K); report["mirror_guard_first_attempt"] = first
    report["mirror_guard_final"] = checks; data.save_report(io.json_dumps(report), "reconstruction.json")
    return mg.conclude(d, checks)

if __name__ == "__main__":
    sys.exit(main())
