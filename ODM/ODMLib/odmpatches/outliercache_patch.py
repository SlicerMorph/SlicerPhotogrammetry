"""Camera placement: stop re-reading every point's errors after each photo (no Slicer dependency).

Cause: ODM sets bundle_outlier_filtering_type AUTO. After the small bundle adjustment that follows each added photo,
OpenSfM's remove_outliers computes the rejection threshold from the reprojection errors of ALL points placed so far,
collected one point at a time in Python (get_error_distribution). That is about 0.45 s per photo at 80,000 points and
grows with the model: 5.4-5.6 of the 13.2 minutes of placement on 720 photos (measured).

This generator patches a copy of opensfm/reconstruction.py taken from the image: the errors are kept in a per-point
store on the reconstruction and only the points the last bundle adjustment touched are re-read, so the threshold is
computed from the same set of numbers with the same formula. Whenever all points are processed (global bundle
adjustments) the store is rebuilt from scratch, and every 100th call is checked against the original computation;
on any mismatch a warning is logged and the original computation is used for the rest of the run.

  ODM_OUTLIER_CACHE=0        switches the patch off
  ODM_OUTLIER_CACHE=verify   computes both on every call and logs the largest difference (as slow as the original)

  python3 outliercache_patch.py <output reconstruction.py> [image]
"""
import subprocess, sys
IMAGE = "opendronemap/nodeodm:gpu"; IN_IMAGE = "/code/SuperBuild/install/bin/opensfm/opensfm/reconstruction.py"; MARKER = "SlicerPhotogrammetry outlier threshold store"
_A1 = '''    if points is None:
        points = reconstruction.points
    threshold_sqr = get_actual_threshold(config, reconstruction.points) ** 2
'''
_N1 = '''    _sp_points_arg = points  # %s
    if points is None:
        points = reconstruction.points
    threshold_sqr = _sp_threshold(config, reconstruction, _sp_points_arg) ** 2
''' % MARKER
_A2 = '''    logger.info("Removed outliers: {}".format(len(outliers)))
    return len(outliers)
'''
_N2 = '''    _sp_after_removal(reconstruction, track_ids)
''' + _A2
_BEFORE = "def get_error_distribution("

HELPERS = '''
# ---- %s (see timefit/proposal/outliercache_patch.py) ----
def _sp_read(lm):
    e = list(lm.reprojection_errors.values())
    return np.array(e, dtype=float).reshape(-1, 2) if e else np.zeros((0, 2))


def _sp_from_store(config, store):
    arrays = [a for a in store.values() if len(a)]
    all_errors = np.concatenate(arrays) if arrays else np.zeros((0, 2))
    robust_mean = np.median(all_errors, axis=0)
    robust_std = 1.486 * np.median(np.linalg.norm(all_errors - robust_mean, axis=1))
    return config["bundle_outlier_auto_ratio"] * np.linalg.norm(robust_mean + robust_std)


def _sp_threshold(config, reconstruction, points_arg):
    """get_actual_threshold(config, reconstruction.points) for AUTO, re-reading only the points given in points_arg."""
    import os
    mode = os.environ.get("ODM_OUTLIER_CACHE", "1").strip()
    state = getattr(reconstruction, "_sp_outlier_state", None)
    if config["bundle_outlier_filtering_type"] != "AUTO" or mode == "0" or (state is not None and state.get("off")):
        return get_actual_threshold(config, reconstruction.points)
    allp = reconstruction.points
    if state is None or points_arg is None or len(allp) == 0:
        if len(allp) == 0:
            return get_actual_threshold(config, allp)
        state = {"store": {pid: _sp_read(lm) for pid, lm in allp.items()}, "calls": 0, "maxdiff": 0.0}
        reconstruction._sp_outlier_state = state
        return _sp_from_store(config, state["store"])
    store = state["store"]
    for pid in points_arg:
        if pid in allp:
            store[pid] = _sp_read(allp[pid])
        else:
            store.pop(pid, None)
    if len(store) != len(allp):
        current = set(allp.keys())
        for pid in [p for p in store if p not in current]:
            del store[pid]
        for pid in current - set(store):
            store[pid] = _sp_read(allp[pid])
    value = _sp_from_store(config, store)
    state["calls"] += 1
    if mode == "verify" or state["calls"] %% 100 == 0:
        exact = get_actual_threshold(config, allp)
        diff = abs(value - exact) / max(abs(exact), 1e-30)
        state["maxdiff"] = max(state["maxdiff"], diff)
        if mode == "verify" and state["calls"] %% 100 == 0:
            logger.info("Outlier threshold store: %%d calls checked, largest relative difference %%.3g" %% (state["calls"], state["maxdiff"]))
        if diff > 1e-9:
            logger.warning("Outlier threshold store differs from the full computation (%%.3g); using the full computation from here on" %% diff)
            state["off"] = True
            return exact
    return value


def _sp_after_removal(reconstruction, track_ids):
    """Keep the store in step with observations and points that remove_outliers has just removed."""
    state = getattr(reconstruction, "_sp_outlier_state", None)
    if state is None or state.get("off"):
        return
    store = state["store"]
    allp = reconstruction.points
    for pid in track_ids:
        if pid in allp:
            store[pid] = _sp_read(allp[pid])
        else:
            store.pop(pid, None)
# ---- end of %s ----


''' % (MARKER, MARKER)


def patch(text):
    if MARKER in text: return text
    if text.count(_A1) != 1 or text.count(_A2) != 1 or text.count("\n" + _BEFORE) != 1: return None
    if "import numpy as np" not in text or "def get_actual_threshold(" not in text: return None
    text = text.replace(_A1, _N1).replace(_A2, _N2)
    return text.replace("\n" + _BEFORE, "\n" + HELPERS.lstrip("\n") + _BEFORE)


if __name__ == "__main__":
    out = sys.argv[1]; image = sys.argv[2] if len(sys.argv) > 2 and sys.argv[2] != "-" else IMAGE
    text = subprocess.run(["docker", "run", "--rm", "--entrypoint", "cat", image, IN_IMAGE], capture_output=True, text=True, timeout=120).stdout
    p = patch(text) if text.strip() else None
    if p is None: print("NOT PATCHED: reconstruction.py is not laid out as expected"); sys.exit(1)
    compile(p, IN_IMAGE, "exec"); open(out, "w").write(p); print("written", out)
