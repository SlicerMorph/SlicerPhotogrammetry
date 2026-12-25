"""Undistort the photos in real processes instead of threads (no Slicer dependency).

Cause of the slow undistortion: OpenSfM's parallel_map (opensfm/context.py) uses joblib's THREADING backend, so the
'processes' that undistort the photos are threads of one Python process, and the Python parts of reading, remapping
and writing each photo take turns on Python's lock (measured).

This generator patches a copy of opensfm/undistort.py taken from the image: the one parallel_map call in
undistort_reconstruction_with_images is replaced by a call that hands the SAME photos to worker processes (joblib
'loky', which this OpenSfM already uses elsewhere). Each photo still goes through the unmodified
undistort_image_and_masks; a worker reads the reconstruction and the undistorted reconstruction that the parent has
just written, so it works with the same cameras. The parent still writes camera_mappings.npz (one map per camera).
The process route is used only when the image filter ODM passes is a no-op (ordinary RGB photos); with a real filter
(thermal, multispectral, radiometric calibration), or on any failure, the original threaded call runs instead.

  ODM_UNDISTORT_PROCESSES=0   switches the patch off (original threaded undistortion)
  ODM_UNDISTORT_PROCESSES=N   caps the number of worker processes (default: the number OpenSfM itself computes from
                              'processes' and the available memory)

  python3 undistortproc_patch.py <output undistort.py> [image]
"""
import subprocess, sys
IMAGE = "opendronemap/nodeodm:gpu"; IN_IMAGE = "/code/SuperBuild/install/bin/opensfm/opensfm/undistort.py"
MARKER = "SlicerPhotogrammetry process undistortion"
_ANCHOR = "        parallel_map(undistort_image_and_masks, arguments, processes)\n"
_BEFORE = "def undistort_reconstruction_with_images("

HELPERS = '''
# ---- %s: photos undistorted in worker processes (see timefit/proposal/undistortproc_patch.py) ----
_sp_worker_state = {}


def _sp_undistort_group(task):
    """Worker: undistort a group of photos with the unmodified per-photo function."""
    import cv2 as _cv2
    _cv2.setNumThreads(0)
    data, udata, reconstruction_file, reconstruction_index, shot_ids = task
    key = (data.data_path, udata.data_path, reconstruction_file, reconstruction_index)
    if _sp_worker_state.get("key") != key:
        rec = data.load_reconstruction(reconstruction_file)[reconstruction_index]
        urec = udata.load_undistorted_reconstruction()[0]
        ids = udata.load_undistorted_shot_ids()
        _sp_worker_state.clear()
        _sp_worker_state.update(key=key, rec=rec, urec=urec, ids=ids)
    rec, urec, ids = _sp_worker_state["rec"], _sp_worker_state["urec"], _sp_worker_state["ids"]
    for shot_id in shot_ids:
        subshots = [urec.shots[u] for u in ids[shot_id]]
        undistort_image_and_masks((rec.shots[shot_id], subshots, data, udata, None))
    return len(shot_ids)


def _sp_filter_is_noop(image_filter):
    """True when the filter cannot change a photo: none given, or ODM's callback with an empty list of steps."""
    if image_filter is None:
        return True
    try:
        cells = [c.cell_contents for c in (image_filter.__closure__ or ())]
        return len(cells) == 1 and isinstance(cells[0], list) and len(cells[0]) == 0
    except Exception:
        return False


def _sp_release_workers():
    """joblib keeps its worker processes for five minutes in case they are needed again. Each still holds what it
    last worked on (about 0.3 GB, measured: 9.5 GB for 32 workers), and that is counted against the stages that
    follow. They are not needed again: end them."""
    try:
        from joblib.externals.loky import get_reusable_executor
        get_reusable_executor(kill_workers=True).shutdown(wait=True)
    except Exception as e:
        logger.warning("Undistortion worker processes could not be ended (%%s)" %% e)


def _sp_parallel_undistort(arguments, processes, data, udata):
    import os
    setting = os.environ.get("ODM_UNDISTORT_PROCESSES", "").strip()
    image_filter = arguments[0][4] if arguments else None
    if setting == "0" or processes <= 1 or len(arguments) < 2 * processes or not _sp_filter_is_noop(image_filter):
        return parallel_map(undistort_image_and_masks, arguments, processes)
    if setting.isdigit():
        processes = max(1, min(processes, int(setting)))
    try:
        from joblib import Parallel, delayed
        reconstruction_file = _sp_worker_state.get("parent_reconstruction_file")
        reconstruction_index = _sp_worker_state.get("parent_reconstruction_index", 0)
        shot_ids = [a[0].id for a in arguments]
        # the parent keeps one map per camera so that camera_mappings.npz is written as before
        seen = set()
        for shot, subshots, _d, _u, _f in arguments:
            if shot.camera.id in seen or shot.camera.projection_type not in ["perspective", "brown", "fisheye", "fisheye_opencv"]:
                continue
            seen.add(shot.camera.id)
            compute_camera_mapping_cached(shot.camera, subshots[0].camera, shot.camera.width, shot.camera.height)
        size = max(1, min(8, len(shot_ids) // (4 * processes)))
        tasks = [(data, udata, reconstruction_file, reconstruction_index, shot_ids[i:i + size]) for i in range(0, len(shot_ids), size)]
        logger.info("Undistorting in %%d worker processes, %%d groups of photos" %% (processes, len(tasks)))
        try:
            done = sum(Parallel(n_jobs=processes, backend="loky", batch_size=1)(delayed(_sp_undistort_group)(t) for t in tasks))
        finally:
            _sp_release_workers()
        if done != len(shot_ids):
            raise RuntimeError("%%d of %%d photos came back" %% (done, len(shot_ids)))
    except Exception as e:
        logger.warning("Undistorting in processes failed (%%s); falling back to OpenSfM's threaded undistortion" %% e)
        return parallel_map(undistort_image_and_masks, arguments, processes)
# ---- end of %s ----


''' % (MARKER, MARKER)

# the parent has to tell the workers which reconstruction file it read; actions/undistort.py passes only the object,
# so the patched function finds the file by comparing shots (ODM always passes "reconstruction.json", index 0).
_FIND = '''        _sp_worker_state["parent_reconstruction_file"] = None
        for _name in ("reconstruction.json",):
            try:
                _recs = data.load_reconstruction(_name)
            except Exception:
                _recs = []
            for _i, _r in enumerate(_recs):
                if set(_r.shots.keys()) == set(reconstruction.shots.keys()) and all(
                    np.allclose(_r.shots[_k].pose.get_Rt(), reconstruction.shots[_k].pose.get_Rt()) for _k in list(_r.shots.keys())[:50]
                ):
                    _sp_worker_state["parent_reconstruction_file"] = _name
                    _sp_worker_state["parent_reconstruction_index"] = _i
        if _sp_worker_state["parent_reconstruction_file"] is None:
            parallel_map(undistort_image_and_masks, arguments, processes)
        else:
            _sp_parallel_undistort(arguments, processes, data, udata)  # %s
''' % MARKER


def patch_undistort_source(text):
    if MARKER in text: return text
    if text.count(_ANCHOR) != 1 or text.count("\n" + _BEFORE) != 1: return None
    for need in ("def undistort_image_and_masks(", "def compute_camera_mapping_cached(", "udata.save_undistorted_shot_ids(", "import numpy as np"):
        if need not in text: return None
    text = text.replace(_ANCHOR, _FIND)
    return text.replace("\n" + _BEFORE, "\n" + HELPERS.lstrip("\n") + _BEFORE)


if __name__ == "__main__":
    out = sys.argv[1]; image = sys.argv[2] if len(sys.argv) > 2 and sys.argv[2] != "-" else IMAGE
    text = subprocess.run(["docker", "run", "--rm", "--entrypoint", "cat", image, IN_IMAGE], capture_output=True, text=True, timeout=120).stdout
    p = patch_undistort_source(text) if text.strip() else None
    if p is None: print("NOT PATCHED: undistort.py is not laid out as expected"); sys.exit(1)
    compile(p, IN_IMAGE, "exec"); open(out, "w").write(p); print("written", out)
