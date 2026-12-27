"""Only the results are kept on the node after a finished run (SlicerPhotogrammetry).

A finished task otherwise keeps everything it made (uploaded photos, features, undistorted photos, depth maps,
point clouds): tens of gigabytes for a few hundred photos, held until someone removes the task. With several
tasks queued on a node with a small disk, the second one then has no room. ODM calls clean() once the run has
ended without error; a run that failed keeps all its files, for looking into.

Kept: odm_texturing (the model), opensfm/reconstruction.json (the placed cameras, for the scale check) and the
small files at the top of the task's folder. Off when ODM_KEEP_RESULTS_ONLY is not "1".
"""
import os
import shutil

REMOVED = ("images", "odm_filterpoints", "odm_meshing", "odm_dem", "odm_texturing_25d", "submodels")
KEPT_IN_OPENSFM = ("reconstruction.json",)


def has_model(project):
    folder = os.path.join(project, "odm_texturing")
    return os.path.isdir(folder) and any(name.lower().endswith(".obj") for name in os.listdir(folder))


def _remove(path):
    if os.path.islink(path) or os.path.isfile(path):
        os.remove(path)
    elif os.path.isdir(path):
        shutil.rmtree(path, ignore_errors=True)


def clean(project, say=print):
    """Delete the working files of the finished task in `project`. Returns the gigabytes freed, or None when
    nothing was deleted (switched off, or no model to keep)."""
    if os.environ.get("ODM_KEEP_RESULTS_ONLY") != "1" or not has_model(project):
        return None
    before = shutil.disk_usage(project).free
    for name in REMOVED:
        _remove(os.path.join(project, name))
    opensfm = os.path.join(project, "opensfm")
    if os.path.isdir(opensfm):
        for name in os.listdir(opensfm):
            if name not in KEPT_IN_OPENSFM:
                _remove(os.path.join(opensfm, name))
    freed = max(0.0, (shutil.disk_usage(project).free - before) / 2.0 ** 30)
    say("[results only] working files deleted, %.1f GB freed; the model and the placed cameras are kept" % freed)
    return freed
