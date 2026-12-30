"""The reconstruction pipeline a NodeODM container launched by this module runs (no Slicer dependency).

ODM is made for aerial surveys. For specimens photographed on a turntable it is slow and, with
several cameras or specimen poses in one task, sometimes wrong without saying so. The module
therefore runs its own image: the NodeODM image with corrected copies of some of ODM's own Python
files, a few helper files beside them, and a few environment variables (built by
ODM/docker/build_image.py). Such a node reports PIPELINE_VERSION among its task options, so it is
recognised wherever it runs.

What the copies do (one generator per item in odmpatches/, each describing its measurements):

  camera placement
    features outside the masks are not used (markers and turntable move relative to a re-posed
      specimen and would tie the poses together in the wrong frame)
    photo pairs are matched, and photos undistorted, in worker processes instead of threads
    photo sets are placed as blocks and joined on all the points they share (block join);
      a mirror-image placement is detected and corrected (mirror guard); a specimen placed twice
      or cameras that contradict what they see stop the task (pose guard)
    fewer global adjustments while photos are added
  dense points
    the depth-map step and the fusion stay inside the memory the container may use
  mesh
    the mesh cell is set from the size of a depth-map pixel on the specimen; the mesher gets one
      weighted point per cell; the face count follows the surface instead of a fixed number

The copies are generated from the files of the base image itself, so they always match the ODM
version in it. Each generator refuses to write anything if the file it works on is not laid out as
it expects; then no copy is used at all.

For developers: with SLICERPHOTOGRAMMETRY_ODM_DEV=1 in the environment of the Slicer process,
'Launch NodeODM' does not use the built image. It generates the copies at launch and starts the
base image with them mounted over its own files, so a changed generator is tried without a build.
"""

import contextlib
import io
import os
import runpy
import shutil
import subprocess
import sys

# The image every correction was written and tested against (ODM 3.5.6, built 2025-10-22), named by its digest:
# the `gpu` tag moves (2026-09-24: ODM 3.6.2, with OpenMVS in another place), and a moved tag would put
# untested software under the corrections without any sign of it.
BASE_IMAGE = "opendronemap/nodeodm@sha256:214fe6a4421fe5283648400e9ce455457bb866c87a20a325fddfd494e4ad482a"

# Version of the corrections. Raise it whenever a generator, FILES or ENVIRONMENT changes: it is how the module
# tells a node with other corrections from its own.
PIPELINE_VERSION = "1"
# The task option whose default value carries PIPELINE_VERSION (odmpatches/taskoptions_patch.py). Never sent.
VERSION_OPTION = "slicermorph-pipeline"

# The name ODM/docker/build_image.py gives the image it builds, and the image the module starts.
IMAGE_TAG = f"ghcr.io/slicermorph/photogrammetry-nodeodm:3.5.6-p{PIPELINE_VERSION}"
# Not published yet: the tag exists only where the image was built. At publication IMAGE is replaced by the
# published digest (name@sha256:...).
IMAGE = IMAGE_TAG

DEVELOPER_VARIABLE = "SLICERPHOTOGRAMMETRY_ODM_DEV"
GENERATORS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "odmpatches")
_OPENDM = "/code/opendm"
_STAGES = "/code/stages"
_OPENSFM = "/code/SuperBuild/install/bin/opensfm/opensfm"

# Marker comment each generator leaves in the file it patches.
M_CONFIG = "SlicerPhotogrammetry extra OpenSfM config"
M_MIRROR = "SlicerPhotogrammetry mirror guard"
M_POSE = "SlicerPhotogrammetry pose guard"
M_BLOCK = "SlicerPhotogrammetry block join"
M_CELL = "SlicerPhotogrammetry mesh cell"
M_FACES = "SlicerPhotogrammetry face budget"
M_POINTS = "SlicerPhotogrammetry point budget"
M_POISSON = "SlicerPhotogrammetry PoissonRecon threads"
M_MATCH = "SlicerPhotogrammetry process matching"
M_SAVE = "SlicerPhotogrammetry threaded match saving"
M_UNDISTORT = "SlicerPhotogrammetry process undistortion"
M_UNDISTORT_CAP = "SlicerPhotogrammetry undistortion worker cap"
M_OUTLIER = "SlicerPhotogrammetry outlier threshold store"
M_FUSION = "SlicerPhotogrammetry fusion in groups"
M_DENSE = "SlicerPhotogrammetry dense thread cap"
M_CAMERAS = "SlicerPhotogrammetry cameras kept for the mesh cell"
M_CROP = "SlicerPhotogrammetry object crop"
M_GPU = "SlicerPhotogrammetry gpu check"
M_TASK = "SlicerPhotogrammetry task options"
M_FIT = "SlicerPhotogrammetry fit budget"
M_KEEP = "SlicerPhotogrammetry results only"

# File in the mount folder -> (where the container sees it, text it must contain).
FILES = {
    "osfm.py": (f"{_OPENDM}/osfm.py", [M_CONFIG, M_MIRROR, M_POSE, M_BLOCK]),
    "mirrorguard.py": (f"{_OPENDM}/mirrorguard.py", ["def guarded_incremental"]),
    "poseguard.py": (f"{_OPENDM}/poseguard.py", ["def main"]),
    "blockjoin.py": (f"{_OPENDM}/blockjoin.py", ["def block_join"]),
    "odm_meshing.py": (f"{_STAGES}/odm_meshing.py", [M_CELL]),
    "mesh.py": (f"{_OPENDM}/mesh.py", [M_CELL, M_FACES, M_POINTS, M_POISSON]),
    "meshcell.py": (f"{_OPENDM}/meshcell.py", ["def choose"]),
    "pointbudget.py": (f"{_OPENDM}/pointbudget.py", ["def "]),
    "matching.py": (f"{_OPENSFM}/matching.py", [M_MATCH, M_SAVE]),
    "undistort.py": (f"{_OPENSFM}/undistort.py", [M_UNDISTORT, M_UNDISTORT_CAP]),
    "reconstruction.py": (f"{_OPENSFM}/reconstruction.py", [M_OUTLIER]),
    "features_processing.py": (f"{_OPENSFM}/features_processing.py", ["_features_inside_mask", "ODM_MASK_FEATURES"]),
    "openmvs.py": (f"{_STAGES}/openmvs.py", [M_FUSION, M_DENSE, M_CAMERAS, M_CROP, M_FIT]),
    "fitbudget.py": (f"{_OPENDM}/fitbudget.py", ["def plan", "def texture_cameras", "def apply_memory_budget"]),
    "export_openmvs.py": (f"{_OPENSFM}/actions/export_openmvs.py", [M_CROP]),
    "objectcrop.py": (f"{_OPENDM}/objectcrop.py", ["def prepare", "def plan"]),
    "gpu.py": (f"{_OPENDM}/gpu.py", [M_GPU]),
    "config.py": (f"{_OPENDM}/config.py", [M_TASK, "--fit-disk-gb", "--fit-memory-gb", f"--{VERSION_OPTION}"]),
    "mvstex.py": (f"{_STAGES}/mvstex.py", [M_FUSION, M_FIT]),
    "fusemem.py": (f"{_OPENDM}/fusemem.py", ["def texture_threads", "def wanted"]),
    "threadcap.py": (f"{_OPENDM}/threadcap.py", ["def dense_threads", "def undistort_workers"]),
    "run.py": ("/code/run.py", [M_KEEP]),
    "keepresults.py": (f"{_OPENDM}/keepresults.py", ["def clean"]),
}

# Switches the copies read from the container's environment.
ENVIRONMENT = {
    # Global adjustment when the points have doubled (ODM: grown by 20%), neighbours of a new
    # photo adjusted locally in between.
    "ODM_EXTRA_OSFM_CONFIG": "bundle_new_points_ratio: 2.0;local_bundle_radius: 1",
    # Mesh cell = 1.25 x one depth-map pixel on the specimen.
    "ODM_MESH_CELL_DEPTH_PIXELS": "1.25",
    # Half of the mesher's faces are kept (never more than 2 x mesh-size).
    "ODM_MESH_FACE_FRACTION": "0.5",
    # Features outside the masks are dropped where they are detected.
    "ODM_MASK_FEATURES": "1",
    # Once a run has ended without error its working files are deleted on the node; the model stays.
    "ODM_KEEP_RESULTS_ONLY": "1",
}

# Task options that belong to the pipeline rather than to the user's choices.
TASK_OPTIONS = {
    # A task whose photo sets could not be joined fails instead of returning part of the specimen.
    "sfm-no-partial": True,
    # The stages after texturing (georeferenced point cloud, report) make nothing the module uses.
    "end-with": "mvs_texturing",
    "skip-report": True,
    # ODM otherwise shrinks the photos by a rule made for aerial surveys (ground sampling distance against the
    # orthophoto resolution, from the cameras' height above "the ground"). Around a specimen that height means
    # nothing: on one session it came out negative and every photo was halved (texture at half resolution, and
    # the depth-map step no longer cut to the specimen). The photos are always used at their own size.
    "ignore-gsd": True,
}


def _run_generator(name, *arguments):
    """Run one generator script in this interpreter. Returns (succeeded, what it printed)."""
    path = os.path.join(GENERATORS, name)
    printed = io.StringIO()
    saved = sys.argv
    sys.argv = [path] + [str(a) for a in arguments]
    try:
        with contextlib.redirect_stdout(printed):
            runpy.run_path(path, run_name="__main__")
        return True, printed.getvalue()
    except SystemExit as e:
        text = printed.getvalue() + (e.code if isinstance(e.code, str) else "")
        return e.code in (None, 0), text
    except Exception as e:
        return False, printed.getvalue() + f"{type(e).__name__}: {e}"
    finally:
        sys.argv = saved


def _check(path, markers):
    """None if the file compiles and carries every marker, else what is wrong."""
    try:
        with open(path) as f:
            text = f.read()
        compile(text, path, "exec")
    except Exception as e:
        return f"{os.path.basename(path)}: {e}"
    missing = [m for m in markers if m not in text]
    return f"{os.path.basename(path)} lacks {missing}" if missing else None


def build(folder, image=BASE_IMAGE):
    """Generate the files of FILES into `folder`. Returns (folder, None) or (None, reason).

    A step that patches a file an earlier step has patched starts from that step's output; every
    output is checked before the next step. On any failure `folder` is left without the files.
    Do not build into a folder that a running container has mounted.
    """
    stage = os.path.join(folder, "_stage")
    try:
        os.makedirs(folder, exist_ok=True)
        for name in FILES:
            if os.path.exists(os.path.join(folder, name)):
                os.remove(os.path.join(folder, name))
        shutil.rmtree(stage, ignore_errors=True)
        os.makedirs(stage)
    except OSError as e:
        return None, f"cannot write to {folder}: {e}"

    def s(*parts):
        return os.path.join(stage, *parts)

    # (what, generator, arguments, file to check, markers it must carry)
    steps = [
        # /code/opendm/osfm.py
        ("extra OpenSfM settings", "extraconfig_patch.py", [s("osfm_1.py"), image],
         s("osfm_1.py"), [M_CONFIG]),
        ("mirror guard", "mirrorguard_patch.py", [s("guard"), image, s("osfm_1.py")],
         s("guard", "osfm.py"), [M_CONFIG, M_MIRROR]),
        ("pose guard", "poseguard_patch.py", [s("pose"), image, s("guard", "osfm.py")],
         s("pose", "osfm.py"), [M_CONFIG, M_MIRROR, M_POSE]),
        ("block join", "blockjoin_patch.py", [s("block"), s("pose", "osfm.py")],
         s("block", "osfm.py"), [M_CONFIG, M_MIRROR, M_POSE, M_BLOCK]),
        # /code/stages/odm_meshing.py and /code/opendm/mesh.py
        ("mesh cell", "meshcell_patch.py", [s("cell"), image],
         s("cell", "mesh_cell.py"), [M_CELL]),
        ("face budget", "facebudget_patch.py", [s("mesh_faces.py"), s("cell", "mesh_cell.py")],
         s("mesh_faces.py"), [M_CELL, M_FACES]),
        ("point budget", "pointbudget_patch.py", [s("budget"), s("mesh_faces.py")],
         s("budget", "mesh_budget.py"), [M_CELL, M_FACES, M_POINTS]),
        ("mesher thread cap", "poissonthreads_patch.py", [s("mesh.py"), s("budget", "mesh_budget.py")],
         s("mesh.py"), [M_CELL, M_FACES, M_POINTS, M_POISSON]),
        # opensfm/matching.py
        ("matching in processes", "matchproc_patch.py", [s("matching_1.py"), image],
         s("matching_1.py"), [M_MATCH]),
        ("match files saved by threads", "savematches_patch.py", [s("matching.py"), s("matching_1.py")],
         s("matching.py"), [M_MATCH, M_SAVE]),
        # opensfm/undistort.py
        ("undistortion in processes", "undistortproc_patch.py", [s("undistort_1.py"), image],
         s("undistort_1.py"), [M_UNDISTORT]),
        ("undistortion worker cap", "undistortcap_patch.py", [s("undistort.py"), s("undistort_1.py")],
         s("undistort.py"), [M_UNDISTORT, M_UNDISTORT_CAP]),
        # opensfm/reconstruction.py
        ("outlier threshold store", "outliercache_patch.py", [s("reconstruction.py"), image],
         s("reconstruction.py"), [M_OUTLIER]),
        # opensfm/features_processing.py
        ("features inside the masks only", "featuremask_patch.py", [s("feat"), image],
         s("feat", "features_processing.py"), FILES["features_processing.py"][1]),
        # /code/stages/openmvs.py and /code/stages/mvstex.py
        ("fusion and texturing inside a memory budget", "fusemem_patch.py", [s("mem"), image, "-", "-"],
         s("mem", "openmvs_groups.py"), [M_FUSION]),
        ("depth-map thread cap", "densethreads_patch.py", [s("dense"), s("mem", "openmvs_groups.py")],
         s("dense", "openmvs.py"), [M_FUSION, M_DENSE]),
        ("placed cameras kept for the mesh cell", "keepcameras_patch.py", [s("openmvs.py"), s("dense", "openmvs.py")],
         s("openmvs.py"), [M_FUSION, M_DENSE, M_CAMERAS]),
        # opensfm/actions/export_openmvs.py and /code/stages/openmvs.py
        ("photos cut to the object for the depth maps", "objectcrop_patch.py", [s("crop"), image, s("openmvs.py")],
         s("crop", "openmvs.py"), [M_FUSION, M_DENSE, M_CAMERAS, M_CROP]),
        # /code/stages/openmvs.py and /code/stages/mvstex.py again: a task inside its disk and memory budget
        ("task fitted to its disk and memory budget", "fitbudget_patch.py", [s("fit"), s("crop", "openmvs.py"), s("mem", "mvstex_threads.py")],
         s("fit", "openmvs.py"), [M_FUSION, M_DENSE, M_CAMERAS, M_CROP, M_FIT]),
        # /code/opendm/gpu.py
        ("graphics card asked, not assumed", "gpucheck_patch.py", [s("gpu.py"), image],
         s("gpu.py"), [M_GPU]),
        # /code/opendm/config.py
        ("task options of the module's own", "taskoptions_patch.py", [s("config.py"), image, PIPELINE_VERSION],
         s("config.py"), [M_TASK]),
        # /code/run.py
        ("only the results kept after a finished run", "keepresults_patch.py", [s("keep"), image],
         s("keep", "run.py"), [M_KEEP]),
    ]
    for what, generator, arguments, output, markers in steps:
        ok, printed = _run_generator(generator, *arguments)
        problem = None
        if not ok:
            problem = printed.strip()[-400:] or "the generator stopped"
        elif not os.path.isfile(output):
            problem = "nothing was written"
        else:
            problem = _check(output, markers)
        if problem:
            shutil.rmtree(stage, ignore_errors=True)
            return None, f"{what}: {problem}"

    sources = {
        "osfm.py": s("block", "osfm.py"), "mirrorguard.py": s("guard", "mirrorguard.py"),
        "poseguard.py": s("pose", "poseguard.py"), "blockjoin.py": s("block", "blockjoin.py"),
        "odm_meshing.py": s("cell", "odm_meshing_cell.py"), "mesh.py": s("mesh.py"),
        "meshcell.py": s("cell", "meshcell.py"), "pointbudget.py": s("budget", "pointbudget.py"),
        "matching.py": s("matching.py"), "undistort.py": s("undistort.py"),
        "reconstruction.py": s("reconstruction.py"),
        "features_processing.py": s("feat", "features_processing.py"),
        "openmvs.py": s("fit", "openmvs.py"), "mvstex.py": s("fit", "mvstex.py"), "fitbudget.py": s("fit", "fitbudget.py"),
        "export_openmvs.py": s("crop", "export_openmvs.py"), "objectcrop.py": s("crop", "objectcrop.py"),
        "gpu.py": s("gpu.py"), "config.py": s("config.py"),
        "fusemem.py": s("mem", "fusemem.py"), "threadcap.py": s("dense", "threadcap.py"),
        "run.py": s("keep", "run.py"), "keepresults.py": s("keep", "keepresults.py"),
    }
    problem = None
    try:
        for name, (_inside, markers) in FILES.items():
            problem = _check(sources[name], markers)
            if problem:
                break
        if problem is None:
            for name, source in sources.items():
                shutil.copyfile(source, os.path.join(folder, name))
                os.chmod(os.path.join(folder, name), 0o644)
    except OSError as e:
        problem = str(e)
    shutil.rmtree(stage, ignore_errors=True)
    if problem:
        for name in FILES:
            if os.path.exists(os.path.join(folder, name)):
                os.remove(os.path.join(folder, name))
        return None, problem
    return folder, None


def docker_arguments(folder):
    """`docker run` arguments that give a container the files of `folder` and the switches."""
    args = []
    for name, (inside, _markers) in FILES.items():
        args += ["-v", f"{os.path.join(folder, name)}:{inside}:ro"]
    for key, value in ENVIRONMENT.items():
        args += ["-e", f"{key}={value}"]
    return args


def developer_launch():
    """True when nodes are to be launched from BASE_IMAGE with the copies mounted (see the top of this file)."""
    return os.environ.get(DEVELOPER_VARIABLE) == "1"


def node_pipeline_version(options):
    """Version of the corrections a node has, from the task options it reports (pyodm Node.options()), or None
    when it has none."""
    for option in options:
        if option.name == VERSION_OPTION:
            return str(option.value)
    return None


def gpu_device_arguments():
    """`docker run` arguments that name the graphics cards' device files (to be given together with --gpus).

    With Docker's systemd cgroup driver on cgroup v2, a container that got its cards through --gpus alone loses them
    when the host's systemd reloads, which any package upgrade triggers: systemd re-applies a device list that never
    held them, and ODM then works on the processor without an error. Devices named with --device are on that list.
    Tested 2026-12-24 on a MorphoCloud node: after systemd re-applied the list, CUDA failed in a --gpus container
    (cuInit error 100) and still worked in one that also had these arguments."""
    import glob
    import stat
    args = []
    for device in sorted(glob.glob("/dev/nvidia*")):
        try:
            if stat.S_ISCHR(os.stat(device).st_mode):
                args += ["--device", device]
        except OSError:
            pass
    return args


def container_data_folder(container_id):
    """Folder of this computer in which the running node keeps its tasks (mounted at /var/www/data), or None."""
    try:
        done = subprocess.run(["docker", "inspect", "-f",
                               '{{range .Mounts}}{{if eq .Destination "/var/www/data"}}{{.Source}}{{end}}{{end}}',
                               container_id], capture_output=True, text=True, timeout=20)
        folder = done.stdout.strip()
        return folder if done.returncode == 0 and folder and os.path.isdir(folder) else None
    except Exception:
        return None


def container_gpu_usable(container_id):
    """Can CUDA be used inside the running container? True, False, or None when that cannot be found out.
    A node started with --gpus alone loses its cards when the host's services are reloaded (see
    gpu_device_arguments); tasks sent to it afterwards make their depth maps on the processor."""
    ask = ("import ctypes,sys\n"
           "try:\n c=ctypes.cdll.LoadLibrary('libcuda.so')\nexcept OSError:\n sys.exit(4)\n"
           "n=ctypes.c_int32()\n"
           "sys.exit(0 if c.cuInit(0)==0 and c.cuDeviceGetCount(ctypes.byref(n))==0 and n.value>0 else 3)\n")
    try:
        done = subprocess.run(["docker", "exec", container_id, "python3", "-c", ask],
                              capture_output=True, text=True, timeout=60)
    except (OSError, subprocess.SubprocessError):
        return None
    return {0: True, 3: False}.get(done.returncode)


def local_container_on_port(port):
    """Id of the running container that publishes `port` on this computer, or None."""
    try:
        done = subprocess.run(["docker", "ps", "--filter", f"publish={port}", "--format", "{{.ID}}"],
                              capture_output=True, text=True, timeout=20)
    except Exception:
        return None
    ids = done.stdout.split() if done.returncode == 0 else []
    return ids[0] if ids else None
