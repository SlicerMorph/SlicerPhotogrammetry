"""The NodeODM image the module runs, and what the module asks of a node (no Slicer dependency).

ODM is made for aerial surveys. For specimens photographed on a turntable it is slow and, with
several cameras or specimen poses in one task, sometimes wrong without saying so. The module
therefore runs an image with corrections to ODM in it. The corrections and the image are kept in
their own repository (SlicerMorph/photogrammetry-nodeodm, AGPL-3.0); this module only talks to a
node. A node with the corrections reports their version among its task options, so it is
recognised wherever it runs. The rules the module shares with the image are in ODMLib/rules.

For developers: with SLICERPHOTOGRAMMETRY_ODM_DEV=<checkout of the corrections repository> in the
environment of the Slicer process, 'Launch NodeODM' does not use the image. It has that checkout
generate the corrected files and starts the base image with them mounted over its own, so a
changed generator is tried without a build.
"""

import json
import os
import subprocess
import sys

# Version of the corrections this module expects (the VERSION file of the corrections repository).
PIPELINE_VERSION = "1"
# The task option whose default value carries that version. Never sent.
VERSION_OPTION = "slicermorph-pipeline"

# The image the module starts (tag 3.5.6-p1: ODM 3.5.6 with version 1 of the corrections), named by its digest
# so that a moved tag cannot put another pipeline under the module without any sign of it.
IMAGE = "ghcr.io/slicermorph/photogrammetry-nodeodm@sha256:6d35c89dfe3c1a3fbfb9cc00a16e74ea99c4f15827bc960847da7c46daecd441"

DEVELOPER_VARIABLE = "SLICERPHOTOGRAMMETRY_ODM_DEV"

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


def developer_checkout():
    """Checkout of the corrections repository that nodes are to be launched with (see the top of this file), or
    "" for the module's own image."""
    return os.environ.get(DEVELOPER_VARIABLE, "").strip()


def developer_files(checkout, folder, moduleFolder):
    """Have the checkout generate the corrected files into `folder`, in a process of its own. Returns
    ((base image, `docker run` arguments), None) or (None, reason). Do not call it while a running container has
    `folder` mounted."""
    script = os.path.join(checkout, "build.py")
    if not os.path.isfile(script):
        return None, f"{DEVELOPER_VARIABLE}: there is no build.py in {checkout}"
    try:
        done = subprocess.run([sys.executable, script, "--files", folder, "--module-checkout", moduleFolder],
                              capture_output=True, text=True, timeout=1800)
        if done.returncode != 0:
            return None, done.stderr.strip()[-600:] or "build.py stopped"
        said = json.loads(done.stdout)
        return (said["image"], list(said["arguments"])), None
    except (OSError, subprocess.SubprocessError, ValueError, KeyError) as e:
        return None, str(e)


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
