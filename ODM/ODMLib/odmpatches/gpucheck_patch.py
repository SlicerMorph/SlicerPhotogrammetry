#!/usr/bin/env python3
"""gpucheck_patch.py <output gpu.py> [image]
Generator: ODM decides that it has a graphics card from the mere presence of the nvidia-smi program
(opendm/gpu.py, has_gpu). A container can have that program and no usable card: with Docker's systemd cgroup driver on
cgroup v2, a container started with --gpus loses its NVIDIA devices as soon as the host's systemd reloads (any package
upgrade does that), because systemd re-applies a device list that never held them. OpenMVS then finds no CUDA device
and makes the depth maps on the processor without a word.
Measured 2026-12-24: a 416-photo session whose container lived through an unattended upgrade took 7 m 08 s + 2 x 2 m
for its depth maps instead of 41 s + 2 x 18 s, with no line about it in the log; a node container started three days
earlier on the workstation had lost its card the same way.

The patched has_gpu asks CUDA itself (cuInit and the device count, in a short-lived process so nothing is cached and
the card can be asked again at every stage). When CUDA cannot be used it says so in the log, on a line that starts
with [gpu check], and answers "no card", so ODM chooses the processor openly. When the question cannot be asked
(no CUDA library) ODM's own answer stands. ODM_GPU_CHECK=0 switches the check off.
The loss itself is prevented where the container is started: pipeline.gpu_arguments() declares the device files.
Refuses if the file is not laid out as expected."""
import subprocess, sys
IMAGE = "opendronemap/nodeodm:gpu"; IN_IMAGE = "/code/opendm/gpu.py"; MARKER = "SlicerPhotogrammetry gpu check"
OLD = ["        if shutil.which('nvidia-smi') is not None:",
       "            log.ODM_INFO(\"nvidia-smi detected\")",
       "            return True"]
NEW = ["        if shutil.which('nvidia-smi') is not None:",
       "            log.ODM_INFO(\"nvidia-smi detected\")",
       "            return _sp_gpu_usable()  # %s" % MARKER]
HELPER = '''

# ---- %s ----
_SP_GPU_ASK = """
import ctypes, sys
try:
    cuda = ctypes.cdll.LoadLibrary("libcuda.so")
except OSError as e:
    print("CUDA library not found (%%s)" %% e); sys.exit(4)
r = cuda.cuInit(0)
if r != 0:
    print("CUDA cannot be initialised (error %%d)" %% r); sys.exit(3)
n = ctypes.c_int32()
r = cuda.cuDeviceGetCount(ctypes.byref(n))
if r != 0 or n.value == 0:
    print("CUDA finds no device (error %%d, %%d devices)" %% (r, n.value)); sys.exit(3)
"""
_sp_gpu_told = []


def _sp_gpu_usable():
    """False only when CUDA was asked and cannot be used; True otherwise (ODM's own answer)."""
    import subprocess
    if os.environ.get("ODM_GPU_CHECK", "1").strip() == "0":
        return True
    try:
        done = subprocess.run([sys.executable, "-c", _SP_GPU_ASK], capture_output=True, text=True, timeout=120)
    except Exception:
        return True
    if done.returncode != 3:
        return True
    if not _sp_gpu_told:
        _sp_gpu_told.append(1)
        log.ODM_WARNING("[gpu check] The graphics card cannot be used in this container: %%s. Depth maps and other "
                        "steps run on the processor instead, several times slower; the model is not affected. "
                        "A container started with --gpus loses the card when the host's services are reloaded "
                        "(system updates do that): start the node again." %% (done.stdout.strip() or "no reason given"))
    return False
''' % MARKER


def patch(text):
    if MARKER in text: return text
    lines = text.rstrip("\n").split("\n")
    hits = [i for i in range(len(lines) - 2) if lines[i:i + 3] == OLD]
    if len(hits) != 1 or "def has_gpu(args):" not in text or "from opendm import log" not in text or "import os" not in lines or "import sys" not in lines:
        return None
    lines[hits[0]:hits[0] + 3] = NEW
    return "\n".join(lines) + "\n" + HELPER


if __name__ == "__main__":
    out = sys.argv[1]; image = sys.argv[2] if len(sys.argv) > 2 and sys.argv[2] != "-" else IMAGE
    r = subprocess.run(["docker", "run", "--rm", "--entrypoint", "cat", image, IN_IMAGE], capture_output=True, text=True)
    if r.returncode != 0: sys.exit("cannot read %s from %s: %s" % (IN_IMAGE, image, r.stderr.strip()[-200:]))
    new = patch(r.stdout)
    if new is None: sys.exit("gpu.py is not laid out as expected; not patched")
    compile(new, "gpu.py", "exec"); open(out, "w").write(new); print("written", out)
