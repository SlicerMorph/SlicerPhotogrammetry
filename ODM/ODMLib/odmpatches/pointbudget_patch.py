"""Point budget for ODM's meshing: PoissonRecon gets one weighted point per mesh cell (no Slicer dependency).

Generator in the style of the other pipeline patches. It patches ONE file, ODM's /code/opendm/mesh.py, and
copies the helper pointbudget.py (to be mounted as /code/opendm/pointbudget.py). It does not touch
/code/stages/openmvs.py, so there is nothing to chain with the memory fix there; it chains after the
mesh-cell patch, which patches the same mesh.py:

  python3 pointbudget_patch.py <output folder> [mesh.py to start from] [image]

  mesh.py to start from: the mesh-cell patch's output (pipeline/mount/_stage/cell/mesh_cell.py). Without it
  (or with "-") the image's own /code/opendm/mesh.py is read and given the same --scale support first.

Writes <output folder>/mesh_budget.py (mount at /code/opendm/mesh.py:ro, INSTEAD of mesh_cell.py) and
<output folder>/pointbudget.py (mount at /code/opendm/pointbudget.py:ro). If mesh.py is not laid out as expected
nothing is written and the exit code is 1.
Switch at run time: docker run -e ODM_POINT_BUDGET=<voxel as a fraction of the mesh cell> (default 1.0, 0 = off).
"""
import os, shutil, subprocess, sys

IMAGE = "opendronemap/nodeodm:gpu"
MESH_IN_IMAGE = "/code/opendm/mesh.py"
HELPER_SOURCE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "pointbudget.py")
MARKER = "SlicerPhotogrammetry point budget"
CELL_MARKER = "SlicerPhotogrammetry mesh cell"

_MESH_DEF = "def screened_poisson_reconstruction(inPointCloud, outMesh, depth = 8, samples = 1, maxVertexCount=100000, pointWeight=4, threads=context.num_cores):"
_MESH_CMD_END = "'--linearFit '.format(**poissonReconArgs))"
_SCALED_CMD_END = "'--linearFit '.format(**poissonReconArgs) + ('--scale %s ' % scale if scale else ''))"
_LOOP = "    while True:"
_CLEANUP = "    # Cleanup and reduce vertex count if necessary"


def with_scale(text):
    """The image's mesh.py with scale= support, exactly as the mesh-cell patch adds it (no-op if already there)."""
    if CELL_MARKER in text: return text
    if text.count(_MESH_DEF) != 1 or text.count(_MESH_CMD_END) != 1: return None
    text = text.replace(_MESH_DEF, _MESH_DEF[:-2] + ", scale=None):  # scale added for the point budget")
    return text.replace(_MESH_CMD_END, _SCALED_CMD_END)


def patch_mesh_source(text):
    """mesh.py whose Poisson call reads budgeted points, or None if it cannot be done safely."""
    if MARKER in text: return text
    text = with_scale(text)
    if text is None or text.count(_SCALED_CMD_END) != 1: return None
    start = text.find("def screened_poisson_reconstruction("); end = text.find(_CLEANUP, start); nxt = text.find("\ndef ", start + 1)
    if start < 0 or end < start or (nxt != -1 and nxt < end): return None                # the clean-up comment must be this function's own
    if text.count(_LOOP, start, end) != 1 or "basename, ext = os.path.splitext(mesh_filename)" not in text[start:end]: return None
    if not start < text.find(_SCALED_CMD_END) < end: return None
    loop = text.find(_LOOP, start, end)
    before = (
        "    # %s: one weighted point per mesh cell for PoissonRecon (see opendm/pointbudget.py)\n"
        "    _pb_points, _pb_extra = os.path.join(mesh_path, '{}.points{}'.format(basename, ext)), ''\n"
        "    try:\n"
        "        from opendm import pointbudget\n"
        "        _pb = pointbudget.prepare(inPointCloud, _pb_points, depth, scale, threads, log)\n"
        "        if _pb: inPointCloud, scale, _pb_extra = _pb\n"
        "    except Exception as _pb_error:\n"
        "        log.ODM_WARNING('Point budget: not applied (%%s)' %% _pb_error)\n\n" % MARKER)
    after = (
        "    if os.path.isfile(_pb_points):\n"
        "        os.remove(_pb_points)\n\n")
    text = text[:loop] + before + text[loop:end] + after + text[end:]
    return text.replace(_SCALED_CMD_END, _SCALED_CMD_END[:-1] + " + _pb_extra)")


def _read(image, path):
    done = subprocess.run(["docker", "run", "--rm", "--entrypoint", "cat", image, path], capture_output=True, text=True, timeout=120)
    return done.stdout if done.returncode == 0 and done.stdout.strip() else None


def write_patched(out_dir, base=None, image=IMAGE):
    text = open(base).read() if base and base != "-" else _read(image, MESH_IN_IMAGE)
    if not text: return None, "could not read mesh.py"
    patched = patch_mesh_source(text)
    if patched is None: return None, "mesh.py is not laid out as expected; nothing written"
    compile(patched, "mesh.py", "exec")
    os.makedirs(out_dir, exist_ok=True)
    mesh = os.path.join(out_dir, "mesh_budget.py"); helper = os.path.join(out_dir, "pointbudget.py")
    with open(mesh, "w") as f: f.write(patched)
    shutil.copyfile(HELPER_SOURCE, helper)
    return (mesh, helper), None


def mount_arguments(paths):
    return ["-v", "%s:%s:ro" % (paths[0], MESH_IN_IMAGE), "-v", "%s:/code/opendm/pointbudget.py:ro" % paths[1]]


if __name__ == "__main__":
    if len(sys.argv) < 2: sys.exit(__doc__)
    paths, problem = write_patched(sys.argv[1], *(sys.argv[2:4]))
    if problem:
        print(problem); sys.exit(1)
    print(" ".join(mount_arguments([os.path.abspath(p) for p in paths])))
