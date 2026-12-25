"""Make ODM choose its mesh cell from the photos' resolution (no Slicer dependency).

Generates, from the files inside the ODM image itself, patched copies of
  /code/stages/odm_meshing.py   (asks opendm.meshcell for PoissonRecon's depth and scale)
  /code/opendm/mesh.py          (passes --scale to PoissonRecon)
and copies the helper meshcell_helper.py, to be mounted as /code/opendm/meshcell.py.
All three are mounted read-only when the container starts (see mount_arguments).
The copies are made fresh from the image, so they match its ODM version; if either
file is not laid out as expected nothing is written and ODM runs unchanged.
The cell multiple c is read by the helper from ODM_MESH_CELL_DEPTH_PIXELS (default 1.25;
0 = stock behaviour); pass it with `docker run -e`.

  python3 meshcell_patch.py <output folder> [image]
"""
import os, shutil, subprocess, sys

IMAGE = "opendronemap/nodeodm:gpu"
STAGE_IN_IMAGE = "/code/stages/odm_meshing.py"
MESH_IN_IMAGE = "/code/opendm/mesh.py"
HELPER_IN_IMAGE = "/code/opendm/meshcell.py"
HELPER_SOURCE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "meshcell_helper.py")
MARKER = "SlicerPhotogrammetry mesh cell"

_STAGE_IMPORT = "from opendm import mesh"
_STAGE_CALL = "mesh.screened_poisson_reconstruction(tree.filtered_point_cloud,"
_STAGE_DEPTH = "depth=self.params.get('oct_tree'),"
_MESH_DEF = "def screened_poisson_reconstruction(inPointCloud, outMesh, depth = 8, samples = 1, maxVertexCount=100000, pointWeight=4, threads=context.num_cores):"
_MESH_CMD_END = "'--linearFit '.format(**poissonReconArgs))"


def _one(lines, wanted):
    hits = [i for i, line in enumerate(lines) if line.strip() == wanted]
    return hits[0] if len(hits) == 1 else None


def patch_stage_source(text):
    """odm_meshing.py asking the helper for depth and scale, or None if it cannot be done safely."""
    if MARKER in text: return text
    lines = text.split("\n")
    imp, call = _one(lines, _STAGE_IMPORT), _one(lines, _STAGE_CALL)
    if imp is None or call is None: return None
    after = [i for i in range(call + 1, min(call + 6, len(lines))) if lines[i].strip() == _STAGE_DEPTH]
    if len(after) != 1: return None
    dep = after[0]
    pad = lines[call][: len(lines[call]) - len(lines[call].lstrip())]
    dpad = lines[dep][: len(lines[dep]) - len(lines[dep].lstrip())]
    lines[dep] = f"{dpad}depth=_cell_depth, scale=_cell_scale,"
    lines[call:call] = [
        f"{pad}# {MARKER}: finest cell from the size of a depth-map pixel on the object (see opendm/meshcell.py)",
        f"{pad}_cell_depth, _cell_scale = self.params.get('oct_tree'), None",
        f"{pad}if meshcell is not None:",
        f"{pad}    _cell_depth, _cell_scale = meshcell.choose(tree, args, outputs, self.params.get('oct_tree'), log)",
    ]
    lines[imp + 1:imp + 1] = ["try:", "    from opendm import meshcell", "except Exception:", "    meshcell = None"]
    return "\n".join(lines)


def patch_mesh_source(text):
    """mesh.py whose Poisson call accepts scale=, or None if it cannot be done safely."""
    if MARKER in text: return text
    if text.count(_MESH_DEF) != 1 or text.count(_MESH_CMD_END) != 1: return None
    text = text.replace(_MESH_DEF, _MESH_DEF[:-2] + ", scale=None):  # " + MARKER)
    return text.replace(_MESH_CMD_END, "'--linearFit '.format(**poissonReconArgs) + ('--scale %s ' % scale if scale else ''))")


def _read(image, path):
    done = subprocess.run(["docker", "run", "--rm", "--entrypoint", "cat", image, path], capture_output=True, text=True, timeout=120)
    return done.stdout if done.returncode == 0 and done.stdout.strip() else None


def write_patched(dest_folder, image=IMAGE):
    """Write the three files. Returns ({container path: host path}, None) or (None, reason)."""
    out = {}
    for inside, patch, name in ((STAGE_IN_IMAGE, patch_stage_source, "odm_meshing_cell.py"), (MESH_IN_IMAGE, patch_mesh_source, "mesh_cell.py")):
        src = _read(image, inside)
        if src is None: return None, f"could not read {inside} from {image}"
        patched = patch(src)
        if patched is None: return None, f"{inside} in {image} is not laid out as expected (a different ODM version?)"
        compile(patched, inside, "exec")
        out[inside] = (os.path.join(dest_folder, name), patched)
    compile(open(HELPER_SOURCE).read(), HELPER_IN_IMAGE, "exec")
    os.makedirs(dest_folder, exist_ok=True)
    result = {}
    for inside, (path, patched) in out.items():
        with open(path, "w") as f: f.write(patched)
        os.chmod(path, 0o644); result[inside] = path
    helper = os.path.join(dest_folder, "meshcell.py"); shutil.copyfile(HELPER_SOURCE, helper); os.chmod(helper, 0o644)
    result[HELPER_IN_IMAGE] = helper
    return result, None


def mount_arguments(paths):
    args = []
    for inside, host in paths.items(): args += ["-v", f"{host}:{inside}:ro"]
    return args


if __name__ == "__main__":
    paths, problem = write_patched(sys.argv[1], *(sys.argv[2:3]))
    if paths is None: sys.exit("NOT PATCHED: " + problem)
    print(" ".join(mount_arguments(paths)))
