#!/usr/bin/env python3
"""keepcameras_patch.py <output openmvs.py> <openmvs.py already patched by the earlier generators>
Generator: with --optimize-disk-space ODM's openmvs stage deletes opensfm/undistorted/reconstruction.json (the placed
cameras, a few megabytes) once the dense points are made. The meshing stage needs that file to set the mesh cell from
the size of a depth-map pixel on the specimen; without it the mesh falls back to --mesh-octree-depth and comes out
several times larger than the photos support. The file is taken off the deletion list; everything else is still
deleted. Refuses if the file is not laid out as expected."""
import sys
MARKER = "SlicerPhotogrammetry cameras kept for the mesh cell"
OLD = ['                         octx.path("undistorted", "tracks.csv"),',
       '                         octx.path("undistorted", "reconstruction.json")',
       '                        ] + files_to_remove']
NEW = ['                         octx.path("undistorted", "tracks.csv"),',
       '                        ] + files_to_remove  # %s: undistorted/reconstruction.json stays' % MARKER]
def patch(text):
    if MARKER in text: return text
    lines = text.split("\n")
    hits = [i for i in range(len(lines) - 2) if lines[i:i + 3] == OLD]
    if len(hits) != 1 or not any("args.optimize_disk_space" in l for l in lines[max(0, hits[0] - 6):hits[0]]): return None
    lines[hits[0]:hits[0] + 3] = NEW
    return "\n".join(lines)
if __name__ == "__main__":
    out, src = sys.argv[1], sys.argv[2]; new = patch(open(src).read())
    if new is None: sys.exit("openmvs.py is not laid out as expected; not patched")
    compile(new, "openmvs.py", "exec"); open(out, "w").write(new); print("written", out)
