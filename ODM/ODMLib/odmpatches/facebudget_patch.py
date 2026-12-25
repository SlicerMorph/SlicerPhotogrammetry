"""Face budget from the mesh itself instead of a fixed --mesh-size (no Slicer dependency).

Why: PoissonRecon's surface at cell c has triangles of about 0.9 c edge everywhere, flat bone included. ODM then
decimates to 2 x --mesh-size faces whatever the object: a fixed number is too many for a small skull (texturing time
grows with the face count, about 85 s per million faces) and may be too few for a large one. Decimating to a fraction
of what PoissonRecon produced keeps the triangle size tied to the mesh cell, which is already tied to what the photos
resolve: a quarter of the faces means triangles of about 2 cells (measured surface change, 95th percentile: README).

  ODM_MESH_FACE_FRACTION=f   decimate to f x (faces PoissonRecon produced), never above ODM's own 2 x --mesh-size limit.
                             Unset: unchanged behaviour.
  python3 facebudget_patch.py <output mesh.py> [input mesh.py, e.g. the one already patched for the mesh cell]
"""
import subprocess, sys
IMAGE = "opendronemap/nodeodm:gpu"; IN_IMAGE = "/code/opendm/mesh.py"; MARKER = "SlicerPhotogrammetry face budget"
_ANCHOR = '''        'infile':outMeshDirty,
        'max_faces': maxVertexCount * 2
    }
'''   # the cleanup after PoissonRecon (the 2.5D mesh has its own, written with a space after 'infile':)
_ADD = '''    # %s (see timefit/proposal/facebudget_patch.py)
    _fraction = os.environ.get('ODM_MESH_FACE_FRACTION', '').strip()
    if _fraction:
        try:
            _raw = None
            with open(outMeshDirty, 'rb') as _f:
                for _line in _f.read(4096).split(b'end_header')[0].split(b'\\n'):
                    if _line.startswith(b'element face'):
                        _raw = int(_line.split()[-1])
            _target = int(_raw * float(_fraction)) if _raw else 0
            if 0 < _target < cleanupArgs['max_faces']:
                log.ODM_INFO("Face budget: %%s of the %%s faces PoissonRecon produced -> %%s faces (instead of %%s)" %% (_fraction, _raw, _target, cleanupArgs['max_faces']))
                cleanupArgs['max_faces'] = _target
        except Exception as _e:
            log.ODM_WARNING("Face budget not applied: %%s" %% _e)
''' % MARKER

def patch(text):
    if MARKER in text: return text
    if text.count(_ANCHOR) != 1 or "import os" not in text: return None
    return text.replace(_ANCHOR, _ANCHOR + _ADD)

if __name__ == "__main__":
    out = sys.argv[1]
    if len(sys.argv) > 2: text = open(sys.argv[2]).read()
    else: text = subprocess.run(["docker", "run", "--rm", "--entrypoint", "cat", IMAGE, IN_IMAGE], capture_output=True, text=True, timeout=120).stdout
    p = patch(text) if text.strip() else None
    if p is None: print("NOT PATCHED: mesh.py is not laid out as expected"); sys.exit(1)
    compile(p, IN_IMAGE, "exec"); open(out, "w").write(p); print("written", out)
