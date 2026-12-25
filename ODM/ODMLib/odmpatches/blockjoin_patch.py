#!/usr/bin/env python3
"""blockjoin_patch.py <output folder> <osfm.py already patched with the mirror guard (and, if used, the pose guard)>
Generator: makes ODM place the cameras with blockjoin.py (mounted as /code/opendm/blockjoin.py) instead of calling
mirrorguard.py directly. blockjoin.py uses mirrorguard.py for every block, so the mirror guard stays in force, and the
pose guard's call after camera placement is untouched. Inserts two lines after the line that sets the mirror guard's
helper; refuses if the file is not laid out as expected. Prints the `docker run` arguments.
Environment in the container: ODM_BLOCK_JOIN=0 switches back to the plain guarded reconstruction."""
import os, shutil, sys
OSFM = "/code/opendm/osfm.py"; HELPER = "/code/opendm/blockjoin.py"; MARKER = "SlicerPhotogrammetry block join"
def patch(text):
    if MARKER in text: return text
    lines = text.split("\n")
    hits = [i for i, l in enumerate(lines) if l.strip() == "_guard = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'mirrorguard.py')"]
    if len(hits) != 1: return None
    at = hits[0]
    if "os.path.isfile(_guard)" not in lines[at + 1] or "reconstruct" not in lines[at + 3] or "_guard" not in lines[at + 3]: return None
    pad = lines[at][: len(lines[at]) - len(lines[at].lstrip())]
    lines[at + 1:at + 1] = [
        f"{pad}# {MARKER}: photo sets of a re-posed specimen are placed as blocks and joined on all their shared tracks (see opendm/blockjoin.py)",
        f"{pad}_block = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'blockjoin.py')",
        f"{pad}if os.path.isfile(_block) and os.path.isfile(_guard) and os.environ.get('ODM_BLOCK_JOIN', '1') != '0': _guard = _block",
    ]
    return "\n".join(lines)
if __name__ == "__main__":
    out, src = sys.argv[1], sys.argv[2]; new = patch(open(src).read())
    if new is None: sys.exit("osfm.py is not laid out as expected (mirror guard patch missing?); not patched")
    compile(new, "osfm.py", "exec"); os.makedirs(out, exist_ok=True); open(os.path.join(out, "osfm.py"), "w").write(new)
    shutil.copy(os.path.join(os.path.dirname(os.path.abspath(__file__)), "blockjoin.py"), os.path.join(out, "blockjoin.py"))
    print(f"-v {os.path.abspath(out)}/osfm.py:{OSFM}:ro -v {os.path.abspath(out)}/blockjoin.py:{HELPER}:ro")
