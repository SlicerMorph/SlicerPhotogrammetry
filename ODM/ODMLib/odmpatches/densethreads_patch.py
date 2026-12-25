#!/usr/bin/env python3
"""densethreads_patch.py <output folder> <openmvs.py already patched by the memory fix>
Generator: the depth-map call of ODM's openmvs stage gets its thread count from threadcap.dense_threads (mounted as
/code/opendm/threadcap.py) instead of --max-concurrency, because that call's memory grows with the thread count
(see threadcap.py for the measurements and the rule). Only the first --max-threads option (the depth-map call) is changed;
refuses if the file is not laid out as expected. Environment: ODM_DENSE_THREADS (0 = no cap), ODM_DENSE_MEMORY_GB."""
import os, shutil, sys
MARKER = "SlicerPhotogrammetry dense thread cap"; NEED = "SlicerPhotogrammetry fusion in groups"
OLD = '                "--max-threads %s" % args.max_concurrency,'
def patch(text):
    if MARKER in text: return text
    lines = text.split("\n")
    if NEED not in text or lines.count(OLD) != 1 or "photos = reconstruction.photos" not in text: return None
    i = lines.index(OLD)
    if not any(l.strip() == "config = [" for l in lines[max(0, i - 8):i]): return None
    lines[i] = '                "--max-threads %s" % __import__("opendm.threadcap", fromlist=["x"]).dense_threads(args.max_concurrency, photos, log),  # ' + MARKER
    return "\n".join(lines)
if __name__ == "__main__":
    out, src = sys.argv[1], sys.argv[2]; new = patch(open(src).read())
    if new is None: sys.exit("openmvs.py is not laid out as expected; not patched")
    compile(new, "openmvs.py", "exec"); os.makedirs(out, exist_ok=True); open(os.path.join(out, "openmvs.py"), "w").write(new)
    shutil.copy(os.path.join(os.path.dirname(os.path.abspath(__file__)), "threadcap.py"), os.path.join(out, "threadcap.py")); print("written", out)
