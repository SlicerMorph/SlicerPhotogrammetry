#!/usr/bin/env python3
"""undistortcap_patch.py <output undistort.py> <undistort.py already patched by undistortproc_patch.py>
Generator: the number of worker processes that undistort the photos is taken from the memory the container may use
(threadcap.undistort_workers, mounted as /code/opendm/threadcap.py), because each worker holds whole photos: 64 workers
on 24-megapixel photos took 43-45 GB, 128 took 86 GB (see threadcap.py). OpenSfM's own count looks at the free memory
of the whole computer, not at the container's limit. ODM_UNDISTORT_PROCESSES=N still sets the number by hand.
Refuses if the file is not laid out as expected."""
import sys
MARKER = "SlicerPhotogrammetry undistortion worker cap"; NEED = "SlicerPhotogrammetry process undistortion"
OLD = ["    if setting.isdigit():", "        processes = max(1, min(processes, int(setting)))"]
NEW = [
    "    else:  # %s: worker count from the memory limit (opendm/threadcap.py)" % MARKER,
    "        try:",
    "            import importlib.util",
    "            _spec = importlib.util.spec_from_file_location('sp_threadcap', '/code/opendm/threadcap.py')",
    "            _tc = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(_tc)",
    "            _mp = max(a[0].camera.width * a[0].camera.height for a in arguments) / 1e6",
    "            _limit = _tc.memory_limit_gb()",
    "            _cap = max(1, min(processes, _tc.undistort_workers(_mp, _limit, processes)))",
    "            if _cap < processes:",
    "                logger.info('Undistortion: %d worker processes instead of %d, to stay inside %.0f GB of memory' % (_cap, processes, _limit))",
    "            processes = _cap",
    "        except Exception as e:",
    "            logger.warning('Undistortion worker cap not applied (%s)' % e)",
]
def patch(text):
    if MARKER in text: return text
    lines = text.split("\n")
    hits = [i for i in range(len(lines) - 1) if lines[i:i + 2] == OLD]
    if NEED not in text or len(hits) != 1: return None
    at = hits[0] + 2
    lines[at:at] = NEW
    return "\n".join(lines)
if __name__ == "__main__":
    out, src = sys.argv[1], sys.argv[2]; new = patch(open(src).read())
    if new is None: sys.exit("undistort.py is not laid out as expected; not patched")
    compile(new, "undistort.py", "exec"); open(out, "w").write(new); print("written", out)
