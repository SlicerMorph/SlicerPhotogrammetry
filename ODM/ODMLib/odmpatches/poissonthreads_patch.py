#!/usr/bin/env python3
"""poissonthreads_patch.py <output mesh.py> <mesh.py already patched with the point budget>
Generator: caps the thread count handed to PoissonRecon. On a 128-thread machine PoissonRecon is several times SLOWER
with 127 threads than with 16-32 (same points: 178 s at 16 threads, 98 s at 32 and 64, 686 s at 127); ODM passes
--max-concurrency - 1 to it. One inserted statement just before the PoissonRecon retry loop; refuses if the file is not
laid out as expected. Environment in the container: ODM_POISSON_THREADS (default 32; 0 = no cap)."""
import sys
MARKER = "SlicerPhotogrammetry PoissonRecon threads"; NEED = "SlicerPhotogrammetry point budget"; DEFAULT = 32
def patch(text):
    if MARKER in text: return text
    if NEED not in text: return None
    lines = text.split("\n"); d = [i for i, l in enumerate(lines) if l.startswith("def screened_poisson_reconstruction(")]
    if len(d) != 1: return None
    w = [i for i in range(d[0], len(lines)) if lines[i] == "    while True:"]
    if not w or "poissonReconArgs" not in lines[w[0] + 1]: return None
    lines[w[0]:w[0]] = [
        f"    # {MARKER}: PoissonRecon gets slower with very many threads (ODM_POISSON_THREADS, default {DEFAULT}, 0 = no cap)",
        f"    _pt = int(os.environ.get('ODM_POISSON_THREADS', '{DEFAULT}') or 0)",
        "    if _pt > 0 and int(threads) > _pt:",
        "        log.ODM_INFO('PoissonRecon threads: %s instead of %s' % (_pt, int(threads)))",
        "        threads = _pt",
        ""]
    return "\n".join(lines)
if __name__ == "__main__":
    out, src = sys.argv[1], sys.argv[2]; new = patch(open(src).read())
    if new is None: sys.exit("mesh.py is not laid out as expected (point budget patch missing?); not patched")
    compile(new, "mesh.py", "exec"); open(out, "w").write(new); print("written", out)
