"""Write OpenSfM's match files with several threads (no Slicer dependency).

Cause: after matching, save_matches writes one gzip-compressed file per photo, one after the other, in the main
process. With all pairs matched that is 93 s for 720 photos (258,840 pairs), 25-29 s for 480-576 photos, all of it
gzip compression, which releases Python's lock. This generator replaces the loop by a thread pool: the same
data.save_matches call per photo, so each file decompresses to exactly the same bytes (measured).

  ODM_SAVE_MATCHES_THREADS=0  switches it off;  =N  caps the threads (default: OpenSfM's 'processes', at most 32)
  python3 savematches_patch.py <output matching.py> [input matching.py, e.g. the one already patched by matchproc_patch.py]
"""
import subprocess, sys
IMAGE = "opendronemap/nodeodm:gpu"; IN_IMAGE = "/code/SuperBuild/install/bin/opensfm/opensfm/matching.py"; MARKER = "SlicerPhotogrammetry threaded match saving"
_ANCHOR = '''    for im1, im1_matches in matches_per_im1.items():
        data.save_matches(im1, im1_matches)
'''
_NEW = '''    # %s (see timefit/proposal/savematches_patch.py)
    import os as _os
    _setting = _os.environ.get("ODM_SAVE_MATCHES_THREADS", "").strip()
    _n = min(32, int(data.config.get("processes", 1)))
    if _setting.isdigit():
        _n = min(_n, int(_setting))
    if _n <= 1 or len(matches_per_im1) < 4:
        for im1, im1_matches in matches_per_im1.items():
            data.save_matches(im1, im1_matches)
    else:
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(_n) as _ex:
            list(_ex.map(lambda kv: data.save_matches(kv[0], kv[1]), list(matches_per_im1.items())))
''' % MARKER

def patch(text):
    if MARKER in text: return text
    if text.count(_ANCHOR) != 1: return None
    return text.replace(_ANCHOR, _NEW)

if __name__ == "__main__":
    out = sys.argv[1]
    if len(sys.argv) > 2: text = open(sys.argv[2]).read()
    else: text = subprocess.run(["docker", "run", "--rm", "--entrypoint", "cat", IMAGE, IN_IMAGE], capture_output=True, text=True, timeout=120).stdout
    p = patch(text) if text.strip() else None
    if p is None: print("NOT PATCHED: matching.py is not laid out as expected"); sys.exit(1)
    compile(p, IN_IMAGE, "exec"); open(out, "w").write(p); print("written", out)
