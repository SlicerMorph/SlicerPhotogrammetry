"""Run OpenSfM's pair matching in real processes instead of threads (no Slicer dependency).

Cause of the slow matching: OpenSfM's parallel_map (opensfm/context.py) uses joblib's THREADING backend, so all
'processes' are threads of one Python process. The descriptor search (cv2 FLANN, ~79% of a pair's time) releases
Python's lock, the geometric check that follows (~21%) does not, so throughput stops at about 5 single threads
(measured: 25 pairs/s with 1 thread, 127 with 16, 98 with 128).

This generator patches a copy of opensfm/matching.py taken from the image: the one parallel_map call in
match_images_with_pairs is replaced by a call that hands the SAME list of pairs to worker processes (joblib 'loky',
which this OpenSfM already uses elsewhere). The pairs, the matcher and its settings are untouched; each pair is
matched by the same function (match_unwrap_args). Pairs are handed out in groups that share photos, so a worker
loads each photo's features once per group, and a worker drops its feature cache after each group (bounded memory).
If the process route fails for any reason the original threaded call runs instead.

  ODM_MATCH_PROCESSES=0   switches the patch off (original threaded matching)
  ODM_MATCH_PROCESSES=N   caps the number of worker processes (default: OpenSfM's 'processes', i.e. --max-concurrency,
                          limited by OpenSfM's own memory check)

  python3 matchproc_patch.py <output matching.py> [image]
"""
import subprocess, sys
IMAGE = "opendronemap/nodeodm:gpu"; IN_IMAGE = "/code/SuperBuild/install/bin/opensfm/opensfm/matching.py"
MARKER = "SlicerPhotogrammetry process matching"
_ANCHOR = "matches = context.parallel_map(match_unwrap_args, args, processes, jobs_per_process)"
_BEFORE = "def match_images_with_pairs("

HELPERS = '''
# ---- %s: pair matching in worker processes (see pipeline/matchproc_patch.py) ----
def _sp_match_group(group):
    """Worker: match one group of pairs with the unmodified per-pair function."""
    import cv2 as _cv2
    _cv2.setNumThreads(0)
    pairs, cameras, exifs, data, config_override, poses = group
    out = []
    for im1, im2 in pairs:
        out.append(match_unwrap_args((im1, im2, cameras, exifs, data, config_override, poses)))
    feature_loader.instance.clear_cache()
    return out


def _sp_groups(args, processes):
    """Order the pairs so that neighbours share photos, then cut the list into groups."""
    images = sorted({a[0] for a in args} | {a[1] for a in args})
    n = len(images)
    block = int(round(n / max(1.0, (16.0 * processes) ** 0.5)))
    block = max(4, min(32, block))
    rank = {im: i // block for i, im in enumerate(images)}

    def key(a):
        b1, b2 = rank[a[0]], rank[a[1]]
        return (min(b1, b2), max(b1, b2), a[0], a[1])

    ordered = sorted(args, key=key)
    size = max(16, min(256, len(ordered) // max(1, 8 * processes)))
    groups, start = [], 0
    while start < len(ordered):
        end = min(len(ordered), start + size)
        # keep a block pair together when that does not make the group much larger
        while end < len(ordered) and end - start < 2 * size and key(ordered[end])[:2] == key(ordered[end - 1])[:2]:
            end += 1
        groups.append(ordered[start:end])
        start = end
    return groups


def _sp_parallel_match(args, processes, jobs_per_process):
    import os
    setting = os.environ.get("ODM_MATCH_PROCESSES", "").strip()
    if setting == "0" or processes <= 1 or len(args) < 2 * processes:
        return context.parallel_map(match_unwrap_args, args, processes, jobs_per_process)
    if setting.isdigit():
        processes = max(1, min(processes, int(setting)))
    try:
        from joblib import Parallel, delayed
        first = args[0]
        tasks = [([(a[0], a[1]) for a in g], first[2], first[3], first[4], first[5], first[6]) for g in _sp_groups(args, processes)]
        logger.info("Pair matching in %%d worker processes, %%d groups of pairs" %% (processes, len(tasks)))
        res = Parallel(n_jobs=processes, backend="loky", batch_size=1)(delayed(_sp_match_group)(t) for t in tasks)
        done = {(im1, im2): m for group in res for im1, im2, m in group}
        if len(done) != len(args):
            raise RuntimeError("%%d of %%d pairs came back" %% (len(done), len(args)))
        return [(a[0], a[1], done[a[0], a[1]]) for a in args]   # same order as the threaded call returns
    except Exception as e:
        logger.warning("Pair matching in processes failed (%%s); falling back to OpenSfM's threaded matching" %% e)
        return context.parallel_map(match_unwrap_args, args, processes, jobs_per_process)
# ---- end of %s ----


''' % (MARKER, MARKER)


def patch_matching_source(text):
    if MARKER in text: return text
    if text.count(_ANCHOR) != 1 or text.count("\n" + _BEFORE) != 1: return None
    if "def match_unwrap_args(" not in text or "feature_loader" not in text: return None
    text = text.replace(_ANCHOR, "matches = _sp_parallel_match(args, processes, jobs_per_process)  # " + MARKER)
    return text.replace("\n" + _BEFORE, "\n" + HELPERS.lstrip("\n") + _BEFORE)


if __name__ == "__main__":
    out = sys.argv[1]; image = sys.argv[2] if len(sys.argv) > 2 and sys.argv[2] != "-" else IMAGE
    text = subprocess.run(["docker", "run", "--rm", "--entrypoint", "cat", image, IN_IMAGE], capture_output=True, text=True, timeout=120).stdout
    p = patch_matching_source(text) if text.strip() else None
    if p is None: print("NOT PATCHED: matching.py is not laid out as expected"); sys.exit(1)
    compile(p, IN_IMAGE, "exec"); open(out, "w").write(p); print("written", out)
