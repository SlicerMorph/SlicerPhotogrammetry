# SPDX-License-Identifier: BSD-2-Clause
# Copyright (c) 2024-2026, SlicerMorph Project
# Also built into the NodeODM image (SlicerMorph/photogrammetry-nodeodm).
"""threadcap.py: thread caps that keep thread-dependent steps inside the memory limit (mounted at /code/opendm/threadcap.py;
also runs on the host: python3 threadcap.py undistort <images folder> <limit GB> <threads>).

Measured (peak process memory of the step, one sample a second; pipeline_v2/v3 runs of 2026-12-23):
  OpenMVS depth-map call (DensifyPointCloud depth maps, two geometric passes, depth filter), fusion not counted:
    primate skull 720 photos (18 and 24 MP, mean 21)   64 threads 73.7 and 75.1 GB     128 threads 111.8 GB   (peak in the depth filter)
    same call, its first five minutes                   64 threads 45 GB                128 threads 80 GB
    primate skull 360 photos                            32 threads 24 GB (start)        128 threads 72 GB (start), 78 GB (filter)
    primate skull 180 photos                            24 threads 16 GB (start)
    mountain beaver 576 photos (16 MP)                  64 threads 29 GB (start), 46 (filter)   128 threads 49 GB (start), 61 (filter)
  Fitted, as an upper envelope (exact for the largest session, 15-30% high for the beaver session):
    GB = max(10, 0.0025 x photos x megapixels) + 0.028 x megapixels x threads
  Undistortion in worker processes: primate 720 photos 42.8-44.7 GB at 64 workers, 85.6 GB at 128; beaver 576 photos 54.6 GB at 128
    GB = 0.032 x megapixels x workers
Rule: the step may use 70% of the memory limit (the same share the fusion pre-check uses); threads are lowered to fit, never below 4.
Two thread counts on three sessions are thin evidence; ODM_DENSE_THREADS / ODM_UNDISTORT_PROCESSES override the caps (0 = no cap for the dense one).
"""
import os, sys
SHARE = 0.70; BASE_MIN = 10.0; BASE_PER_PHOTO_MP = 0.0025; DENSE_PER_MP_THREAD = 0.028; UNDISTORT_PER_MP_WORKER = 0.032; FLOOR = 4

def memory_limit_gb():
    lim = None
    for p in ('/sys/fs/cgroup/memory.max', '/sys/fs/cgroup/memory/memory.limit_in_bytes'):
        try:
            v = open(p).read().strip()
            if v.isdigit() and int(v) < 2**50: lim = int(v) / 2**30; break
        except IOError: pass
    tot = None
    for l in open('/proc/meminfo'):
        if l.startswith('MemTotal:'): tot = int(l.split()[1]) / 2**20
    return min(x for x in (lim, tot) if x)

def dense_cap(n_photos, megapixels, limit_gb):
    base = max(BASE_MIN, BASE_PER_PHOTO_MP * n_photos * megapixels)
    return max(FLOOR, int((SHARE * limit_gb - base) / (DENSE_PER_MP_THREAD * megapixels))), base

def dense_threads(max_concurrency, photos, log=None, level=1):
    """Thread count for ODM's depth-map call. photos: the sizes OpenMVS is given; level: how many times it halves
    them for the depth maps. The rule was measured at level 1 (pc-quality ultra on photos undistorted at full size)
    and its megapixels are those of such photos, so 4 x the depth-map megapixels are counted: photos that ODM
    undistorted at half size and that are used at level 0 hold the same depth maps as full photos at level 1."""
    try:
        t = int(max_concurrency); v = os.environ.get('ODM_DENSE_THREADS', '').strip()
        if v == '0': return t
        if v: return max(1, min(t, int(v)))
        n = len(photos); given = sum(p.width * p.height for p in photos) / 1e6 / max(n, 1); mp = given * 4.0 ** (1 - int(level))
        v = os.environ.get('ODM_DENSE_MEMORY_GB', '').strip(); lim = float(v) / SHARE if v else memory_limit_gb()
        cap, base = dense_cap(n, mp, lim); use = max(1, min(t, cap))
        if log: log.ODM_INFO('Thread cap: depth-map call with %d photos of %.0f megapixels needs about %.0f GB plus %.2f GB per thread; %.0f%% of %.0f GB -> %d thread(s) of %d%s' % (
            n, mp, base, DENSE_PER_MP_THREAD * mp, 100 * SHARE, lim, use, t, '' if int(level) == 1 else ' (the photos are given at %.1f megapixels and halved %d time(s) for the depth maps; counted as full-size photos halved once)' % (given, int(level))))
        return use
    except Exception as e:
        if log: log.ODM_WARNING('Thread cap: not applied (%s)' % e)
        return max_concurrency

def undistort_workers(megapixels, limit_gb, threads):
    return max(FLOOR, min(int(threads), int(SHARE * limit_gb / (UNDISTORT_PER_MP_WORKER * megapixels))))

if __name__ == '__main__' and len(sys.argv) >= 5 and sys.argv[1] == 'undistort':
    from PIL import Image
    d = sys.argv[2]; fs = sorted(f for f in os.listdir(d) if f.lower().endswith(('.jpg', '.jpeg', '.png', '.tif', '.tiff')) and '_mask.' not in f.lower())
    mp = max(Image.open(os.path.join(d, f)).size[0] * Image.open(os.path.join(d, f)).size[1] for f in fs[::max(1, len(fs) // 24)]) / 1e6
    print(undistort_workers(mp, float(sys.argv[3]), int(sys.argv[4])))
