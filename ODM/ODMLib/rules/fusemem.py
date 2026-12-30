#!/usr/bin/env python3
# SPDX-License-Identifier: BSD-2-Clause
# Copyright (c) 2024-2026, SlicerMorph Project
# Also built into the NodeODM image (SlicerMorph/photogrammetry-nodeodm).
"""Depth-map fusion within a memory budget (helper for the patched ODM openmvs stage; no Slicer dependency).

Why: OpenMVS's DensifyPointCloud loads EVERY depth map of the scene before it fuses them (depth, normal, confidence and
view maps, 24 bytes per depth pixel, plus a 4-byte index map and about 200 bytes per fused point). Memory therefore
grows with photos x depth-map pixels: 720 photos of 18-24 megapixels needed 135 GB (measured, primate skull).

What: photos exchange information during fusion only with their depth-map neighbours, which are listed in every .dmap
header. Photos are put into groups that fit the budget:
  * linked sets of photos that are not neighbours of any photo outside the set are kept whole and packed into groups;
    fusing such groups one after another gives the same points as fusing everything at once (tested: identical set);
  * a linked set that is itself larger than the budget is cut into runs; each run is fused together with a halo (all
    neighbours of its photos) and keeps only the points whose lowest-numbered view is one of its own photos, so every
    point is produced once.
Each group is fused by the unmodified DensifyPointCloud on a copy of scene.mvs in which the other photos are switched
off (pose id set to "none", 4 bytes per photo; nothing else is rewritten). The groups' points are joined into one
scene_dense.mvs, on which ODM's normal visibility filter then runs as before.

Environment:
  ODM_FUSE_MEMORY_GB   memory the fusion may use (default: 70% of the container's memory limit, or of the machine's
                       memory when there is no limit)
  ODM_FUSE_GROUPS=0    switch off (stock: one fusion of the whole scene)
  ODM_FUSE_NEIGHBOUR_PASS=0   do not make the throwaway low-resolution pass that gives the groups the whole scene's
                       neighbour lists (see neighbour_lists)
"""
import sys, os, json, struct, glob, shutil, subprocess, time, re
try:
    import numpy as np
except ImportError:
    np = None

NO_ID = 0xFFFFFFFF
BYTES_PER_DEPTH_PIXEL = 28.0     # measured: 24 loaded from the .dmap + 4 for the fusion index map
BYTES_PER_POINT = 200.0          # measured: 190 on the primate skull (146 M points)
POINTS_PER_VALID_PIXEL = 0.2     # measured: 0.16-0.18 on four sessions
FIXED_BYTES = 3 * 2**30          # scene, images' headers, allocator slack


def log(*a):
    print('[fusion in groups]', *a, flush=True)


# ---------------------------------------------------------------- OpenMVS interface file (MVSI), read just enough
class _R:
    def __init__(s, f): s.f = f
    def u32(s): return struct.unpack('<I', s.f.read(4))[0]
    def u64(s): return struct.unpack('<Q', s.f.read(8))[0]
    def st(s): return s.f.read(s.u64())
    def skip(s, n): s.f.seek(n, 1)


def mvsi_head(path):
    """Positions of each image's pose field and of the point block. Layout from OpenMVS Interface.h (versions 2-7)."""
    with open(path, 'rb') as f:
        r = _R(f)
        if f.read(4) != b'MVSI':
            raise ValueError('not an OpenMVS interface file: ' + path)
        ver = r.u32(); r.u32()
        if not 2 <= ver <= 7:
            raise ValueError('OpenMVS interface version %d is not known to this helper' % ver)
        for _ in range(r.u64()):                      # platforms
            r.st()
            for _ in range(r.u64()):                  # cameras
                r.st()
                if ver > 3: r.st()
                r.skip(8)                             # width, height
                r.skip(8 * 21)                        # K, R, C
            r.skip(r.u64() * 8 * 12)                  # poses
        imgs = []; images_offset = f.tell()
        for _ in range(r.u64()):
            start = f.tell(); r.st()
            if ver > 4: r.st()
            r.skip(8); off = f.tell(); pose = r.u32(); iid = r.u32() if ver > 2 else NO_ID
            nb = None
            if ver > 6:
                r.skip(12); n = r.u64(); raw = f.read(n * 24); nb = [struct.unpack_from('<I', raw, 24 * k)[0] for k in range(n)]
            imgs.append(dict(ID=len(imgs) if iid == NO_ID else iid, poseID=pose, pose_offset=off, neighbours=nb, start=start, end=f.tell()))
        return dict(version=ver, images=imgs, images_offset=images_offset, vertices_offset=f.tell(), size=os.path.getsize(path))


def write_subscene(src, dst, keep_ids):
    h = mvsi_head(src); keep = set(keep_ids); shutil.copyfile(src, dst); n = 0
    with open(dst, 'r+b') as f:
        for im in h['images']:
            if im['poseID'] == NO_ID: continue
            if im['ID'] in keep: n += 1
            else:
                f.seek(im['pose_offset']); f.write(struct.pack('<I', NO_ID))
    return n


def dense_blocks(path):
    """Byte ranges of the point records, normals and colours of an interface file that has no line data."""
    h = mvsi_head(path); tl = 24 + 128 + (120 if h['version'] > 5 else 0); end = h['size'] - tl
    with open(path, 'rb') as f:
        f.seek(h['vertices_offset']); nv = struct.unpack('<Q', f.read(8))[0]
        f.seek(end)
        if f.read(24) != b'\0' * 24: raise ValueError('unexpected line data in ' + path)
        def block(stop, width):
            f.seek(stop - 8 - width * nv)
            if nv and struct.unpack('<Q', f.read(8))[0] == nv: return stop - 8 - width * nv, nv
            f.seek(stop - 8)
            if struct.unpack('<Q', f.read(8))[0] != 0: raise ValueError('cannot locate point attributes in ' + path)
            return stop - 8, 0
        c0, nc = block(end, 3); n0, nn = block(c0, 12)
    return dict(head=h, nv=nv, nn=nn, nc=nc, v=(h['vertices_offset'] + 8, n0), n=(n0 + 8, c0), c=(c0 + 8, end), tail=(end, h['size']))


def _copy(fi, fo, a, b, buf=1 << 26):
    fi.seek(a); left = b - a
    while left > 0:
        d = fi.read(min(buf, left))
        if not d: raise IOError('short read')
        fo.write(d); left -= len(d)


def fused_header(parts, B, cores, fo):
    """Cameras and photos as the fused parts hold them. The parts' camera records are at the resolution the depth maps
    were fused at (half the photo at pc-quality ultra), the same as in the scene ODM's single fusion writes. The scene
    file from OpenSfM holds them at full photo resolution, and ODM's visibility filter takes its ray width from that
    resolution: with the OpenSfM header the filter ran 2.7 times slower (measured, 720 photos, same points).
    A part holds a usable record only for the photos it fused and for the cameras those photos use (OpenMVS writes the
    others without size), so every photo's record and every camera's record is taken from a part that fused it."""
    S = [read_scene(p, header_only=True) for p in parts]; n = len(S[0]['images'])
    if any(len(x['images']) != n or x['ver'] != S[0]['ver'] or len(x['platforms']) != len(S[0]['platforms']) for x in S):
        raise ValueError('the fused parts do not list the same photos')
    for pi, p in enumerate(S[0]['platforms']):
        if any(len(x['platforms'][pi]['cameras']) != len(p['cameras']) or x['platforms'][pi]['poses'] != p['poses'] for x in S):
            raise ValueError('the fused parts do not hold the same cameras and poses')
    M = S[0]; images = []; done = set()
    for i in range(n):
        ok = [k for k, x in enumerate(S) if x['images'][i]['pose'] != NO_ID]
        own = [k for k in ok if cores and (i if x_id(S[k]['images'][i], i) is None else x_id(S[k]['images'][i], i)) in cores[k]]
        k = (own or ok or [0])[0]; d = S[k]['images'][i]; images.append(d)
        if ok and (d['platform'], d['camera']) not in done:
            M['platforms'][d['platform']]['cameras'][d['camera']] = S[k]['platforms'][d['platform']]['cameras'][d['camera']]; done.add((d['platform'], d['camera']))
    M['images'] = images; M['rest'] = b''
    for p in M['platforms']:
        for c in p['cameras']:
            if c['w'] == 0 and any((d['platform'], d['camera']) == (M['platforms'].index(p), p['cameras'].index(c)) and d['pose'] != NO_ID for d in images):
                raise ValueError('a camera in use has no size in any fused part')
    tmp = fo.name + '.head'; write_scene(M, tmp)
    with open(tmp, 'rb') as f: fo.write(f.read())
    os.remove(tmp)


def x_id(d, i):
    return i if d['ID'] == NO_ID else d['ID']


def join(base_scene, parts, dst, cores=None):
    """dst = cameras and photos + the points of all parts (bytes copied, nothing re-encoded)."""
    B = [dense_blocks(p) for p in parts]; hb = mvsi_head(base_scene)
    nv = sum(b['nv'] for b in B); hasn = all(b['nn'] == b['nv'] for b in B); hasc = all(b['nc'] == b['nv'] for b in B)
    with open(dst, 'wb') as fo:
        try:
            if os.environ.get('ODM_FUSE_OPENSFM_HEADER', '0').strip() == '1': raise ValueError('ODM_FUSE_OPENSFM_HEADER=1')
            fused_header(parts, B, cores, fo)
        except Exception as e:
            log('WARNING: joined scene gets the camera records of the OpenSfM scene (%s); ODM\'s visibility filter will be slower' % e)
            fo.seek(0); fo.truncate()
            with open(base_scene, 'rb') as fi: _copy(fi, fo, 0, hb['vertices_offset'])
        fo.write(struct.pack('<Q', nv))
        for p, b in zip(parts, B):
            with open(p, 'rb') as fi: _copy(fi, fo, *b['v'])
        for key, has in (('n', hasn), ('c', hasc)):
            fo.write(struct.pack('<Q', nv if has else 0))
            if has:
                for p, b in zip(parts, B):
                    with open(p, 'rb') as fi: _copy(fi, fo, *b[key])
        with open(parts[0], 'rb') as fi: _copy(fi, fo, *B[0]['tail'])
    return nv


def keep_owned(path, core):
    """In one group's fused points keep those whose lowest-numbered view is a core photo (views are stored sorted)."""
    import numpy as np
    b = dense_blocks(path); nv = b['nv']; v0, v1 = b['v']
    mm = np.memmap(path, dtype=np.uint8, mode='r'); buf = memoryview(mm)[v0:v1]
    u64 = struct.Struct('<Q').unpack_from; u32 = struct.Struct('<I').unpack_from
    keep = np.zeros(nv, bool); out = bytearray(); o = 0; core = frozenset(core)
    for i in range(nv):
        e = o + 20 + 8 * u64(buf, o + 12)[0]
        if u32(buf, o + 20)[0] in core:
            keep[i] = True; out += buf[o:e]
        o = e
    if o != v1 - v0: raise ValueError('point block of %s did not parse cleanly' % path)
    k = int(keep.sum()); tmp = path + '.tmp'
    with open(tmp, 'wb') as fo:
        fo.write(mm[:b['head']['vertices_offset']].tobytes()); fo.write(struct.pack('<Q', k)); fo.write(out)
        for key, n, w in (('n', b['nn'], 12), ('c', b['nc'], 3)):
            if n == nv and nv:
                a = np.frombuffer(memoryview(mm)[b[key][0]:b[key][1]], np.uint8).reshape(nv, w)
                fo.write(struct.pack('<Q', k)); fo.write(a[keep].tobytes())
            else:
                fo.write(struct.pack('<Q', 0))
        fo.write(mm[b['tail'][0]:b['tail'][1]].tobytes())
    del buf, mm
    os.replace(tmp, path)
    return k, nv


# ---------------------------------------------------------------- depth maps: neighbours and size
def dmap_header(path, want_valid=False):
    with open(path, 'rb') as f:
        b = f.read(8192)
        name, typ, pad, iw, ih, dw, dh, dmin, dmax = struct.unpack_from('<HBBIIIIff', b, 0)
        if name != 0x5244: raise ValueError('not a depth map: ' + path)
        o = 28; n = struct.unpack_from('<H', b, o)[0]; o += 2 + n
        k = struct.unpack_from('<I', b, o)[0]; ids = struct.unpack_from('<%dI' % k, b, o + 4)
        h = dict(id=ids[0], neighbours=list(ids[1:]), pixels=dw * dh, bytes=os.path.getsize(path))
        if want_valid:
            import numpy as np
            f.seek(o + 4 + 4 * k + 8 * 21); d = np.fromfile(f, np.float32, dw * dh); h['valid'] = float((d > 0).mean())
    return h


def load_graph(depthmaps):
    files = [p for p in sorted(glob.glob(os.path.join(depthmaps, 'depth*.dmap'))) if not p.endswith('.geo.dmap')]
    H = {}
    for p in files:
        h = dmap_header(p); H[h['id']] = h
    step = max(1, len(files) // 24)
    valid = [dmap_header(p, True)['valid'] for p in files[::step]]
    adj = {i: set() for i in H}
    for i, h in H.items():
        for j in h['neighbours']:
            if j in H: adj[i].add(j); adj[j].add(i)
    return H, adj, (sum(valid) / len(valid) if valid else 0.25)


def components(H, adj):
    seen = set(); out = []
    for i in sorted(H):
        if i in seen: continue
        st = [i]; seen.add(i); c = []
        while st:
            x = st.pop(); c.append(x)
            for y in adj[x]:
                if y not in seen: seen.add(y); st.append(y)
        out.append(sorted(c))
    return out


def record_links(records, comps):
    """How many neighbour records link each pair of linked sets (photos of one set listing photos of the other)."""
    T = read_scene(records, header_only=True) if isinstance(records, str) else records; where = {}; A = {}
    for ci, c in enumerate(comps):
        for i in c: where[i] = ci
    for i, d in enumerate(T['images']):
        a = where.get(x_id(d, i)); n = struct.unpack_from('<Q', d['extra'], 12)[0] if len(d['extra']) >= 20 else 0
        if a is None: continue
        for k in range(n):
            b = where.get(struct.unpack_from('<I', d['extra'], 20 + 24 * k)[0])
            if b is not None and b != a: A[(min(a, b), max(a, b))] = A.get((min(a, b), max(a, b)), 0) + 1
    return A


def plan(depthmaps, budget_gb, records=None):
    H, adj, valid = load_graph(depthmaps); budget = budget_gb * 2**30
    per_pixel = H and (sum(h['bytes'] for h in H.values()) / sum(h['pixels'] for h in H.values()) + 4.0) or BYTES_PER_DEPTH_PIXEL
    per_pixel = max(per_pixel, 8.0) + BYTES_PER_POINT * POINTS_PER_VALID_PIXEL * valid
    cost = lambda pixels: 1.05 * (FIXED_BYTES + pixels * per_pixel)   # 5% margin: the estimate was 2-3% low on two measured runs
    px = lambda c: sum(H[i]['pixels'] for i in c)
    comps = components(H, adj); whole = cost(px(list(H)))
    if whole <= budget:
        groups = [dict(core=sorted(H), halo=[], pixels=px(list(H)))]; cut = 0
    else:
        fit = [c for c in comps if cost(px(c)) <= budget]; big = [c for c in comps if cost(px(c)) > budget]
        # Linked sets that the neighbour records tie together (two cameras on one specimen pose) go into the same group
        # while the group fits: fusion also checks a point against partner photos beyond the 8 depth-map partners, and
        # those are mostly in the tied set (measured on the primate skull: pairing the sets by pose instead of at random
        # brings the grouped result closer to the single fusion).
        try:
            A = record_links(records, fit) if records else {}
        except Exception:
            A = {}
        clusters = [[c] for c in fit]; cpx = lambda cl: sum(px(c) for c in cl)
        while A:
            best = None; ix = {id(c): i for i, c in enumerate(fit)}
            for a in range(len(clusters)):
                for b in range(a + 1, len(clusters)):
                    v = sum(A.get((min(ix[id(x)], ix[id(y)]), max(ix[id(x)], ix[id(y)])), 0) for x in clusters[a] for y in clusters[b])
                    if v > 0 and cost(cpx(clusters[a]) + cpx(clusters[b])) <= budget and (best is None or v > best[0]): best = (v, a, b)
            if best is None: break
            clusters[best[1]] = clusters[best[1]] + clusters[best[2]]; del clusters[best[2]]
        tied = any(len(cl) > 1 for cl in clusters)
        fit = [sorted(i for c in cl for i in c) for cl in clusters] if tied else fit
        fit.sort(key=px, reverse=True); bins = []
        for c in fit:                                  # how many groups are needed (first fit, largest first)
            for b in bins:
                if cost(b + px(c)) <= budget: bins[bins.index(b)] = b + px(c); break
            else: bins.append(px(c))
        groups = [dict(core=[], halo=[], pixels=0) for _ in bins]
        for c in fit:                                  # then spread evenly over that many groups (lowest peak)
            g = min(groups, key=lambda g: g['pixels']); g['core'] += c; g['pixels'] += px(c)
        if any(cost(g['pixels']) > budget for g in groups):   # even spread overshot: fall back to first fit
            groups = []
            for c in fit:
                for g in groups:
                    if cost(g['pixels'] + px(c)) <= budget: g['core'] += c; g['pixels'] += px(c); break
                else: groups.append(dict(core=list(c), halo=[], pixels=px(c)))
        for c in big: groups += split_component(c, H, adj, budget, cost)
        cut = len(big)
    for g in groups:
        g['core'].sort(); g['halo'].sort(); g['est_gb'] = round(cost(g['pixels']) / 2**30, 1)
    return dict(images=len(H), pixels=px(list(H)), valid_share=round(valid, 3), bytes_per_pixel=round(per_pixel, 1),
                linked_sets=sorted((len(c) for c in comps), reverse=True), whole_scene_est_gb=round(whole / 2**30, 1),
                budget_gb=budget_gb, cut_sets=cut, groups=groups)


def split_component(c, H, adj, budget, cost):
    cs = set(c)
    def bfs(s):
        order = [s]; seen = {s}; k = 0
        while k < len(order):
            for y in sorted(adj[order[k]]):
                if y in cs and y not in seen: seen.add(y); order.append(y)
            k += 1
        return order
    order = bfs(bfs(c[0])[-1])                         # walk from a far end so that runs are compact
    out = []; i = 0
    while i < len(order):
        core = []; members = set(); pix = 0
        while i < len(order):
            x = order[i]; new = ({x} | adj[x]) - members
            add = sum(H[y]['pixels'] for y in new)
            if core and cost(pix + add) > budget: break
            core.append(x); members |= new; pix += add; i += 1
        out.append(dict(core=core, halo=sorted(members - set(core)), pixels=pix))
    return out


# ---------------------------------------------------------------- depth maps cropped to the rectangle that holds depth
MARGIN = 16
CROP_WORTH_SHARE = 0.80      # depth maps are cut for the merge only when that leaves less than this share of their pixels


def dmap_read_header(f):
    b = f.read(8192)
    name, typ, pad, iw, ih, dw, dh, dmin, dmax = struct.unpack_from('<HBBIIIIff', b, 0)
    if name != 0x5244: raise ValueError('not a depth map')
    o = 28; n = struct.unpack_from('<H', b, o)[0]; fn = b[o + 2:o + 2 + n]; o += 2 + n
    k = struct.unpack_from('<I', b, o)[0]; ids = struct.unpack_from('<%dI' % k, b, o + 4); o += 4 + 4 * k
    K = list(struct.unpack_from('<9d', b, o)); RC = b[o + 72:o + 72 + 96]; o += 168
    return dict(typ=typ, pad=pad, iw=iw, ih=ih, dw=dw, dh=dh, dmin=dmin, dmax=dmax, fn=fn, ids=ids, K=K, RC=RC, data=o)


# layers after the header, in file order, with bytes per pixel (present when the bit is set in the type field)
LAYERS = ((1, 4), (2, 12), (4, 4), (8, 4))


def bbox(depth, margin):
    v = depth > 0
    ys = np.flatnonzero(v.any(1)); xs = np.flatnonzero(v.any(0))
    if not len(ys): return 0, 0, min(8, depth.shape[1]), min(8, depth.shape[0])
    x0 = max(0, int(xs[0]) - margin); y0 = max(0, int(ys[0]) - margin)
    x1 = min(depth.shape[1], int(xs[-1]) + 1 + margin); y1 = min(depth.shape[0], int(ys[-1]) + 1 + margin)
    return x0, y0, x1 - x0, y1 - y0


def crop_one(job):
    path, out_dmap, image_src, out_image, margin = job
    with open(path, 'rb') as f:
        h = dmap_read_header(f); n = h['dw'] * h['dh']
        f.seek(h['data']); depth = np.fromfile(f, np.float32, n).reshape(h['dh'], h['dw'])
        x0, y0, w, hh = bbox(depth, margin)
        K = list(h['K']); K[2] -= x0; K[5] -= y0
        head = struct.pack('<HBBIIIIff', 0x5244, h['typ'], h['pad'], w, hh, w, hh, h['dmin'], h['dmax'])
        fn = os.path.relpath(out_image, os.path.dirname(out_dmap)).encode()
        head += struct.pack('<H', len(fn)) + fn + struct.pack('<I', len(h['ids'])) + struct.pack('<%dI' % len(h['ids']), *h['ids'])
        head += struct.pack('<9d', *K) + h['RC']
        with open(out_dmap, 'wb') as fo:
            fo.write(head); off = h['data']
            for bit, bpp in LAYERS:
                if not h['typ'] & bit: continue
                f.seek(off); a = np.fromfile(f, np.uint8, n * bpp).reshape(h['dh'], h['dw'], bpp)
                fo.write(np.ascontiguousarray(a[y0:y0 + hh, x0:x0 + w]).tobytes()); off += n * bpp
    if image_src:
        import cv2
        cv2.setNumThreads(1)
        im = cv2.imread(image_src, cv2.IMREAD_COLOR)
        if im is None: raise IOError('cannot read ' + image_src)
        if (im.shape[1], im.shape[0]) != (h['dw'], h['dh']):
            if (h['iw'], h['ih']) != (h['dw'], h['dh']): raise ValueError('depth map is not at its photo\'s working resolution')
            im = cv2.resize(im, (h['dw'], h['dh']), interpolation=cv2.INTER_AREA)   # as OpenMVS does when it loads a photo for a resolution level
        cv2.imwrite(out_image, im[y0:y0 + hh, x0:x0 + w], [cv2.IMWRITE_PNG_COMPRESSION, 1])
    return dict(id=h['ids'][0], x0=x0, y0=y0, w=w, h=hh, dw=h['dw'], dh=h['dh'], K=K, valid=int((depth > 0).sum()))


# ---------------------------------------------------------------- OpenMVS interface file (versions 2-7), read and rewritten
def _u32(f): return struct.unpack('<I', f.read(4))[0]
def _u64(f): return struct.unpack('<Q', f.read(8))[0]
def _st(f): return f.read(_u64(f))
def _wst(b): return struct.pack('<Q', len(b)) + b


def read_scene(path, header_only=False):
    with open(path, 'rb') as f:
        if f.read(4) != b'MVSI': raise ValueError('not an OpenMVS interface file')
        ver = _u32(f); res = _u32(f)
        if not 2 <= ver <= 7: raise ValueError('OpenMVS interface version %d is not known to this helper' % ver)
        plats = []
        for _ in range(_u64(f)):
            p = dict(name=_st(f), cameras=[])
            for _ in range(_u64(f)):
                c = dict(name=_st(f)); c['band'] = _st(f) if ver > 3 else b''
                c['w'], c['h'] = struct.unpack('<II', f.read(8)); c['K'] = f.read(72); c['RC'] = f.read(96); p['cameras'].append(c)
            p['poses'] = f.read(_u64(f) * 96); plats.append(p)
        imgs = []
        for _ in range(_u64(f)):
            d = dict(name=_st(f)); d['mask'] = _st(f) if ver > 4 else b''
            d['platform'], d['camera'], d['pose'] = struct.unpack('<III', f.read(12)); d['ID'] = _u32(f) if ver > 2 else 0xFFFFFFFF
            d['extra'] = b''
            if ver > 6:
                e = f.read(12); n = _u64(f); d['extra'] = e + struct.pack('<Q', n) + f.read(n * 24)
            imgs.append(d)
        rest = b'' if header_only else f.read()
    return dict(ver=ver, res=res, platforms=plats, images=imgs, rest=rest)


def write_scene(S, path):
    ver = S['ver']
    with open(path, 'wb') as f:
        f.write(b'MVSI' + struct.pack('<II', ver, S['res'])); f.write(struct.pack('<Q', len(S['platforms'])))
        for p in S['platforms']:
            f.write(_wst(p['name'])); f.write(struct.pack('<Q', len(p['cameras'])))
            for c in p['cameras']:
                f.write(_wst(c['name']))
                if ver > 3: f.write(_wst(c['band']))
                f.write(struct.pack('<II', c['w'], c['h'])); f.write(c['K']); f.write(c['RC'])
            f.write(struct.pack('<Q', len(p['poses']) // 96)); f.write(p['poses'])
        f.write(struct.pack('<Q', len(S['images'])))
        for d in S['images']:
            f.write(_wst(d['name']))
            if ver > 4: f.write(_wst(d['mask']))
            f.write(struct.pack('<III', d['platform'], d['camera'], d['pose']))
            if ver > 2: f.write(struct.pack('<I', d['ID']))
            f.write(d['extra'])
        f.write(S['rest'])


def crop(scene, depthmaps, out, workers=8, margin=MARGIN, image_root=None, records=None):
    """image_root: folder against which relative photo names of the scene are resolved (default: the scene's folder).
    records: scene file whose photos carry whole-scene neighbour records (see neighbour_records); they are copied in."""
    from multiprocessing import Pool
    t0 = time.time(); S = read_scene(scene); root = image_root or os.path.dirname(os.path.abspath(scene))
    os.makedirs(os.path.join(out, 'depthmaps'), exist_ok=True); os.makedirs(os.path.join(out, 'images'), exist_ok=True)
    jobs = []; index = {}
    for i, d in enumerate(S['images']):
        iid = i if d['ID'] == 0xFFFFFFFF else d['ID']; index[iid] = i
        src = os.path.join(depthmaps, 'depth%04u.dmap' % iid)
        if d['pose'] == 0xFFFFFFFF or not os.path.exists(src): continue
        name = d['name'].decode(); name = name if os.path.isabs(name) else os.path.normpath(os.path.join(root, name))
        jobs.append((src, os.path.join(out, 'depthmaps', 'depth%04u.dmap' % iid), name, os.path.join(out, 'images', '%04u.png' % iid), margin))
    with Pool(workers) as pool: R = pool.map(crop_one, jobs, chunksize=1)
    for r in R:
        d = S['images'][index[r['id']]]; p = S['platforms'][d['platform']]; base = p['cameras'][d['camera']]
        p.setdefault('new', []).append(dict(name=base['name'], band=base['band'], w=r['w'], h=r['h'], K=struct.pack('<9d', *r['K']), RC=base['RC']))
        d['new_camera'] = len(p['cameras']) + len(p['new']) - 1
        d['name'] = os.path.join(out, 'images', '%04u.png' % r['id']).encode(); d['mask'] = b''
    for p in S['platforms']: p['cameras'] = p['cameras'] + p.pop('new', [])
    for d in S['images']:
        if 'new_camera' in d: d['camera'] = d.pop('new_camera')
    if records: add_records(S, records)
    write_scene(S, os.path.join(out, 'scene_crop.mvs'))
    full = sum(r['dw'] * r['dh'] for r in R); kept = sum(r['w'] * r['h'] for r in R); valid = sum(r['valid'] for r in R)
    info = dict(photos=len(R), pixels_stored=full, pixels_cropped=kept, pixels_valid=valid, share=kept / max(1, full), seconds=round(time.time() - t0, 1), margin=margin,
                crops={r['id']: [r['x0'], r['y0'], r['w'], r['h']] for r in R})
    json.dump(info, open(os.path.join(out, 'crop.json'), 'w'))
    return info


def estimate(depthmaps, sample=24, margin=MARGIN):
    files = [p for p in sorted(glob.glob(os.path.join(depthmaps, 'depth*.dmap'))) if not p.endswith('.geo.dmap')]
    full = kept = valid = 0
    for p in files[::max(1, len(files) // sample)]:
        with open(p, 'rb') as f:
            h = dmap_read_header(f); f.seek(h['data']); d = np.fromfile(f, np.float32, h['dw'] * h['dh']).reshape(h['dh'], h['dw'])
        x0, y0, w, hh = bbox(d, margin); full += d.size; kept += w * hh; valid += int((d > 0).sum())
    return dict(files=len(files), share_cropped=kept / max(1, full), share_valid=valid / max(1, full))


def add_records(S, records):
    """Give every photo of scene S the neighbour records (partner photos with their score, angle, scale and area) that
    another scene file of the same photos holds. With them DensifyPointCloud does not select neighbours again, so the
    fusion uses the partners of the whole, uncropped scene. Measured on a 576-photo mountain beaver session, depth maps
    cropped: with the records of the stock run 99.885% of the fused points are bit-identical to the stock fusion's;
    with lists of photo numbers only (--view-neighbors-file) 68.5%; with neighbours selected again on the cropped
    photos 39% (and 0.8% fewer points)."""
    T = read_scene(records) if isinstance(records, str) else records
    if T['ver'] < 7 or len(T['images']) != len(S['images']): raise ValueError('no usable neighbour records')
    for i, (a, b) in enumerate(zip(S['images'], T['images'])):
        if a['platform'] != b['platform'] or a['pose'] != b['pose']: raise ValueError('neighbour records belong to another scene')
    for i, (a, b) in enumerate(zip(S['images'], T['images'])):
        a['extra'] = b['extra']
        if a['ID'] == 0xFFFFFFFF: a['ID'] = i
    S['ver'] = 7
    return S


def scene_with_records(scene, records, out):
    S = add_records(read_scene(scene), records); write_scene(S, out); return out


# ---------------------------------------------------------------- budget and run
def memory_limit_gb():
    for p in ('/sys/fs/cgroup/memory.max', '/sys/fs/cgroup/memory/memory.limit_in_bytes'):
        try:
            v = open(p).read().strip()
            if v.isdigit() and int(v) < 2**50: lim = int(v) / 2**30; break
        except IOError:
            pass
    else:
        lim = None
    tot = None
    for l in open('/proc/meminfo'):
        if l.startswith('MemTotal:'): tot = int(l.split()[1]) / 2**20
    return min(x for x in (lim, tot) if x)


def budget_gb():
    v = os.environ.get('ODM_FUSE_MEMORY_GB', '').strip()
    return float(v) if v else 0.70 * memory_limit_gb()


def enabled():
    return os.environ.get('ODM_FUSE_GROUPS', '1').strip() != '0'


def wanted(photos, resolution_level, masks_dir):
    """Called before the depth maps exist: is fusing the whole scene at once expected to exceed the budget?
    If not, ODM's stock single call is left exactly as it is (no extra time). Depth pixels follow from the photo sizes
    and the resolution level; the share of pixels that will hold a depth is bounded by the masks (object share)."""
    try:
        if not enabled(): return False
        lvl = max(0, int(resolution_level)); pixels = sum((p.width >> lvl) * (p.height >> lvl) for p in photos)
        share = 0.5
        files = sorted(glob.glob(os.path.join(masks_dir, '*.png'))) if masks_dir and os.path.isdir(masks_dir) else []
        if files:
            import cv2, numpy as np
            v = []
            for f in files[::max(1, len(files) // 24)]:
                m = cv2.imread(f, cv2.IMREAD_UNCHANGED)
                if m is not None: v.append(float((m[::8, ::8] > 0).mean()))
            if v: share = sum(v) / len(v)
        est = 1.05 * (FIXED_BYTES + pixels * (BYTES_PER_DEPTH_PIXEL + BYTES_PER_POINT * POINTS_PER_VALID_PIXEL * share)) / 2**30
        B = budget_gb(); need = est > B
        log('%d photos, %.3g depth pixels, object in %.0f%% of the frame: fusing all at once would need about %.0f GB, budget %.0f GB -> %s'
            % (len(photos), pixels, 100 * share, est, B, 'fusion in groups' if need else "ODM's single fusion, unchanged"))
        return need
    except Exception as e:
        log('could not estimate the fusion memory (%s); fusing in groups to be safe' % e)
        return True


NEIGHBOUR_PASS_OPTS = ['--resolution-level 8', '--min-resolution 160', '--sub-resolution-levels 0', '--iters 1', '--geometric-iters 0',
                       '--postprocess-dmaps 0', '--number-views-fuse 2', '--estimate-colors 0', '--estimate-normals 0', '--archive-type -1', '-v 0']


def neighbour_pass_start(densify, scene, wd, tool_opts):
    """OpenMVS picks each photo's fusion partners from neighbour records it builds for the whole, uncropped scene. A
    throwaway pass over the whole scene at very low resolution (about 2 minutes, 1.3 GB for 720 photos) makes OpenMVS
    write those records into a scene file. It reads only scene.mvs and the photos, so it is started BEFORE the depth
    maps are estimated and runs beside that call; by the time the depth maps are done it has long finished and costs
    no wall time. Returns a handle for neighbour_records(); None when switched off (ODM_FUSE_NEIGHBOUR_PASS=0)."""
    if not enabled() or os.environ.get('ODM_FUSE_NEIGHBOUR_PASS', '1').strip() == '0': return None
    tmp = os.path.join(wd, 'neighbour_pass')
    try:
        if os.path.isdir(tmp): shutil.rmtree(tmp)
        os.makedirs(tmp)
        cmd = '"%s" "%s" %s -w "%s" -o "%s" %s' % (densify, scene, ' '.join(NEIGHBOUR_PASS_OPTS), tmp, os.path.join(tmp, 'nb.mvs'), ' '.join(tool_opts))
        log('neighbour pass started beside the depth maps:', cmd)
        logf = open(os.path.join(tmp, 'neighbour_pass.log'), 'w')
        return dict(proc=subprocess.Popen(cmd, shell=True, stdout=logf, stderr=subprocess.STDOUT), log=logf, tmp=tmp, t=time.time())
    except Exception as e:
        log('could not start the neighbour pass (%s)' % e); return None


def neighbour_records(handle, densify, scene, wd, tool_opts):
    """Scene file whose photos carry the whole scene's neighbour records, or None. Waits for a pass started earlier, or
    runs the pass now when none was started (or it failed)."""
    if os.environ.get('ODM_FUSE_NEIGHBOUR_PASS', '1').strip() == '0': return None
    for attempt in (0, 1):
        if handle is None:
            handle = neighbour_pass_start(densify, scene, wd, tool_opts)
            if handle is None: return None
            attempt = 1
        r = handle['proc'].wait(); handle['log'].close(); nb = os.path.join(handle['tmp'], 'nb.mvs')
        try:
            if r != 0: raise RuntimeError('DensifyPointCloud exited with code %s' % r)
            S = read_scene(nb)
            if S['ver'] < 7 or not any(len(d['extra']) > 20 for d in S['images']): raise RuntimeError('no neighbour records in the scene file')
            keep = os.path.join(wd, 'neighbour_records.mvs')
            shutil.move(nb, keep); shutil.rmtree(handle['tmp'], ignore_errors=True)
            log('whole-scene neighbour records ready (pass took %.0f s%s)' % (time.time() - handle['t'], ', beside the depth maps' if attempt == 0 else ''))
            return keep
        except Exception as e:
            log('neighbour pass failed (%s)%s' % (e, '; running it again' if attempt == 0 else '; photos will select their neighbours within the fused scene'))
            shutil.rmtree(handle['tmp'], ignore_errors=True); handle = None
            if attempt == 1: return None
    return None


def _threads(opts, default=8):
    m = re.search(r'--max-threads\s+(\d+)', ' '.join(opts)); n = int(m.group(1)) if m else 0
    return n if n > 0 else (os.cpu_count() or default)


def crop_options(fuse_opts, depthmaps):
    """The fusion options for a scene whose photos and depth maps are already at fusion resolution (cropped)."""
    o = ' ' + ' '.join(fuse_opts) + ' '
    for name in ('--resolution-level', '--max-resolution', '--min-resolution', '--sub-resolution-levels'):
        o = re.sub(r'\s%s\s+\S+' % re.escape(name), ' ', o)
    o = re.sub(r'\s(-w|--working-folder)\s+("[^"]*"|\S+)', ' ', o)
    return [o.strip(), '--resolution-level 0', '--max-resolution 1000000', '--min-resolution 8', '--sub-resolution-levels 0', '-w "%s"' % depthmaps]


def fuse(densify, scene, depthmaps, out, fuse_opts, tool_opts, want_ply=False, neighbour_pass=None):
    """Fuse the depth maps in <depthmaps> for <scene> (interface file) into <out> inside the memory budget.
    fuse_opts: DensifyPointCloud options for a fusion-only pass; tool_opts: options every call needs (GPU, masks).
    1. the depth maps are cropped to the rectangle that holds depth (ODM_FUSE_CROP=0 switches this off);
    2. if the whole scene then fits the budget it is fused in ONE call, which writes the same files as ODM's own
       single fusion (scene_dense.mvs in OpenMVS's own format, scene_dense.ply);
    3. otherwise the photos are fused in groups and the groups' points joined into one scene_dense.mvs."""
    wd = os.path.dirname(os.path.abspath(out)); B = budget_gb(); t0 = time.time()
    def run(args):
        cmd = '"%s" %s' % (densify, ' '.join(args)); log('running', cmd)
        r = subprocess.call(cmd, shell=True)
        if r != 0: raise RuntimeError('DensifyPointCloud exited with code %s' % r)
    records = os.environ.get('ODM_FUSE_RECORDS', '').strip() or neighbour_records(neighbour_pass, densify, scene, wd, tool_opts)   # ODM_FUSE_RECORDS: for tests
    src_scene, src_maps, opts, tools, cropdir = scene, depthmaps, list(fuse_opts), list(tool_opts), None
    worth = True
    if os.environ.get('ODM_FUSE_CROP', '1').strip() != '0':
        # Photos already cut to the object (objectcrop.py) leave little to cut from their depth maps, and the cut
        # copies are a second set on disk while the groups are merged (measured, 720 photos already cut: 87% of the
        # pixels kept, 30 GB of copies). Below a fifth saved they are not made.
        try:
            e = estimate(depthmaps); worth = e['share_cropped'] < CROP_WORTH_SHARE
            if not worth: log('depth maps are not cut again: the rectangle that holds depth is %.0f%% of what is stored' % (100 * e['share_cropped']))
        except Exception:
            worth = True
    if worth and os.environ.get('ODM_FUSE_CROP', '1').strip() != '0':
        cropdir = os.path.join(wd, 'fusion_crop')
        try:
            if os.path.isdir(cropdir): shutil.rmtree(cropdir)
            info = crop(scene, depthmaps, cropdir, workers=max(1, min(_threads(fuse_opts), 32)))
            src_scene = os.path.join(cropdir, 'scene_crop.mvs'); src_maps = os.path.join(cropdir, 'depthmaps')
            opts = crop_options(fuse_opts, src_maps); tools = [re.sub(r'--ignore-mask-label\s+\S+', '', ' '.join(tool_opts)).strip()]   # the cropped scene names no masks
            log('depth maps cropped to the rectangle that holds depth: %.3g -> %.3g pixels (%.0f%% of the stored size) in %.0f s'
                % (info['pixels_stored'], info['pixels_cropped'], 100 * info['share'], info['seconds']))
        except Exception as e:
            log('could not crop the depth maps (%s); fusing them as stored' % e)
            shutil.rmtree(cropdir, ignore_errors=True); cropdir = None
            src_scene, src_maps, opts, tools = scene, depthmaps, list(fuse_opts), list(tool_opts)
    P = plan(src_maps, B, records); nb_opts = []
    if records:
        # Whole linked sets (and the whole scene) get the full neighbour records: the fusion then has the partners of
        # the whole scene. Groups cut out of one linked set get the lists of photo numbers only, as in the first
        # version: with the full records a cut group merges across its edge differently and the same surface point is
        # kept by two groups more often (measured, 576-photo beaver session cut in four: +2.4% points against +1.5% with the lists).
        try:
            if P['cut_sets'] and os.environ.get('ODM_FUSE_CUT_RECORDS', '0').strip() != '1':
                txt = os.path.join(wd, 'view_neighbours.txt'); T = read_scene(records, header_only=True)
                with open(txt, 'w') as f:
                    for i, d in enumerate(T['images']):
                        n = struct.unpack_from('<Q', d['extra'], 12)[0] if len(d['extra']) >= 20 else 0
                        if n: f.write('%d %s\n' % (x_id(d, i), ' '.join(str(struct.unpack_from('<I', d['extra'], 20 + 24 * k)[0]) for k in range(n))))
                nb_opts = ['--view-neighbors-file "%s"' % txt]
            else:
                src_scene = scene_with_records(src_scene, records, os.path.join(wd, 'scene_records.mvs'))
        except Exception as e:
            log('could not use the neighbour records (%s); photos will select their neighbours within the fused scene' % e)
    log('%d photos, %.3g depth pixels (%.0f%% valid), linked sets of %s photos' % (P['images'], P['pixels'], 100 * P['valid_share'], P['linked_sets']))
    log('fusing all at once would need about %.0f GB; budget %.0f GB -> %d group(s)%s' % (P['whole_scene_est_gb'], B, len(P['groups']),
        '; %d linked set(s) larger than the budget had to be cut' % P['cut_sets'] if P['cut_sets'] else ''))
    with open(os.path.join(wd, 'fusion_groups.json'), 'w') as f: json.dump(P, f)
    if len(P['groups']) == 1:
        run(['"%s"' % src_scene] + opts + nb_opts + tools + ['--archive-type 3', '-o "%s"' % out])     # the files ODM's single fusion writes
        if not os.path.exists(out): raise RuntimeError('the fusion produced no scene')
        nv = -1
        log('whole scene fused in one call into %s; fusion took %.1f min in all' % (out, (time.time() - t0) / 60))
    else:
        parts = []
        for k, g in enumerate(P['groups']):
            t = time.time(); sub = os.path.join(wd, 'scene_f%02d.mvs' % k); base = sub[:-4]
            n = write_subscene(src_scene, sub, g['core'] + g['halo'])
            log('group %d of %d: %d photos%s, about %.0f GB' % (k + 1, len(P['groups']), n, ' (%d of them halo)' % len(g['halo']) if g['halo'] else '', g['est_gb']))
            run(['"%s"' % sub] + opts + nb_opts + tools + ['--archive-type 1'])                         # -> <base>_dense.mvs with points and views
            if not os.path.exists(base + '_dense.mvs'): raise RuntimeError('group %d produced no point cloud' % (k + 1))
            # rewrite as an interface file that holds the dense points (a save with archive type -1 straight after fusion keeps only the sparse points)
            run(['-i "%s_dense.mvs"' % base, '--export-number-views -2', '--archive-type -1', '-w "%s"' % wd, '-v 0'] + tools)
            part = base + '_dense_dense_2views.mvs'      # OpenMVS names the output <input>_dense_<n>views
            if not os.path.exists(part): raise RuntimeError('group %d could not be exported' % (k + 1))
            for f in (sub, base + '_dense.mvs', base + '_dense.ply', base + '_dense_dense_2views.ply'):
                if os.path.exists(f): os.remove(f)
            if g['halo']:
                kept, total = keep_owned(part, set(g['core'])); log('group %d: %d of %d points are its own' % (k + 1, kept, total))
            parts.append(part); log('group %d done in %.0f s' % (k + 1, time.time() - t))
        t = time.time(); nv = join(src_scene, parts, out, [set(g['core']) for g in P['groups']])
        if os.environ.get('ODM_FUSE_KEEP_PARTS', '0').strip() != '1':
            for p in parts: os.remove(p)
        log('%d points joined into %s (%.0f s); fusion took %.1f min in all' % (nv, out, time.time() - t, (time.time() - t0) / 60))
        if want_ply:                                                                                   # only needed when the visibility filter is skipped
            run(['-i "%s"' % out, '--export-number-views 2', '-w "%s"' % wd, '-v 0'] + tools)
            os.replace(out[:-4] + '_dense_2views.ply', out[:-4] + '.ply')
    if os.environ.get('ODM_FUSE_KEEP_PARTS', '0').strip() != '1':
        if cropdir: shutil.rmtree(cropdir, ignore_errors=True)
        for f in (os.path.join(wd, 'scene_records.mvs'), os.path.join(wd, 'neighbour_records.mvs'), os.path.join(wd, 'view_neighbours.txt')):
            if os.path.exists(f) and f != records or os.path.exists(f) and not os.environ.get('ODM_FUSE_RECORDS'): os.remove(f)
    return nv


# ---------------------------------------------------------------- texturing
TEX_FIXED_GB = 15.0                 # fitted on seven measured runs (320-720 photos, 1.7-5.9 M faces, 16-128 threads)
TEX_BYTES_PER_FACE_PHOTO = 16.0     # texrecon keeps a record for every (face, photo that sees it); about 45% of photos see a face
TEX_GB_PER_THREAD_PER_MEGAPIXEL = 0.010   # measured 0.19 GB per thread with 18-24 megapixel photos


def ply_faces(path):
    with open(path, 'rb') as f:
        for _ in range(60):
            l = f.readline().decode('ascii', 'replace').strip()
            if l.startswith('element face'): return int(l.split()[-1])
            if l == 'end_header': break
    return 0


def texture_threads(max_concurrency, model, photos, undistorted_max=None):
    """Largest texrecon thread count that keeps texturing inside the budget (ODM_TEXTURE_MEMORY_GB, default 80% of the limit).
    undistorted_max: longer side of the undistorted photos, which are what texrecon loads (ODM may have written them
    smaller than the cameras' size)."""
    try:
        if not enabled(): return max_concurrency
        v = os.environ.get('ODM_TEXTURE_MEMORY_GB', '').strip(); budget = float(v) if v else 0.80 * memory_limit_gb()
        faces = ply_faces(model); n = len(photos)
        mp = max(p.width * p.height * min(1.0, float(undistorted_max) / max(p.width, p.height)) ** 2 if undistorted_max else p.width * p.height for p in photos) / 1e6
        base = TEX_FIXED_GB + TEX_BYTES_PER_FACE_PHOTO * faces * n / 2**30; per = TEX_GB_PER_THREAD_PER_MEGAPIXEL * mp
        t = int(max(1, min(int(max_concurrency), (budget - base) // per)))
        log('texturing: %d faces x %d photos need about %.0f GB plus %.2f GB per thread; budget %.0f GB -> %d thread(s) of %s'
            % (faces, n, base, per, budget, t, max_concurrency))
        if base + per > budget:
            log('WARNING: texturing is expected to need about %.0f GB whatever the thread count; lower --mesh-size or use a larger machine' % (base + per))
        return t
    except Exception as e:
        log('texturing thread estimate failed (%s); using --max-concurrency' % e)
        return max_concurrency


if __name__ == '__main__':
    if len(sys.argv) > 2 and sys.argv[1] == 'plan':
        P = plan(sys.argv[2], float(sys.argv[3]) if len(sys.argv) > 3 else budget_gb())
        for g in P['groups']: g['core'] = len(g['core']); g['halo'] = len(g['halo'])
        print(json.dumps(P))
    elif len(sys.argv) > 5 and sys.argv[1] == 'fuse':   # fuse <DensifyPointCloud> <scene.mvs> <depthmaps> <out.mvs> -- <fuse opts> -- <tool opts>
        rest = sys.argv[6:]; i = rest.index('--'); a = rest[i + 1:]; j = a.index('--')
        fuse(sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5], a[:j], a[j + 1:])
    else:
        print(__doc__)
