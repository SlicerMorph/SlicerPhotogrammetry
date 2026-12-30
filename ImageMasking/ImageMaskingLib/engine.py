"""Masking engine for ImageMasking (no Slicer dependency).

Used both inside Slicer (seed previews, set discovery, signatures) and by the
stand-alone batch worker (worker.py) that Slicer launches with PythonSlicer.

Approach
--------
Each image set is masked from one or more *seed* images. A seed is a mask the
user approved on one image (made from include/exclude points). SAM 2 then
propagates the seed through the set as if it were a video. The order of the
"video" comes from the capture order (file names), a closed loop (turntable),
or visual similarity (unordered sets). With several seeds, every image is
handled by its nearest seed, and segments overlap by a few images so that
neighbouring seeds can be cross-checked.

ArUco markers are never prompted through SAM: they are detected per image on
the original photo. They stay visible in the masked image but are left out of
the mask (<file>_mask.png), so photogrammetry ignores them: markers are usually
fixed to a turntable or the ground, not to the specimen, and would otherwise be
reconstructed as loose pieces. Their corner positions are saved per set
(markers.json), so that the markers of one chosen set can scale the model.

Markers are read for a whole set before it is masked (marker_step, markerring.py):
with the turntable ring, which stick is in which hole can only be worked out from
all photos of a set, and problems with the ring then show within seconds.
"""

import hashlib
import json
import os
import shutil
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from . import markerring

IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp")
ENGINE_VERSION = 3  # bump when outputs or review flags change, so earlier results are re-run
STATE_DIR = "_imagemasking"  # inside the output folder: seeds, work files
DONE_FILE = ".imagemasking_done.json"  # per set output folder
REPORT_FILE = "imagemasking_report.json"  # per set output folder
MARKERS_FILE = "markers.json"  # per set output folder: marker corners per image (markerring.py)
LAYOUT_FILE = "gcp_coord.txt"  # per set output folder: 'id x y z' (mm) of a known target's markers

# Marker targets whose geometry is known (Resources/MarkerTargets/<name>.json): {name: label}.
# With one of these nothing has to be typed or chosen for scale; a plain dictionary needs a
# layout file in the ODM module.
MARKER_TARGETS = {"turntable_ring": "Turntable ring"}
MARKER_DICTIONARIES = ("DICT_4X4_50", "DICT_4X4_100", "DICT_4X4_250", "DICT_4X4_1000",
                       "DICT_5X5_50", "DICT_5X5_100", "DICT_5X5_250", "DICT_6X6_50", "DICT_6X6_250",
                       "DICT_ARUCO_ORIGINAL", "DICT_APRILTAG_36h11")

SAM2_URL = "https://dl.fbaipublicfiles.com/segment_anything_2/092824/"
SAM2_MODELS = {
    # label: (checkpoint file, hydra config)
    "SAM 2.1 large": ("sam2.1_hiera_large.pt", "configs/sam2.1/sam2.1_hiera_l.yaml"),
    "SAM 2.1 base+": ("sam2.1_hiera_base_plus.pt", "configs/sam2.1/sam2.1_hiera_b+.yaml"),
    "SAM 2.1 small": ("sam2.1_hiera_small.pt", "configs/sam2.1/sam2.1_hiera_s.yaml"),
    "SAM 2.1 tiny": ("sam2.1_hiera_tiny.pt", "configs/sam2.1/sam2.1_hiera_t.yaml"),
}

ORDERINGS = {
    "capture": "Capture order (file names)",
    "loop": "Capture order, closed loop (turntable)",
    "similarity": "Visual similarity (unordered sets, experimental)",
}


# ---------------------------------------------------------------------------
# Sets and files
# ---------------------------------------------------------------------------
def list_images(folder):
    return sorted(
        f for f in os.listdir(folder)
        if f.lower().endswith(IMAGE_EXTENSIONS) and os.path.isfile(os.path.join(folder, f))
    )


def discover_sets(input_dir, exclude=()):
    """Return {set name: folder}. Sub-folders with images are sets; if the input
    folder itself holds images (and no sub-folder does), it is a single set.
    Folders in `exclude` (e.g. an output folder inside the input) are skipped."""
    skip = {os.path.realpath(e) for e in exclude}
    sets = {}
    for name in sorted(os.listdir(input_dir)):
        p = os.path.join(input_dir, name)
        if os.path.realpath(p) in skip:
            continue
        if os.path.isdir(p) and not name.startswith((".", "_")) and list_images(p):
            sets[name] = p
    if not sets and list_images(input_dir):
        sets[os.path.basename(os.path.normpath(input_dir))] = input_dir
    return sets


def mask_name(image_file):
    return os.path.splitext(image_file)[0] + "_mask.png"


def load_work_image(path, max_side=2048):
    """Fast reduced-resolution RGB load (JPEG draft decoding). Returns
    (uint8 HxWx3 array, (full height, full width))."""
    from PIL import Image
    im = Image.open(path)
    w, h = im.size
    im.draft("RGB", (max_side, max_side))
    im = im.convert("RGB")
    s = min(1.0, max_side / max(w, h))
    tw, th = max(1, round(w * s)), max(1, round(h * s))
    if im.size != (tw, th):
        im = im.resize((tw, th), Image.BILINEAR)
    return np.asarray(im), (h, w)


def file_sha1(path, chunk=1 << 20):
    h = hashlib.sha1()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def set_signature(set_spec, options):
    """Changes whenever anything that affects a set's masks changes."""
    payload = {
        "engine": ENGINE_VERSION,
        "files": set_spec["files"],
        "seeds": [(s["file"], file_sha1(s["mask"])) for s in set_spec["seeds"]],
        "options": {k: options.get(k) for k in
                    ("model", "ordering", "overlap", "aruco_dict", "marker_pad",
                     "save_masked", "jpeg_quality")},
    }
    if options.get("marker_target"):  # absent for plain dictionaries, so sets masked before targets existed stay valid
        payload["options"]["marker_target"] = options["marker_target"]
    return hashlib.sha1(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def read_done(set_out_dir):
    p = os.path.join(set_out_dir, DONE_FILE)
    if os.path.isfile(p):
        try:
            with open(p) as f:
                return json.load(f)
        except Exception:
            return None
    return None


# ---------------------------------------------------------------------------
# ArUco markers
# ---------------------------------------------------------------------------
_rings = {}


def marker_target(name):
    """The markerring.Ring of a known target, or None for a plain dictionary."""
    if not name:
        return None
    if name not in _rings:
        path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                            "Resources", "MarkerTargets", name + ".json")
        _rings[name] = markerring.Ring(path)
    return _rings[name]


def marker_dictionary(options):
    """The ArUco dictionary the options stand for (a target brings its own)."""
    ring = marker_target(options.get("marker_target"))
    return ring.dictionary if ring is not None else options.get("aruco_dict", "DICT_4X4_50")


def marker_step(set_spec, options, log=None, progress=None, should_stop=None, workers=8):
    """Read the markers of one set from its photos and save them (markers.json in the set's
    output folder). Which set gives the scale is decided afterwards (choose_scale_set). Returns the markerring.scan_set result, or None if stopped. Needs no GPU."""
    ring = marker_target(options.get("marker_target"))
    result = markerring.scan_set(set_spec["folder"], set_spec["files"], marker_dictionary(options), ring,
                                 workers=workers, progress=progress, should_stop=should_stop)
    if result is None:
        return None
    os.makedirs(set_spec["out"], exist_ok=True)
    path = os.path.join(set_spec["out"], MARKERS_FILE)
    # a coordinate file of this set's earlier markers no longer holds
    markerring.write_layout(os.path.join(set_spec["out"], LAYOUT_FILE), None, markerring.read_markers(path))
    markerring.write_markers(path, result)
    return result


def choose_scale_set(output):
    """Write gcp_coord.txt for the one set of the output folder that gives the scale, and remove
    it from the others. Sets of earlier runs count too. Returns (name, [other sets that show
    the target]) or (None, [])."""
    sets = {}
    for name in sorted(os.listdir(output)):
        markers = markerring.read_markers(os.path.join(output, name, MARKERS_FILE))
        if markers and (markers.get("target") or {}).get("layout"):
            sets[name] = markers
    chosen = markerring.scale_set(sets)
    for name, markers in sets.items():
        markerring.write_layout(os.path.join(output, name, LAYOUT_FILE), markers if name == chosen else None, markers)
    return chosen, [n for n in sets if n != chosen]


def markers_state(set_spec, options):
    """(saved markers.json or None, whether it is up to date) for one set."""
    saved = markerring.read_markers(os.path.join(set_spec["out"], MARKERS_FILE))
    if saved is None:
        return None, False
    ring = marker_target(options.get("marker_target"))
    try:
        wanted = markerring.marker_signature(set_spec["folder"], set_spec["files"], marker_dictionary(options), ring)
    except OSError:
        return saved, False
    return saved, saved.get("signature") == wanted


class MarkerMasker:
    """Markers of ONE image and the image area they cover (with a margin). Used for the seed
    preview; a run reads the markers of a whole set at once (marker_step) with the same
    detector, so preview and result agree.

    Plain dictionary: decoded markers, plus undecoded candidates that look like markers
    (similar size, convex, strongly two-toned): oblique or slightly blurred markers often
    fail decoding but must still be kept out of the reconstruction.
    Target (ring): the flat markers that fit the ring, every decoded stick marker, and
    undecoded candidates where the ring has a flat marker.
    """

    def __init__(self, dictionary="DICT_4X4_50", pad_frac=0.25, target=None, channel=None):
        self.ring = marker_target(target)
        self.dictionary = self.ring.dictionary if self.ring is not None else dictionary
        self.pad_frac = pad_frac
        self.channel = channel

    def detect(self, image, full_width=None):
        """({marker id: 4x2 corners}, [all marker quads incl. undecoded]) at the resolution of
        `image` (RGB or one channel). `full_width` is the width of the photo `image` was
        reduced from: the search then runs at the size it has in a run."""
        w = image.shape[1] / float(full_width) if full_width else 1.0
        scales = tuple(sorted({min(1.0, s / w) for s in markerring.DETECT_SCALES}, reverse=True))
        channel = self.channel
        if channel is None and image.ndim == 3:
            channel = markerring.choose_channel([image], self.dictionary, self.ring, scales)[0]
        r = markerring.read_photo(image, channel or "gray", self.dictionary, self.ring, scales, refine_corners=False)
        if self.ring is None:
            return r["decoded"], r["cut"]
        decoded = dict(r["flats"])
        decoded.update({i: q for i, q in r["sticks"]})
        return decoded, list(r["flats"].values()) + [q for _, q in r["sticks"]] + r["extra"]

    def area(self, shape, quads):
        """uint8 mask (1 = marker incl. its white margin) of the given quads."""
        return marker_area(shape, quads, self.pad_frac)

    def marker_mask(self, image, full_width=None):
        """uint8 mask (1 = marker incl. margin) at the resolution of `image`, decoded and total counts."""
        decoded, quads = self.detect(image, full_width)
        return self.area(image.shape, quads), len(decoded), len(quads)


def marker_area(shape, quads, pad_frac=0.25):
    """uint8 mask (1 = marker incl. its quiet zone) of the given quads."""
    import cv2
    mm = np.zeros(shape[:2], np.uint8)
    for q in quads:
        q = np.asarray(q, np.float64)
        c = q.mean(axis=0)
        grown = c + (q - c) * (1 + 2 * pad_frac)  # the quiet zone is part of the marker
        cv2.fillConvexPoly(mm, np.round(grown).astype(np.int32), 1)
    return mm


# ---------------------------------------------------------------------------
# SAM 2
# ---------------------------------------------------------------------------
def patch_sam2_frame_loader():
    """SAM 2 decodes every frame at full resolution and then shrinks it to
    1024x1024. JPEG 'draft' decoding at reduced scale gives the same input
    several times faster. The original size is kept for the output masks."""
    import torch
    from PIL import Image
    import sam2.utils.misc as misc

    if getattr(misc, "_imagemasking_patched", False):
        return

    def _load_img_as_tensor(img_path, image_size):
        img = Image.open(img_path)
        width, height = img.size
        img.draft("RGB", (image_size, image_size))
        arr = np.asarray(img.convert("RGB").resize((image_size, image_size)), dtype=np.float32) / 255.0
        return torch.from_numpy(arr).permute(2, 0, 1), height, width

    misc._load_img_as_tensor = _load_img_as_tensor
    misc._imagemasking_patched = True


def best_device():
    import torch
    if torch.cuda.is_available():
        idx = max(range(torch.cuda.device_count()),
                  key=lambda i: torch.cuda.get_device_properties(i).total_memory)
        return f"cuda:{idx}"
    return "cpu"


def autocast(device):
    import torch
    from contextlib import nullcontext
    return torch.autocast("cuda", dtype=torch.bfloat16) if device.startswith("cuda") else nullcontext()


def build_image_predictor(model_label, checkpoint, device):
    from sam2.build_sam import build_sam2
    from sam2.sam2_image_predictor import SAM2ImagePredictor
    cfg = SAM2_MODELS[model_label][1]
    return SAM2ImagePredictor(build_sam2(cfg, checkpoint, device=device))


def build_video_predictor(model_label, checkpoint, device):
    from sam2.build_sam import build_sam2_video_predictor
    patch_sam2_frame_loader()
    cfg = SAM2_MODELS[model_label][1]
    return build_sam2_video_predictor(cfg, checkpoint, device=device)


class SeedPredictor:
    """Interactive single-image prediction for seeding (runs inside Slicer)."""

    def __init__(self, model_label, checkpoint, device):
        self.device = device
        self.predictor = build_image_predictor(model_label, checkpoint, device)
        self.key = None
        self.scale = 1.0
        self.full_shape = None
        self.steps = []  # [(point, SAM 2's small answer after that point)] of the image shown

    def set_image(self, key, rgb, full_shape):
        """rgb: HxWx3 uint8, at any resolution (typically already reduced);
        full_shape: (height, width) of the original image."""
        import torch
        if key == self.key:
            return
        self.scale = rgb.shape[1] / full_shape[1]
        with torch.inference_mode(), autocast(self.device):
            self.predictor.set_image(rgb)
        self.key = key
        self.full_shape = tuple(full_shape)
        self.steps = []

    def predict(self, include_xy, exclude_xy):
        """Points in full-resolution pixels. Returns float32 logits at the working
        resolution (call full_mask() to get the full-resolution boolean mask).

        The points are given to SAM 2 one after the other, each together with its answer so
        far, which is how SAM 2 is meant to be corrected: a further click then changes the
        mask where it was put. With all points at once and nothing to start from, every click
        made SAM 2 decide the whole mask again, and parts came and went elsewhere. The result
        depends only on the points and their order (specimen points first), so a saved seed
        gives the same mask when it is opened again."""
        import torch
        pts = [(float(x), float(y), 1) for x, y in include_xy] + [(float(x), float(y), 0) for x, y in exclude_xy]
        if not include_xy:
            self.steps = []
            return None
        keep = 0
        while keep < min(len(self.steps), len(pts)) and self.steps[keep][0] == pts[keep]:
            keep += 1
        keep = min(keep, len(pts) - 1)  # the last step is always made: its full answer is not kept
        del self.steps[keep:]
        logits = None
        with torch.inference_mode(), autocast(self.device):
            for n in range(keep, len(pts)):
                coords = np.array([[x * self.scale, y * self.scale] for x, y, _ in pts[:n + 1]], np.float32)
                labels = np.array([l for _, _, l in pts[:n + 1]], np.int32)
                masks, scores, low = self.predictor.predict(
                    point_coords=coords, point_labels=labels, mask_input=self.steps[n - 1][1] if n else None,
                    multimask_output=n == 0,  # a single click is ambiguous: take SAM's best guess
                    return_logits=True)
                best = int(np.argmax(scores))
                self.steps.append((pts[n], np.asarray(low[best], np.float32)[None]))
                logits = masks[best]
        return np.asarray(logits, np.float32)

    def full_mask(self, logits):
        import cv2
        h, w = self.full_shape
        return cv2.resize(logits, (w, h), interpolation=cv2.INTER_LINEAR) > 0


# ---------------------------------------------------------------------------
# Ordering and segment planning
# ---------------------------------------------------------------------------
def similarity_order(paths, start):
    """Greedy nearest-neighbour chain through small normalized thumbnails,
    starting at `start`. Experimental: good enough to keep neighbouring views
    together in unordered sets; seeds should be spread out for large sets."""
    from PIL import Image
    feats = []
    for p in paths:
        im = Image.open(p)
        im.draft("L", (96, 96))
        v = np.asarray(im.convert("L").resize((48, 32)), np.float32).ravel()
        v = (v - v.mean()) / (v.std() + 1e-6)
        feats.append(v / np.sqrt(v.size))
    F = np.stack(feats)
    sim = F @ F.T
    n = len(paths)
    order, used = [start], np.zeros(n, bool)
    used[start] = True
    for _ in range(n - 1):
        s = sim[order[-1]].copy()
        s[used] = -np.inf
        nxt = int(np.argmax(s))
        order.append(nxt)
        used[nxt] = True
    return order


def plan_segments(n, seed_positions, loop, overlap):
    """Split a sequence of n images among seeds.

    Returns (owner, segments): owner[x] = (seed index, direction) of the
    segment responsible for position x (direction +1 forward, -1 backward);
    each segment is ((seed index, direction), [positions starting at the seed])
    and runs `overlap` positions past its own territory so that neighbouring
    segments can be compared.
    """
    seeds = list(seed_positions)
    is_seed = set(seeds)

    def fwd_dist(a, b):
        d = b - a
        return d % n if loop else (d if d >= 0 else None)

    owner = []
    for x in range(n):
        best = None
        for j, p in enumerate(seeds):
            for d, pref, step in ((fwd_dist(p, x), 0, 1), (fwd_dist(x, p), 1, -1)):
                if d is not None and (best is None or (d, pref) < best[:2]):
                    best = (d, pref, (j, step))
        owner.append(best[2])

    segments = []
    for j, p in enumerate(seeds):
        for step in (1, -1):
            seq, x, extra = [p], p, 0
            for _ in range(n - 1):
                x = x + step
                if loop:
                    x %= n
                elif x < 0 or x >= n:
                    break
                if x in is_seed:
                    break
                if owner[x] != (j, step):
                    extra += 1
                    if extra > overlap:
                        break
                seq.append(x)
            if len(seq) > 1:
                segments.append(((j, step), seq))
    return owner, segments


# ---------------------------------------------------------------------------
# Propagation
# ---------------------------------------------------------------------------
def _link(src, dst):
    try:
        os.symlink(src, dst)
    except (OSError, NotImplementedError):
        try:
            os.link(src, dst)
        except OSError:
            shutil.copyfile(src, dst)


def propagate_linear(predictor, device, paths, seed_mask, work_dir, chunk_size, on_mask, should_stop):
    """Propagate seed_mask (for paths[0]) along paths. Calls on_mask(k, bool mask)
    for k >= 1. Long sequences are processed in chunks, each started from the
    last mask of the previous chunk, to bound memory."""
    import torch
    k0, cur = 0, seed_mask
    while k0 < len(paths) - 1:
        chunk = paths[k0:k0 + chunk_size]
        if os.path.isdir(work_dir):
            shutil.rmtree(work_dir)
        os.makedirs(work_dir)
        for i, p in enumerate(chunk):
            _link(p, os.path.join(work_dir, f"{i:05d}.jpg"))
        last = None
        with torch.inference_mode(), autocast(device):
            state = predictor.init_state(work_dir, offload_video_to_cpu=True, async_loading_frames=True)
            predictor.add_new_mask(state, frame_idx=0, obj_id=1, mask=cur)
            for i, _, logits in predictor.propagate_in_video(state):
                if i == 0:
                    continue
                m = (logits[0, 0] > 0).cpu().numpy()
                on_mask(k0 + i, m)
                last = m
                if should_stop():
                    break
            predictor.reset_state(state)
        del state
        if device.startswith("cuda"):
            torch.cuda.empty_cache()
        shutil.rmtree(work_dir, ignore_errors=True)
        if should_stop() or last is None:
            return
        cur = last
        k0 += len(chunk) - 1


def _small(mask, width=512):
    import cv2
    h, w = mask.shape
    s = width / w
    return cv2.resize(mask.astype(np.uint8) * 255, (width, max(1, round(h * s))), interpolation=cv2.INTER_AREA) > 127


def _iou(a, b):
    u = np.logical_or(a, b).sum()
    return float(np.logical_and(a, b).sum() / u) if u else 1.0


def run_set(set_spec, options, predictor, device, log, progress, should_stop, markers=None):
    """Mask one set. set_spec: {name, folder, files, seeds:[{file, mask}], out}.
    Writes <file>_mask.png (+ masked image) per image, a report and a done marker.
    `markers` is the set's marker_step result; it is made here if not given."""
    import cv2
    from PIL import Image

    name, folder, files, out = set_spec["name"], set_spec["folder"], set_spec["files"], set_spec["out"]
    os.makedirs(out, exist_ok=True)
    paths = [os.path.join(folder, f) for f in files]
    n = len(paths)
    t0 = time.time()

    # ---- order ----
    seed_idx = [files.index(s["file"]) for s in set_spec["seeds"]]
    ordering = options.get("ordering", "capture")
    if ordering == "similarity":
        order = similarity_order(paths, seed_idx[0])
        log(f"[{name}] similarity order computed")
    else:
        order = list(range(n))
    pos_of = {img: k for k, img in enumerate(order)}
    seeds = sorted(((pos_of[i], s) for i, s in zip(seed_idx, set_spec["seeds"])), key=lambda t: t[0])
    seed_pos = [p for p, _ in seeds]
    owner, segments = plan_segments(n, seed_pos, loop=(ordering == "loop"), overlap=int(options.get("overlap", 4)))
    in_segments = {}
    for _, seq in segments:
        for x in seq[1:]:
            in_segments[x] = in_segments.get(x, 0) + 1
    overlapped = {x for x, c in in_segments.items() if c > 1}

    # ---- output writer (threads) ----
    if markers is None:
        markers = marker_step(set_spec, options, should_stop=should_stop)
        if markers is None:
            log(f"[{name}] stopped; set left incomplete")
            return None
    marker_quads, marker_counts = markers["_cut"], markers["_counts"]
    pad = options.get("marker_pad", 0.25)
    save_masked = options.get("save_masked", True)
    quality = int(options.get("jpeg_quality", 95))
    stats = {}
    lock = threading.Lock()
    gate = threading.Semaphore(8)
    pool = ThreadPoolExecutor(max_workers=4)
    errors = []
    done = [0]

    def write(x, spec_mask):
        try:
            img_i = order[x]
            f = files[img_i]
            src = paths[img_i]
            pil = Image.open(src)
            exif = pil.info.get("exif")
            rgb = np.asarray(pil.convert("RGB"))
            # markers were read from the whole set beforehand, on this same pixel grid
            mm = marker_area(rgb.shape, marker_quads.get(f, ()), pad)
            n_decoded, n_quads = marker_counts.get(f, (0, 0))
            # The mask (what photogrammetry uses) is the specimen only: markers are left out
            # even where they were clicked into a seed. The masked image keeps them visible.
            m = (spec_mask.astype(bool) & (mm == 0)).astype(np.uint8)
            # pieces of the specimen mask, ignoring marker areas (they come and go as the view changes)
            small = _small(m.astype(bool))
            ncc, _, st, _ = cv2.connectedComponentsWithStats(small.astype(np.uint8), connectivity=8)
            area_small = max(1, int(small.sum()))
            pieces = int((st[1:, cv2.CC_STAT_AREA] > 0.01 * area_small).sum()) if ncc > 1 else 0
            cv2.imwrite(os.path.join(out, mask_name(f)), m * 255, [cv2.IMWRITE_PNG_COMPRESSION, 1])
            if save_masked:
                cut = rgb * (m | mm)[..., None]
                ext = os.path.splitext(f)[1].lower()
                kw = {"exif": exif} if exif else {}
                if ext in (".jpg", ".jpeg"):
                    Image.fromarray(cut).save(os.path.join(out, f), "JPEG", quality=quality, **kw)
                else:
                    Image.fromarray(cut).save(os.path.join(out, f), **kw)
            with lock:
                stats[x].update(area_pct=round(float(m.mean() * 100), 3), pieces=pieces,
                                markers_decoded=n_decoded, markers_total=n_quads)
                done[0] += 1
                progress(done[0], n)
        except Exception as e:  # keep going; report at the end
            with lock:
                errors.append(f"{files[order[x]]}: {e}")
        finally:
            gate.release()

    def finalize(x, mask):
        with lock:
            stats[x] = {"i": order[x], "pos": x, "file": files[order[x]],
                        "seed": files[order[seed_pos[owner[x][0]]]]}
            if x in overlapped:
                stats[x]["_small"] = _small(mask)
        gate.acquire()
        pool.submit(write, x, mask)

    # seeds first: their masks are the approved ones, unchanged
    seed_masks = {}
    for p, s in seeds:
        sm = cv2.imread(s["mask"], cv2.IMREAD_GRAYSCALE) > 127
        seed_masks[p] = sm
        finalize(p, sm)

    # ---- propagate ----
    work_root = os.path.join(options["state_dir"], "work", name)
    others = {}  # overlap predictions from non-owner seeds, small
    for si, (j, seq) in enumerate(segments):
        if should_stop():
            break
        seq_paths = [paths[order[x]] for x in seq]
        log(f"[{name}] segment {si + 1}/{len(segments)}: seed image {files[order[seq[0]]]}, "
            f"{len(seq) - 1} images {'forward' if j[1] == 1 else 'backward'}")

        def on_mask(k, m, j=j, seq=seq):
            x = seq[k]
            if owner[x] == j:
                finalize(x, m)
            else:
                others.setdefault(x, []).append(_small(m))

        propagate_linear(predictor, device, seq_paths, seed_masks[seq[0]], work_root,
                         int(options.get("chunk_size", 200)), on_mask, should_stop)
    pool.shutdown(wait=True)
    shutil.rmtree(work_root, ignore_errors=True)

    if should_stop():
        log(f"[{name}] stopped; set left incomplete")
        return None

    # ---- review flags ----
    rows = [stats[x] for x in sorted(stats)]
    areas = np.array([r.get("area_pct", 0.0) for r in rows])
    loop = ordering == "loop"
    # a specimen in several pieces is fine if its seed was in as many pieces
    seed_files = {s["file"] for _, s in seeds}
    seed_pieces = {r["file"]: r.get("pieces", 1) for r in rows if r.get("file") in seed_files}
    m = len(rows)  # equals n unless images failed to be written
    for k, r in enumerate(rows):
        x = r["pos"]
        ref = [areas[(k + d) % m] if loop else areas[k + d] for d in (-2, -1, 1, 2) if loop or 0 <= k + d < m]
        med = float(np.median(ref)) if ref else areas[k]
        r["area_jump"] = round(abs(areas[k] - med) / med, 3) if med > 0 else 0.0
        small = r.pop("_small", None)
        if small is not None and x in others:
            r["overlap_iou"] = round(min(_iou(small, o) for o in others[x]), 4)
        flags = []
        if r.get("area_pct", 0) < 0.1:
            flags.append("empty")
        if r["area_jump"] > 0.10:
            flags.append("area_jump")
        if r.get("pieces", 1) > max(1, seed_pieces.get(r.get("seed"), 1)):
            flags.append("fragmented")
        if r.get("overlap_iou", 1.0) < 0.90:
            flags.append("seeds_disagree")
        r["flags"] = flags
    rows.sort(key=lambda r: r["i"])
    flagged = [r["file"] for r in rows if r["flags"]]
    report = {"set": name, "images": n, "seconds": round(time.time() - t0, 1), "ordering": ordering,
              "seeds": [s["file"] for _, s in seeds], "flagged": flagged, "errors": errors, "frames": rows}
    with open(os.path.join(out, REPORT_FILE), "w") as f:
        json.dump(report, f, indent=1)
    if not errors:
        with open(os.path.join(out, DONE_FILE), "w") as f:
            json.dump({"signature": set_spec["signature"], "finished": time.strftime("%Y-%m-%d %H:%M:%S"),
                       "flagged": len(flagged)}, f)
    return report
