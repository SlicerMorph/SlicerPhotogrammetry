#!/usr/bin/env python3
"""objectcrop_patch.py <output folder> <image | -> <openmvs.py already patched by the earlier generators>
Generator: OpenMVS is given only the part of each undistorted photo that holds the object (see objectcrop.py for the
reason, the measurements and the rule). Writes into the output folder:
  export_openmvs.py -> mount at /code/SuperBuild/install/bin/opensfm/opensfm/actions/export_openmvs.py
                       (the step that writes OpenMVS's scene: cut photos, cut masks, a camera per cut photo)
  openmvs.py        -> mount at /code/stages/openmvs.py
                       (tells the export step the depth-map level; --min-resolution from the record, also for the
                        fusion-only and tiled calls; the memory rules get the sizes OpenMVS is given; the cut photos
                        are deleted with the depth maps under --optimize-disk-space)
  objectcrop.py     -> mount at /code/opendm/objectcrop.py
Texturing is not touched: it reads the whole undistorted photos. Refuses if a file is not laid out as expected.
Environment: ODM_OBJECT_CROP=0 switches it off, ODM_OBJECT_CROP_MARGIN (photo pixels, default 64)."""
import os, shutil, subprocess, sys
IMAGE = "opendronemap/nodeodm:gpu"; IN_IMAGE = "/code/SuperBuild/install/bin/opensfm/opensfm/actions/export_openmvs.py"
MARKER = "SlicerPhotogrammetry object crop"; NEED = ["SlicerPhotogrammetry fusion in groups", "SlicerPhotogrammetry dense thread cap"]

# ---------------------------------------------------------------- opensfm/actions/export_openmvs.py
E_OLD1 = ["    shots_map = {}"]
E_NEW1 = ["    _sp_cut = _sp_object_crop(reconstruction, udata, export_only, exporter)  # %s" % MARKER,
          "    shots_map = {}"]
E_OLD2 = ["            shots_map[str(shot.id)] = shot",
          "",
          "            exporter.add_shot(",
          "                str(os.path.abspath(image_path)),",
          "                str(os.path.abspath(mask_path)),",
          "                str(shot.id),",
          "                str(shot.camera.id),"]
E_NEW2 = ["            shots_map[str(shot.id)] = shot",
          "",
          "            _sp_camera = str(shot.camera.id)",
          "            if shot.id in _sp_cut:  # %s: the cut photo, its mask and its own camera" % MARKER,
          "                image_path, mask_path, _sp_camera = _sp_cut[shot.id]",
          "",
          "            exporter.add_shot(",
          "                str(os.path.abspath(image_path)),",
          "                str(os.path.abspath(mask_path)),",
          "                str(shot.id),",
          "                _sp_camera,"]
E_HELPER = '''

# ---- %s (opendm/objectcrop.py) ----
def _sp_object_crop(reconstruction, udata, export_only, exporter):
    """{shot id: (cut photo, cut mask, camera id)}. A cut photo keeps its focal length and pose; its camera differs
    from the whole photo's only in size and in the principal point, moved by the rectangle's corner. Sizes are those
    of the undistorted photos as written (ODM may undistort at a smaller size than the camera's)."""
    record = os.path.join(udata.data_path, "openmvs", "objectcrop.json")
    try:
        if os.path.exists(record):
            os.remove(record)
        import importlib.util, sys
        spec = importlib.util.spec_from_file_location("sp_objectcrop", "/code/opendm/objectcrop.py")
        oc = importlib.util.module_from_spec(spec)
        sys.modules["sp_objectcrop"] = oc         # its worker processes find the functions under this name
        spec.loader.exec_module(oc)
        if not oc.enabled():
            return {}
        shots = {}
        for shot in reconstruction.shots.values():
            if export_only is not None and shot.id not in export_only:
                continue
            if shot.camera.projection_type != "perspective":
                continue
            image_path = udata._undistorted_image_file(shot.id)
            mask_path = udata._undistorted_mask_file(shot.id)
            if os.path.isfile(image_path):
                shots[shot.id] = (os.path.abspath(image_path), os.path.abspath(mask_path) if os.path.isfile(mask_path) else "",
                                  shot.camera.width, shot.camera.height)
        cut = oc.prepare(shots, os.path.join(udata.data_path, "openmvs"))
        out = {}
        for shot_id, (image, mask, (x0, y0, w, h), (W, H), (w2, h2)) in cut.items():
            camera = reconstruction.shots[shot_id].camera
            f = camera.focal * max(W, H)          # W, H: the undistorted photo as written
            sx, sy = w2 / float(w), h2 / float(h)  # 1 unless the task's budget made the cut photos smaller (fitbudget.py)
            # pixel centres: a pixel x of the cut photo is at (x + 0.5) * sx - 0.5 in the reduced one
            K = np.array([[f * sx, 0, ((W - 1.0) / 2.0 - x0 + 0.5) * sx - 0.5], [0, f * sy, ((H - 1.0) / 2.0 - y0 + 0.5) * sy - 0.5], [0, 0, 1]])
            name = "%%s cut %%s" %% (camera.id, shot_id)
            exporter.add_camera(name, K, int(w2), int(h2))
            out[shot_id] = (image, mask or udata._undistorted_mask_file(shot_id), name)
        return out
    except Exception as e:
        print("[object crop] WARNING: not applied (%%s: %%s); photos are passed whole, so depth maps are made for whole photos" %% (type(e).__name__, e), flush=True)
        try:
            if os.path.exists(record):
                os.remove(record)
        except OSError:
            pass
        return {}
''' % MARKER


def _replace(lines, old, new, count=1):
    hits = [i for i in range(len(lines) - len(old) + 1) if lines[i:i + len(old)] == old]
    if len(hits) != count:
        return None
    for i in reversed(hits):
        lines[i:i + len(old)] = new
    return lines


def patch_export(text):
    if MARKER in text: return text
    if "exporter = pydense.OpenMVSExporter()" not in text or "import numpy as np" not in text or "udata._undistorted_mask_file(shot.id)" not in text:
        return None
    lines = text.rstrip("\n").split("\n")
    for old, new in ((E_OLD1, E_NEW1), (E_OLD2, E_NEW2)):
        lines = _replace(lines, old, new)
        if lines is None: return None
    return "\n".join(lines) + "\n" + E_HELPER


# ---------------------------------------------------------------- stages/openmvs.py
S_STEPS = [
    # the export step is told how the depth maps will be made (same expressions as the stage uses further down)
    (["                cmd = 'export_openmvs'",
      "                octx.run(cmd)"],
     ["                cmd = 'export_openmvs'",
      "                _sp_res = get_depthmap_resolution(args, photos)  # %s" % MARKER,
      "                _sp_level = 0 if outputs[\"undist_image_max_size\"] <= _sp_res else int(round(math.log(outputs['undist_image_max_size'] / float(_sp_res)) / math.log(2)))",
      "                objectcrop.before_export(_sp_level, 320 if args.pc_quality in [\"low\", \"lowest\"] else 640, args.max_concurrency, args.mesh_size)",
      "                octx.run(cmd)"]),
    (["            if not io.file_exists(openmvs_scene_file) or self.rerun():"],
     ["            if not io.file_exists(openmvs_scene_file) or self.rerun() or not objectcrop.scene_usable(tree.openmvs):"]),
    # what OpenMVS is given
    (["            min_resolution = 320 if args.pc_quality in [\"low\", \"lowest\"] else 640"],
     ["            min_resolution = 320 if args.pc_quality in [\"low\", \"lowest\"] else 640",
      "            _sp_crop = objectcrop.record(tree.openmvs)  # %s: cut photos keep their level with this value" % MARKER,
      "            if _sp_crop and int(_sp_crop.get('level', -1)) != int(resolution_level):",
      "                raise system.ExitException('The photos were cut for depth-map level %s, not %s; delete %s and run again' % (_sp_crop.get('level'), resolution_level, tree.openmvs))",
      "            min_resolution = objectcrop.min_resolution(_sp_crop, min_resolution)",
      "            _sp_photos = objectcrop.sizes(tree.openmvs, photos, outputs['undist_image_max_size'])"]),
    (['                "--max-threads %s" % __import__("opendm.threadcap", fromlist=["x"]).dense_threads(args.max_concurrency, photos, log),  # SlicerPhotogrammetry dense thread cap'],
     ['                "--max-threads %s" % __import__("opendm.threadcap", fromlist=["x"]).dense_threads(args.max_concurrency, _sp_photos, log, resolution_level),  # SlicerPhotogrammetry dense thread cap']),
    (['            fuse_in_groups = fusemem.wanted(photos, resolution_level, os.path.join(tree.opensfm, "undistorted", "masks"))'],
     ['            fuse_in_groups = fusemem.wanted(_sp_photos, resolution_level, objectcrop.masks_dir(_sp_crop, os.path.join(tree.opensfm, "undistorted", "masks")))']),
    # the calls that load photos without the first call's --min-resolution
    (["                    '--sub-resolution-levels %s' % subres_levels,"],
     ["                    '--sub-resolution-levels %s' % subres_levels,",
      "                    '--min-resolution %s' % min_resolution,"]),
    (['                            "--sub-resolution-levels %s" % subres_levels,'],
     ['                            "--sub-resolution-levels %s" % subres_levels,',
      '                            "--min-resolution %s" % min_resolution,']),
    # --optimize-disk-space
    (["                        os.remove(f)",
      "                shutil.rmtree(depthmaps_dir)"],
     ["                        os.remove(f)",
      "                shutil.rmtree(depthmaps_dir)",
      "                objectcrop.clean(tree.openmvs)"]),
]
S_IMPORT_AFTER = "from opendm import fusemem  # SlicerPhotogrammetry fusion in groups"


def patch_stage(text):
    if MARKER in text: return text
    if any(n not in text for n in NEED) or "photos = reconstruction.photos" not in text: return None
    lines = text.split("\n")
    if lines.count(S_IMPORT_AFTER) != 1: return None
    i = lines.index(S_IMPORT_AFTER)
    lines[i + 1:i + 1] = ["from opendm import objectcrop  # %s" % MARKER]
    for old, new in S_STEPS:
        lines = _replace(lines, old, new)
        if lines is None: return None
    # the level is computed before min_resolution is set (the check added above reads it)
    a = [k for k, l in enumerate(lines) if l.strip().startswith("resolution_level = int(round(")]
    b = [k for k, l in enumerate(lines) if l.startswith("            _sp_crop = objectcrop.record(")]
    if len(a) != 1 or len(b) != 1 or a[0] > b[0]: return None
    return "\n".join(lines)


if __name__ == "__main__":
    if len(sys.argv) < 4: sys.exit(__doc__)
    out, image, stage = sys.argv[1], sys.argv[2], sys.argv[3]
    image = IMAGE if image == "-" else image
    here = os.path.dirname(os.path.abspath(__file__))
    r = subprocess.run(["docker", "run", "--rm", "--entrypoint", "cat", image, IN_IMAGE], capture_output=True, text=True)
    if r.returncode != 0: sys.exit("cannot read %s from %s: %s" % (IN_IMAGE, image, r.stderr.strip()[-200:]))
    export = patch_export(r.stdout)
    if export is None: sys.exit("export_openmvs.py is not laid out as expected; not patched")
    new = patch_stage(open(stage).read())
    if new is None: sys.exit("openmvs.py is not laid out as expected; not patched")
    compile(export, "export_openmvs.py", "exec"); compile(new, "openmvs.py", "exec")
    os.makedirs(out, exist_ok=True)
    open(os.path.join(out, "export_openmvs.py"), "w").write(export)
    open(os.path.join(out, "openmvs.py"), "w").write(new)
    shutil.copy(os.path.join(here, "objectcrop.py"), os.path.join(out, "objectcrop.py"))
    print("written", out)
