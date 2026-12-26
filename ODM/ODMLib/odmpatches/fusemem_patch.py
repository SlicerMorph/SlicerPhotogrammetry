"""Generate the ODM files that keep the dense stage and texturing inside a memory budget (no Slicer dependency).

  python3 fusemem_patch.py <output folder> [image | -] [openmvs.py already patched | -] [mvstex.py already patched | -]

Writes into <output folder>, from the image's own files:
  openmvs_groups.py   -> mount at /code/stages/openmvs.py   (depth maps as before; fusion inside the memory budget: depth maps
                         cropped to the rectangle that holds depth, then one fusion call, or groups if that still does not fit)
  mvstex_threads.py   -> mount at /code/stages/mvstex.py    (texturing threads limited so that texturing fits)
  fusemem.py          -> mount at /code/opendm/fusemem.py   (the helper; copied from this folder)
  mount_args.txt      docker -v arguments for the three files

Cause (measured on the 720-photo primate skull, see README.txt): OpenMVS loads every depth map of the scene before
fusing (135 GB), and texrecon keeps one record per mesh face and photo that sees it (85-92 GB).
"""
import subprocess, sys, os, shutil

IMAGE = "opendronemap/nodeodm:gpu"
MARKER = "SlicerPhotogrammetry fusion in groups"   # kept from the first version: build_mounts.sh checks for it
HERE = os.path.dirname(os.path.abspath(__file__))


def read(image, path):
    return subprocess.run(["docker", "run", "--rm", "--entrypoint", "cat", image, path], check=True, capture_output=True, text=True).stdout


def once(s, old, new, what):
    if s.count(old) != 1:
        raise SystemExit("cannot patch: expected exactly one '%s' (%s), found %d" % (old.strip().splitlines()[0], what, s.count(old)))
    return s.replace(old, new)


def patch_openmvs(s):
    if MARKER in s: raise SystemExit("already patched")
    s = once(s, "from opendm.point_cloud import fast_merge_ply\n",
             "from opendm.point_cloud import fast_merge_ply\nfrom opendm import fusemem  # %s\n" % MARKER, "import")
    s = once(s, "            try:\n                run_densify()\n",
             "            # %s: this call only estimates the depth maps; they are fused below, a group at a time\n"
             "            fuse_in_groups = fusemem.wanted(photos, resolution_level, os.path.join(tree.opensfm, \"undistorted\", \"masks\"))\n"
             "            neighbour_pass = None\n"
             "            if fuse_in_groups:\n"
             "                config.append(\"--fusion-mode 1\")\n"
             "                # the low-resolution pass that gives the whole scene's neighbour records runs beside the depth maps\n"
             "                neighbour_pass = fusemem.neighbour_pass_start(context.omvs_densify_path, openmvs_scene_file, tree.openmvs,\n"
             "                                                              gpu_config + [e for e in extra_config if not e.startswith('--geometric-iters')])\n"
             "\n"
             "            try:\n                run_densify()\n" % MARKER, "first densify call")
    s = once(s, "                    pc_tile = True\n                    config.append(\"--fusion-mode 1\")\n",
             "                    pc_tile = True\n                    if \"--fusion-mode 1\" not in config:\n                        config.append(\"--fusion-mode 1\")\n",
             "out-of-memory fallback")
    s = once(s, "            self.update_progress(85)\n            files_to_remove = []\n",
             "            if fuse_in_groups and not pc_tile:\n"
             "                # %s\n"
             "                fuse_ini = os.path.join(tree.openmvs, 'fuse-config.ini')\n"
             "                with open(fuse_ini, 'w+') as f:\n"
             "                    f.write(\"Optimize = 0\\nEstimation Geometric Iters = 0\\nMin Views Filter = 1\\n\")\n"
             "                fuse_config = [\n"
             "                    '--resolution-level %%s' %% int(resolution_level),\n"
             "                    '--max-resolution %%s' %% int(outputs['undist_image_max_size']),\n"
             "                    '--sub-resolution-levels %%s' %% subres_levels,\n"
             "                    '--dense-config-file \"%%s\"' %% fuse_ini,\n"
             "                    '--number-views-fuse %%s' %% number_views_fuse,\n"
             "                    '--max-threads %%s' %% args.max_concurrency,\n"
             "                    '--postprocess-dmaps 0',\n"
             "                    '--geometric-iters 0',\n"
             "                    '-w \"%%s\"' %% depthmaps_dir,\n"
             "                    '-v 0',\n"
             "                ]\n"
             "                tool_config = gpu_config + [e for e in extra_config if not e.startswith('--geometric-iters')]\n"
             "                scene_dense_out = os.path.join(tree.openmvs, 'scene_dense.mvs')\n"
             "                try:\n"
             "                    fusemem.fuse(context.omvs_densify_path, openmvs_scene_file, depthmaps_dir, scene_dense_out,\n"
             "                                 fuse_config, tool_config, want_ply=(args.pc_filter <= 0), neighbour_pass=neighbour_pass)\n"
             "                except Exception as e:\n"
             "                    log.ODM_WARNING(\"Fusion within the memory budget failed (%%s); fusing the whole scene at once as ODM normally does\" %% str(e))\n"
             "                    system.run('\"%%s\" \"%%s\" %%s' %% (context.omvs_densify_path, openmvs_scene_file,\n"
             "                               ' '.join(fuse_config + tool_config + ['--archive-type 3'])))\n"
             "\n"
             "            self.update_progress(85)\n            files_to_remove = []\n" % MARKER, "after the densify call")
    compile(s, "openmvs.py", "exec")
    return s


def patch_mvstex(s):
    if MARKER in s: raise SystemExit("already patched")
    s = once(s, "from opendm.gltf import obj2glb\n", "from opendm.gltf import obj2glb\nfrom opendm import fusemem  # %s\n" % MARKER, "import")
    s = once(s, "                    'numThreads': '--num_threads=%s' % args.max_concurrency,\n",
             "                    'numThreads': '--num_threads=%s' % fusemem.texture_threads(args.max_concurrency, r['model'], reconstruction.photos, outputs.get('undist_image_max_size')),  # " + MARKER + "\n",
             "texrecon thread count")
    compile(s, "mvstex.py", "exec")
    return s


if __name__ == "__main__":
    # optional 3rd/4th arguments = openmvs.py / mvstex.py already patched by an earlier generator ('-' = the image's own), as in pipeline_v2
    out = sys.argv[1]; image = sys.argv[2] if len(sys.argv) > 2 and sys.argv[2] != "-" else IMAGE; os.makedirs(out, exist_ok=True)
    src = lambda i, path: open(sys.argv[i]).read() if len(sys.argv) > i and sys.argv[i] != "-" else read(image, path)
    open(os.path.join(out, "openmvs_groups.py"), "w").write(patch_openmvs(src(3, "/code/stages/openmvs.py")))
    open(os.path.join(out, "mvstex_threads.py"), "w").write(patch_mvstex(src(4, "/code/stages/mvstex.py")))
    if os.path.abspath(out) != HERE: shutil.copyfile(os.path.join(HERE, "fusemem.py"), os.path.join(out, "fusemem.py"))
    compile(open(os.path.join(out, "fusemem.py")).read(), "fusemem.py", "exec")
    a = os.path.abspath(out)
    open(os.path.join(out, "mount_args.txt"), "w").write(
        "-v %s/openmvs_groups.py:/code/stages/openmvs.py:ro -v %s/mvstex_threads.py:/code/stages/mvstex.py:ro -v %s/fusemem.py:/code/opendm/fusemem.py:ro\n" % (a, a, a))
    print("written to", a)
