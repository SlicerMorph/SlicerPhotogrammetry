#!/usr/bin/env python3
"""fitbudget_patch.py <output folder> <openmvs.py already patched> <mvstex.py already patched>
Generator for the switch "Use memory and disk more efficiently for large datasets" (no Slicer dependency).

Writes into <output folder>:
  openmvs.py     -> mount at /code/stages/openmvs.py     (the pipeline's memory rules get the task's memory budget)
  mvstex.py      -> mount at /code/stages/mvstex.py      (texrecon gets fewer of the photos when texturing would not fit)
  fitbudget.py   -> mount at /code/opendm/fitbudget.py   (the rule; copied from this folder)

The rule itself and what it gives up in which order are in fitbudget.py. The reduced photos for the depth maps are
written by objectcrop.py, the mesh cell follows in meshcell.py. Without the task options --fit-disk-gb /
--fit-memory-gb none of the added lines changes anything. Refuses if a file is not laid out as expected."""
import sys, os, shutil
MARKER = "SlicerPhotogrammetry fit budget"
HERE = os.path.dirname(os.path.abspath(__file__))


def once(s, old, new):
    return s.replace(old, new) if s.count(old) == 1 else None


def patch_openmvs(s):
    if MARKER in s: return s
    s = once(s, "from opendm import objectcrop  # SlicerPhotogrammetry object crop\n",
             "from opendm import objectcrop  # SlicerPhotogrammetry object crop\nfrom opendm import fitbudget  # %s\n" % MARKER)
    if s is None: return None
    return once(s, "        pc_tile = False\n",
                "        pc_tile = False\n        fitbudget.apply_memory_budget()  # %s: the memory rules below work inside the task's budget\n" % MARKER)


def patch_mvstex(s):
    if MARKER in s: return s
    s = once(s, "from opendm import fusemem  # SlicerPhotogrammetry fusion in groups\n",
             "from opendm import fusemem  # SlicerPhotogrammetry fusion in groups\nfrom opendm import fitbudget  # %s\n" % MARKER)
    if s is None: return None
    s = once(s, "                # mvstex definitions\n                kwargs = {\n",
             "                # %s: inside a memory budget texrecon is given fewer of the photos; geometry is not touched\n"
             "                fitbudget.apply_memory_budget()\n"
             "                _sp_nvm, _sp_tex_photos = fitbudget.texture_cameras(r['nvm_file'], r['model'], reconstruction.photos, outputs.get('undist_image_max_size'), log)\n"
             "                # mvstex definitions\n                kwargs = {\n" % MARKER)
    if s is None: return None
    s = once(s, "fusemem.texture_threads(args.max_concurrency, r['model'], reconstruction.photos, outputs.get('undist_image_max_size'))",
             "fusemem.texture_threads(args.max_concurrency, r['model'], _sp_tex_photos, outputs.get('undist_image_max_size'))")
    if s is None: return None
    return once(s, "                    'nvm_file': r['nvm_file'],\n", "                    'nvm_file': _sp_nvm,\n")


if __name__ == "__main__":
    out, stage, tex = sys.argv[1], sys.argv[2], sys.argv[3]
    a = patch_openmvs(open(stage).read()); b = patch_mvstex(open(tex).read())
    if a is None: sys.exit("openmvs.py is not laid out as expected; not patched")
    if b is None: sys.exit("mvstex.py is not laid out as expected; not patched")
    compile(a, "openmvs.py", "exec"); compile(b, "mvstex.py", "exec"); os.makedirs(out, exist_ok=True)
    open(os.path.join(out, "openmvs.py"), "w").write(a); open(os.path.join(out, "mvstex.py"), "w").write(b)
    shutil.copyfile(os.path.join(HERE, "fitbudget.py"), os.path.join(out, "fitbudget.py"))
    print("written", out)
