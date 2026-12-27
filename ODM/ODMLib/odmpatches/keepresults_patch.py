#!/usr/bin/env python3
"""keepresults_patch.py <output folder> [image | -]
Generator: makes ODM delete a task's working files once the run has ended without error, so that only the results
stay on the node (see keepresults.py, which is written beside the patched run.py and belongs in /code/opendm).
Refuses if run.py is not laid out as expected."""
import os, shutil, subprocess, sys
IMAGE = "opendronemap/nodeodm:gpu"; IN_IMAGE = "/code/run.py"; MARKER = "SlicerPhotogrammetry results only"
OLD = "    if retcode == 0:\n        save_opts(opts_json, args)\n"
NEW = OLD + ("        # ---- %s ----\n"
             "        from opendm import keepresults\n"
             "        keepresults.clean(args.project_path, log.ODM_INFO)\n") % MARKER


def patch(text):
    if MARKER in text: return text
    if text.count(OLD) != 1: return None
    return text.replace(OLD, NEW)


if __name__ == "__main__":
    out = sys.argv[1]; image = sys.argv[2] if len(sys.argv) > 2 and sys.argv[2] != "-" else IMAGE
    r = subprocess.run(["docker", "run", "--rm", "--entrypoint", "cat", image, IN_IMAGE], capture_output=True, text=True)
    if r.returncode != 0: sys.exit("cannot read %s from %s: %s" % (IN_IMAGE, image, r.stderr.strip()[-200:]))
    new = patch(r.stdout)
    if new is None: sys.exit("run.py is not laid out as expected; not patched")
    compile(new, "run.py", "exec"); os.makedirs(out, exist_ok=True)
    open(os.path.join(out, "run.py"), "w").write(new)
    shutil.copyfile(os.path.join(os.path.dirname(os.path.abspath(__file__)), "keepresults.py"), os.path.join(out, "keepresults.py"))
    print("written", out)
