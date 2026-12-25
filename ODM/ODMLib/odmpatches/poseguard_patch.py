#!/usr/bin/env python3
"""poseguard_patch.py <output folder> [image] [already patched osfm.py to start from]
Generator: makes ODM run the pose guard (poseguard.py, mounted as /code/opendm/poseguard.py) right after camera
placement. Reads /code/opendm/osfm.py from the ODM image (or takes a copy already patched by the other generators,
e.g. pipeline/mount/osfm.py with the extra-config and mirror-guard patches) and inserts one call at the end of the
block that places the cameras. Refuses if the file is not laid out as expected. Prints the `docker run` arguments.
Environment in the container: ODM_POSE_GUARD=0 off, =warn report only."""
import os, shutil, subprocess, sys
IMAGE = "opendronemap/nodeodm:gpu"; OSFM = "/code/opendm/osfm.py"; HELPER = "/code/opendm/poseguard.py"; MARKER = "SlicerPhotogrammetry pose guard"
def patch(text):
    if MARKER in text: return text
    lines = text.split("\n")
    hits = [i for i, l in enumerate(lines) if l.strip() == "self.check_merge_partial_reconstructions()"]
    if len(hits) != 1: return None
    at = hits[0]
    if lines[at - 1].strip() != "if merge_partial:": return None
    if not any(l.strip().startswith("def reconstruct(self") for l in lines[max(0, at - 16):at]): return None
    if not any(l.strip() == "from opendm import system" for l in lines) or not any(l.startswith("import os") for l in lines): return None
    pad = lines[at - 1][: len(lines[at - 1]) - len(lines[at - 1].lstrip())]
    lines[at + 1:at + 1] = [
        f"{pad}# {MARKER}: stop if the specimen was placed twice or cameras are misplaced (see opendm/poseguard.py)",
        f"{pad}_pose_guard = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'poseguard.py')",
        f"{pad}if os.path.isfile(_pose_guard) and os.environ.get('ODM_POSE_GUARD', '1') != '0' and self.reconstructed():",
        f"{pad}    log.ODM_INFO('Pose guard: checking that the photo sets were joined in the specimen frame')",
        f"{pad}    system.run('\"%s\" \"%s\" \"%s\"' % (sys.executable, _pose_guard, self.opensfm_project_path))",
    ]
    text = "\n".join(lines)
    if not any(l.strip() == "import sys" or l.startswith("import sys") for l in lines): text = "import sys\n" + text
    return text
if __name__ == "__main__":
    out = sys.argv[1]; image = sys.argv[2] if len(sys.argv) > 2 and sys.argv[2] != "-" else IMAGE
    src = open(sys.argv[3]).read() if len(sys.argv) > 3 else subprocess.run(["docker", "run", "--rm", "--entrypoint", "cat", image, OSFM], capture_output=True, text=True, check=True).stdout
    new = patch(src)
    if new is None: sys.exit("osfm.py is not laid out as expected; not patched")
    compile(new, "osfm.py", "exec"); os.makedirs(out, exist_ok=True); open(os.path.join(out, "osfm.py"), "w").write(new)
    shutil.copy(os.path.join(os.path.dirname(os.path.abspath(__file__)), "poseguard.py"), os.path.join(out, "poseguard.py"))
    print(f"-v {os.path.abspath(out)}/osfm.py:{OSFM}:ro -v {os.path.abspath(out)}/poseguard.py:{HELPER}:ro")
