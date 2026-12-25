"""Make ODM test (and correct) its camera placement for the mirror-image solution (no Slicer dependency).

Generates, from the file inside the ODM image itself, a patched copy of /code/opendm/osfm.py in which the
'reconstruct' step is run by mirrorguard.py (mounted as /code/opendm/mirrorguard.py) instead of plain
'opensfm reconstruct'. Both files are mounted read-only when the container starts (see mount_arguments).
The copy is made fresh from the image, so it matches its ODM version; if the file is not laid out as expected
nothing is written and ODM runs unchanged. The patch composes with other patches of the same file
(e.g. ODMLib/pairselection.py): pass their output as the input text.

  python3 mirrorguard_patch.py <output folder> [image] [already patched osfm.py to start from]
Environment inside the container: ODM_MIRROR_GUARD=0 turns the guard off; ODM_MIRROR_GUARD_SHOTS (default 40).
"""
import os, shutil, subprocess, sys

IMAGE = "opendronemap/nodeodm:gpu"
OSFM_IN_IMAGE = "/code/opendm/osfm.py"
HELPER_IN_IMAGE = "/code/opendm/mirrorguard.py"
HELPER_SOURCE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "mirrorguard.py")
MARKER = "SlicerPhotogrammetry mirror guard"
_ANCHOR = "self.run('reconstruct')"


def patch_osfm_source(text):
    """ODM's osfm.py with the guarded reconstruct, or None if it cannot be done safely."""
    if MARKER in text:
        return text
    lines = text.split("\n")
    hits = [i for i, line in enumerate(lines) if line.strip() == _ANCHOR]
    if len(hits) != 1:
        return None
    at = hits[0]
    if not any(l.strip().startswith("def reconstruct(self") for l in lines[max(0, at - 6):at]):
        return None
    if not any(l.strip() == "from opendm import system" for l in lines) or not any(l.startswith("import os") for l in lines):
        return None
    pad = lines[at][: len(lines[at]) - len(lines[at].lstrip())]
    lines[at:at + 1] = [
        f"{pad}# {MARKER}: place the cameras with a test for the mirror-image solution (see opendm/mirrorguard.py)",
        f"{pad}_guard = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'mirrorguard.py')",
        f"{pad}if os.path.isfile(_guard) and os.environ.get('ODM_MIRROR_GUARD', '1') != '0':",
        f"{pad}    log.ODM_INFO('Mirror guard: camera placement is tested against its mirror-image twin')",
        f"{pad}    system.run('\"%s\" \"%s\" reconstruct \"%s\"' % (sys.executable, _guard, self.opensfm_project_path))",
        f"{pad}else:",
        f"{pad}    self.run('reconstruct')",
    ]
    return "\n".join(lines)


def write_patch(dest_folder, image=IMAGE, start_from=None):
    """Write osfm.py (patched) and mirrorguard.py into dest_folder. Returns (folder, None) or (None, reason)."""
    if start_from:
        text = open(start_from).read()
    else:
        try:
            done = subprocess.run(["docker", "run", "--rm", "--entrypoint", "cat", image, OSFM_IN_IMAGE], capture_output=True, text=True, timeout=120)
        except Exception as e:
            return None, f"could not read {OSFM_IN_IMAGE} from {image}: {e}"
        if done.returncode != 0 or not done.stdout.strip():
            return None, f"could not read {OSFM_IN_IMAGE} from {image}: {done.stderr.strip()[-300:]}"
        text = done.stdout
    patched = patch_osfm_source(text)
    if patched is None:
        return None, f"{OSFM_IN_IMAGE} is not laid out as expected (a different ODM version?)"
    try:
        compile(patched, OSFM_IN_IMAGE, "exec"); compile(open(HELPER_SOURCE).read(), HELPER_IN_IMAGE, "exec")
        os.makedirs(dest_folder, exist_ok=True)
        with open(os.path.join(dest_folder, "osfm.py"), "w") as f: f.write(patched)
        shutil.copyfile(HELPER_SOURCE, os.path.join(dest_folder, "mirrorguard.py"))
        for n in ("osfm.py", "mirrorguard.py"): os.chmod(os.path.join(dest_folder, n), 0o644)
    except Exception as e:
        return None, f"could not write the patch to {dest_folder}: {e}"
    return dest_folder, None


def mount_arguments(folder):
    """docker run arguments that put the patched file and the helper in place."""
    return ["-v", f"{os.path.join(folder, 'osfm.py')}:{OSFM_IN_IMAGE}:ro", "-v", f"{os.path.join(folder, 'mirrorguard.py')}:{HELPER_IN_IMAGE}:ro"]


if __name__ == "__main__":
    out = sys.argv[1]; folder, why = write_patch(out, sys.argv[2] if len(sys.argv) > 2 and sys.argv[2] != "-" else IMAGE, sys.argv[3] if len(sys.argv) > 3 else None)
    if folder is None: print("NOT PATCHED:", why); sys.exit(1)
    args = mount_arguments(os.path.abspath(folder)); open(os.path.join(folder, "mount_args.txt"), "w").write(" ".join(args) + "\n"); print("written to", folder); print(" ".join(args))
