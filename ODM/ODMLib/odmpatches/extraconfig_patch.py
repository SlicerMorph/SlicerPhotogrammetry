"""Let extra OpenSfM settings reach ODM's config.yaml (no Slicer dependency).

ODM writes OpenSfM's settings from a fixed list in /code/opendm/osfm.py. This generator patches a copy of that
file (taken from the image, or from an already patched copy) so that every 'key: value' item of the environment
variable ODM_EXTRA_OSFM_CONFIG (items separated by ';') is put into that list after ODM has finished it,
replacing ODM's own value for the same key. Used here for
  bundle_new_points_ratio: 2.0;local_bundle_radius: 1     (fewer global bundle adjustments)
Refuses to patch if the file is not laid out as expected.

  python3 extraconfig_patch.py <output osfm.py> [image] [osfm.py to start from]
"""
import subprocess, sys
IMAGE = "opendronemap/nodeodm:gpu"; OSFM_IN_IMAGE = "/code/opendm/osfm.py"
MARKER = "SlicerPhotogrammetry extra OpenSfM config"; _ANCHOR = "config = config + append_config"

def patch_osfm_source(text):
    if MARKER in text: return text
    lines = text.split("\n"); hits = [i for i, l in enumerate(lines) if l.strip() == _ANCHOR]
    if len(hits) != 1: return None
    at = hits[0]
    if not any(l.strip().startswith("config = [") for l in lines[:at]): return None
    pad = lines[at][: len(lines[at]) - len(lines[at].lstrip())]
    # After ODM has finished its own list, so a setting given here replaces ODM's value for the same key
    # (ODM itself appends e.g. 'local_bundle_radius: 0', and the last value of a key wins in YAML).
    lines[at + 1:at + 1] = [f"{pad}# {MARKER}: items of ODM_EXTRA_OSFM_CONFIG ('key: value;key: value') replace or extend OpenSfM's settings",
                    f"{pad}for item in [x.strip() for x in os.environ.get('ODM_EXTRA_OSFM_CONFIG', '').split(';') if x.strip()]:",
                    f"{pad}    log.ODM_INFO('Extra OpenSfM config: %s' % item)",
                    f"{pad}    config = [c for c in config if c.split(':')[0].strip() != item.split(':')[0].strip()] + [item]"]
    return "\n".join(lines)

if __name__ == "__main__":
    out = sys.argv[1]; image = sys.argv[2] if len(sys.argv) > 2 and sys.argv[2] != "-" else IMAGE
    if len(sys.argv) > 3: text = open(sys.argv[3]).read()
    else: text = subprocess.run(["docker", "run", "--rm", "--entrypoint", "cat", image, OSFM_IN_IMAGE], capture_output=True, text=True, timeout=120).stdout
    p = patch_osfm_source(text) if text.strip() else None
    if p is None: print("NOT PATCHED: osfm.py is not laid out as expected"); sys.exit(1)
    compile(p, OSFM_IN_IMAGE, "exec"); open(out, "w").write(p); print("written", out)
