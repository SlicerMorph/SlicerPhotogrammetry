#!/usr/bin/env python3
"""taskoptions_patch.py <output config.py> <image | -> <pipeline version>
Generator: gives ODM two task options of the module's own, so that a setting can travel with ONE task instead of
being fixed for the node when its container is started (the container's environment is the same for every task).

NodeODM builds the list of options it accepts from ODM's own opendm/config.py, so options added there are accepted
from the module like any other and reach ODM's stages as args.<name>:
  --fit-disk-gb <GB>     working disk space the task may use while it runs
  --fit-memory-gb <GB>   memory the task may use
Not given = no limit: ODM behaves as before. The values are also put into the environment of the ODM process
(ODM_FIT_DISK_GB, ODM_FIT_MEMORY_GB), where the pipeline's helpers read them.

One more option is not a setting:
  --slicermorph-pipeline   its default is the version of this pipeline (pipeline.PIPELINE_VERSION). NodeODM lists
                           it with that default, so a node can be asked over its API which corrections it has.
                           Nothing reads it in a run.
Refuses if config.py is not laid out as expected."""
import subprocess, sys
IMAGE = "opendronemap/nodeodm:gpu"; IN_IMAGE = "/code/opendm/config.py"; MARKER = "SlicerPhotogrammetry task options"
BEFORE = "    parser.add_argument('--no-gpu',"
OPTIONS = '''    # ---- %s ----
    parser.add_argument('--fit-disk-gb',
                        metavar='<positive float>',
                        action=StoreValue,
                        type=float,
                        default=0,
                        help='Working disk space in GB that the task may use while it runs. When the task would need more, '
                             'the depth maps are made and merged in groups of photos: same model, longer run. '
                             'Default: no limit')

    parser.add_argument('--fit-memory-gb',
                        metavar='<positive float>',
                        action=StoreValue,
                        type=float,
                        default=0,
                        help='Memory in GB that the task may use. When the task would need more, the work is done in '
                             'smaller parts: same model, longer run. Default: no limit')

''' % MARKER
VERSION_OPTION = '''    parser.add_argument('--slicermorph-pipeline',
                        metavar='<string>',
                        action=StoreValue,
                        type=str,
                        default=%r,
                        help='Version of the SlicerPhotogrammetry pipeline in this node. Not a setting: it has '
                             'no effect on a run')

'''
PARSED = "    args, unknown = parser.parse_known_args(argv)"
EXPORT = '''
    for _sp_name in ('fit_disk_gb', 'fit_memory_gb'):   # %s: where the pipeline's helpers read them
        _sp_value = getattr(args, _sp_name, 0) or 0
        if _sp_value > 0: os.environ['ODM_' + _sp_name.upper()] = str(_sp_value)
''' % MARKER


def patch(text, version):
    if MARKER in text: return text
    if text.count(BEFORE) != 1 or text.count(PARSED) != 1: return None
    text = text.replace(BEFORE, OPTIONS + VERSION_OPTION % version + BEFORE)
    return text.replace(PARSED, PARSED + EXPORT)


if __name__ == "__main__":
    if len(sys.argv) < 4: sys.exit("usage: taskoptions_patch.py <output config.py> <image | -> <pipeline version>")
    out = sys.argv[1]; version = sys.argv[3]; image = sys.argv[2] if len(sys.argv) > 2 and sys.argv[2] != "-" else IMAGE
    r = subprocess.run(["docker", "run", "--rm", "--entrypoint", "cat", image, IN_IMAGE], capture_output=True, text=True)
    if r.returncode != 0: sys.exit("cannot read %s from %s: %s" % (IN_IMAGE, image, r.stderr.strip()[-200:]))
    new = patch(r.stdout, version)
    if new is None: sys.exit("config.py is not laid out as expected; not patched")
    compile(new, "config.py", "exec"); open(out, "w").write(new); print("written", out)
