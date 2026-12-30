#!/usr/bin/env python3
"""python3 build_image.py

Builds the image the ODM module starts: the base NodeODM image (ODMLib/pipeline.py BASE_IMAGE) with the
corrections of the pipeline copied into it, tagged pipeline.IMAGE_TAG. Needs docker; nothing is uploaded.
Which files, where they go and which environment variables are set all come from ODMLib/pipeline.py."""
import os
import subprocess
import sys
import tempfile

ODM_FOLDER = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.dont_write_bytecode = True
sys.path.insert(0, ODM_FOLDER)
from ODMLib import pipeline

SOURCE = "https://github.com/SlicerMorph/SlicerPhotogrammetry"


def output(command):
    done = subprocess.run(command, capture_output=True, text=True)
    if done.returncode != 0:
        sys.exit(f"{' '.join(command[:3])} failed: {done.stderr.strip()[-400:]}")
    return done.stdout


def in_base(script, *arguments):
    """Output of a shell script run in the base image."""
    return output(["docker", "run", "--rm", "--network", "none", "--entrypoint", "sh", pipeline.BASE_IMAGE,
                   "-c", script, "sh", *arguments])


def base_owners_and_modes():
    """File name of FILES -> (uid:gid, mode) it gets: those of the file it replaces; a file the base image
    does not have gets its folder's owner and mode 644."""
    script = ('for p; do if [ -e "$p" ]; then stat -c "%u:%g %a" "$p"; '
              'else echo "$(stat -c %u:%g "$(dirname "$p")") 644"; fi; done')
    lines = in_base(script, *[inside for inside, _markers in pipeline.FILES.values()]).split("\n")
    return {name: tuple(line.split()) for name, line in zip(pipeline.FILES, lines)}


def licence():
    """SPDX name of the licence file the base image carries for ODM."""
    text = " ".join(in_base("head -n 5 /code/LICENSE").split())
    if "GNU AFFERO GENERAL PUBLIC LICENSE Version 3" not in text:
        sys.exit(f"/code/LICENSE of the base image is not the licence expected: {text[:200]}")
    return "AGPL-3.0"


def revision():
    """Commit the image is built from, marked when the files of the module differ from it."""
    commit = output(["git", "-C", ODM_FOLDER, "rev-parse", "HEAD"]).strip()
    changed = output(["git", "-C", ODM_FOLDER, "status", "--porcelain", "--untracked-files=no", "--", "."]).strip()
    return commit + ("-dirty" if changed else "")


def quoted(value):
    return '"' + str(value).replace("\\", "\\\\").replace('"', '\\"').replace("$", "\\$") + '"'


def dockerfile(owners, labels):
    lines = [f"FROM {pipeline.BASE_IMAGE}"]
    lines += [f"COPY --chown={owners[name][0]} files/{name} {inside}"
              for name, (inside, _markers) in pipeline.FILES.items()]
    lines += [f"ENV {key}={quoted(value)}" for key, value in pipeline.ENVIRONMENT.items()]
    lines += [f"LABEL {key}={quoted(value)}" for key, value in labels.items()]
    return "\n".join(lines) + "\n"


def main():
    with tempfile.TemporaryDirectory(prefix="odm_image_") as context:
        files = os.path.join(context, "files")
        built, problem = pipeline.build(files, image=pipeline.BASE_IMAGE)
        if built is None:
            sys.exit(f"The corrections could not be prepared: {problem}")
        owners = base_owners_and_modes()
        for name in pipeline.FILES:
            os.chmod(os.path.join(files, name), int(owners[name][1], 8))
        labels = {
            "org.opencontainers.image.source": SOURCE,
            "org.opencontainers.image.revision": revision(),
            "org.opencontainers.image.base.name": pipeline.BASE_IMAGE,
            "org.opencontainers.image.base.digest": pipeline.BASE_IMAGE.split("@")[1],
            "org.opencontainers.image.licenses": licence(),
            "org.slicermorph.pipeline-version": pipeline.PIPELINE_VERSION,
        }
        with open(os.path.join(context, "Dockerfile"), "w") as f:
            f.write(dockerfile(owners, labels))
        done = subprocess.run(["docker", "build", "-t", pipeline.IMAGE_TAG, context])
        if done.returncode != 0:
            sys.exit("docker build failed")
    print(f"built {pipeline.IMAGE_TAG} (pipeline version {pipeline.PIPELINE_VERSION})")


if __name__ == "__main__":
    main()
