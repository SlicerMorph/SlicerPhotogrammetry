# The NodeODM image of the ODM module

The image is NodeODM with this module's corrections to ODM copied into it (`ODM/ODMLib/pipeline.py`
says what they are). A node started from it behaves the same wherever it runs.

## Build

On a computer with Docker and this repository:

    python3 ODM/docker/build_image.py

It takes the base image named in `pipeline.py` (downloaded if missing, about 9 GB), generates the
corrected files from it and tags the result `ghcr.io/slicermorph/photogrammetry-nodeodm:3.5.6-p<version>`.
Nothing is uploaded. The image is not published yet, so a computer that runs the module has to build
it first.

## A dedicated node

The computer needs an NVIDIA card, its driver and the NVIDIA Container Toolkit.

    mkdir -p /srv/nodeodm-data && sudo chown 1000:1000 /srv/nodeodm-data
    docker run -d --restart unless-stopped --name photogrammetry-node \
      --gpus all \
      $(for d in /dev/nvidia*; do [ -c "$d" ] && printf -- '--device %s ' "$d"; done) \
      -p 3000:3000 \
      -v /srv/nodeodm-data:/var/www/data \
      ghcr.io/slicermorph/photogrammetry-nodeodm:3.5.6-p1 \
      --token CHOOSE_A_TOKEN

- `--device`: with `--gpus` alone a running container loses its cards when the host reloads its
  services (any package upgrade does that), and ODM then works on the processor without an error.
- If only a group may open `/dev/nvidiactl` on that computer, add `--group-add <its group id>`.
- The data folder holds the tasks. The node's user (id 1000) must be able to write to it.
- `--token`: the node is reachable from the network, so do not run it without one. The token and the
  photos travel unencrypted; use a trusted network or a tunnel.

In the module, enter the node's address, port and token, and do not press 'Launch NodeODM'.

## How the module recognises the node

The image adds one task option, `slicermorph-pipeline`, whose default is the pipeline version. It is
not a setting. Before a task is sent the module reads the node's `/options`:

- same version as the module's `PIPELINE_VERSION`: the task is sent
- another version: the module asks, naming both
- no such option: the module says the node runs ODM as it is, and asks

## When to raise PIPELINE_VERSION

Whenever a generator in `ODMLib/odmpatches`, `FILES` or `ENVIRONMENT` changes. Then build the image
again, and replace the nodes that run the old one.

To try a change without building, start Slicer with `SLICERPHOTOGRAMMETRY_ODM_DEV=1`: 'Launch NodeODM'
then mounts the generated files over the base image.
