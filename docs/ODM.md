# ODM User Guide

ODM (OpenDroneMap) is a 3D Slicer module for photogrammetry reconstruction. It takes masked images from the ImageMasking, PhotoMasking or VideoMasking modules and reconstructs them into a 3D textured model using NodeODM.

## Table of Contents
1. [Overview](#overview)
2. [Prerequisites](#prerequisites)
3. [Managing NodeODM](#managing-nodeodm)
   - [Installing and Launching NodeODM](#installing-and-launching-nodeodm)
   - [Stopping the NodeODM Container](#stopping-the-nodeodm-container)
4. [Selecting the Masked Images Folder](#selecting-the-masked-images-folder)
5. [Scale from ArUco Markers](#scale-from-aruco-markers)
6. [Configuring and Running ODM Tasks](#configuring-and-running-odm-tasks)
7. [Saving and Restoring Tasks](#saving-and-restoring-tasks)
8. [Importing the Final 3D Model into Slicer](#importing-the-final-3d-model-into-slicer)

---

## Overview

**ODM** is the photogrammetry reconstruction engine module that interfaces with **NodeODM/WebODM** to convert masked photographs into 3D models. This module accepts masked images from either:
- [PhotoMasking module](PhotoMasking.md) - for static photograph masking
- [VideoMasking module](VideoMasking.md) - for video frame extraction and masking

### What ODM Allows You To Do
1. **Launch and manage NodeODM** Docker containers for reconstruction.
2. **Scale the model** from the ArUco markers of one image set, to obtain accurate physical dimensions of the specimens.
3. **Configure reconstruction parameters** with detailed tooltips for each option.
4. **Monitor task progress** in real-time via console logs.
5. **Download and import the final 3D model** back into Slicer for further inspection and visualization.
6. **Save and restore reconstruction tasks** for reproducibility.

---

## Prerequisites

ODM requires Docker to be installed on your system:
- [Install Docker](https://docs.docker.com/engine/install/)
- [Install NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html) (for GPU acceleration)

> **Note:** If you're using [MorphoCloud On Demand](https://instances.morpho.cloud), all prerequisites are already installed.

---

## Managing NodeODM

### Installing and Launching NodeODM

The ODM module includes tools to manage NodeODM:

1. **Launch NodeODM**  
   - Checks for Docker.  
   - Pulls the `opendronemap/nodeodm:gpu` image if not present.  
   - Attempts to start the container on **port 3002** with GPU enabled.  
   - The container accepts connections from this computer only. To use a node from another computer, start NodeODM there yourself.  
   - Starts it with this module's corrections to ODM (see below).  

2. Click the **Launch NodeODM** button to start the service.

> You can ignore these steps if you already have a local NodeODM instance running. In that case, just enter its IP and port in the configuration section.

**Node IP** defaults to `127.0.0.1` with **port** `3002`. Unless you have specialized Docker port forwarding or remote server usage, stick with these defaults.

#### What a launched node does differently from plain ODM

ODM is made for aerial surveys. A node started with **Launch NodeODM** runs it with corrected copies of some of ODM's own files, generated from the installed image at every launch (nothing in the image is changed; `ODM/ODMLib/pipeline.py` lists them):

- **Camera placement.** Only features inside the masks are used. Photo sets are placed as blocks and joined on all the points they share; a mirror-image placement is detected and corrected; a task in which the specimen was placed twice, or cameras contradict what they see, stops with a message instead of returning a wrong model. The console log ends with a short list of these checks.
- **Speed.** Photo pairs are matched and photos undistorted in worker processes, and fewer global adjustments are made while photos are added.
- **Memory.** The dense stage and texturing stay inside the memory the container may use. **Expected memory** on the panel shows the peak the task is expected to reach, worked out from the number and size of the photos and the masks, next to the memory the node has free (the tooltip names the step that reaches it). If the task is expected to need more than is free, or more than 90% of what is installed, the module asks before sending it and says which `max-concurrency` would fit. **Expected disk space** shows the space the task needs while it runs and, for a node on this computer, how much is free where the node keeps its tasks; if it does not fit, the module asks before sending and says what would make it fit.
- **Limits for large datasets.** With **Use memory and disk more efficiently for large datasets** ticked, a task is kept inside a memory limit and a disk limit (see [Large datasets on a small node](#large-datasets-on-a-small-node) below).
- **Graphics card.** A running container can lose its card when the computer's services are reloaded, for example by a software update; ODM then works on the processor without saying so. The launched node keeps its card across such reloads, ODM checks that the card really works and says so in the log when it does not, and the module asks before sending a task to a node on this computer that has lost its card.
- **Photo size.** The photos are always used at their own size. ODM otherwise shrinks them by a rule made for aerial surveys (`ignore-gsd` off), which around a specimen can halve them for no reason; the option is therefore fixed and no longer on the panel.
- **Disk.** Depth maps are made only for the rectangle of each photo that holds the masked specimen, not for the whole frame. In tests this cut the working space of a 576-photo session from 102 GB to 12 GB and its time from 39 to 23 minutes, with the same model. Photos without a mask are used whole.
- **Mesh.** The mesh cell is set from the size of a depth-map pixel on the specimen, so the mesh is as fine as the photos support and no finer; `mesh-size` is only an upper limit.

A node started in another way runs ODM as it is; the module says so before a task is sent to such a node on the same computer.

#### How many photos

As a rule of thumb, keep a session to **about 500 photos**. Up to that size a reconstruction at the default settings finishes in under an hour and fits a MorphoCloud GPU instance (g3.xl: 32 cores, 115 GB of memory, 100 GB of storage). More photos still work, but time, memory and above all working storage grow with them.

What a session needs depends on the number of photos and on how much of the frame the specimen fills, because depth maps are made only for the part of each photo that holds the specimen. Measured on a g3.xl instance, one session at a time:

| Session | Photos | Specimen fills | Time | Memory | Working storage |
|---|---|---|---|---|---|
| Small skull, 16 MP | 320 | about 4% of the frame | 15-20 min | 30 GB | 5-7 GB |
| Small skull, 16 MP | 576 | about 4% of the frame | 32-36 min | 32 GB | 11 GB |
| Larger skull, 18-24 MP | 360 | about 22% of the frame | 50 min | 46 GB | 42 GB |
| Larger skull, 18-24 MP | 720 | about 22% of the frame | 98 min | 86 GB | 90 GB |

The working storage is freed when the task ends; only the model is kept. The **Expected memory** and **Expected disk space** lines on the panel give the figures for your own photos before a task is sent, and the module asks first when they do not fit the node.

#### Large datasets on a small node

A session that needs more memory or storage than the node has does not have to be cut down by hand. Tick **Use memory and disk more efficiently for large datasets** and the task is kept inside two limits:

- **Memory limit** and **Disk limit** are offered from the node (90% of its memory, and 90% of the free space where it keeps its tasks) and can be changed, for example to leave room for other programs and files. On a computer with plenty of both, the limits are never reached and nothing changes.
- **Changed to fit** lists, for your photos and before the task is sent, every setting the limits change, each with its default (for example `Depth maps: 75% size, mesh: 56% of the polygons (default 100%)`). Photos that fit as they are show `Nothing.`
- Texture is given up before geometry. When texturing would not fit the memory limit, the texture is made from fewer of the photos, spread evenly around the specimen; the mesh is not affected. Only when that is not enough, or when the disk limit is reached, are the depth maps made smaller, by the smallest factor that fits (never below half size); the smallest detail of the mesh grows by the same factor.
- The task does not take longer: a smaller depth map is quicker to make.

Measured on a g3.xl instance with the 720-photo session of the table above (without limits: 86 GB of memory, 90 GB of storage, 98 min):

| Memory limit | Disk limit | What the task did | Memory | Storage | Time | Mesh against the one without limits |
|---|---|---|---|---|---|---|
| 103 GB | 88 GB (as offered on this instance) | depth maps at 98% | 85 GB | 80 GB | 97 min | 0.006 mm (median) |
| 60 GB | 60 GB | depth maps at 80%, texture from 656 of 720 photos | 52 GB | 56 GB | 73 min | 0.010 mm |
| 50 GB | 45 GB | depth maps at 68%, texture from 687 photos | 43 GB | 42 GB | about 75 min | 0.013 mm |

Two runs of the same task without limits differ by 0.008 mm, so the first two rows are at the level of run-to-run noise. Lowering `pc-quality` from ultra to high also makes this session fit (33 GB, 27 GB, 50 min), but it halves the depth maps whether that is needed or not: that mesh is 0.025 mm from the one without limits and visibly smoother.

The limits work on a node started with **Launch NodeODM**; the module says so before sending a task with limits to any other node. Feature detection is not reduced by the memory limit (it needs about 1 GB per thread, 35 GB at most); a lower `max-concurrency` lowers it.

### Stopping the NodeODM Container

Click **Stop Node** to stop any running NodeODM container on port 3002.

---

## Selecting the Masked Images Folder

Before running a reconstruction task:

1. Use the **Masked Images Folder** selector to point to your output folder containing masked images.
2. This folder should contain:
   - Masked color images (`.jpg`)
   - Binary mask files (`_mask.png` or `_mask.jpg`)
   - Usually one sub-folder per image set (acquisition)

The masked images can come from the ImageMasking, [PhotoMasking](PhotoMasking.md) or [VideoMasking](VideoMasking.md) modules. Folders whose names start with `_` or `.` (for example ImageMasking's `_imagemasking` working folder) and downloaded results (`WebODM_*`) are not uploaded.

---

## Scale from ArUco Markers

The model is scaled by the ArUco markers of **one** image set. Markers are usually fixed to a turntable or to the ground, not to the specimen: when the specimen is turned over or moved between acquisitions, the markers stay where they are, so markers from different sets would contradict each other. Pick a set in which the markers stay fixed relative to the specimen in every photo.

1. **Scale from**: choose the set. Each set is listed with what its markers can do; *None* leaves the model unscaled.
2. **Marker layout** (shown only when it is needed): a text file with one `id x y z` line per marker, giving its position in mm (for example `gcp_coord.txt` in this repository).
3. Run the task. The module writes `gcp_list.txt` (ODM ground control points) from the chosen set's markers and uploads it with the images; the console log reports how many markers and photos were used. A marker has to be seen in at least 3 photos, and at least 3 markers are needed.

Masks from **ImageMasking** leave the markers out (they stay visible in the masked photos), so they are not reconstructed, and the marker positions found while masking are reused here. For folders from other masking modules the markers are looked for when the task starts; choose their **Marker dictionary** (shown only then).

### The turntable ring

With the marker ring (`MarkerTarget/ring`: 16 flat markers and five plug-in sticks of different heights) nothing has to be typed or chosen. ImageMasking, with **Scale markers** set to *Turntable ring*, finds the ring in each set and works out which stick is in which hole and which way it faces; the layout written to `gcp_list.txt` is the ring's design, not what was measured in the photos. Only **one** set gives the scale, because the specimen is turned over between sets while the ring stays where it is: the first set (by name) in which the ring and enough sticks were read. Other sets that show the ring are not offered. The set is listed as, for example:

- `s1_T6 - ring, 5 sticks`: scale, and a check of height and handedness. It is preselected.
- `s1_T6 - ring, no usable sticks`: scale only.
- `s1_T7 - no scale markers`: normal for a camera level with the turntable, which sees no flat marker.

A stick that is not pushed in, or was read in too few photos, is left out and named in ImageMasking's log; the other sticks are still used.

ImageMasking also saves the marker positions of that one set as `gcp_coord.txt` in the set's output folder (one `id x y z` line per marker, in mm). The ODM module does not need the file; it is there for other programs, or to use as a **Marker layout**.

### Check after the run

When a task that was scaled finishes, its final cameras are compared with the markers and one line is added to the console log, for example `Scale check passed: size +0.03 %, height +0.2 %, 5 sticks`. The flat markers give the size; the sticks, which are not part of that fit, show a model that is stretched along the turntable axis or mirrored (flat markers alone cannot show either). A failed check is shown in a message; the results are kept as they are and nothing is rescaled. The numbers are also saved in the task record (`WebODM_<name>.json`).

## Configuring and Running ODM Tasks

The **Launch WebODM Task** section provides options for configuring your reconstruction:

### Connection Settings
- **Node IP**: Your local or remote NodeODM service (default `127.0.0.1`)
- **Node Port**: Port number (default `3002`)

### Reconstruction Parameters
A list of advanced parameters is available, each with a **tooltip** for detailed explanation. The preselected values are those the launched node was measured with (15 mountain beaver skulls of 320-576 photos, and a primate skull of 720 photos from two cameras and two specimen poses in a single task); each tooltip also gives ODM's own default:
- **matcher-neighbors**: Number of nearby images to match
- **mesh-octree-depth**: Detail level of the mesh
- **mesh-size**: Maximum number of triangles in the mesh
- **min-num-features**: Minimum features to extract per image. A launched node raises the number by itself (up to 4x) when photo sets share too few features to be joined
- **pc-filter**: Point cloud filtering level. Low values (1-2) also delete real surface where few photos see it
- **matcher-type**: Algorithm for image matching (bruteforce, bow, flann)
- **feature-type**: Feature detection algorithm (dspsift, akaze, hahog, orb, sift). The preselected `hahog` is the one the reconstructions were measured with
- **feature-quality**: Quality level for feature extraction
- **pc-quality**: Point cloud quality
- **optimize-disk-space**: Reduce disk usage during processing
- **no-gpu**: Disable GPU acceleration

### Additional Settings
- **max-concurrency**: Threads and worker processes the task may use. Defaults to the number of processor cores of this computer, and is lowered to the node's own count when the task is sent. Fewer threads need less memory and take longer.
- **Dataset name**: A friendly label for your reconstruction
- **Use memory and disk more efficiently for large datasets**: Off by default. Ticked, the task is kept inside the **Memory limit** and **Disk limit** shown below it, and **Changed to fit** lists the settings that changes for your photos. See [Large datasets on a small node](#large-datasets-on-a-small-node).

### Running the Task

**Steps to run**:
1. Confirm your masked images folder is set correctly.
2. Adjust parameters or accept defaults (tuned for typical scenarios).  
3. Click **Run WebODM Task With Selected Parameters**.

The module then:
- Uploads your masked images (and `gcp_list.txt` when a set is chosen under **Scale**) to NodeODM.
- Creates a new WebODM task using these parameters.

### Task Monitoring
- A console log appears in the **Console Log** box showing real-time progress.
- You can click **Stop Monitoring** if you want to disconnect from real-time updates (the task continues on NodeODM in the background).

---

## Saving and Restoring Tasks

You can **Save Task** at any point (even while a task is running). This creates a JSON file containing:
- Your folder paths
- WebODM parameters
- (Optional) Output directory of the WebODM results

Later, **Restore Task** re-loads everything exactly as it was, so you can continue or re-run the reconstruction.

> **Recommendation**: Save the task JSON into the same folder you used for the masked images, so you have everything in one place.

---

## Importing the Final 3D Model into Slicer

When the ODM task finishes:
1. The module automatically downloads the result into a folder named something like `WebODM_<hash>` under your masked images folder.
2. Click **Import WebODM Model** to load the `odm_textured_model_geo.obj` (or equivalent) back into Slicer.
3. Slicer will switch to a **3D layout** showing you the reconstructed mesh.

From there, you can continue analyzing or refining in Slicer, or export to other software.

---

## Tips for Best Results

- **More images = better results**: Use 50-200 images with good overlap (60-80% recommended).
- **Consistent lighting**: Avoid shadows and reflections when photographing.
- **Use a turntable setup**: Rotating the object while keeping the camera fixed produces consistent results.
- **Include ArUco markers**: For accurate physical scale of your 3D model. Keep them fixed relative to the specimen within the set you scale from.
- **GPU acceleration**: Significantly speeds up reconstruction, especially for large image sets.
