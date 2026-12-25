#!/usr/bin/env python3
"""featuremask_patch.py <output folder> [image]
Generator: reads opensfm/features_processing.py from the ODM image and writes a copy in which feature detection drops
the features that lie outside the photo's mask when the container runs with ODM_MASK_FEATURES=1. Stock ODM never drops
them (masking.load_features_mask returns all-true, "ODM fork hack"), so masks only act in the dense stage.
Refuses if the file is not as expected. Prints the arguments for `docker run`.
Why: on a turntable everything outside the specimen mask (markers, turntable, stand) moves relative to the specimen
when it is re-posed. Features on those things tie the poses in the turntable's frame, and the specimen comes out twice.
Only detection is changed: the saved feature files hold specimen features only, so matching, tracks and camera
placement need no change and no extra time."""
import subprocess, sys, os
out = sys.argv[1]; image = sys.argv[2] if len(sys.argv) > 2 else "opendronemap/nodeodm:gpu"; P = "/code/SuperBuild/install/bin/opensfm/opensfm/features_processing.py"
src = subprocess.run(["docker", "run", "--rm", "--entrypoint", "cat", image, P], capture_output=True, text=True, check=True).stdout
old = '''        fmask = masking.load_features_mask(data, image, p_unmasked)
'''
new = '''        fmask = masking.load_features_mask(data, image, p_unmasked)
        if os.environ.get("ODM_MASK_FEATURES", "0") == "1":
            fmask = _features_inside_mask(data, image, p_unmasked)
'''
func = '''

def _features_inside_mask(data: DataSetBase, image: str, points: np.ndarray) -> np.ndarray:
    """Pose-join fix (posejoin/proposal): true for features whose centre lies inside the photo's mask.
    White = keep; the threshold is half of the mask's own maximum, so 0/1 masks, 0/255 masks and JPEG masks
    with noise near black all work. No mask for the photo: every feature is kept."""
    if points is None or len(points) == 0:
        return np.array([], dtype=bool)
    mask_image = data.load_mask(image)
    if mask_image is None:
        return np.ones((points.shape[0],), dtype=bool)
    if mask_image.ndim == 3:
        mask_image = mask_image[:, :, 0]
    exif = data.load_exif(image)
    new_height, new_width = mask_image.shape[:2]
    ps = upright.opensfm_to_upright(
        points[:, :2], exif["width"], exif["height"], exif["orientation"], new_width=new_width, new_height=new_height
    ).astype(int)
    ps[:, 0] = np.clip(ps[:, 0], 0, new_width - 1)
    ps[:, 1] = np.clip(ps[:, 1], 0, new_height - 1)
    inside = np.asarray(mask_image[ps[:, 1], ps[:, 0]] > (float(mask_image.max()) / 2.0)).reshape(-1)
    logger.info("Feature mask: kept {} of {} features of {}".format(int(inside.sum()), len(inside), image))
    return np.array(inside, dtype=bool)
'''
ok = src.count(old) == 1 and "_features_inside_mask" not in src and "upright" in src.split("def ")[0] and "masking" in src.split("def ")[0] and "logger" in src and "DataSetBase" in src
if not ok: sys.exit("features_processing.py in the image is not as expected; not patched")
src = src.replace(old, new) + func
if "\nimport os\n" not in src: src = "import os\n" + src
os.makedirs(out, exist_ok=True); open(os.path.join(out, "features_processing.py"), "w").write(src)
print(f"-v {os.path.abspath(out)}/features_processing.py:{P}:ro -e ODM_MASK_FEATURES=1")
