"""Small z-buffer renderer for the marker-ring STLs (black body + light inlay)."""
import sys, os, math
import numpy as np
import trimesh
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

D = sys.argv[1]
OUT = sys.argv[2]
black = trimesh.load(os.path.join(D, "preview_assembled_black.stl"))
light = trimesh.load(os.path.join(D, "preview_assembled_light.stl"))
BASE = {"black": np.array([0.16, 0.16, 0.17]), "light": np.array([0.55, 0.78, 0.94])}


def render(meshes, elev, azim, W, H, center=None, span=None, light_dir=(0.4, -0.3, 0.85)):
    e, a = math.radians(elev), math.radians(azim)
    # camera looks along -fwd; right/up screen axes
    fwd = np.array([math.cos(e) * math.cos(a), math.cos(e) * math.sin(a), math.sin(e)])
    right = np.array([-math.sin(a), math.cos(a), 0.0])
    up = np.cross(fwd, right)
    allv = np.vstack([m.vertices for m, _ in meshes])
    if center is None:
        center = (allv.min(0) + allv.max(0)) / 2
    P = lambda v: np.column_stack([(v - center) @ right, (v - center) @ up, (v - center) @ fwd])
    pv = P(allv)
    if span is None:
        span = max(np.ptp(pv[:, 0]), np.ptp(pv[:, 1]) * W / H) * 1.04
    sc = W / span
    img = np.ones((H, W, 3)) * 0.93
    zb = np.full((H, W), -np.inf)
    L = np.array(light_dir) / np.linalg.norm(light_dir)
    for m, kind in meshes:
        v = P(m.vertices)
        x = v[:, 0] * sc + W / 2
        y = H / 2 - v[:, 1] * sc
        z = v[:, 2]
        shade = 0.35 + 0.65 * np.clip(m.face_normals @ L, 0, 1)
        if kind == "light":
            shade = 0.55 + 0.45 * np.clip(m.face_normals @ L, 0, 1)
        col = np.outer(shade, BASE[kind])
        vis = (m.face_normals @ fwd) > -1e-6
        for f, c in zip(m.faces[vis], col[vis]):
            xs, ys, zs = x[f], y[f], z[f]
            x0, x1 = int(max(0, np.floor(xs.min()))), int(min(W - 1, np.ceil(xs.max())))
            y0, y1 = int(max(0, np.floor(ys.min()))), int(min(H - 1, np.ceil(ys.max())))
            if x0 > x1 or y0 > y1:
                continue
            gx, gy = np.meshgrid(np.arange(x0, x1 + 1) + 0.5, np.arange(y0, y1 + 1) + 0.5)
            d = (ys[1] - ys[2]) * (xs[0] - xs[2]) + (xs[2] - xs[1]) * (ys[0] - ys[2])
            if abs(d) < 1e-12:
                continue
            l0 = ((ys[1] - ys[2]) * (gx - xs[2]) + (xs[2] - xs[1]) * (gy - ys[2])) / d
            l1 = ((ys[2] - ys[0]) * (gx - xs[2]) + (xs[0] - xs[2]) * (gy - ys[2])) / d
            l2 = 1 - l0 - l1
            inside = (l0 >= -1e-6) & (l1 >= -1e-6) & (l2 >= -1e-6)
            if not inside.any():
                continue
            zz = l0 * zs[0] + l1 * zs[1] + l2 * zs[2]
            sub = zb[y0:y1 + 1, x0:x1 + 1]
            upd = inside & (zz > sub + (0.02 if kind == "black" else -0.02))
            sub[upd] = zz[upd]
            img[y0:y1 + 1, x0:x1 + 1][upd] = c
    return img


meshes = [(black, "black"), (light, "light")]
fig, axs = plt.subplots(2, 2, figsize=(16, 13), dpi=100)
im = render(meshes, 28, -100, 1100, 700)
axs[0, 0].imshow(im); axs[0, 0].set_title("Whole ring with 4 sticks (camera 28° up)", fontsize=12)
im = render(meshes, 90, -90, 900, 900)
axs[0, 1].imshow(im); axs[0, 1].set_title("From above", fontsize=12)
# close-up of hole O1 (azimuth 15) with stick
t = math.radians(15)
c = np.array([104.5 * math.cos(t), 104.5 * math.sin(t), 4.0])
im = render(meshes, 30, 15 - 35, 900, 700, center=c, span=42)
axs[1, 0].imshow(im); axs[1, 0].set_title("Close-up: stick H10 in hole O1", fontsize=12)
# empty hole from above, very close (hole O2, azimuth 47)
t = math.radians(47)
c = np.array([104.5 * math.cos(t), 104.5 * math.sin(t), 0.0])
im = render([(black, "black")], 90, 47 - 90, 900, 700, center=c, span=30)
axs[1, 1].imshow(im); axs[1, 1].set_title("Close-up from above: empty hole O2 (outward = up)\nslot, leaf spring with pad, gaps; number engraved", fontsize=12)
for ax in axs.ravel():
    ax.set_axis_off()
plt.tight_layout()
plt.savefig(OUT, dpi=100)
print("saved")
