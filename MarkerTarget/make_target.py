#!/usr/bin/env python3
"""Parametric 3D-printable ArUco marker target for a photogrammetry turntable.

One command regenerates every output (STLs, marker layout, corner file, printable
marker sheet, preview) from the parameters below, e.g. after measuring the platter:

    python3 make_target.py --platter 197.2
    python3 make_target.py --platter 197.3      # = snug fit-ring inner diameter - clearance
    python3 make_target.py --fit-test            # only the three fit-test rings

Requires numpy, trimesh, manifold3d, matplotlib and opencv-contrib (cv2.aruco).

Coordinate frame of all marker coordinates: origin at the platter centre on the TOP
surface of the base plate, z up, x towards post/socket 0 (ID = first id), y 90 deg
counter-clockwise from x seen from above. Units mm.

Local post frame (used below): X radial (outward), Y tangential (counter-clockwise),
Z up, origin on the plate top directly below the centre of the tilted face.
"""
import argparse
import math
import os
import sys

import numpy as np

try:
    import manifold3d as mf
except ImportError:
    sys.exit("manifold3d is missing: pip install manifold3d (or put it on PYTHONPATH)")
import trimesh

EPS = 0.05  # overlap used to keep booleans clean


# ----------------------------------------------------------------------------- helpers
def affine(R, t=(0, 0, 0)):
    """3x4 matrix from a 3x3 rotation and a translation."""
    M = np.zeros((3, 4))
    M[:, :3] = R
    M[:, 3] = t
    return M


def rot_z(deg):
    a = math.radians(deg)
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


def to_trimesh(m):
    mesh = m.to_mesh64()
    return trimesh.Trimesh(np.asarray(mesh.vert_properties)[:, :3], np.asarray(mesh.tri_verts), process=True)


def text_section(s, size):
    """CrossSection of a text string, cap height ~size mm, centred on the origin."""
    from matplotlib.font_manager import FontProperties
    from matplotlib.textpath import TextPath
    path = TextPath((0, 0), s, size=size * 1.37, prop=FontProperties(family="DejaVu Sans", weight="bold"))
    polys = [p for p in path.to_polygons(closed_only=True) if len(p) >= 3]
    cs = mf.CrossSection.even_odd(polys)
    (x0, y0), (x1, y1) = np.reshape(cs.bounds(), (2, 2))
    return cs.translate((-(x0 + x1) / 2, -(y0 + y1) / 2)), (x1 - x0, y1 - y0)


def engraving(s, size, depth, frame, origin):
    """Text solid to subtract: text plane spanned by frame[:,0] (reading direction) and
    frame[:,1] (up), cut 'depth' into the surface along -frame[:,2]."""
    cs, _ = text_section(s, size)
    solid = cs.extrude(depth + EPS).translate((0, 0, -depth))
    return solid.transform(affine(frame, origin))


# ----------------------------------------------------------------------------- geometry
class Target:
    def __init__(self, a):
        self.a = a
        self.T = math.radians(a.tilt)
        self.skirt_id = a.skirt_id if a.skirt_id else a.platter + a.clearance
        self.R_in = self.skirt_id / 2
        self.R_out = self.R_in + a.wall
        self.pocket = a.marker + 2 * a.margin + a.pocket_clearance          # pocket floor side
        self.face = self.pocket + 2 * a.pocket_depth + 2 * a.rim             # tilted face side
        half = self.face / 2
        self.cx, self.sz = half * math.cos(self.T), half * math.sin(self.T)
        n = a.n_posts
        self.ids = a.ids if a.ids else list(range(a.first_id, a.first_id + n))
        if len(self.ids) != n:
            sys.exit(f"--ids lists {len(self.ids)} ids for {n} posts")
        self.heights = [a.heights[i % len(a.heights)] for i in range(n)]
        self.angles = [a.start_angle + i * 360.0 / n for i in range(n)]
        # face frame in local post coordinates: right, up-slope, normal
        T = self.T
        self.n = np.array([math.sin(T), 0, math.cos(T)])
        self.u = np.array([-math.cos(T), 0, math.sin(T)])
        self.r = np.cross(self.u, self.n)
        self.check()

    def check(self):
        a = self
        low = min(self.heights) - self.sz
        if low < 1.0:
            sys.exit(f"lowest face edge would be {low:.2f} mm above the plate; raise the lowest height "
                     f"to at least {self.sz + 1:.1f} mm (or reduce tilt/marker size)")
        if self.a.post_radius + self.cx > self.R_in - 1.0:
            sys.exit("posts reach past the platter edge; reduce --post-radius")
        chord = 2 * self.a.post_radius * math.sin(math.pi / self.a.n_posts)
        if chord < self.face + 2:
            sys.exit(f"posts overlap: {self.a.n_posts} posts of {self.face:.1f} mm on radius {self.a.post_radius}")
        if self.a.socket_depth >= self.a.plate - 0.4:
            sys.exit("socket too deep for the plate")

    # placement of post i: local post frame -> world
    def placement(self, i):
        th = self.angles[i]
        R = rot_z(th)
        t = R @ np.array([self.a.post_radius, 0, 0])
        return R, t

    # --- post (local frame) ---
    def post_local(self, i):
        a, h = self.a, self.heights[i]
        cx, sz, F = self.cx, self.sz, self.face
        prof = mf.CrossSection([[(-cx, 0), (cx, 0), (cx, h - sz), (-cx, h + sz)]])
        # extrude along w, map (u, v, w) -> (X=u, Y=F/2-w, Z=v)  (rotation about X by +90 deg)
        body = prof.extrude(F).transform(affine(np.array([[1, 0, 0], [0, 0, -1], [0, 1.0, 0]]), (0, F / 2, 0)))
        # pocket: 45-degree walls, floor 'pocket' wide, 'pocket_depth' deep
        c = np.array([0, 0, h])
        d, P = a.pocket_depth, self.pocket / 2
        pts = []
        for s, hw in ((-d, P), (EPS, P + d + EPS)):
            for sr in (-1, 1):
                for su in (-1, 1):
                    pts.append(c + s * self.n + sr * hw * self.r + su * hw * self.u)
        body = body - mf.Manifold.hull_points(np.array(pts))
        body = body + self.peg()
        # ID engraved on the +Y side face (faces up when printed), read from +Y
        # largest text (<= text_size) that fits in the side profile: 0.6 mm from the inner wall,
        # 1.2 mm above the plate, 1.5 mm below the tilted face
        size = a.text_size
        while True:
            _, (w, hgt) = text_section(str(self.ids[i]), size)
            xc, zc = -cx + 0.6 + w / 2, 1.2 + hgt / 2
            top_at = h - (xc + w / 2) * math.tan(self.T)      # face height above the text's outer end
            if zc + hgt / 2 <= top_at - 1.5 and xc + w / 2 < cx - 0.6:
                break
            size -= 0.25
            if size < 2.5:
                sys.exit(f"post ID text does not fit on post {self.ids[i]}")
        frame = np.column_stack([(-1, 0, 0), (0, 0, 1), (0, 1, 0)]).astype(float)
        body = body - engraving(str(self.ids[i]), size, a.text_depth, frame, (xc, F / 2, zc))
        return body

    def socket_profile(self, inset, bottom, top):
        """Keyed socket/peg cross-section in the local (Y, Z) plane: a square of side
        'socket' whose -Y wall slopes at 45 deg (wider at the mouth). 'inset' shrinks it
        perpendicular to every wall."""
        s, D = self.a.socket / 2, self.a.socket_depth
        k = -s - D + inset * math.sqrt(2)      # sloped wall: Y + Z = k
        right = s - inset
        return mf.CrossSection([[(k - bottom, bottom), (right, bottom), (right, top), (k - top, top)]])

    def peg(self):
        a = self.a
        c = a.peg_clearance
        tip = -(a.socket_depth - a.peg_gap)
        prof = self.socket_profile(c, tip, 1.0)
        L = a.socket - 2 * c
        # (u, v, w) -> (X = w - L/2, Y = u, Z = v)
        return prof.extrude(L).transform(affine(np.array([[0, 0, 1], [1, 0, 0], [0, 1.0, 0]]), (-L / 2, 0, 0)))

    def socket(self):
        a = self.a
        s, D, ch = a.socket / 2, a.socket_depth, a.mouth_chamfer
        prof = self.socket_profile(0, -D, EPS)
        sock = prof.extrude(a.socket + 2 * EPS).transform(
            affine(np.array([[0, 0, 1], [1, 0, 0], [0, 1.0, 0]]), (-s - EPS, 0, 0)))
        # mouth chamfer against elephant's foot (sloped side left as is: it already flares)
        ylo0, ylo1 = -s - D, -s - D + ch
        pts = []
        for z, g, ylo in ((EPS, ch + EPS, ylo0 - EPS), (-ch, 0, ylo1)):
            for x in (-s - g, s + g):
                for y in (ylo, s + g):
                    pts.append((x, y, z))
        return sock + mf.Manifold.hull_points(np.array(pts))

    # --- assemblies ---
    def post_world(self, i):
        R, t = self.placement(i)
        return self.post_local(i).transform(affine(R, t))

    def base(self):
        a = self.a
        seg = a.segments
        H = a.plate + a.skirt_depth
        disc = mf.Manifold.cylinder(H, self.R_out, self.R_out, seg).translate((0, 0, -H))
        hole = mf.Manifold.cylinder(a.skirt_depth + EPS, self.R_in, self.R_in, seg).translate((0, 0, -H - EPS))
        lead = mf.Manifold.cylinder(a.lead_in + EPS, self.R_in + a.lead_in + EPS, self.R_in, seg).translate(
            (0, 0, -H - EPS))
        cut = [hole, lead]
        th_size = a.text_size
        r_out_post = a.post_radius + self.cx
        r_text = (r_out_post + self.R_out) / 2
        outside = (r_text - th_size / 2 > r_out_post + 0.8) and (r_text + th_size / 2 < self.R_out - 0.8)
        if not outside:
            r_text = a.post_radius - self.cx - 1.0 - th_size / 2
        for i in range(a.n_posts):
            R, t = self.placement(i)
            cut.append(self.socket().transform(affine(R, t)))
            # ID on the plate top, read from outside looking at the centre (up = towards centre)
            frame = R @ np.column_stack([(0, 1, 0), (-1, 0, 0), (0, 0, 1)]).astype(float)
            org = R @ np.array([r_text, 0, 0])
            cut.append(engraving(str(self.ids[i]), th_size, a.text_depth, frame, org))
        return disc - mf.Manifold.batch_boolean(cut, mf.OpType.Add)

    # --- marker geometry (world) ---
    def marker(self, i):
        a = self.a
        R, t = self.placement(i)
        c_loc = np.array([0, 0, self.heights[i]]) - (a.pocket_depth - a.paper) * self.n
        c = R @ c_loc + t
        n, u, r = R @ self.n, R @ self.u, R @ self.r
        s = a.marker / 2
        corners = np.array([c - s * r + s * u, c + s * r + s * u, c + s * r - s * u, c - s * r - s * u])
        face_c = R @ np.array([0, 0, self.heights[i]]) + t
        return dict(id=self.ids[i], centre=c, normal=n, up=u, right=r, corners=corners, face_centre=face_c,
                    floor_centre=c - a.paper * n)


def fit_ring(a, inner_d):
    R_in = inner_d / 2
    R_out = R_in + a.wall
    fl, fw, D = a.fit_flange, a.fit_flange_width, a.skirt_depth
    seg = a.segments
    flange = mf.Manifold.cylinder(fl, R_out, R_out, seg) - mf.Manifold.cylinder(
        fl + 2 * EPS, R_in - fw, R_in - fw, seg).translate((0, 0, -EPS))
    skirt = mf.Manifold.cylinder(D + EPS, R_out, R_out, seg) - mf.Manifold.cylinder(
        D + 3 * EPS, R_in, R_in, seg).translate((0, 0, -EPS))
    lead = mf.Manifold.cylinder(a.lead_in + EPS, R_in + a.lead_in + EPS, R_in, seg).translate((0, 0, -EPS))
    ring = flange.translate((0, 0, -fl)) + (skirt - lead).translate((0, 0, -fl - D))
    label = f"{inner_d:.1f}"
    size = min(a.text_size, fw - 1.6)
    for ang in (90, 270):  # label twice, on opposite sides
        R = rot_z(ang)
        frame = R @ np.column_stack([(0, 1, 0), (-1, 0, 0), (0, 0, 1)]).astype(float)
        ring = ring - engraving(label, size, a.text_depth, frame, R @ np.array([R_in - fw / 2, 0, 0]))
    return ring


# ----------------------------------------------------------------------------- outputs
FLIP_X180 = np.array([[1, 0, 0], [0, -1, 0], [0, 0, -1.0]])   # base / rings: plate top onto the bed
LIE_ON_SIDE = np.array([[1, 0, 0], [0, 0, -1], [0, 1.0, 0]])  # posts: local -Y side onto the bed


def on_bed(m, R, xy=(0, 0)):
    m = m.transform(affine(R))
    (x0, y0, z0), (x1, y1, z1) = np.reshape(m.bounding_box(), (2, 3))
    return m.translate((xy[0] - (x0 + x1) / 2, xy[1] - (y0 + y1) / 2, -z0))


def save(m, path, report):
    tm = to_trimesh(m)
    tm.export(path)
    back = trimesh.load(path)
    ok = back.is_watertight and back.is_winding_consistent and back.volume > 0
    report.append((os.path.basename(path), back.is_watertight, back.volume, back.extents))
    if not ok:
        sys.exit(f"{path} is not a closed solid")
    return back


def write_layout(tg, markers, out):
    a = tg.a
    hdr = [
        "# ArUco marker target - marker CENTRES, generated by make_target.py",
        "# Format: id x y z  (mm). Dictionary DICT_4X4_50, black square side "
        f"{a.marker:g} mm (incl. the 1-cell black border).",
        "# Frame: origin = platter centre on the TOP surface of the base plate, z up,",
        f"#   x towards post {tg.ids[0]}, y 90 deg counter-clockwise (seen from above).",
        f"# Centre = pocket floor centre + {a.paper:g} mm paper along the face normal.",
        f"# Skirt inner diameter {tg.skirt_id:.2f} mm (platter {a.platter:g} + clearance {a.clearance:g})"
        if not a.skirt_id else f"# Skirt inner diameter {tg.skirt_id:.2f} mm (--skirt-id)",
        f"# Posts on radius {a.post_radius:g} mm, faces tilted {a.tilt:g} deg facing outward, "
        f"face-centre heights {' '.join(f'{h:g}' for h in a.heights)} mm (cycled).",
    ]
    with open(os.path.join(out, "marker_layout.txt"), "w") as f:
        f.write("\n".join(hdr) + "\n")
        for m in markers:
            x, y, z = m["centre"]
            f.write(f"{m['id']} {x:.3f} {y:.3f} {z:.3f}\n")
    hdr2 = [
        "# ArUco marker target - marker CORNERS, generated by make_target.py",
        "# Format: id x_tl y_tl z_tl x_tr y_tr z_tr x_br y_br z_br x_bl y_bl z_bl  (mm)",
        "# Corner order = OpenCV ArUco order: top-left, top-right, bottom-right, bottom-left of the",
        "#   black square as seen from the front. The marker's TOP edge lies along the HIGHER",
        "#   (inner, towards the centre) edge of the tilted face.",
        "# Same frame as marker_layout.txt: origin platter centre on the plate top, z up, mm.",
    ]
    with open(os.path.join(out, "marker_corners.txt"), "w") as f:
        f.write("\n".join(hdr2) + "\n")
        for m in markers:
            f.write(f"{m['id']} " + " ".join(f"{v:.3f}" for v in m["corners"].ravel()) + "\n")


def marker_cells(mid, dict_name):
    import cv2
    d = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, dict_name))
    img = cv2.aruco.generateImageMarker(d, mid, 6, borderBits=1)
    return img < 128  # True = black, row 0 = top


def write_pdf(tg, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    a = tg.a
    W, H = (215.9, 279.4) if a.page == "letter" else (210.0, 297.0)
    fig = plt.figure(figsize=(W / 25.4, H / 25.4))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.set_axis_off()
    cut = a.marker + 2 * a.margin
    ax.text(W / 2, H - 14, "ArUco marker target  -  DICT_4X4_50", ha="center", va="center", fontsize=13,
            weight="bold")
    ax.text(W / 2, H - 21, f"Print at 100 % / Actual size (no 'fit to page'). Black square {a.marker:g} mm, "
            f"cut on the grey lines ({cut:g} mm).", ha="center", va="center", fontsize=8.5)
    ax.text(W / 2, H - 26, "Stick each marker into the pocket of the post with the same ID, "
            "TOP edge towards the high edge of the face.", ha="center", va="center", fontsize=8.5)
    cols, pitch_x, pitch_y = 4, 46.0, 28.0
    x_start = W / 2 - (cols - 1) * pitch_x / 2
    sets = [("Set", 0), ("Spares", 1)]
    y = H - 42
    for title, k in sets:
        ax.text(14, y + 8, title, fontsize=9, weight="bold", va="center")
        for j, mid in enumerate(tg.ids):
            cxm = x_start + (j % cols) * pitch_x
            cym = y - (j // cols) * pitch_y - 12
            cells = marker_cells(mid, a.dictionary)
            x0, y0 = cxm - a.marker / 2, cym - a.marker / 2
            # one seamless bitmap per marker (adjacent vector cells can leave hairline seams)
            img = np.kron(np.where(cells, 0, 255).astype(np.uint8), np.ones((100, 100), np.uint8))
            ax.imshow(img, cmap="gray", vmin=0, vmax=255, interpolation="none",
                      extent=(x0, x0 + a.marker, y0, y0 + a.marker), zorder=2)
            ax.add_patch(Rectangle((cxm - cut / 2, cym - cut / 2), cut, cut, fill=False, edgecolor="0.6",
                                   linewidth=0.3))
            ax.text(cxm, cym + cut / 2 + 3.2, f"\u25B2 top   ID {mid}", ha="center", va="center", fontsize=7.5)
        y -= ((len(tg.ids) + cols - 1) // cols) * pitch_y + 12
    ax.set_aspect("auto")
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    # 100 mm scale bar
    yb, xb = 30, W / 2 - 50
    ax.plot([xb, xb + 100], [yb, yb], color="black", linewidth=1.0, solid_capstyle="butt")
    for k in range(11):
        ax.plot([xb + 10 * k, xb + 10 * k], [yb, yb + (3 if k % 5 == 0 else 1.8)], color="black", linewidth=0.6, solid_capstyle="butt")
    ax.text(W / 2, yb - 4.5, "100 mm scale bar - measure it; if it is not 100 mm, fix the printer scaling",
            ha="center", va="center", fontsize=7.5)
    fig.savefig(path)
    plt.close(fig)


def write_preview(tg, base_w, posts_w, markers, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    a = tg.a
    light = np.array([0.3, -0.5, 0.8])
    light /= np.linalg.norm(light)
    cmap = {h: c for h, c in zip(sorted(set(tg.heights)), [(0.95, 0.6, 0.25), (0.35, 0.65, 0.9), (0.5, 0.8, 0.45),
                                                            (0.8, 0.5, 0.8)])}
    polys, cols = [], []

    def add(tm, rgb, skip_markers=False, edge=6.0):
        # small triangles so matplotlib's per-polygon depth sort works
        v, f = trimesh.remesh.subdivide_to_size(tm.vertices, tm.faces, max_edge=edge)
        tri = v[f]
        nrm = trimesh.Trimesh(v, f, process=False).face_normals
        keep = np.ones(len(tri), bool)
        if skip_markers:  # hide pocket floors: the paper markers are drawn instead
            cen = tri.mean(axis=1)
            for m in markers:
                dz = (cen - m["floor_centre"]) @ m["normal"]
                inplane = (np.abs(dz) < 0.02) & (np.abs((cen - m["floor_centre"]) @ m["right"]) < tg.pocket / 2) & (
                    np.abs((cen - m["floor_centre"]) @ m["up"]) < tg.pocket / 2)
                keep &= ~inplane
        shade = 0.45 + 0.55 * np.clip(nrm @ light, 0, 1)
        polys.extend(tri[keep])
        cols.extend(np.clip(np.outer(shade[keep], rgb), 0, 1))

    add(base_w, np.array([0.82, 0.82, 0.8]))
    for i, p in enumerate(posts_w):
        add(p, np.array(cmap[tg.heights[i]]), skip_markers=True, edge=3.0)
    for m in markers:
        # paper as a grid of non-overlapping cells (margin + 6x6 code cells), white or black
        cells = np.pad(marker_cells(m["id"], a.dictionary), 1)
        cs = a.marker / (cells.shape[0] - 2)
        edges = np.concatenate([[-a.marker / 2 - a.margin], -a.marker / 2 + cs * np.arange(cells.shape[0] - 1),
                                [a.marker / 2 + a.margin]])
        o = m["centre"] + 0.02 * m["normal"]
        for r_ in range(cells.shape[0]):
            for c_ in range(cells.shape[1]):
                x0, x1 = edges[c_], edges[c_ + 1]
                y1, y0 = -edges[r_], -edges[r_ + 1]          # row 0 is the top (up direction)
                q = [o + x * m["right"] + y * m["up"] for x, y in ((x0, y0), (x1, y0), (x1, y1), (x0, y1))]
                polys.append(np.array(q))
                cols.append((0, 0, 0) if cells[r_, c_] else (1, 1, 1))
    cols = np.array(cols)
    fig = plt.figure(figsize=(21, 7.5), dpi=100)
    R = tg.R_out
    zr = (-a.plate - a.skirt_depth, max(tg.heights) + tg.sz + 2)
    for k, (elev, azim, title) in enumerate(((30, -60, "Upper camera view, 30\u00b0 elevation"),
                                             (10, -60, "Low camera view, 10\u00b0 elevation"),
                                             (90, -90, "Top view (x right, y up)"))):
        ax = fig.add_subplot(1, 3, k + 1, projection="3d")
        ax.add_collection3d(Poly3DCollection(polys, facecolors=cols, edgecolors=cols, linewidths=0.2))
        ax.set_xlim(-R, R)
        ax.set_ylim(-R, R)
        ax.set_zlim(*zr)
        ax.set_box_aspect((2 * R, 2 * R, zr[1] - zr[0]), zoom=1.25)
        ax.set_proj_type("ortho")
        ax.view_init(elev=elev, azim=azim)
        ax.set_axis_off()
        ax.set_title(title)
        if elev == 90:
            for m in markers:
                x, y, _ = m["centre"]
                ax.text(x * 1.3, y * 1.3, 0, f"{m['id']}\n{m['centre'][2]:.1f}", ha="center", va="center",
                        fontsize=8)
    fig.suptitle(f"Skirt ID {tg.skirt_id:.2f} mm, outer \u00d8 {2 * tg.R_out:.2f} mm; {a.n_posts} posts, "
                 f"faces tilted {a.tilt:g}\u00b0 outward; top-view labels: id / marker-centre z (mm)")
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def first_hit(tri, o, d):
    """Distance along unit ray (o, d) to the nearest triangle (Moller-Trumbore), or None."""
    v0, e1, e2 = tri[:, 0], tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]
    pv = np.cross(d, e2)
    det = np.einsum("ij,ij->i", e1, pv)
    ok = np.abs(det) > 1e-12
    inv = np.where(ok, 1.0 / np.where(ok, det, 1), 0)
    tv = o - v0
    uu = np.einsum("ij,ij->i", tv, pv) * inv
    qv = np.cross(tv, e1)
    vv = (qv @ d) * inv
    t = np.einsum("ij,ij->i", e2, qv) * inv
    good = ok & (uu >= -1e-9) & (vv >= -1e-9) & (uu + vv <= 1 + 1e-9) & (t > 0)
    return t[good].min() if good.any() else None


def verify(tg, assembled, markers):
    """Re-derive marker geometry from the assembled mesh and compare with the layout."""
    a = tg.a
    tri, nrm, area = assembled.triangles, assembled.face_normals, assembled.area_faces
    cen = tri.mean(axis=1)
    cosT = math.cos(tg.T)
    # candidate faces: tilted by the requested angle and facing outward
    radial = cen[:, :2] / np.linalg.norm(cen[:, :2], axis=1, keepdims=True).clip(1e-9)
    horiz = np.einsum("ij,ij->i", nrm[:, :2], radial)
    cand = (np.abs(nrm[:, 2] - cosT) < 1e-4) & (horiz > 0)
    worst = dict(centre=0.0, tilt=0.0, side=0.0, height=0.0)
    for m in markers:
        floor_c = m["floor_centre"]
        d_plane = (cen - floor_c) @ m["normal"]
        sel = cand & (np.abs(d_plane) < 1e-3) & (np.linalg.norm(cen - floor_c, axis=1) < tg.face)
        if not sel.any():
            raise SystemExit(f"verify: no pocket floor found for marker {m['id']}")
        floor_area = area[sel].sum()
        centroid = (cen[sel] * area[sel, None]).sum(0) / floor_area
        meas_centre = centroid + a.paper * nrm[sel].mean(0)
        side = math.sqrt(floor_area)
        tilt = math.degrees(math.acos(np.clip(nrm[sel].mean(0)[2], -1, 1)))
        # face surface plane: faces tilted the same way, offset by pocket_depth above the floor
        face_sel = cand & (np.abs(d_plane - a.pocket_depth) < 1e-3) & (np.linalg.norm(cen - floor_c, axis=1) < tg.face)
        face_pts = assembled.vertices[np.unique(assembled.faces[face_sel])]
        face_centre_z = (face_pts[:, 2].min() + face_pts[:, 2].max()) / 2
        i = tg.ids.index(m["id"])
        worst["centre"] = max(worst["centre"], np.linalg.norm(meas_centre - m["centre"]))
        worst["tilt"] = max(worst["tilt"], abs(tilt - a.tilt))
        worst["side"] = max(worst["side"], abs(side - tg.pocket))
        worst["height"] = max(worst["height"], abs(face_centre_z - tg.heights[i]))
    # ray check: shoot along -normal onto each marker centre
    rays_o = np.array([m["centre"] + 5 * m["normal"] for m in markers])
    rays_d = np.array([-m["normal"] for m in markers])
    hits = [first_hit(tri, o, d) for o, d in zip(rays_o, rays_d)]
    locs = [h for h in hits if h is not None]
    ray_err = max(abs(h - (5 + a.paper)) for h in locs)
    print(f"verify: {len(markers)} pocket floors found in the assembled mesh")
    print(f"  max |layout centre - measured pocket centre| = {worst['centre']:.4f} mm")
    print(f"  max |face tilt - {a.tilt:g} deg| = {worst['tilt']:.4f} deg")
    print(f"  max |pocket floor side - {tg.pocket:.2f}| = {worst['side']:.4f} mm")
    print(f"  max |face centre height - requested| = {worst['height']:.4f} mm")
    print(f"  ray check (5 mm above marker along normal -> floor): max error {ray_err:.4f} mm, "
          f"{len(locs)}/{len(markers)} hits")
    if worst["centre"] > 0.01 or worst["tilt"] > 0.01 or worst["height"] > 0.01 or ray_err > 0.01 \
            or len(locs) != len(markers):
        raise SystemExit("verify: FAILED")
    return worst


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = p.add_argument_group("turntable fit")
    g.add_argument("--platter", type=float, default=197.2, help="platter diameter, mm (default 197.2)")
    g.add_argument("--clearance", type=float, default=0.4, help="diametral clearance skirt-platter, mm")
    g.add_argument("--skirt-id", type=float, default=None,
                   help="skirt inner diameter directly (e.g. the fit-test ring that fitted); overrides platter+clearance")
    g.add_argument("--wall", type=float, default=2.4, help="skirt wall thickness, mm")
    g.add_argument("--skirt-depth", type=float, default=6.0, help="skirt depth below the plate, mm")
    g.add_argument("--plate", type=float, default=3.0, help="plate thickness, mm")
    g.add_argument("--lead-in", type=float, default=0.6, help="45-deg lead-in chamfer at the skirt's free edge, mm")
    g.add_argument("--segments", type=int, default=720, help="segments on the circles")
    g = p.add_argument_group("posts")
    g.add_argument("--n-posts", type=int, default=12)
    g.add_argument("--post-radius", type=float, default=82.0, help="radius of the face centres, mm")
    g.add_argument("--heights", type=float, nargs="+", default=[8, 20, 32],
                   help="face-centre heights above the plate top, cycled over the posts, mm")
    g.add_argument("--tilt", type=float, default=40.0, help="face tilt from horizontal, deg (faces outward)")
    g.add_argument("--start-angle", type=float, default=0.0, help="azimuth of the first post, deg")
    g.add_argument("--first-id", type=int, default=10)
    g.add_argument("--ids", type=int, nargs="+", default=None, help="explicit marker ids (overrides --first-id)")
    g.add_argument("--rim", type=float, default=1.0, help="rim around the pocket mouth on the face, mm")
    g.add_argument("--socket", type=float, default=8.0, help="socket square side, mm")
    g.add_argument("--socket-depth", type=float, default=2.5)
    g.add_argument("--peg-clearance", type=float, default=0.15, help="per-wall clearance peg-socket, mm")
    g.add_argument("--peg-gap", type=float, default=0.2, help="peg is this much shorter than the socket depth")
    g.add_argument("--mouth-chamfer", type=float, default=0.4, help="socket mouth chamfer (elephant's foot), mm")
    g.add_argument("--text-size", type=float, default=5.0, help="engraved ID text height, mm")
    g.add_argument("--text-depth", type=float, default=0.6)
    g = p.add_argument_group("markers")
    g.add_argument("--marker", type=float, default=12.0, help="black square side, mm")
    g.add_argument("--margin", type=float, default=2.0, help="white margin each side, mm")
    g.add_argument("--pocket-clearance", type=float, default=0.3)
    g.add_argument("--pocket-depth", type=float, default=0.6)
    g.add_argument("--paper", type=float, default=0.1, help="paper/sticker thickness, mm")
    g.add_argument("--dictionary", default="DICT_4X4_50")
    g.add_argument("--page", choices=["letter", "a4"], default="letter")
    g = p.add_argument_group("fit test")
    g.add_argument("--fit-test", action="store_true", help="only write the fit-test rings")
    g.add_argument("--fit-ids", type=float, nargs="+", default=[197.4, 197.7, 198.0],
                   help="inner diameters of the fit-test rings, mm")
    g.add_argument("--fit-flange", type=float, default=1.2, help="fit ring flange thickness, mm")
    g.add_argument("--fit-flange-width", type=float, default=6.0, help="fit ring flange width (inward), mm")
    p.add_argument("--out", default=os.path.dirname(os.path.abspath(__file__)))
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    report = []

    if a.fit_test:
        rings = [fit_ring(a, d) for d in a.fit_ids]
        placed = []
        x = 0.0
        for d, r in zip(a.fit_ids, rings):
            od = d + 2 * a.wall
            save(on_bed(r, FLIP_X180), os.path.join(a.out, f"fit_ring_{d:.1f}.stl"), report)
            placed.append(on_bed(r, FLIP_X180, (x + od / 2, 0)))
            x += od + 5
        save(mf.Manifold.batch_boolean(placed, mf.OpType.Add), os.path.join(a.out, "fit_test_rings.stl"), report)
        for name, wt, vol, ext in report:
            print(f"{name:28s} watertight={wt} volume={vol / 1000:7.2f} cm3 extents={np.round(ext, 1)}")
        print("Print flange-down (as exported). Ring inner diameters: " + ", ".join(f"{d:.1f}" for d in a.fit_ids))
        return

    tg = Target(a)
    base = tg.base()
    posts = [tg.post_world(i) for i in range(a.n_posts)]
    markers = [tg.marker(i) for i in range(a.n_posts)]

    save(on_bed(base, FLIP_X180), os.path.join(a.out, "base.stl"), report)
    plate = []
    cols = 4
    for i in range(a.n_posts):
        pl = tg.post_local(i)
        save(on_bed(pl, LIE_ON_SIDE), os.path.join(a.out, f"post_{tg.ids[i]}.stl"), report)
        plate.append(on_bed(pl, LIE_ON_SIDE, ((i % cols) * (2 * tg.cx + 8), (i // cols) * (max(a.heights) + tg.sz + 8))))
    save(mf.Manifold.batch_boolean(plate, mf.OpType.Add), os.path.join(a.out, "posts_all.stl"), report)
    assembled = save(mf.Manifold.batch_boolean([base] + posts, mf.OpType.Add),
                     os.path.join(a.out, "preview_assembled.stl"), report)

    write_layout(tg, markers, a.out)
    write_pdf(tg, os.path.join(a.out, "markers_print.pdf"))
    write_preview(tg, to_trimesh(base), [to_trimesh(p_) for p_ in posts], markers, os.path.join(a.out, "preview.png"))

    for name, wt, vol, ext in report:
        print(f"{name:24s} watertight={wt} volume={vol / 1000:7.2f} cm3 extents={np.round(ext, 1)}")
    print(f"skirt inner diameter {tg.skirt_id:.2f} mm, outer diameter {2 * tg.R_out:.2f} mm; "
          f"face {tg.face:.1f} x {tg.face:.1f} mm, post footprint {2 * tg.cx:.1f} (radial) x {tg.face:.1f} mm")
    for m in markers:
        print(f"  id {m['id']:2d}: centre ({m['centre'][0]:8.3f}, {m['centre'][1]:8.3f}, {m['centre'][2]:7.3f}) "
              f"face centre z {m['face_centre'][2]:.1f}")
    verify(tg, assembled, markers)


if __name__ == "__main__":
    main()
