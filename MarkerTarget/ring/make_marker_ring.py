#!/usr/bin/env python3
"""Marker ring for the photogrammetry turntable: open-centre ring with permanent flat ArUco markers,
keyed sprung rim holes, and double-sided marker sticks (5 heights).

    python3 make_marker_ring.py                 # defaults (platter 198.0 mm, estimate)
    python3 make_marker_ring.py --platter 197.8

Requires numpy, trimesh, manifold3d, matplotlib, opencv-contrib (cv2.aruco).

World frame (all coordinates, slots.json): origin = platter centre on the ring's TOP surface, z up, mm.
The ring's top surface is z = 0; it sits on the platter top at z = -plate.
Rim hole k is at azimuth a_k; its local frame: u = radial outward, v = tangential (counter-clockwise), z up.
A stick's axis passes through the hole's (u, v) = (0, 0); seated normally (tang towards +u) its front face is on the
-v side and its back face on the +v side, T/2 off the axis. The tang is a plain rectangle, tang_offset off the axis, so a
stick also fits turned by 180 degrees: front and back are then exchanged and the stick sits 2 * tang_offset further out.

Colours: every part has a BLACK body STL and a LIGHT (light-blue) inlay STL. Load both as parts of one object
in Bambu Studio and give each its filament. Markers are INVERTED (light border and cells on black): run Find-GCP with -r.
"""
import argparse
import json
import math
import os
import sys

import numpy as np
import manifold3d as mf
import trimesh

EPS = 0.05
GROW = 0.01  # marker cells grow by this much so cells touching only at an edge or corner merge (no zero-width edges)


# ----------------------------------------------------------------------------- helpers
def affine(R, t=(0, 0, 0)):
    M = np.zeros((3, 4))
    M[:, :3] = R
    M[:, 3] = t
    return M


def rot_z(deg):
    a = math.radians(deg)
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


def box(x0, x1, y0, y1, z0, z1):
    return mf.Manifold.cube((x1 - x0, y1 - y0, z1 - z0)).translate((x0, y0, z0))


def union(parts):
    parts = [p for p in parts if p is not None]
    return mf.Manifold.batch_boolean(parts, mf.OpType.Add) if parts else None


def to_trimesh(m):
    mesh = m.to_mesh64()
    return trimesh.Trimesh(np.asarray(mesh.vert_properties)[:, :3], np.asarray(mesh.tri_verts), process=True)


def marker_cells(mid, dict_name):
    import cv2
    d = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, dict_name))
    return cv2.aruco.generateImageMarker(d, mid, 6, borderBits=1) < 128   # True = black in a NORMAL marker


def light_cells(mid, a):
    """Cells that are LIGHT in the printed marker. Inverted marker: light where a normal marker is black."""
    c = marker_cells(mid, a.dictionary)
    return c if a.inverted else ~c


def text_section(s, size):
    from matplotlib.font_manager import FontProperties
    from matplotlib.textpath import TextPath
    path = TextPath((0, 0), s, size=size * 1.37, prop=FontProperties(family="DejaVu Sans", weight="bold"))
    polys = [p for p in path.to_polygons(closed_only=True) if len(p) >= 3]
    cs = mf.CrossSection.even_odd(polys)
    (x0, y0), (x1, y1) = np.reshape(cs.bounds(), (2, 2))
    return cs.translate((-(x0 + x1) / 2, -(y0 + y1) / 2))


# ----------------------------------------------------------------------------- design
class Ring:
    def __init__(self, a):
        self.a = a
        self.R_open = a.open_radius
        self.R_rim = a.rim_radius
        # rim hole geometry in the hole's local (u, v): datum corner at (-1, -1) for a 3 x 2 tang offset +0.5 in u
        W, T, off, c = a.shaft, a.thick, a.tang_offset, a.hole_clearance
        self.u0 = off - W / 2            # inner datum wall (u)
        self.v0 = -T / 2                 # side datum wall (v)
        self.u1 = self.u0 + W + c        # outer slot wall = leaf face
        self.v1 = self.v0 + T + c
        self.leaf_in = self.u1           # leaf: u1 .. u1 + leaf_t
        self.leaf_out = self.u1 + a.hole_leaf_t
        self.gap_in = self.u1 - a.hole_gap   # relief gap on the slot side of the leaf
        self.gap_out = self.leaf_out + a.hole_gap
        self.R_out = self.R_rim + self.gap_out + a.rim_wall
        self.depth = a.plate + a.skirt_depth
        self.hole_angles = [a.first_hole_angle + k * 360.0 / a.n_holes + a.hole_jitter[k % len(a.hole_jitter)]
                            for k in range(a.n_holes)]
        self.flat_angles = [90.0 + k * 360.0 / a.n_flat for k in range(a.n_flat)]
        self.check()

    def check(self):
        a = self
        if a.R_out * 2 > 250:
            sys.exit(f"ring diameter {2 * a.R_out:.1f} mm does not fit the bed")
        if a.a.flat_radius + a.a.flat_marker / 2 + 1 > a.a.platter / 2 - 0.5:
            sys.exit("flat markers reach the platter edge")
        if a.a.flat_radius - a.a.flat_marker / 2 - 1 < a.R_open + 1:
            sys.exit("flat markers reach the open centre")

    # ------------------------------------------------------------------ ring body (black) + inlays (light)
    def body(self):
        a = self.a
        seg = a.segments
        P = a.platter
        plate = (mf.Manifold.cylinder(a.plate, self.R_out, self.R_out, seg)
                 - mf.Manifold.cylinder(a.plate + 2 * EPS, self.R_open, self.R_open, seg).translate((0, 0, -EPS))
                 ).translate((0, 0, -a.plate))
        Rc = P / 2 + a.skirt_clearance
        skirt = (mf.Manifold.cylinder(a.skirt_depth, Rc + a.skirt_wall, Rc + a.skirt_wall, seg)
                 - mf.Manifold.cylinder(a.skirt_depth + 2 * EPS, Rc, Rc, seg).translate((0, 0, -EPS))
                 ).translate((0, 0, -self.depth))
        lead = mf.Manifold.cylinder(a.lead_in + EPS, Rc + a.lead_in + EPS, Rc, seg).translate((0, 0, -self.depth - EPS))
        adds, cuts, late = [], [], []
        # --- platter-gripping leaf springs in the skirt (straight leaves, bend in the layer plane)
        aa = P / 2 + a.grip_clear
        z_top = -a.plate
        for k in range(a.n_grip):
            th = a.grip_angle0 + k * 360.0 / a.n_grip
            R = rot_z(th)
            L, t, g = a.grip_len, a.grip_t, a.grip_gap
            # the leaf runs the full height (skirt + plate) and is freed by through-slots on both sides, so it
            # stands on the bed from the first layer (ring prints top face down): nothing is printed in mid-air
            adds.append(box(aa, aa + t + g + a.grip_back, -L / 2 - 2.5, L / 2 + 2.5, -self.depth, z_top + EPS).transform(affine(R)))
            cuts.append(box(aa + t, aa + t + g, -L / 2, L / 2, -self.depth - EPS, 1).transform(affine(R)))      # gap behind (= hard stop)
            cuts.append(box(aa - a.grip_relief, aa, -L / 2, L / 2, z_top - EPS, 1).transform(affine(R)))        # relief slot through the plate
            cuts.append(box(aa - 3, aa, -L / 2, L / 2, -self.depth - EPS, z_top).transform(affine(R)))          # nothing inside the leaf face
            h = a.grip_clear + a.grip_interference
            pts = []
            for z, hh in ((z_top - a.grip_top_gap, h), (-self.depth + 1.0, h), (-self.depth, 0.0)):
                for y, xx in ((-2.5, aa + EPS), (2.5, aa + EPS), (-1.5, aa - hh), (1.5, aa - hh)):
                    pts.append((xx if hh > 0 else aa, y, z))
            late.append(mf.Manifold.hull_points(np.array(pts)).transform(affine(R)))
        # --- rim holes with leaf spring + 45-degree pad
        for k, th in enumerate(self.hole_angles):
            R = rot_z(th)
            t = R @ np.array([self.R_rim, 0, 0])
            M = affine(R, t)
            half = a.hole_leaf_len / 2
            adds.append(box(-(self.R_rim - Rc - a.skirt_wall / 2), self.R_out - self.R_rim, -half - 2.5, half + 2.5,
                            -self.depth, -a.plate + EPS).transform(M))
            cuts.append(box(self.u0, self.u1, self.v0, self.v1, -self.depth - 1, 1).transform(M))          # slot (through)
            cuts.append(box(self.gap_in, self.leaf_in, -half, half, -self.depth - 1, 1).transform(M))     # relief gap
            cuts.append(box(self.leaf_out, self.gap_out, -half, half, -self.depth - 1, 1).transform(M))   # gap behind leaf
            late.append(self.hole_pad().transform(M))
            # hole number engraved in the top face, on the inner side of the hole
            lbl = text_section(f"{k + 1}", a.label_size).extrude(a.label_depth + EPS).translate((0, 0, -a.label_depth))
            frame = R @ np.column_stack([(0, 1, 0), (-1, 0, 0), (0, 0, 1)]).astype(float)   # read from outside
            cuts.append(lbl.transform(affine(frame, R @ np.array([self.R_rim + self.u0 - 1.0 - a.label_size / 2 - 0.6, 0, 0]))))
        body = plate + skirt - lead
        body = body + union(adds)
        body = body - union(cuts)
        body = body + union(late)
        # flat-marker pockets (filled by the light inlay)
        inl = self.flat_inlays()
        body = body - inl
        return body, inl

    def hole_pad(self):
        """Triangular pad on the leaf's slot face; its 45-degree face presses the tang's (+u, +v) corner into the
        datum corner (-u, -v). Lead-in at the top."""
        a = self.a
        i = a.hole_interference
        cu, cv = self.u0 + a.shaft, self.v0 + a.thick            # tang corner when seated
        k = cu + cv - i * math.sqrt(2)                             # pad face: u + v = k
        lo = -self.depth
        ul = self.leaf_in + EPS          # pad root, just inside the leaf
        vt = self.v1 - 0.06              # pad top edge stays below the slot's +v wall
        if k - vt < self.gap_in + 0.1:
            sys.exit("hole pad would touch the rim wall: increase --hole-gap")

        def tri(kk):
            return [(ul, kk - ul), (kk - vt, vt), (ul, vt)]
        pts = [(u, v, lo) for u, v in tri(k)] + [(u, v, -0.8) for u, v in tri(k)] + [(u, v, 0) for u, v in tri(k + 0.4)]
        return mf.Manifold.hull_points(np.array(pts))

    def flat_inlays(self):
        a = self.a
        parts = []
        s = a.flat_marker / 6
        for k, th in enumerate(self.flat_angles):
            cells = light_cells(a.flat_ids[k], a)
            R = rot_z(th)
            c = R @ np.array([a.flat_radius, 0, 0])
            up, right = R @ np.array([1.0, 0, 0]), R @ np.array([0, -1.0, 0])   # marker 'up' = radially outward
            for r_ in range(6):
                for q in range(6):
                    if cells[r_, q]:
                        o = c + (-a.flat_marker / 2 + q * s) * right + (a.flat_marker / 2 - (r_ + 1) * s) * up
                        cube = box(-GROW, s + GROW, -GROW, s + GROW, -a.inlay, 0)
                        Mx = np.column_stack([right, up, (0, 0, 1)])
                        parts.append(cube.transform(affine(Mx, o)))
        return union(parts)

    # ------------------------------------------------------------------ sticks
    def stick_profile(self, H):
        a = self.a
        W, hd, off = a.shaft, a.head, a.tang_offset
        h0 = H - hd / 2
        tl, tr = off - W / 2, off + W / 2
        ch = 0.5
        cw, chh = a.collar_w, a.collar_h
        return [(tl + ch, -a.tang_len), (tr - ch, -a.tang_len), (tr, -a.tang_len + ch), (tr, 0), (cw / 2, 0), (cw / 2, chh),
                (W / 2, chh + (cw - W) / 2), (W / 2, h0), (hd / 2, h0), (hd / 2, H + hd / 2), (-hd / 2, H + hd / 2),
                (-hd / 2, h0), (-W / 2, h0), (-W / 2, chh + (cw - W) / 2), (-cw / 2, chh), (-cw / 2, 0), (tl, 0),
                (tl, -a.tang_len + ch)]

    def stick(self, k):
        """Stick k in its LOCAL frame: X = width (radial u when installed), Y = height (z), Z = thickness (v).
        Front face at Z = +T/2 carries front_id; back face at Z = -T/2 carries back_id (mirrored so it reads from behind)."""
        a = self.a
        H = a.heights[k]
        T = a.thick
        prof = mf.CrossSection([self.stick_profile(H)])
        body = prof.extrude(T).translate((0, 0, -T / 2))
        s = a.stick_marker / 6
        parts = []
        for face, mid in ((+1, a.front_ids[k]), (-1, a.back_ids[k])):
            cells = light_cells(mid, a)
            for r_ in range(6):
                for q in range(6):
                    if cells[r_, q]:
                        x0 = -a.stick_marker / 2 + q * s
                        if face < 0:
                            x0 = -x0 - s       # mirror so the back marker reads correctly from behind
                        y0 = H + a.stick_marker / 2 - (r_ + 1) * s
                        z0, z1 = (T / 2 - a.inlay, T / 2) if face > 0 else (-T / 2, -T / 2 + a.inlay)
                        parts.append(box(x0 - GROW, x0 + s + GROW, y0 - GROW, y0 + s + GROW, z0, z1))
        inl = union(parts)
        return body - inl, inl

    @staticmethod
    def stick_to_world(m, R, t):
        """local (X width, Y height, Z thickness) -> world (u, v, z) of a hole: X->u, Y->z, Z->-v
        (a rotation; with Z->+v the matrix has determinant -1 and mirrors the stick)"""
        L2H = np.array([[1, 0, 0], [0, 0, -1.0], [0, 1.0, 0]])
        return m.transform(affine(R @ L2H, t))


# ----------------------------------------------------------------------------- outputs
FLIP = np.array([[1, 0, 0], [0, -1, 0], [0, 0, -1.0]])            # ring: top face onto the bed
LIE = np.eye(3)                                                   # stick local frame already lies flat: back face (-Z) on the bed


def place(m, R, offset):
    return m.transform(affine(R)).translate(offset)


def bed_offset(m, R, xy=(0, 0)):
    mm = m.transform(affine(R))
    (x0, y0, z0), (x1, y1, z1) = np.reshape(mm.bounding_box(), (2, 3))
    return (xy[0] - (x0 + x1) / 2, xy[1] - (y0 + y1) / 2, -z0)


def save(m, path, report):
    tm = to_trimesh(m)
    tm.export(path)
    back = trimesh.load(path)
    ok = back.is_watertight and back.volume > 0
    report.append((os.path.basename(path), back.is_watertight, back.volume, back.extents))
    if not ok:
        sys.exit(f"{path} is not a closed solid")
    return back


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = p.add_argument_group("platter fit")
    g.add_argument("--platter", type=float, default=198.0, help="platter diameter (estimate until fit-tested)")
    g.add_argument("--plate", type=float, default=3.0)
    g.add_argument("--skirt-depth", type=float, default=6.0)
    g.add_argument("--skirt-wall", type=float, default=2.4)
    g.add_argument("--skirt-clearance", type=float, default=1.0, help="radial clearance of the plain skirt")
    g.add_argument("--lead-in", type=float, default=0.6)
    g.add_argument("--n-grip", type=int, default=6, help="platter-gripping leaf springs")
    g.add_argument("--grip-angle0", type=float, default=0.0)
    g.add_argument("--grip-len", type=float, default=36.0)
    g.add_argument("--grip-t", type=float, default=1.2)
    g.add_argument("--grip-gap", type=float, default=0.8)
    g.add_argument("--grip-back", type=float, default=1.6)
    g.add_argument("--grip-clear", type=float, default=0.3)
    g.add_argument("--grip-interference", type=float, default=0.25)
    g.add_argument("--grip-top-gap", type=float, default=1.0, help="bump starts this far below the platter top")
    g.add_argument("--grip-relief", type=float, default=0.6, help="through-slot between the leaf and the plate")
    g = p.add_argument_group("ring")
    g.add_argument("--open-radius", type=float, default=68.0)
    g.add_argument("--n-flat", type=int, default=16)
    g.add_argument("--flat-radius", type=float, default=90.0)
    g.add_argument("--flat-marker", type=float, default=12.0)
    g.add_argument("--flat-ids", type=int, nargs="+", default=list(range(16)))
    g.add_argument("--segments", type=int, default=720)
    g = p.add_argument_group("rim holes")
    g.add_argument("--n-holes", type=int, default=12)
    g.add_argument("--rim-radius", type=float, default=104.5, help="radius of the stick axes")
    g.add_argument("--first-hole-angle", type=float, default=15.0)
    g.add_argument("--hole-jitter", type=float, nargs="+", default=[0, 2, -1, 1, -2, 0, 2, -2, 1, -1, 2, 0])
    g.add_argument("--hole-clearance", type=float, default=0.15)
    g.add_argument("--hole-leaf-t", type=float, default=0.8)
    g.add_argument("--hole-leaf-len", type=float, default=20.0)
    g.add_argument("--hole-gap", type=float, default=0.6)
    g.add_argument("--hole-interference", type=float, default=0.15, help="pad overlap on the tang corner (normal to the pad)")
    g.add_argument("--rim-wall", type=float, default=1.6)
    g.add_argument("--label-size", type=float, default=3.0)
    g.add_argument("--label-depth", type=float, default=0.4)
    g = p.add_argument_group("sticks")
    g.add_argument("--heights", type=float, nargs="+", default=[10, 20, 30, 40, 50], help="marker-centre heights above the ring top")
    g.add_argument("--front-ids", type=int, nargs="+", default=[20, 21, 22, 23, 24])
    g.add_argument("--back-offset", type=int, default=30)
    g.add_argument("--thick", type=float, default=2.0)
    g.add_argument("--shaft", type=float, default=3.0)
    g.add_argument("--head", type=float, default=10.0)
    g.add_argument("--stick-marker", type=float, default=8.0)
    g.add_argument("--tang-len", type=float, default=8.5)
    g.add_argument("--tang-offset", type=float, default=0.5)
    g.add_argument("--collar-w", type=float, default=6.0)
    g.add_argument("--collar-h", type=float, default=1.5)
    g = p.add_argument_group("markers")
    g.add_argument("--dictionary", default="DICT_4X4_100")
    g.add_argument("--inverted", action=argparse.BooleanOptionalAction, default=True)
    g.add_argument("--inlay", type=float, default=0.4, help="inlay depth (2 layers at 0.2)")
    g = p.add_argument_group("preview")
    g.add_argument("--demo-holes", type=int, nargs="+", default=[1, 5, 9, 12], help="holes that get a stick in the assembled preview")
    p.add_argument("--out", default=os.path.dirname(os.path.abspath(__file__)))
    a = p.parse_args()
    a.back_ids = [i + a.back_offset for i in a.front_ids]
    if len(a.front_ids) != len(a.heights):
        sys.exit("--front-ids and --heights must have the same length")
    os.makedirs(a.out, exist_ok=True)
    rg = Ring(a)
    report = []

    body, inl = rg.body()
    # ring, in print orientation (top face on the bed); body and inlay share one transform
    off = bed_offset(body, FLIP)
    save(place(body, FLIP, off), os.path.join(a.out, "ring_black.stl"), report)
    save(place(inl, FLIP, off), os.path.join(a.out, "ring_light.stl"), report)

    # sticks: all on one plate, lying flat (back face on the bed); 16 mm pitch
    sticks = [rg.stick(k) for k in range(len(a.heights))]
    sb, si = [], []
    for k, (b, i) in enumerate(sticks):
        offk = bed_offset(b, LIE, (k * 16.0, 0))
        sb.append(place(b, LIE, offk))
        si.append(place(i, LIE, offk))
        save(place(b, LIE, offk), os.path.join(a.out, f"stick_H{a.heights[k]:g}_black.stl"), report)
        save(place(i, LIE, offk), os.path.join(a.out, f"stick_H{a.heights[k]:g}_light.stl"), report)
    save(union(sb), os.path.join(a.out, "sticks_black.stl"), report)
    save(union(si), os.path.join(a.out, "sticks_light.stl"), report)

    # assembled preview (world frame): ring + sticks in the demo holes
    asm_b, asm_i = [body], [inl]
    holes = []
    for k, th in enumerate(rg.hole_angles):
        R = rot_z(th)
        axis = R @ np.array([a.rim_radius, 0, 0])
        holes.append(dict(id=f"O{k + 1}", azimuth_deg=th, axis_xy=[round(axis[0], 4), round(axis[1], 4)],
                          u=[round(x, 6) for x in (R @ np.array([1.0, 0, 0]))[:2]],
                          v=[round(x, 6) for x in (R @ np.array([0, 1.0, 0]))[:2]]))
    for j, hole_no in enumerate(a.demo_holes):
        k = j % len(sticks)
        th = rg.hole_angles[hole_no - 1]
        R = rot_z(th)
        t = R @ np.array([a.rim_radius, 0, 0])
        asm_b.append(Ring.stick_to_world(sticks[k][0], R, t))
        asm_i.append(Ring.stick_to_world(sticks[k][1], R, t))
    save(union(asm_b), os.path.join(a.out, "preview_assembled_black.stl"), report)
    save(union(asm_i), os.path.join(a.out, "preview_assembled_light.stl"), report)

    # slots.json: everything the GCP / live-feed tools need
    flats = []
    for k, th in enumerate(rg.flat_angles):
        c = rot_z(th) @ np.array([a.flat_radius, 0, 0])
        flats.append(dict(id=a.flat_ids[k], centre=[round(c[0], 4), round(c[1], 4), 0.0], normal=[0, 0, 1]))
    data = dict(
        frame="origin = platter centre on the ring top surface; z up; mm",
        dictionary=a.dictionary, inverted=a.inverted, platter_diameter=a.platter,
        flat_markers=flats, flat_marker_size=a.flat_marker,
        rim_holes=holes,
        sticks=[dict(front_id=a.front_ids[k], back_id=a.back_ids[k], height=a.heights[k]) for k in range(len(a.heights))],
        stick_marker_size=a.stick_marker, stick_thickness=a.thick, tang_offset=a.tang_offset,
        stick_marker_centre="seated normally: axis_xy + height * z + (-thickness/2 * v for the front id, +thickness/2 * v for "
                            "the back id); turned by 180 degrees: signs exchanged and 2 * tang_offset * u added",
    )
    with open(os.path.join(a.out, "slots.json"), "w") as f:
        json.dump(data, f, indent=1)

    for name, wt, vol, ext in report:
        print(f"{name:34s} watertight={wt} volume={vol / 1000:7.2f} cm3 extents={np.round(ext, 1)}")
    print(f"ring: open centre {2 * rg.R_open:.0f} mm, outer {2 * rg.R_out:.1f} mm, depth {rg.depth:.1f} mm; "
          f"skirt ID {a.platter + 2 * a.skirt_clearance:.1f} mm, grip bumps at {a.platter - 2 * a.grip_interference:.2f} mm")
    print("hole azimuths:", ", ".join(f"O{k + 1} {t:g}" for k, t in enumerate(rg.hole_angles)))
    # hole leaf strain (fixed-fixed beam, deflection = interference * sqrt 2)
    d = a.hole_interference * math.sqrt(2)
    print(f"hole leaf: deflection {d:.2f} mm, strain {100 * 12 * d * a.hole_leaf_t / a.hole_leaf_len ** 2:.2f} %")


if __name__ == "__main__":
    main()
