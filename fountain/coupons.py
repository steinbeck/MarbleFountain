"""Test prints for the H2S: python -m fountain.coupons OUTDIR"""
import os
import subprocess
import sys

import numpy as np

from fountain import rods, simulate

BALL = 5.98
ROD = 1.0                                    # radius of rails and guides
GATE_PLAY = (0.4, 0.55, 0.7, 0.85, 1.0)      # mm per side, marked with 1 to 5 bars
SHAFT_PLAY = (0.1, 0.2, 0.3, 0.4, 0.5)
CORE = rods.defs.SCREW_RAD - rods.defs.MARBLE_RAD                          # screw core radius
GUIDE_OFFSET = np.sqrt((rods.defs.MARBLE_RAD + ROD)**2 - (2*ROD)**2)       # half distance between the guide rods
FLOOR = -12.0                                # underside of the inlet model


def rod(a, b, r):
    ball = lambda p: f'translate([{p[0]:.4f},{p[1]:.4f},{p[2]:.4f}]) sphere(r={r});'
    return f'hull(){{{ball(a)}{ball(b)}}}\n'


def chain(points, r):
    return ''.join(rod(a, b, r) for a, b in zip(points[:-1], points[1:]))


def box(x, y, z, w, d, h):
    return f'translate([{x},{y},{z}]) cube([{w},{d},{h}]);\n'


def gates():
    out, t = '$fn=32;\n' + box(-8, -8, -3, 84, 40, 3), np.linspace(0, np.pi, 13)
    for k, play in enumerate(GATE_PLAY):
        x, r = 16*k, BALL/2 + play + ROD
        arch = [[x - r*np.cos(a), 0, 8 + r*np.sin(a)] for a in t]
        cup = [[x - r*np.cos(a), 20, 8 - r*np.sin(a)] for a in t]
        out += chain([[x-r, 0, -1], *arch, [x+r, 0, -1]], ROD)
        out += chain([[x-r, 20, 18], *cup, [x+r, 20, 18]], ROD)
        out += rod([x, 20, 8-r], [x, 20, -1], ROD)          # without it the arc would start in mid-air
        out += rod([x-r, 20, 8], [x-r-1.2, 20, -1], ROD) + rod([x+r, 20, 8], [x+r+1.2, 20, -1], ROD)
        out += ''.join(box(x - 4 + 2*q, 27, 0, 1, 2, 0.8) for q in range(k+1))
    return out


def guide_radius(play):
    """Distance of the guide rods from the screw axis, in the direction of the ball."""
    return CORE + BALL/2 + play + np.sqrt((BALL/2 + ROD + play)**2 - GUIDE_OFFSET**2)


def shaft():
    out = f'$fn=96;\ntranslate([0,0,-3]) cylinder(r=30,h=3);\ncylinder(r={CORE},h=25);\n'
    for k, play in enumerate(SHAFT_PLAY):
        a, d = 2*np.pi*k/5, guide_radius(play)
        for s in (-1, 1):
            x = d*np.cos(a) - s*GUIDE_OFFSET*np.sin(a)
            y = d*np.sin(a) + s*GUIDE_OFFSET*np.cos(a)
            back = 1 + 5/np.hypot(x, y)         # a rib on the outside keeps the slim guide from bending
            out += f'hull() {{ {rod([x, y, -1], [x, y, 25], ROD)}{rod([x*back, y*back, -1], [x*back, y*back, 25], ROD)}}}\n'
        out += ''.join(f'rotate([0,0,{np.degrees(a)}]) ' + box(27.5, -4 + 2*q, 0, 1.5, 1, 0.8) for q in range(k+1))
    return out


def bars():
    """Upright rods and sloped rails, low and high above the bed, to measure the printed thickness."""
    out, drop = '$fn=32;\n' + box(-5, -10, -3, 95, 60, 3), 0.035
    for k, d in enumerate((2.0, 2.4, 2.8, 3.2)):
        out += rod([8*k, 0, -1], [8*k, 0, 40], d/2)
    for j, (z, d) in enumerate(((5, 2.0), (5, 2.6), (32, 2.0), (32, 2.6))):
        y = 12 + 9*j
        out += rod([0, y, z], [80, y, z - 80*drop], d/2)
        out += ''.join(rod([x, y, -1], [x, y, z - x*drop], d/2) for x in range(0, 81, 20))
    return out


def approach(points=34, radius=45.0):
    """A 14 % curve that bends into the straight, steep entry of lift 0, as pathGen.py builds it."""
    angle, straight = rods.shared.getPathAnchorAngle(0), 6
    u, v = np.array([np.cos(angle), np.sin(angle)]), np.array([-np.sin(angle), np.cos(angle)])
    r_end, step = rods.defs.SCREW_RAD + 2*rods.defs.PT_SPACING, rods.defs.PT_SPACING
    flat = [(r_end + step*k, 0.0) for k in range(straight)]
    for k in range(1, points - straight + 1):
        a = k*step/radius
        flat.append((flat[straight-1][0] + radius*np.sin(a), radius*(1 - np.cos(a))))
    flat, steep = np.array(flat), rods.defs.INITIAL_POINT_MULT_SLOPE
    z = np.cumsum([steep, steep, steep, 0.6*steep] + [0.14*step]*(points - 4))
    xy = rods.defs.SCREW_POS[:2] + np.outer(flat[:, 0], u) + np.outer(flat[:, 1], v)
    return np.array([xy[:, 0], xy[:, 1], z])[:, ::-1]


def posts(rod_list, path, wide=8, narrow=4):
    """Vertical supports under the rails: wide apart on the first half of the free track, then half that distance."""
    out, rails = [], [r for r in rod_list if r.kind == 'rail']
    guided = path.shape[1] - simulate.GUIDED_POINTS
    for n, r in enumerate(rails):
        point = int(np.linalg.norm(path.T - np.array(r.a), axis=1).argmin())
        if point % (wide if point < guided//2 else narrow):
            continue
        below = path[:, path[2] < r.a[2] + 1]
        if below.size and np.hypot(below[0] - r.a[0], below[1] - r.a[1]).min() < BALL/2 + ROD + 0.4:
            continue            # the post would stand in the way of the ball
        out.append(rods.Rod('post', 0, r.a, (r.a[0], r.a[1], FLOOR), ROD))
    return out


def inlet_rods(top=25.0):
    """Rods of the inlet model and the path of the ball: curve, guide rails and gate of one lift."""
    paths, rod_list = rods.rods_from_paths([approach()]*4)
    path, out = simulate.with_lift_entry(paths[0]), []
    for r in (r for r in rod_list if r.track == 0):
        a, b = np.array(r.a), np.array(r.b)
        if r.kind == 'lift':    # cut the lift off above the gate and leave out the braces to its neighbours
            angle = rods.shared.getPathAnchorAngle(0)
            aside = [abs((q[1] - rods.defs.SCREW_POS[1])*np.cos(angle) - (q[0] - rods.defs.SCREW_POS[0])*np.sin(angle))
                     for q in (a, b)]
            if max(aside) > 9:
                continue
            if min(a[2], b[2]) >= top:
                continue
            if a[2] > top:
                a = b + (a - b)*(top - b[2])/(a[2] - b[2])
            if b[2] > top:
                b = a + (b - a)*(top - a[2])/(b[2] - a[2])
        out.append(rods.Rod(r.kind, 0, tuple(a), tuple(b), r.radius))
    return out + posts(out, path[:, :paths[0].shape[1]]), path


def inlet():
    rod_list, _ = inlet_rods()
    ends = np.array([r.a for r in rod_list] + [r.b for r in rod_list])
    (x0, y0), (x1, y1) = ends[:, :2].min(0) - 4, ends[:, :2].max(0) + 4
    return ('$fn=24;\n' + box(x0, y0, FLOOR - 2, x1 - x0, y1 - y0, 3)
            + ''.join(rod(r.a, r.b, r.radius) for r in rod_list))


def main(outdir):
    os.makedirs(outdir, exist_ok=True)
    for name, make in (('gates', gates), ('shaft', shaft), ('bars', bars), ('inlet', inlet)):
        base = os.path.join(outdir, name)
        with open(base + '.scad', 'w') as f:
            f.write(make())
        subprocess.run([os.environ.get('OPENSCAD', 'openscad'), '--backend=manifold', '--export-format', 'binstl',
                        '-o', base + '.stl', base + '.scad'], check=True, capture_output=True)
        print(base + '.stl')


if __name__ == '__main__':
    main(sys.argv[1])
