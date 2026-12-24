"""Test prints for the H2S: python -m fountain.coupons OUTDIR"""
import os
import subprocess
import sys

import numpy as np

BALL = 5.98
ROD = 1.0                                    # radius of rails and guides
GATE_PLAY = (0.4, 0.55, 0.7, 0.85, 1.0)      # mm per side, marked with 1 to 5 bars
SHAFT_PLAY = (0.1, 0.2, 0.3, 0.4, 0.5)
CORE = 14.85                                 # screw core radius
GUIDE_OFFSET = 3.636                         # half distance between the two guide rods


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
        out += rod([x-r, 20, 8], [x-r-1.2, 20, -1], ROD) + rod([x+r, 20, 8], [x+r+1.2, 20, -1], ROD)
        out += ''.join(box(x - 4 + 2*q, 27, 0, 1, 2, 0.8) for q in range(k+1))
    return out


def guide_radius(play):
    """Distance of the guide rods from the screw axis, in the direction of the ball."""
    return CORE + BALL/2 + play + np.sqrt((BALL/2 + ROD + play)**2 - GUIDE_OFFSET**2)


def shaft():
    out = f'$fn=96;\ntranslate([0,0,-3]) cylinder(r=26,h=3);\ncylinder(r={CORE},h=25);\n'
    for k, play in enumerate(SHAFT_PLAY):
        a, d = 2*np.pi*k/5, guide_radius(play)
        for s in (-1, 1):
            x = d*np.cos(a) - s*GUIDE_OFFSET*np.sin(a)
            y = d*np.sin(a) + s*GUIDE_OFFSET*np.cos(a)
            out += rod([x, y, -1], [x, y, 25], ROD)
        out += ''.join(f'rotate([0,0,{np.degrees(a)}]) ' + box(23.5, -4 + 2*q, 0, 1.5, 1, 0.8) for q in range(k+1))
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


def main(outdir):
    os.makedirs(outdir, exist_ok=True)
    for name, make in (('gates', gates), ('shaft', shaft), ('bars', bars)):
        base = os.path.join(outdir, name)
        with open(base + '.scad', 'w') as f:
            f.write(make())
        subprocess.run([os.environ.get('OPENSCAD', 'openscad'), '--backend=manifold', '--export-format', 'binstl',
                        '-o', base + '.stl', base + '.scad'], check=True, capture_output=True)
        print(base + '.stl')


if __name__ == '__main__':
    main(sys.argv[1])
