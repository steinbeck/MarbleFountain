"""Stand with the motor underneath: python -m fountain.stand OUTDIR [LENGTH OF THE MOTOR SHAFT]

The thickness of its plate sets the height of the screw. Made for the shortest shaft (23 mm), it fits longer ones with
spacers between motor and plate: shaft length minus 23 mm, measured from the mounting face to the tip.
Printed upside down, without supports. Needs four countersunk M3 x 8 screws.
"""
import os
import subprocess
import sys

from fountain.rods import defs

SIZE = 92.0         # edge of the plate
LEG = 11.0
BODY = 39.0         # length of the motor
AIR = 9.0           # below the motor
BOSS = 22.0         # round collar of the motor, 2 mm high
HOLES = 31.0        # distance of the M3 threads


def plate_thickness(shaft_length):
    """The screw has to sit at the same height whatever the length of the shaft."""
    return defs.STAND_PLATE + shaft_length - defs.SHAFT_LENGTH


def stand(shaft_length):
    t = plate_thickness(shaft_length)
    if not 3.9 <= t <= 6.1:
        raise ValueError(f'a shaft of {shaft_length} mm needs a plate of {t} mm, M3 x 8 screws fit 4 to 6 mm')
    corner = SIZE/2 - LEG/2
    legs = ''.join(f'translate([{x*corner - LEG/2},{y*corner - LEG/2},0]) cube([{LEG},{LEG},{t + BODY + AIR}]);\n'
                   for x in (-1, 1) for y in (-1, 1))
    screws = ''.join(f'translate([{x*HOLES/2},{y*HOLES/2},-1]) cylinder(d=3.4,h={t + 2});\n'
                     f'translate([{x*HOLES/2},{y*HOLES/2},-0.01]) cylinder(d1=6.6,d2=3.4,h=1.7);\n'
                     for x in (-1, 1) for y in (-1, 1))
    return (f'$fn=96;\ndifference() {{\nunion() {{\ntranslate([{-SIZE/2},{-SIZE/2},0]) cube([{SIZE},{SIZE},{t}]);\n{legs}}}\n'
            f'translate([0,0,-1]) cylinder(d={BOSS + 0.4},h={t + 2});\n{screws}}}\n')


RING = defs.STAND_PLATE + 0.5        # height; reaches 1.5 to 3.5 mm into the base, depending on the spacers
SPACERS = (0.5, 0.5, 1.0)


def ring():
    """Lies on the collar of the motor and centres the base of the fountain."""
    return f'$fn=96;\ndifference() {{ cylinder(d=21.8,h={RING}); translate([0,0,-1]) cylinder(d=14,h={RING + 2}); }}\n'


def spacer(thickness):
    holes = ''.join(f'translate([{x*HOLES/2},{y*HOLES/2},-1]) cylinder(d=3.6,h={thickness + 2});\n' for x in (-1, 1) for y in (-1, 1))
    return (f'$fn=96;\ndifference() {{ translate([-21,-21,0]) cube([42,42,{thickness}]);\n'
            f'translate([0,0,-1]) cylinder(d={BOSS + 0.4},h={thickness + 2});\n{holes}}}\n')


def main(outdir, shaft_length=23.0):
    os.makedirs(outdir, exist_ok=True)
    parts = {'stand': stand(shaft_length), 'ring': ring()}
    parts.update({f'spacer_{n}_{s:.1f}mm': spacer(s) for n, s in enumerate(SPACERS, 1)})
    for name, text in parts.items():
        base = os.path.join(outdir, name)
        with open(base + '.scad', 'w') as f:
            f.write(text)
        subprocess.run([os.environ.get('OPENSCAD', 'openscad'), '--backend=manifold', '--export-format', 'binstl',
                        '-o', base + '.stl', base + '.scad'], check=True, capture_output=True)
        print(base + '.stl')


if __name__ == '__main__':
    main(sys.argv[1], *map(float, sys.argv[2:3]))
