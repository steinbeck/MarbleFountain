"""Stand with the motor underneath: python -m fountain.stand OUTDIR [LENGTH OF THE MOTOR SHAFT]

The thickness of its plate sets the height of the screw, so measure the shaft from the mounting face to the tip.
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


def ring(shaft_length):
    """Lies on the collar of the motor and centres the base of the fountain, 2.5 mm above the plate."""
    height = plate_thickness(shaft_length) - 2 + 2.5
    return f'$fn=96;\ndifference() {{ cylinder(d=21.8,h={height}); translate([0,0,-1]) cylinder(d=14,h={height + 2}); }}\n'


def main(outdir, shaft_length=float(defs.SHAFT_LENGTH)):
    os.makedirs(outdir, exist_ok=True)
    for name, make in (('stand', stand), ('ring', ring)):
        base = os.path.join(outdir, name)
        with open(base + '.scad', 'w') as f:
            f.write(make(shaft_length))
        subprocess.run([os.environ.get('OPENSCAD', 'openscad'), '--backend=manifold', '--export-format', 'binstl',
                        '-o', base + '.stl', base + '.scad'], check=True, capture_output=True)
        print(base + '.stl', f'plate {plate_thickness(shaft_length):.1f} mm')


if __name__ == '__main__':
    main(sys.argv[1], *map(float, sys.argv[2:3]))
