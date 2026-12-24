"""Test the tracks again with the grown supports in place.

python modelGen.py RUNS/00001/ && python -m fountain.supports RUNS/00001
"""
import json
import os
import pickle
import sys

import numpy as np

from fountain import simulate
from fountain.rods import Rod, defs


def support_rods(columns, every=4):
    """columns: (size, Nx3 points) as written by modelGen.py. Neighbouring points are only 0.5 mm apart."""
    out = []
    for size, pts in columns:
        radius = float(np.interp(size, *defs.SUPPORT_SIZE_INTERP))
        keep = list(range(0, len(pts) - 1, every)) + [len(pts) - 1]
        out += [Rod('support', -1, tuple(pts[a]), tuple(pts[b]), radius) for a, b in zip(keep[:-1], keep[1:])]
    return out


def clearance(rods, path):
    """Smallest distance between the middle of the ball and the surface of any of the rods, mm."""
    a, b, r = (np.array([getattr(rod, k) for rod in rods]) for k in ('a', 'b', 'radius'))
    ab = b - a
    best = np.inf
    for p in path.T:
        t = np.clip(((p - a)*ab).sum(1)/np.maximum((ab*ab).sum(1), 1e-12), 0, 1)
        best = min(best, (np.linalg.norm(p - a - t[:, None]*ab, axis=1) - r).min())
    return float(best)


def main(work):
    with open(os.path.join(work, 'rods.pkl'), 'rb') as f:
        paths, rods = pickle.load(f)
    with open(os.path.join(work, 'supports.pkl'), 'rb') as f:
        supports = support_rods(pickle.load(f))
    whole = [simulate.with_lift(p) for p in paths]
    report = dict(clearance=[round(clearance(supports, p), 2) for p in whole],
                  faults=[simulate.check_track(rods + supports, p) for p in whole])
    report['passed'] = not any(report['faults'])
    with open(os.path.join(work, 'supports.json'), 'w') as f:
        json.dump(report, f, indent=1)
    print(os.path.basename(os.path.normpath(work)), json.dumps(report), flush=True)


if __name__ == '__main__':
    main(sys.argv[1])
