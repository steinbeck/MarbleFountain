"""Turn solved paths into a flat list of round rods, the single source for simulation and Blender."""
import pickle
import sys
from dataclasses import dataclass

import numpy as np

_argv, sys.argv = sys.argv, sys.argv[:1]  # defs.py reads sys.argv[1] as working directory
import defs
import openScadGenerators as gen
import shared
sys.argv = _argv

from fountain.paths import enforce_descent  # noqa: E402


@dataclass(frozen=True)
class Rod:
    kind: str      # 'rail' or 'lift'
    track: int
    a: tuple       # start point, mm
    b: tuple       # end point, mm
    radius: float  # mm


def _segments(kind, track, pts, radius):
    for p, q in zip(pts.T[:-1], pts.T[1:]):
        if np.linalg.norm(p - q) > 1e-4:
            yield Rod(kind, track, tuple(p), tuple(q), radius)


def _record(func, *args):
    gen.ROD_LOG = []
    try:
        func(*args)
        return gen.ROD_LOG
    finally:
        gen.ROD_LOG = None


def rods_from_paths(raw_paths):
    """raw_paths: list of 3xN arrays as stored in path.pkl. Returns (paths, rods)."""
    paths = [enforce_descent(shared.subdividePath(np.asarray(p)), min_slope=0.01) for p in raw_paths]
    rods = []
    for i, path in enumerate(paths):
        angle = shared.getPathAnchorAngle(i)
        rot = shared.calculatePathRotations(path, angle)
        for pts in _record(gen.generateTrackFromPathSubdiv, path, rot):
            rods += _segments('rail', i, pts, defs.TRACK_RAD)
        c, s = np.cos(angle), np.sin(angle)
        for pts in _record(gen.generateScrewPathJoins, angle):
            x = pts[0] + defs.SCREW_RAD + defs.SCREW_PLAY
            world = np.array([c*x - s*pts[1], s*x + c*pts[1], pts[2]]) + defs.SCREW_POS[:, None]
            rods += _segments('lift', i, world, defs.TRACK_RAD)
    return paths, rods


def screw_rods():
    """The four helical rails of the screw, relative to its axis. The core is a plain cylinder."""
    helices = _record(gen.generateCenterScrewRotatingPart)[:4]
    return [r for pts in helices for r in _segments('screw', -1, pts, defs.TRACK_RAD)]


def load(path_pkl):
    with open(path_pkl, 'rb') as f:
        return rods_from_paths(pickle.load(f))
