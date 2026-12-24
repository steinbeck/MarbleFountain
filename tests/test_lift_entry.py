"""The whole way: a curved track, the steep end, the guide rails and the gate of the lift."""
import numpy as np
import pytest
from fountain import rods, simulate as sim


def approach(n=60):
    """A 14 % track that bends into the straight, steep entry of lift 0, as pathGen.py builds it."""
    angle = rods.shared.getPathAnchorAngle(0)
    u, v = np.array([np.cos(angle), np.sin(angle)]), np.array([-np.sin(angle), np.cos(angle)])
    r_end = rods.defs.SCREW_RAD + 2*rods.defs.PT_SPACING
    step, straight, radius = rods.defs.PT_SPACING, 6, 45.0
    pts = [(r_end + step*k, 0.0) for k in range(straight)]
    for k in range(1, n - straight + 1):
        a = k*step/radius
        pts.append((pts[straight-1][0] + radius*np.sin(a), radius*(1 - np.cos(a))))
    drop = np.array([4.25, 4.25, 4.25, 2.5] + [0.84]*(n - 4))
    z = np.cumsum(drop)
    xy = rods.defs.SCREW_POS[:2] + np.outer([p[0] for p in pts], u) + np.outer([p[1] for p in pts], v)
    return np.array([xy[:, 0], xy[:, 1], z])[:, ::-1]


def model(margin):
    old = rods.gen.END_RAIL_GUIDE_MARGIN
    rods.gen.END_RAIL_GUIDE_MARGIN = margin
    try:
        paths, rod_list = rods.rods_from_paths([approach()]*4)
        return rod_list, sim.with_lift_entry(paths[0])
    finally:
        rods.gen.END_RAIL_GUIDE_MARGIN = old


def test_ball_enters_the_lift_with_the_project_settings():
    rod_list, path = model(rods.defs.END_RAIL_GUIDE_MARGIN)
    for mu in sim.FRICTIONS:
        res = sim.run(sim.build(sim.near(rod_list, path), friction=mu), path)
        assert res.ok
        assert np.hypot(*(res.log[-1, 4:6] - rods.defs.SCREW_POS[:2])) < 23


def test_ball_also_enters_when_rods_are_printed_too_thick():
    rod_list, path = model(rods.defs.END_RAIL_GUIDE_MARGIN)
    assert sim.run(sim.build(sim.near(rod_list, path), thicker=0.3), path).ok


def test_old_guide_margin_jams_and_is_reported():
    rod_list, path = model(1.2)
    res = sim.run(sim.build(sim.near(rod_list, path), thicker=0.3), path)
    assert res.status == 'stuck'
    assert sim.check_track(rod_list, path)
