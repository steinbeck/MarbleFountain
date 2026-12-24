"""The whole way: a curved track, the steep end, the guide rails and the gate of the lift."""
import numpy as np
import pytest
from fountain import coupons, rods, simulate as sim


def model(margin):
    old = rods.gen.END_RAIL_GUIDE_MARGIN
    rods.gen.END_RAIL_GUIDE_MARGIN = margin
    try:
        paths, rod_list = rods.rods_from_paths([coupons.approach(60)]*4)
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


def test_ball_rolls_through_the_printed_inlet_model():
    rod_list, path = coupons.inlet_rods()
    assert any(r.kind == 'post' for r in rod_list)
    for thicker in (0.0, 0.3):
        assert sim.run(sim.build(rod_list, thicker=thicker), path).ok
