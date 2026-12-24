"""The whole way: a curved track, the steep end, the guide rails and the gate of the lift."""
import numpy as np
import pytest
from fountain import coupons, rods, simulate as sim


def model(**settings):
    """Inlet with other values for constants of the generator, for example END_RAIL_GUIDE_MARGIN=1.2."""
    old = {k: getattr(rods.defs, k) for k in settings}
    try:
        for module in (rods.defs, rods.gen):
            for k, v in settings.items():
                setattr(module, k, v)
        paths, rod_list = rods.rods_from_paths([coupons.approach(60)]*4)
        return rod_list, sim.with_entry(paths[0])
    finally:
        for module in (rods.defs, rods.gen):
            for k, v in old.items():
                setattr(module, k, v)


def test_ball_enters_the_lift_with_the_project_settings():
    rod_list, path = model()
    for mu in sim.FRICTIONS:
        res = sim.run(sim.build(sim.near(rod_list, path), friction=mu), path)
        assert res.ok
        assert np.hypot(*(res.log[-1, 4:6] - rods.defs.SCREW_POS[:2])) < 23


def test_ball_also_enters_when_rods_are_printed_too_thick():
    rod_list, path = model()
    assert sim.run(sim.build(sim.near(rod_list, path), thicker=0.3), path).ok


def test_ball_cannot_escape_between_the_guide_rails():
    d, ball = rods.defs, 2*sim.BALL_RADIUS
    reach = d.MARBLE_RAD + d.TRACK_RAD
    guide = (reach + d.END_RAIL_GUIDE_MARGIN)*np.array([np.cos(d.END_RAIL_GUIDE_CONTACT_ANGLE), -np.sin(d.END_RAIL_GUIDE_CONTACT_ANGLE)])
    running = reach*np.array([np.cos(d.TRACK_CONTACT_ANGLE), -np.sin(d.TRACK_CONTACT_ANGLE)])
    assert 2*guide[0] - 2*d.TRACK_RAD < ball - 0.1
    assert np.hypot(*(guide - running)) - 2*d.TRACK_RAD < ball - 0.1


def test_original_inlet_jams_and_is_reported():
    d = rods.defs
    rod_list, path = model(END_RAIL_GUIDE_MARGIN=1.2, END_RAIL_GUIDE_CONTACT_ANGLE=-np.pi/4,
                           INITIAL_POINT_MULT_SLOPE=5.0*d.PT_DROP)
    res = sim.run(sim.build(sim.near(rod_list, path), thicker=0.3), path)
    assert res.status == 'stuck'
    assert sim.check_track(rod_list, path)


def test_ball_rolls_through_the_printed_inlet_model():
    rod_list, path = coupons.inlet_rods()
    assert any(r.kind == 'post' for r in rod_list)
    for thicker in (0.0, 0.3):
        assert sim.run(sim.build(rod_list, thicker=thicker), path).ok


def exit_model(tilt=None):
    """A track that leaves the loop and is fully banked after 20 mm, the worst the path solver produces."""
    d = rods.defs
    angle, step = rods.shared.getPathAnchorAngle(0), d.PT_SPACING
    u, v = np.array([np.cos(angle), np.sin(angle)]), np.array([-np.sin(angle), np.cos(angle)])
    along, turn, xy = 0.0, 0.0, [np.array([d.SCREW_RAD + 2*step, 0.0])]
    for k in range(59):
        turn += 0.0 if k < 3 else step/40
        xy.append(xy[-1] + step*np.array([np.cos(turn), np.sin(turn)]))
    xy = np.array(xy)
    z = d.SIZE_Z - d.INITIAL_POINT_MULT_SLOPE - np.cumsum([0] + [d.INITIAL_POINT_MULT_SLOPE]*3 + [0.14*step]*56)
    world = d.SCREW_POS[:2] + np.outer(xy[:, 0], u) + np.outer(xy[:, 1], v)
    paths, rod_list = rods.rods_from_paths([np.array([world[:, 0], world[:, 1], z])]*4)
    return rod_list, sim.with_lift(paths[0])


def test_ball_leaves_the_loop_at_the_top_onto_a_banked_track():
    rod_list, path = exit_model()
    for thicker in (0.0, 0.3):
        for mu in sim.FRICTIONS:
            res = sim.run(sim.build(sim.near(rod_list, path), friction=mu, thicker=thicker), path, until=40, **sim.FROM_SCREW)
            assert res.ok, (thicker, mu, res.status, res.point)


def test_whole_way_starts_in_the_loop_and_ends_in_the_shaft():
    path = exit_model()[1]
    radius = np.hypot(*(path[:2] - rods.defs.SCREW_POS[:2, None]))
    assert radius[0] < 24 and radius[-1] < 20
    assert path[2, 0] > rods.defs.SIZE_Z - 1.5
    assert np.diff(path[2])[:-3].max() <= 0
