"""The screw picks a ball up at the gate and carries it up the shaft."""
import re

import numpy as np
import pytest
from fountain import coupons, lift, rods


@pytest.fixture(scope='module')
def tower():
    paths, rod_list = rods.rods_from_paths([coupons.approach(60)]*4)
    return paths[0], rod_list


def test_shaft_has_play_on_both_sides():
    d = rods.defs
    core = d.SCREW_RAD - d.MARBLE_RAD - d.SCREW_CORE_PLAY
    assert 0.1 <= d.SCREW_PLAY <= 0.25
    assert 0.1 <= d.SCREW_CORE_PLAY <= 0.25
    inner = [r for r in rods.screw_rods() if np.hypot(*r.a[:2]) < 16 and r.a[2] > 40 and r.a[2] < 250]
    assert inner and max(np.hypot(*r.a[:2]) + r.radius for r in inner) == pytest.approx(core, abs=0.01)


@pytest.mark.parametrize('thicker', [0.0, 0.2])
def test_screw_lifts_the_ball(tower, thicker):
    """At some angles the screw nips the ball for a moment when it picks it up, but it must not squeeze it all the way."""
    runs = [lift.ride(*tower, phase=phase, thicker=thicker, goal=70.0) for phase in np.arange(0, 6.2, 0.7)]
    assert all(r.ok for r in runs), runs
    assert np.median([r.force for r in runs]) < 3.0      # newton


def test_without_play_a_ball_is_crushed_when_parts_are_too_thick(tower, monkeypatch):
    path, _ = tower
    for module in (rods.defs, rods.gen):
        monkeypatch.setattr(module, 'SCREW_PLAY', 0.0)
        monkeypatch.setattr(module, 'SCREW_CORE_PLAY', 0.0)
    _, tight = rods.rods_from_paths([coupons.approach(60)]*4)
    runs = [lift.ride(path, tight, phase=p, thicker=0.2, goal=70.0, raised=0.0) for p in (0.0, 1.6, 3.1, 4.7)]
    assert any(not r.ok or r.force > 15.0 for r in runs)


def test_balls_go_round_and_round():
    """Sculpture 141: up with the screw, through the loop, down the track and into the screw again."""
    paths, rod_list = rods.load('sculptures/141/path.pkl')
    trip = lift.circulate(paths[0], rod_list, track=0, balls=3, seconds=22.0)
    assert trip.lost == 0
    assert min(trip.climbs) >= 1
    assert trip.log.shape[1:] == (3, 3)


def test_balls_enter_one_after_another_through_the_loop():
    """A ball that stands on the track at the beginning gets hit by the next one, which never happens in reality."""
    paths, rod_list = rods.load('sculptures/141/path.pkl')
    trip = lift.circulate(paths[0], rod_list, balls=3, seconds=2.0)
    first = [int(np.argmax(np.linalg.norm(trip.log[:, n] - trip.log[0, n], axis=1) > 0.01)) for n in range(3)]
    assert max(trip.log[f, n, 2] - trip.log[0, n, 2] for n, f in enumerate(first)) < 0.5     # laid down, not dropped from above
    assert trip.log[0, :, 2].min() > rods.defs.SIZE_Z - 5       # all of them wait in the loop
    assert trip.log[-1, :, 2].max() < rods.defs.SIZE_Z - 5      # and all of them are on their way at the end
    gaps = np.linalg.norm(np.diff(trip.log[-1], axis=0), axis=1)
    assert gaps.min() > 4*lift.simulate.BALL_RADIUS
    assert trip.lost == 0


def test_gate_and_loop_leave_room_for_the_ball():
    assert rods.defs.GATE_PLAY >= 0.5


@pytest.mark.parametrize('phase', [0.0, 2.1, 4.2])
def test_ball_passes_gate_and_loop_even_with_very_thick_rods(phase):
    """0.6 mm too thick, as the first print from 2025 probably was. From the gate through the loop onto the track."""
    paths, rod_list = rods.load('sculptures/141/path.pkl')
    res = lift.ride(paths[0], rod_list, phase=phase, thicker=0.6)
    assert res.ok, res


def test_key_of_the_screw_only_meets_the_flat_of_the_shaft():
    d = rods.defs
    flat_from = d.SHAFT_TIP - d.SHAFT_FLAT
    key_from = d.BASE_OF_MODEL + 2 - d.SCREW_SINK
    assert key_from >= flat_from + 1.25         # tolerances of the motor: 1 mm on the length, 0.25 mm on the flat
    assert d.SHAFT_TIP - (d.BASE_OF_MODEL - d.SCREW_SINK) >= 10         # enough shaft inside the screw


@pytest.mark.parametrize('error', [-0.5, 0.0, 0.5])
def test_balls_keep_moving_when_the_screw_is_half_a_millimetre_off(error):
    paths, rod_list = rods.load('sculptures/141/path.pkl')
    trip = lift.circulate(paths[0], rod_list, balls=3, seconds=22.0, raised=error - rods.defs.SCREW_SINK)
    assert trip.lost == 0 and min(trip.climbs) >= 1


def test_core_holds_the_ball_until_it_has_left_through_the_loop():
    """In the first print the core ended 9 mm below the top. Wherever the screw sat a little too low, balls got lost there."""
    d = rods.defs
    ball_at_the_top = d.SIZE_Z + 1.0
    too_low = 3.0
    assert d.SIZE_Z + d.SCREW_CORE_TOP - d.SCREW_SINK - too_low > ball_at_the_top + 1.0
    assert d.SIZE_Z + d.SCREW_CORE_TOP - d.SCREW_SINK < d.SIZE_Z + 10     # not above the loops
    scad = rods.gen.generateCenterScrewRotatingPart().as_scad()
    heights = [float(h) for h in re.findall(r'cylinder\([^)]*h = ([0-9.]+)[^)]*\)', scad)]
    assert max(heights) == pytest.approx(d.SIZE_Z + d.SCREW_CORE_TOP)


def test_foot_of_the_screw_is_a_closed_ring():
    """The vents for resin printing cut it into six pieces. A brim then runs through the gaps and fills the bore."""
    assert not rods.defs.VENT_HOLES
    assert 'height = 300' not in rods.gen.generateCenterScrewRotatingPart().as_scad()


def test_ribs_in_the_bore_hold_the_shaft_without_play():
    """A screw with 0.15 mm play on the shaft leans by 1 mm at the top. Ribs that get squeezed center it."""
    d = rods.defs
    assert d.SHAFT_RIB_RAD <= 2.5 - 0.03                    # always touches the shaft of 5.0 mm
    assert d.SHAFT_RIB_RAD >= 2.5 - 0.15                    # and can still be pushed on by hand
    half_flat = np.degrees(np.arccos(2.0/2.5))              # the flat is 2.0 mm away from the axis
    for angle in d.SHAFT_RIB_ANGLES:
        off = abs((angle - d.SHAFT_KEY_ANGLE + 180) % 360 - 180)
        assert off > half_flat + 10                         # on the round part of the shaft
    assert sorted(np.diff(sorted(d.SHAFT_RIB_ANGLES))) == [120, 120]
