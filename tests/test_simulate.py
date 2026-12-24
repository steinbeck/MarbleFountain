import numpy as np
import pytest
from fountain.rods import Rod
from fountain import simulate as sim

HALF_GAUGE = 4.0*np.cos(np.pi/5)
DROP = np.sqrt((sim.BALL_RADIUS + 1)**2 - HALF_GAUGE**2)


def two_rails(path):
    t = np.gradient(path, axis=1)
    side = np.array([-t[1], t[0], 0*t[0]])/np.hypot(t[0], t[1])
    up = np.cross(t.T, side.T).T
    up /= np.linalg.norm(up, axis=0)
    out = []
    for s in (-1, 1):
        q = path + s*HALF_GAUGE*side - DROP*up
        out += [Rod('rail', 0, tuple(a), tuple(b), 1.0) for a, b in zip(q.T[:-1], q.T[1:])]
    return out


def straight(slope, length=600, n=121):
    x = np.linspace(0, length, n)
    return np.array([x, 0*x, 100 - slope*x])


@pytest.mark.parametrize('slope', [0.05, 0.14, 0.30])
def test_acceleration_matches_rolling_formula(slope):
    path = straight(slope)
    res = sim.run(sim.build(two_rails(path), friction=0.4, rolling=0.0), path, start=2)
    assert res.ok
    log = res.log[res.log[:, 0] > 0.15]
    measured = np.polyfit(log[:, 0], log[:, 3], 1)[0]
    roll = DROP*sim.BALL_RADIUS/(sim.BALL_RADIUS + 1)
    expected = 9810*np.sin(np.arctan(slope))/(1 + 0.4*(sim.BALL_RADIUS/roll)**2)
    assert measured == pytest.approx(expected, rel=0.04)


def test_ball_leaves_a_flat_tight_curve_when_fast():
    a = np.linspace(0, np.pi, 80)
    path = np.array([25*np.sin(a), -25*np.cos(a), 50 - 2*a])
    model = sim.build(two_rails(path))
    assert sim.run(model, path, start=2, speed=1200).status == 'off'
    assert sim.run(model, path, start=2, speed=120).ok


def test_ball_stops_in_a_dip():
    x = np.linspace(0, 300, 101)
    path = np.array([x, 0*x, 50 + 10*np.cos(x/300*2*np.pi) + 6*x/300])  # far side is higher
    res = sim.run(sim.build(two_rails(path)), path, start=2)
    assert not res.ok and res.point < 92


def test_rising_track_is_reported():
    path = straight(0.14)
    path[2, 60] = path[2, 59] + 0.05
    assert any('rises' in f for f in sim.check_track(two_rails(path), path))


def test_good_track_passes_everything():
    path = straight(0.14, length=300, n=61)
    assert sim.check_track(two_rails(path), path) == []


def test_result_does_not_depend_on_time_step():
    path = straight(0.14)
    a, b = (sim.run(sim.build(two_rails(path), dt=dt), path, start=2).time for dt in (1e-4, 5e-5))
    assert a == pytest.approx(b, rel=0.02)


def test_train_arrives_on_a_good_track_and_fails_on_a_bad_one():
    good = straight(0.14, length=400, n=81)
    assert sim.run_train(two_rails(good), good)
    x = np.linspace(0, 300, 101)
    dip = np.array([x, 0*x, 50 + 10*np.cos(x/300*2*np.pi) + 6*x/300])
    assert not sim.run_train(two_rails(dip), dip, tmax=4)


def test_start_inside_a_rail_does_not_shoot_the_ball_away():
    path = straight(0.14, length=300, n=61)
    rails = two_rails(path + [[0], [0], [0.9]])       # rails 0.9 mm too high for a ball centred on the path
    res = sim.run(sim.build(rails), path)
    assert res.ok and res.log[0, 3] < 60
    assert sim.run_train(rails, path)


def test_speed_reserve_keeps_the_extra_speed():
    """A ball restarted with speed and spin times 1.2 must really be faster further on."""
    path = straight(0.02, length=600, n=121)
    model = sim.build(two_rails(path), friction=0.45)
    nominal = sim.run(model, path, start=2, speed=300)
    state = nominal.states[len(nominal.states)//3]
    fast = sim.run(model, path, state=state, factor=1.2)
    k = fast.log[:, 1].searchsorted(state[0] + 10)
    n = nominal.log[:, 1].searchsorted(state[0] + 10)
    assert fast.log[k, 3] > 1.12*nominal.log[n, 3]


def test_speed_reserve_finds_a_curve_that_is_only_just_good_enough():
    a = np.linspace(0, 2*np.pi, 160)
    path = np.array([30*np.sin(a), -30*np.cos(a), 60 - 5*a])
    model = sim.build(two_rails(path), friction=0.3)
    lost = [v for v in range(100, 1200, 50) if not sim.run(model, path, start=2, speed=v).ok]
    nominal = sim.run(model, path, start=2, speed=lost[0] - 50)
    assert nominal.ok and sim.speed_reserve(model, path, nominal)


def test_ball_on_top_of_one_rail_does_not_count_as_on_track():
    top = np.hypot(HALF_GAUGE, sim.BALL_RADIUS + 1 - DROP)
    assert sim.OFF_DIST < top - 0.5
