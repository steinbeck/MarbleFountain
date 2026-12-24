import numpy as np
from fountain import rods


def straight_path(n=60):
    """A gently winding synthetic track, 14 % slope."""
    s = np.linspace(0, 1, n)
    return np.array([60 + 200*s, 90 + 12*np.sin(5*s), 200 - 28*s])


def test_rails_touch_the_ball_everywhere():
    paths, rod_list = rods.rods_from_paths([straight_path()]*4)
    rails = [r for r in rod_list if r.kind == 'rail' and r.track == 0]
    want = rods.defs.MARBLE_RAD + rods.defs.TRACK_RAD
    for p in paths[0].T[10:60:10]:
        d = min(seg_dist(p, np.array(r.a), np.array(r.b)) for r in rails)
        assert abs(d - want) < 0.15


def test_both_kinds_for_all_tracks():
    _, rod_list = rods.rods_from_paths([straight_path()]*4)
    assert {(r.kind, r.track) for r in rod_list} == {(k, t) for k in ('rail', 'lift') for t in range(4)}


def test_recording_is_switched_off_afterwards():
    rods.rods_from_paths([straight_path()]*4)
    assert rods.gen.ROD_LOG is None


def seg_dist(p, a, b):
    t = np.clip((p-a) @ (b-a) / ((b-a) @ (b-a)), 0, 1)
    return np.linalg.norm(p - a - t*(b-a))


def test_subdivided_paths_never_rise():
    path = straight_path()
    path[2] += 0.4*np.sin(np.arange(60)*1.3)
    paths, _ = rods.rods_from_paths([path]*4)
    assert np.diff(paths[0][2]).max() <= 0
