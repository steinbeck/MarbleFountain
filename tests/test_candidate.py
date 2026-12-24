import json
import pickle

import numpy as np
from fountain import candidate, rods, summary


def fake_solver(broken=False):
    def solve(seed, work):
        if broken:
            raise RuntimeError('solver crashed')
        s, paths = np.arange(60)*rods.defs.PT_SPACING, []
        for k in range(4):          # straight away from the loop of each lift, so none of them comes back
            angle, r = rods.shared.getPathAnchorAngle(k), rods.defs.SCREW_RAD + 2*rods.defs.PT_SPACING + s
            paths.append(np.array([rods.defs.SCREW_POS[0] + r*np.cos(angle), rods.defs.SCREW_POS[1] + r*np.sin(angle),
                                   rods.defs.SIZE_Z - rods.defs.INITIAL_POINT_MULT_SLOPE - 0.14*s]))
        with open(work + 'path.pkl', 'wb') as f:
            pickle.dump(paths, f)
        return True
    return solve


def report(tmp_path, seed):
    return json.loads((tmp_path/f'{seed:05d}'/'report.json').read_text())


def test_report_is_written_with_gap_and_faults(tmp_path, monkeypatch):
    monkeypatch.setattr(candidate, 'solve', fake_solver())
    candidate.main(7, str(tmp_path))
    r = report(tmp_path, 7)
    assert r['seed'] == 7 and r['converged'] and len(r['faults']) == 4 and r['min_gap'] > 0
    assert (tmp_path/'00007'/'rods.pkl').exists()


def test_crash_becomes_a_report_and_does_not_stop_the_search(tmp_path, monkeypatch):
    monkeypatch.setattr(candidate, 'solve', fake_solver(broken=True))
    candidate.main(8, str(tmp_path))
    assert report(tmp_path, 8)['passed'] is False and 'crashed' in report(tmp_path, 8)['error']


def test_finished_seed_is_not_solved_again(tmp_path, monkeypatch):
    monkeypatch.setattr(candidate, 'solve', fake_solver())
    candidate.main(9, str(tmp_path))
    monkeypatch.setattr(candidate, 'solve', fake_solver(broken=True))
    candidate.main(9, str(tmp_path))
    assert 'error' not in report(tmp_path, 9)


def test_summary_puts_the_best_first(tmp_path):
    for seed, good, passed in ((1, 2, False), (2, 4, True), (3, 3, False)):
        (tmp_path/f'{seed:05d}').mkdir()
        (tmp_path/f'{seed:05d}'/'report.json').write_text(json.dumps(
            dict(seed=seed, passed=passed, good_tracks=good, faults=[[]]*good + [['x']]*(4 - good))))
    assert [r['seed'] for r in summary.ranked(str(tmp_path))] == [2, 3, 1]


def test_half_written_report_is_ignored(tmp_path):
    (tmp_path/'00004').mkdir()
    (tmp_path/'00004'/'report.json').write_text('{"seed": 4, "pas')
    assert summary.ranked(str(tmp_path)) == []


def test_too_large_sculpture_is_a_fault():
    from fountain.rods import Rod
    big = [Rod('rail', 0, (0, 0, 0), (330, 0, 300), 1.0)]
    assert candidate.size_faults(big) and not candidate.size_faults([Rod('rail', 0, (0, 0, 0), (280, 180, 295), 1.0)])


def test_recheck_uses_the_solved_path_and_replaces_the_report(tmp_path, monkeypatch):
    monkeypatch.setattr(candidate, 'solve', fake_solver())
    candidate.main(11, str(tmp_path))
    (tmp_path/'00011'/'report.json').write_text(json.dumps(dict(seed=11, converged=True, passed=True, faults=[])))
    monkeypatch.setattr(candidate, 'solve', fake_solver(broken=True))
    candidate.recheck(str(tmp_path/'00011'))
    r = report(tmp_path, 11)
    assert r['seed'] == 11 and r['converged'] and len(r['faults']) == 4 and 'error' not in r


def test_ball_cannot_fall_through_between_the_rails():
    d = rods.defs
    for angle in (d.TRACK_CONTACT_ANGLE, d.END_RAIL_CONTACT_ANGLE):
        gap = 2*(d.MARBLE_RAD + d.TRACK_RAD)*np.cos(angle) - 2*d.TRACK_RAD
        assert gap < 2*d.MARBLE_RAD - 1.0
