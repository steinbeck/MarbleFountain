import json
import pickle

import numpy as np
from fountain import candidate, summary


def fake_solver(broken=False):
    def solve(seed, work):
        if broken:
            raise RuntimeError('solver crashed')
        s = np.linspace(0, 1, 60)
        with open(work + 'path.pkl', 'wb') as f:
            pickle.dump([np.array([60 + 200*s, 40 + 40*k + 0*s, 200 - 28*s]) for k in range(4)], f)
        return True
    return solve


def report(tmp_path, seed):
    return json.loads((tmp_path/f'{seed:05d}'/'report.json').read_text())


def test_report_is_written_with_gap_and_faults(tmp_path, monkeypatch):
    monkeypatch.setattr(candidate, 'solve', fake_solver())
    candidate.main(7, str(tmp_path))
    r = report(tmp_path, 7)
    assert r['seed'] == 7 and r['converged'] and len(r['faults']) == 4 and r['min_gap'] == 40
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
