"""Solve one random sculpture and test it: python -m fountain.candidate SEED OUTDIR"""
import json
import os
import pickle
import subprocess
import sys
import time

BOOT = ("import sys,random,runpy,numpy as np; s=int(sys.argv[1]); random.seed(s); np.random.seed(s); "
        "sys.argv=sys.argv[2:]; runpy.run_path(sys.argv[0], run_name='__main__')")


def solve(seed, workdir):
    env = dict(os.environ, MPLBACKEND='Agg', OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
    for script, *args in (('newPath.py', workdir, 'SOLVE'), ('pathGen.py', workdir)):
        out = subprocess.run([sys.executable, '-c', BOOT, str(seed), script, *args], env=env,
                             capture_output=True, text=True, timeout=3600)
        if out.returncode:
            raise RuntimeError(out.stderr[-500:])
    return 'converged' in out.stdout


def main(seed, outdir):
    from fountain import rods, simulate
    from fountain.paths import enforce_descent, min_gap
    work = os.path.join(outdir, f'{seed:05d}', '')
    if os.path.exists(work + 'report.json'):
        return              # finished earlier, so an interrupted search can simply be restarted
    os.makedirs(work, exist_ok=True)
    t0, report = time.time(), {'seed': seed}
    try:
        report['converged'] = solve(seed, work)
        with open(work + 'path.pkl', 'rb') as f:
            raw = [enforce_descent(p) for p in pickle.load(f)]
        with open(work + 'path.pkl', 'wb') as f:
            pickle.dump(raw, f)
        report['min_gap'] = round(float(min_gap(raw)), 2)
        paths, rod_list = rods.rods_from_paths(raw)
        report['faults'] = [simulate.check_track(rod_list, p) for p in paths]
        report['good_tracks'] = sum(not f for f in report['faults'])
        report['passed'] = report['good_tracks'] == len(paths)
        with open(work + 'rods.pkl', 'wb') as f:
            pickle.dump((paths, rod_list), f)
    except Exception as err:
        report.update(passed=False, error=str(err))
    report['seconds'] = round(time.time() - t0)
    with open(work + 'report.json', 'w') as f:
        json.dump(report, f, indent=1)
    print(json.dumps({k: v for k, v in report.items() if k != 'faults'}), flush=True)


if __name__ == '__main__':
    main(int(sys.argv[1]), sys.argv[2])
