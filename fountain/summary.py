"""List all candidates, best first: python -m fountain.summary OUTDIR"""
import glob
import json
import os
import sys


def ranked(outdir):
    reports = []
    for name in glob.glob(os.path.join(outdir, '*', 'report.json')):
        try:
            with open(name) as f:
                reports.append(json.load(f))
        except json.JSONDecodeError:
            print('skipping unreadable', name)
    return sorted(reports, key=lambda r: (not r['passed'], -r.get('good_tracks', -1),
                                          sum(map(len, r.get('faults', []))), r['seed']))


def main(outdir):
    reports = ranked(outdir)
    print(f"{len(reports)} sculptures, {sum(r['passed'] for r in reports)} passed, "
          f"{sum('error' in r for r in reports)} with errors")
    for r in reports[:10]:
        print(f"seed {r['seed']:5d}  good tracks {r.get('good_tracks', '-')}  gap {r.get('min_gap', '-')} mm  "
              f"faults per track {[len(f) for f in r.get('faults', [])]}  "
              f"lost at +20 % speed and friction 0.45: {r.get('hard_losses', '-')}")


if __name__ == '__main__':
    main(sys.argv[1])
