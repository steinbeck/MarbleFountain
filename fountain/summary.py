"""List all candidates, best first: python -m fountain.summary OUTDIR"""
import glob
import json
import os
import sys


def ranked(outdir):
    reports = [json.load(open(f)) for f in glob.glob(os.path.join(outdir, '*', 'report.json'))]
    return sorted(reports, key=lambda r: (not r['passed'], -r.get('good_tracks', -1),
                                          sum(map(len, r.get('faults', []))), r['seed']))


def main(outdir):
    reports = ranked(outdir)
    print(f"{len(reports)} sculptures, {sum(r['passed'] for r in reports)} passed, "
          f"{sum('error' in r for r in reports)} with errors")
    for r in reports[:10]:
        print(f"seed {r['seed']:5d}  good tracks {r.get('good_tracks', '-')}  gap {r.get('min_gap', '-')} mm  "
              f"faults per track {[len(f) for f in r.get('faults', [])]}")


if __name__ == '__main__':
    main(sys.argv[1])
