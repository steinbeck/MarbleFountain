"""Write view.json for blender_view.py: python -m fountain.export_view RUNS/00001"""
import json
import os
import pickle
import sys

import numpy as np

from fountain import simulate

FPS = 60
COLORS = {'rail_0': (0.75, 0.3, 0.1, 1), 'rail_1': (0.1, 0.45, 0.7, 1), 'rail_2': (0.15, 0.55, 0.25, 1),
          'rail_3': (0.7, 0.6, 0.1, 1), 'lift': (0.4, 0.4, 0.4, 1)}


def chains(rods):
    """Join consecutive rods into polylines."""
    out = []
    for r in rods:
        if out and out[-1][-1] == list(r.a):
            out[-1].append(list(r.b))
        else:
            out.append([list(r.a), list(r.b)])
    return out


def main(work, friction=0.2):
    with open(os.path.join(work, 'rods.pkl'), 'rb') as f:
        paths, rods = pickle.load(f)
    view = dict(fps=FPS, rod_radius=rods[0].radius, ball_radius=simulate.BALL_RADIUS, colors=COLORS, balls=[], faults=[])
    view['chains'] = {f'rail_{i}': chains([r for r in rods if r.kind == 'rail' and r.track == i]) for i in range(len(paths))}
    view['chains']['lift'] = chains([r for r in rods if r.kind == 'lift'])
    for path in map(simulate.with_lift, paths):
        res = simulate.run(simulate.build(simulate.near(rods, path), friction=friction), path, **simulate.FROM_SCREW)
        t = np.arange(0, res.time, 1/FPS)
        view['balls'].append(np.stack([np.interp(t, res.log[:, 0], res.log[:, c]) for c in (4, 5, 6)], 1).round(3).tolist())
        if not res.ok:
            view['faults'].append(path[:, res.point].tolist())
    out = os.path.join(work, 'view.json')
    with open(out, 'w') as f:
        json.dump(view, f)
    print(out)


if __name__ == '__main__':
    main(sys.argv[1])
