import shutil

import numpy as np
import pytest
from fountain import coupons


@pytest.mark.parametrize('play', coupons.SHAFT_PLAY)
def test_shaft_play_is_the_same_on_core_and_guides(play):
    ball = coupons.CORE + coupons.BALL/2 + play
    gap = np.hypot(coupons.guide_radius(play) - ball, coupons.GUIDE_OFFSET) - coupons.ROD - coupons.BALL/2
    assert gap == pytest.approx(play)


@pytest.mark.skipif(not shutil.which('openscad'), reason='needs OpenSCAD')
def test_all_coupons_export_and_gates_have_the_right_width(tmp_path):
    from stl import mesh
    coupons.main(str(tmp_path))
    v = mesh.Mesh.from_file(str(tmp_path/'gates.stl')).vectors.reshape(-1, 3)
    post = v[(abs(v[:, 1]) < 2) & (v[:, 2] > 1) & (v[:, 2] < 8) & (v[:, 0] < 8)]
    width = post[post[:, 0] > 0][:, 0].min() - post[post[:, 0] < 0][:, 0].max()
    assert width == pytest.approx(coupons.BALL + 2*coupons.GATE_PLAY[0], abs=0.05)
    assert (tmp_path/'shaft.stl').stat().st_size > 1000 and (tmp_path/'bars.stl').stat().st_size > 1000
    size = np.ptp(mesh.Mesh.from_file(str(tmp_path/'inlet.stl')).vectors.reshape(-1, 3), axis=0)
    assert size[0] < 200 and size[1] < 200
