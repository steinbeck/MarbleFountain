import shutil

import numpy as np
import pytest
from fountain import stand
from fountain.rods import defs


@pytest.mark.parametrize('length', [23.0, 24.0, 25.0])
def test_tip_of_the_shaft_is_always_at_the_same_height(length):
    face = defs.BASE_OF_MODEL - defs.BASE_THICKNESS - stand.plate_thickness(length)
    assert face + length == defs.SHAFT_TIP


def test_shaft_that_needs_other_screws_is_refused():
    with pytest.raises(ValueError):
        stand.stand(20.0)


def test_ring_stays_clear_of_the_turning_screw():
    top_of_ring = defs.BASE_OF_MODEL - defs.BASE_THICKNESS + 2.5
    assert defs.BASE_OF_MODEL - defs.SCREW_SINK - top_of_ring >= 1.0


@pytest.mark.skipif(not shutil.which('openscad'), reason='needs OpenSCAD')
def test_stand_has_room_for_the_motor(tmp_path):
    from stl import mesh
    stand.main(str(tmp_path), 24.0)
    v = mesh.Mesh.from_file(str(tmp_path/'stand.stl')).vectors.reshape(-1, 3)
    assert np.ptp(v[:, 2]) == pytest.approx(5 + 39 + 9)
    legs = v[v[:, 2] > 20]
    assert np.abs(legs[:, :2]).max(axis=1).min() > 30       # motor is 42 mm wide
