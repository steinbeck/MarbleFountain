import numpy as np
from fountain import supports


def column(x, y=0.0, top=50.0, size=1):
    z = np.arange(top, -12, -0.5)
    return size, np.array([0*z + x, 0*z + y, z]).T


def test_columns_become_connected_rods_down_to_the_base():
    rods = supports.support_rods([column(10.0, size=15)])
    assert rods[0].a[2] == 50.0 and rods[-1].b[2] == -11.5
    assert all(p.b == q.a for p, q in zip(rods[:-1], rods[1:]))
    assert rods[0].radius == 3.0


def test_clearance_sees_a_support_in_the_way():
    path = np.array([np.linspace(0, 100, 101), np.zeros(101), np.full(101, 20.0)])
    assert abs(supports.clearance(supports.support_rods([column(50.0, 7.0)]), path) - 6.0) < 1e-6
    assert supports.clearance(supports.support_rods([column(50.0, 1.0)]), path) < 0.1
