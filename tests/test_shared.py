import numpy as np
import shared


def test_curvature_of_a_circle_works_with_current_numpy():
    a = np.linspace(0, np.pi, 40)
    path = np.array([30*np.cos(a), 30*np.sin(a), 0*a])
    radii = shared.approximatePathCurvatureXY(path)[0]
    assert np.allclose(np.abs(radii), 30, rtol=0.02)
