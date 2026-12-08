import numpy as np
import pytest


@pytest.fixture
def x():
    return np.linspace(0.0, 10.0, 500)


@pytest.fixture
def y(x):
    return np.sin(2.0 * np.pi * x) + 0.5 * np.sin(6.0 * np.pi * x)


@pytest.fixture
def signal(x, y):
    return np.column_stack((x, y))


@pytest.fixture
def gap_mask_1d(x):
    mask = np.ones(x.size)
    mask[(x >= 4.0) & (x <= 4.5)] = 0.0
    return mask


@pytest.fixture
def short_signal():
    x = np.arange(8, dtype=float)
    y = np.array([0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0])
    return np.column_stack((x, y))
