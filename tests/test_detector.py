import numpy as np
import pytest
from detector import detect

def test_identical():
    image = np.zeros((20, 20, 3), dtype=np.uint8)
    mask, heat, score = detect(image, image)
    assert not mask.any()
    assert score == 0
    assert heat.shape == image.shape

def test_synthetic_defect():
    ref = np.zeros((20, 20, 3), dtype=np.uint8)
    sample = ref.copy()
    sample[5:10, 5:10] = 255
    mask, _, score = detect(ref, sample)
    assert np.count_nonzero(mask) == 25
    assert score == pytest.approx(25 / 400)

def test_shape_mismatch():
    with pytest.raises(ValueError):
        detect(np.zeros((2, 2, 3), np.uint8), np.zeros((3, 3, 3), np.uint8))
