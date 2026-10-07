import numpy as np

from ocr_tensor.marks import bullet_indexes
from ocr_tensor.segment import Box


def test_line_start_disc_is_a_bullet():
    image = np.full((80, 420, 3), 255, np.uint8)
    yy, xx = np.ogrid[:80, :420]
    image[(yy - 40) ** 2 + (xx - 28) ** 2 <= 6 ** 2] = 0
    image[26:54, 70:240] = 0
    boxes = [Box(20, 32, 14, 14), Box(70, 26, 170, 28)]
    assert bullet_indexes(image, boxes) == {0}


def test_trailing_dot_is_not_a_bullet():
    image = np.full((80, 420, 3), 255, np.uint8)
    yy, xx = np.ogrid[:80, :420]
    image[(yy - 50) ** 2 + (xx - 250) ** 2 <= 4 ** 2] = 0
    image[26:54, 40:200] = 0
    boxes = [Box(40, 26, 160, 28), Box(244, 44, 10, 10)]
    assert bullet_indexes(image, boxes) == set()
