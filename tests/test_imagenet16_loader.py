"""ImageNet16-120 .npy loader: raw pixels load unchanged, mean-subtracted files are rejected (not clipped)."""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from search.imagenet16_search import ImageNet16  # noqa: E402


def _write(root, x, y, split='train'):
    np.save(os.path.join(root, f'x_{split}.npy'), x)
    np.save(os.path.join(root, f'y_{split}.npy'), y)


@pytest.mark.parametrize('as_float', [False, True])
def test_raw_pixels_load_unchanged(tmp_path, as_float):
    rng = np.random.default_rng(0)
    raw = rng.integers(0, 256, size=(8, 3, 16, 16), dtype=np.uint8)
    _write(tmp_path, raw.astype(np.float32) / 255.0 if as_float else raw, np.arange(8, dtype=np.int64))
    ds = ImageNet16(root=str(tmp_path), train=True)
    assert len(ds) == 8
    img, target = ds[3]
    assert target == 3
    assert np.array_equal(np.asarray(img), raw[3].transpose(1, 2, 0))


def test_mean_subtracted_images_are_rejected(tmp_path):
    rng = np.random.default_rng(0)
    x = rng.random((8, 3, 16, 16), dtype=np.float32)
    _write(tmp_path, x - x.mean(0), np.arange(8, dtype=np.int64))
    with pytest.raises(ValueError, match='negative values'):
        ImageNet16(root=str(tmp_path), train=True)
