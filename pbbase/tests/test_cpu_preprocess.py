from pathlib import Path
import shutil
import subprocess

import numpy as np
import pytest
import torch

from pbbase.models.cpu_preprocess import load_bgr_packer


@pytest.mark.skipif(shutil.which("g++") is None, reason="A C++ compiler is required for the optional kernel.")
def test_native_packer_matches_reference_for_strided_images_and_vector_tails(tmp_path):
    src = Path(__file__).resolve().parents[1] / "models" / "bgr_pack.cpp"
    library = tmp_path / "libpickviz_pack.so"
    subprocess.run(["g++", "-std=c++17", "-O3", "-fPIC", "-shared", str(src), "-o", str(library)], check=True)
    pack = load_bgr_packer(str(library))
    random = np.random.default_rng(4)

    for width in (5, 16, 17, 39, 960):
        images = [random.integers(0, 256, (31, width + 2, 3), dtype=np.uint8)[:, 1:-1] for _ in range(2)]
        expected = torch.from_numpy(np.stack(images)).permute(0, 3, 1, 2).contiguous().flip(1).float().div_(255)
        assert torch.equal(pack(images), expected)

    assert pack([images[0], images[1][:, :-1]]) is None
