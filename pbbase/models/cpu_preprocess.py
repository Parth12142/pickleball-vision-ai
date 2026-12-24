"""Optional native BGR-to-RGB tensor packing for letterboxed CPU inputs."""

import ctypes
from functools import lru_cache

import numpy as np
import torch


@lru_cache(maxsize=2)
def load_bgr_packer(path: str):
    library = ctypes.CDLL(path)
    pack = library.pickviz_pack_bgr8_to_rgb_f32
    pack.argtypes = [
        ctypes.c_void_p, ctypes.c_ssize_t, ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p,
    ]
    pack.restype = None
    # Use the reference predictor's exact FP32 division for every possible input byte.
    values = torch.arange(256, dtype=torch.float32, device="cpu").div_(255).numpy()

    def pack_images(images: list[np.ndarray]) -> torch.Tensor | None:
        if not images or any(
            image.ndim != 3 or image.shape[2] != 3 or image.shape != images[0].shape
            or image.dtype != np.uint8 or image.strides[1:] != (3, 1)
            for image in images
        ):
            return None
        height, width = images[0].shape[:2]
        output = np.empty((len(images), 3, height, width), dtype=np.float32)
        for image, target in zip(images, output, strict=True):
            pack(image.ctypes.data, image.strides[0], width, height, target.ctypes.data, values.ctypes.data)
        return torch.from_numpy(output)

    return pack_images
