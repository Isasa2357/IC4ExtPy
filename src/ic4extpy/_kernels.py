"""Single-pass CUDA kernels for the published frame formats."""

from functools import lru_cache

import cupy
import numpy as np
import torch

from .types import PixelFormat


_CUDA = r"""
__device__ unsigned char avg(int total, int shift)
{
    int base = total >> shift;
    int remainder = total - (base << shift);
    int half = 1 << (shift - 1);
    return base + (remainder > half || (remainder == half && (base & 1)));
}

extern "C" __global__ void to_rgba(
    const unsigned char *src, uchar4 *dst, int w, int h, int format, int red_x, int red_y)
{
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= w || y >= h) return;
    const int index = y * w + x;
    if (format == 1) {
        const unsigned char v = src[index];
        dst[index] = make_uchar4(v, v, v, 255);
    } else if (format == 3 || format == 4) {
        const unsigned char *p = src + index * format;
        dst[index] = make_uchar4(p[2], p[1], p[0], format == 4 ? p[3] : 255);
    } else {
        const int left = max(x - 1, 0);
        const int right = min(x + 1, w - 1);
        const int up = max(y - 1, 0) * w;
        const int down = min(y + 1, h - 1) * w;
        const int row = y * w;
        const int horizontal = src[row + left] + src[row + right];
        const int vertical = src[up + x] + src[down + x];
        const int dx = (x & 1) ^ red_x;
        const int dy = (y & 1) ^ red_y;
        const unsigned char center = src[index];

        if (dx == dy) {
            const unsigned char green = avg(horizontal + vertical, 2);
            const unsigned char diagonal = avg(
                src[up + left] + src[up + right] + src[down + left] + src[down + right], 2);
            dst[index] = dx == 0 ? make_uchar4(center, green, diagonal, 255)
                                 : make_uchar4(diagonal, green, center, 255);
        } else {
            const bool horizontal_red =
                dy == 0 && ((left & 1) == red_x || (right & 1) == red_x);
            const unsigned char across = avg(horizontal, 1);
            const unsigned char downwards = avg(vertical, 1);
            dst[index] = horizontal_red ? make_uchar4(across, center, downwards, 255)
                                        : make_uchar4(downwards, center, across, 255);
        }
    }
}

__device__ unsigned int hash32(unsigned int value)
{
    value ^= value >> 16;
    value *= 0x7feb352du;
    value ^= value >> 15;
    value *= 0x846ca68bu;
    return value ^ (value >> 16);
}

__device__ unsigned char scale(int pos, int size)
{
    return size > 1 ? __float2uint_rn(255.0f * pos / (size - 1)) : 0;
}

extern "C" __global__ void synthetic(
    uchar4 *dst, int w, int h, int pattern, unsigned int frame, unsigned int lo, unsigned int hi)
{
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= w || y >= h) return;
    uchar4 color;
    if (pattern == 1) {
        color = make_uchar4(scale(x, w), scale(y, h), frame & 255u, 255);
    } else if (pattern == 2) {
        const bool check = ((x / 16) + (y / 16) + frame) & 1u;
        color = make_uchar4(check ? 255 : 20, check ? 31 : 230, (frame * 13) & 255u, 255);
    } else if (pattern == 3) {
        const bool bit = (frame >> min(7, (x * 8) / w)) & 1u;
        color = make_uchar4(bit ? 255 : 13, scale(y, h), bit ? 0 : 242, 255);
    } else {
        const unsigned int value = hash32(x * 0x9e3779b9u ^ y * 0x85ebca6bu ^
                                           frame * 0xc2b2ae35u ^ lo ^ hi);
        const unsigned int value2 = hash32(value ^ 0x27d4eb2fu);
        color = make_uchar4(value & 255u, (value >> 8) & 255u, (value2 >> 16) & 255u, 255);
    }
    dst[y * w + x] = color;
}
"""

# Format code 0 uses the red site's CFA coordinates. Packed formats use bytes per pixel.
_FORMATS = {
    PixelFormat.MONO8: (1, 0, 0),
    PixelFormat.BAYER_RG8: (0, 0, 0),
    PixelFormat.BAYER_GR8: (0, 1, 0),
    PixelFormat.BAYER_GB8: (0, 0, 1),
    PixelFormat.BAYER_BG8: (0, 1, 1),
    PixelFormat.BGR8: (3, 0, 0),
    PixelFormat.BGRA8: (4, 0, 0),
}


@lru_cache(maxsize=2)
def _kernel(name):
    return cupy.RawKernel(_CUDA, name)


def warm_up(name: str, device: torch.device):
    with cupy.cuda.Device(device.index):
        _kernel(name).compile()


def convert_rgba(src, output, pixel_format, stream):
    height, width = output.shape[:2]
    args = tuple(np.int32(value) for value in (width, height, *_FORMATS[pixel_format]))
    with cupy.cuda.Stream.from_external(stream):
        _kernel("to_rgba")(
            ((width + 31) // 32, (height + 7) // 8),
            (32, 8),
            (np.uint64(src.data_ptr()), np.uint64(output.data_ptr()), *args),
        )


def generate_synthetic(output, pattern, frame_number, seed, stream):
    height, width = output.shape[:2]
    with cupy.cuda.Stream.from_external(stream):
        _kernel("synthetic")(
            ((width + 31) // 32, (height + 7) // 8),
            (32, 8),
            (
                np.uint64(output.data_ptr()), np.int32(width), np.int32(height), np.int32(pattern),
                np.uint32(frame_number & 0xffffffff), np.uint32(seed & 0xffffffff),
                np.uint32((seed >> 32) & 0xffffffff),
            ),
        )
