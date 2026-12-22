"""MLX port of the model/test utilities in r2dreamer-main/tools.py."""

import math
import mlx.core as mx
import mlx.nn as nn


def to_f32(x: mx.array) -> mx.array:
    return x.astype(mx.float32)


def to_i32(x: mx.array) -> mx.array:
    return x.astype(mx.int32)


def rpad(x: mx.array, pad: int) -> mx.array:
    for _ in range(pad):
        x = mx.expand_dims(x, -1)
    return x


def _calculate_fan_in_and_fan_out(module: nn.Module, weight: mx.array) -> tuple[int, int]:
    """Match torch.nn.init._calculate_fan_in_and_fan_out.

    MLX Conv2d stores weights as (O, kH, kW, I); BlockLinear stores (O/G, I/G, G),
    which matches PyTorch's 3D tensor layout directly.
    """
    ndim = weight.ndim
    if ndim < 2:
        raise ValueError("Fan in and fan out can not be computed for tensor with fewer than 2 dimensions")
    if isinstance(module, nn.Conv2d):
        num_output_fmaps = weight.shape[0]
        num_input_fmaps = weight.shape[-1]
        receptive_field_size = math.prod(weight.shape[1:-1])
    else:
        num_input_fmaps = weight.shape[1]
        num_output_fmaps = weight.shape[0]
        receptive_field_size = math.prod(weight.shape[2:]) if ndim > 2 else 1
    return num_input_fmaps * receptive_field_size, num_output_fmaps * receptive_field_size


def weight_init_(m: nn.Module, fan_type: str = "in", key: mx.array | None = None) -> None:
    """MLX port of r2dreamer-main/tools.py:weight_init_."""
    if isinstance(m, nn.RMSNorm):
        m.weight = mx.ones_like(m.weight)
        return

    weight = getattr(m, "weight", None)
    if weight is None or weight.size == 0:
        return

    in_num, out_num = _calculate_fan_in_and_fan_out(m, weight)
    fan = {"avg": (in_num + out_num) / 2.0, "in": in_num, "out": out_num}[fan_type]
    std = 1.1368 * math.sqrt(1.0 / fan)
    m.weight = mx.random.truncated_normal(-2.0, 2.0, shape=weight.shape, dtype=mx.float32, key=key) * std

    bias = getattr(m, "bias", None)
    if bias is not None:
        m.bias = mx.zeros_like(bias)


def tensorstats(tensor: mx.array, prefix: str) -> dict[str, mx.array]:
    """Match PyTorch tensorstats (torch.std defaults to unbiased=True -> ddof=1)."""
    return {
        f"{prefix}_mean": mx.mean(tensor),
        f"{prefix}_std": mx.std(tensor, ddof=1),
        f"{prefix}_min": mx.min(tensor),
        f"{prefix}_max": mx.max(tensor),
    }


def compute_rms(tensors) -> mx.array:
    """Compute the root mean square (RMS) of a list of tensors."""
    flat = [mx.reshape(t, (-1,)) for t in tensors if t is not None]
    if not flat:
        return mx.array(0.0, dtype=mx.float32)
    flattened = mx.concatenate(flat, axis=0)
    if flattened.size == 0:
        return mx.array(0.0, dtype=mx.float32)
    return mx.linalg.norm(flattened) / (flattened.size ** 0.5)


def compute_global_norm(tensors) -> mx.array:
    """Compute the global L2 norm across a list of tensors."""
    flat = [mx.reshape(t, (-1,)) for t in tensors if t is not None]
    if not flat:
        return mx.array(0.0, dtype=mx.float32)
    flattened = mx.concatenate(flat, axis=0)
    if flattened.size == 0:
        return mx.array(0.0, dtype=mx.float32)
    return mx.linalg.norm(flattened)


class Every:
    def __init__(self, every):
        self._every = every
        self._last = None

    def __call__(self, step):
        if not self._every:
            return 0
        if self._last is None:
            self._last = step
            return 1
        count = int((step - self._last) / self._every)
        self._last += self._every * count
        return count


class Once:
    def __init__(self):
        self._once = True

    def __call__(self):
        if self._once:
            self._once = False
            return True
        return False


def convert(value, precision=32):
    """1:1 port of r2dreamer-main/tools.py:convert."""
    import numpy as np
    if isinstance(value, dict):
        return {key: convert(val, precision=precision) for key, val in value.items()}
    value = np.array(value)
    if np.issubdtype(value.dtype, np.floating):
        dtype = {16: np.float16, 32: np.float32, 64: np.float64}[precision]
    elif np.issubdtype(value.dtype, np.signedinteger):
        dtype = {16: np.int16, 32: np.int32, 64: np.int64}[precision]
    elif np.issubdtype(value.dtype, np.uint8):
        dtype = np.uint8
    elif np.issubdtype(value.dtype, bool):
        dtype = bool
    else:
        raise NotImplementedError(value.dtype)
    return value.astype(dtype)
