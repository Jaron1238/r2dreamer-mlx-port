"""1:1 MLX port of r2dreamer-main/networks.py (r2dreamer path: no decoder)."""

import re
from functools import partial

import mlx.core as mx
import mlx.nn as nn

import distributions as dists
from tools import weight_init_


def _get_act(name: str):
    if name == "SiLU":
        return nn.SiLU
    return getattr(nn, name)


def _init_modules(root: nn.Module) -> None:
    root.apply_to_modules(lambda _, m: weight_init_(m))


class LambdaLayer(nn.Module):
    """Wrap an arbitrary callable into an ``nn.Module``."""

    def __init__(self, lambd):
        super().__init__()
        self.lambd = lambd

    def __call__(self, x: mx.array) -> mx.array:
        return self.lambd(x)


class BlockLinear(nn.Module):
    """Block-wise linear layer with weight layout (O/G, I/G, G) matching PyTorch."""

    def __init__(self, in_ch: int, out_ch: int, blocks: int, outscale: float = 1.0):
        super().__init__()
        self.in_ch = int(in_ch)
        self.out_ch = int(out_ch)
        self.blocks = int(blocks)
        self.outscale = float(outscale)

        self.weight = mx.zeros(
            (self.out_ch // self.blocks, self.in_ch // self.blocks, self.blocks),
            dtype=mx.float32,
        )
        self.bias = mx.zeros((self.out_ch,), dtype=mx.float32)

    def __call__(self, x: mx.array) -> mx.array:
        batch_shape = x.shape[:-1]
        x = mx.reshape(x, (*batch_shape, self.blocks, self.in_ch // self.blocks))
        x = mx.einsum("...gi,oig->...go", x, self.weight)
        x = mx.reshape(x, (*batch_shape, self.out_ch))
        return x + self.bias


class Conv2dSamePad(nn.Conv2d):
    """Conv2d layer emulating TensorFlow 'SAME' padding in MLX NHWC layout."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int | tuple[int, int],
        stride: int | tuple[int, int] = 1,
        dilation: int | tuple[int, int] = 1,
        groups: int = 1,
        bias: bool = True,
    ):
        self._kernel_size = (kernel_size, kernel_size) if isinstance(kernel_size, int) else tuple(kernel_size)
        self._stride_t = (stride, stride) if isinstance(stride, int) else tuple(stride)
        self._dilation_t = (dilation, dilation) if isinstance(dilation, int) else tuple(dilation)
        super().__init__(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=self._kernel_size,
            stride=self._stride_t,
            padding=0,
            dilation=self._dilation_t,
            groups=groups,
            bias=bias,
        )

    @staticmethod
    def _calc_same_pad(i: int, k: int, s: int, d: int) -> int:
        i_div_s_ceil = (i + s - 1) // s
        return max((i_div_s_ceil - 1) * s + (k - 1) * d + 1 - i, 0)

    def __call__(self, x: mx.array) -> mx.array:
        ih, iw = x.shape[1], x.shape[2]
        pad_h = self._calc_same_pad(ih, self._kernel_size[0], self._stride_t[0], self._dilation_t[0])
        pad_w = self._calc_same_pad(iw, self._kernel_size[1], self._stride_t[1], self._dilation_t[1])

        if pad_h > 0 or pad_w > 0:
            x = mx.pad(
                x,
                [
                    (0, 0),
                    (pad_h // 2, pad_h - pad_h // 2),
                    (pad_w // 2, pad_w - pad_w // 2),
                    (0, 0),
                ],
            )
        return super().__call__(x)


class RMSNorm2D(nn.RMSNorm):
    """RMSNorm over channel dimension on NHWC 4D tensors (no permute needed in MLX)."""

    def __init__(self, ch: int, eps: float = 1e-3):
        super().__init__(ch, eps=eps)


class ConvEncoder(nn.Module):
    """CNN encoder running natively in NHWC; transposes NHWC->NCHW right before flatten
    so the flattened feature order matches PyTorch's r2dreamer-main/networks.py 1:1.
    """

    def __init__(self, config, input_shape):
        super().__init__()
        act = _get_act(config.act)
        h, w, input_ch = input_shape
        self.depths = tuple(int(config.depth) * int(mult) for mult in list(config.mults))
        self.kernel_size = int(config.kernel_size)
        in_dim = input_ch
        layers = []
        for depth in self.depths:
            layers.append(
                Conv2dSamePad(
                    in_channels=in_dim,
                    out_channels=depth,
                    kernel_size=self.kernel_size,
                    stride=1,
                    bias=True,
                )
            )
            layers.append(nn.MaxPool2d(kernel_size=2, stride=2))
            if config.norm:
                layers.append(RMSNorm2D(depth, eps=1e-4))
            layers.append(act())
            in_dim = depth
            h, w = h // 2, w // 2

        self.out_dim = self.depths[-1] * h * w
        self.layers = nn.Sequential(*layers)

    def __call__(self, obs: mx.array) -> mx.array:
        obs = obs - 0.5
        x = mx.reshape(obs, (-1, *obs.shape[-3:]))  # (N, H, W, C) NHWC
        x = self.layers(x)                          # (N, H_feat, W_feat, C_feat) NHWC
        x = mx.transpose(x, (0, 3, 1, 2))           # (N, C_feat, H_feat, W_feat) match PyTorch flatten
        x = mx.reshape(x, (x.shape[0], -1))         # (N, C_feat*H_feat*W_feat)
        return mx.reshape(x, (*obs.shape[:-3], x.shape[-1]))


class MLP(nn.Module):
    def __init__(self, config, inp_dim: int):
        super().__init__()
        act = _get_act(config.act)
        self._symlog_inputs = bool(config.symlog_inputs)
        layers = []
        dim = int(inp_dim)
        for _ in range(int(config.layers)):
            layers.append(nn.Linear(dim, int(config.units), bias=True))
            layers.append(nn.RMSNorm(int(config.units), eps=1e-4))
            layers.append(act())
            dim = int(config.units)
        self.layers = nn.Sequential(*layers)
        self.out_dim = int(config.units)

    def __call__(self, x: mx.array) -> mx.array:
        if self._symlog_inputs:
            x = dists.symlog(x)
        return self.layers(x)


class MultiEncoder(nn.Module):
    def __init__(self, config, shapes: dict):
        super().__init__()
        excluded = ("is_first", "is_last", "is_terminal", "reward")
        shapes = {k: v for k, v in shapes.items() if k not in excluded and not k.startswith("log_")}
        self.cnn_shapes = {k: v for k, v in shapes.items() if len(v) == 3 and re.match(config.cnn_keys, k)}
        self.mlp_shapes = {k: v for k, v in shapes.items() if len(v) in (1, 2) and re.match(config.mlp_keys, k)}

        self.out_dim = 0
        self.selectors = []
        self.encoders = []
        if self.cnn_shapes:
            cnn_keys = list(self.cnn_shapes.keys())
            input_ch = sum(v[-1] for v in self.cnn_shapes.values())
            input_shape = tuple(self.cnn_shapes.values())[0][:2] + (input_ch,)
            self.encoders.append(ConvEncoder(config.cnn, input_shape))
            self.selectors.append(lambda obs, keys=cnn_keys: mx.concatenate([obs[k] for k in keys], axis=-1))
            self.out_dim += self.encoders[-1].out_dim
        if self.mlp_shapes:
            mlp_keys = list(self.mlp_shapes.keys())
            inp_dim = sum(sum(v) for v in self.mlp_shapes.values())
            self.encoders.append(MLP(config.mlp, inp_dim))
            self.selectors.append(lambda obs, keys=mlp_keys: mx.concatenate([obs[k] for k in keys], axis=-1))
            self.out_dim += self.encoders[-1].out_dim

        if len(self.encoders) > 1:
            self.fuser = lambda xs: mx.concatenate(xs, axis=-1)
        elif len(self.encoders) == 1:
            self.fuser = lambda xs: xs[0]
        else:
            raise NotImplementedError("MultiEncoder requires at least one CNN or MLP key.")

        _init_modules(self)

    def __call__(self, obs: dict) -> mx.array:
        return self.fuser([enc(sel(obs)) for enc, sel in zip(self.encoders, self.selectors)])


class MLPHead(nn.Module):
    def __init__(self, config, inp_dim: int):
        super().__init__()
        self.mlp = MLP(config, inp_dim)
        self._dist_name = str(config.dist.name)
        self._outscale = float(config.outscale)
        dist_fn = getattr(dists, self._dist_name)

        if self._dist_name == "bounded_normal":
            self.last = nn.Linear(self.mlp.out_dim, int(config.shape[0]) * 2, bias=True)
            kwargs = {"min_std": float(config.dist.min_std), "max_std": float(config.dist.max_std)}
        elif self._dist_name == "onehot":
            self.last = nn.Linear(self.mlp.out_dim, int(config.shape[0]), bias=True)
            kwargs = {"unimix_ratio": float(config.dist.unimix_ratio)}
        elif self._dist_name == "multi_onehot":
            self.last = nn.Linear(self.mlp.out_dim, sum(int(s) for s in config.shape), bias=True)
            kwargs = {
                "unimix_ratio": float(config.dist.unimix_ratio),
                "shape": tuple(int(s) for s in config.shape),
            }
        elif self._dist_name == "symexp_twohot":
            self.last = nn.Linear(self.mlp.out_dim, int(config.shape[0]), bias=True)
            kwargs = {"bin_num": int(config.dist.bin_num)}
        elif self._dist_name in ("binary", "identity"):
            self.last = nn.Linear(self.mlp.out_dim, int(config.shape[0]), bias=True)
            kwargs = {}
        else:
            raise NotImplementedError(self._dist_name)

        self._dist = partial(dist_fn, **kwargs)
        _init_modules(self.mlp)
        weight_init_(self.last)
        if self._outscale != 1.0:
            self.last.weight = self.last.weight * self._outscale

    def __call__(self, x: mx.array):
        return self._dist(self.last(self.mlp(x)))


class Projector(nn.Module):
    def __init__(self, in_ch1: int, in_ch2: int):
        super().__init__()
        self.w = nn.Linear(int(in_ch1), int(in_ch2), bias=False)
        _init_modules(self)

    def __call__(self, x: mx.array) -> mx.array:
        return self.w(x)


class ReturnEMA:
    """Running 5th/95th percentile EMA (non-trainable state, 1:1 port)."""

    def __init__(self, alpha: float = 1e-2):
        self.alpha = float(alpha)
        self.range = mx.array([0.05, 0.95], dtype=mx.float32)
        self.ema_vals = mx.zeros((2,), dtype=mx.float32)

    def __call__(self, x: mx.array) -> tuple[mx.array, mx.array]:
        flat = mx.reshape(mx.stop_gradient(x), (-1,))
        srt = mx.sort(flat)
        n = srt.shape[0]
        pos = self.range * (n - 1)
        lo = mx.clip(mx.floor(pos).astype(mx.int32), a_min=0, a_max=n - 1)
        hi = mx.clip(mx.ceil(pos).astype(mx.int32), a_min=0, a_max=n - 1)
        frac = pos - mx.floor(pos)
        x_quantile = srt[lo] + (srt[hi] - srt[lo]) * frac
        self.ema_vals = self.alpha * mx.stop_gradient(x_quantile) + (1.0 - self.alpha) * self.ema_vals
        scale = mx.clip(self.ema_vals[1] - self.ema_vals[0], a_min=1.0, a_max=None)
        offset = self.ema_vals[0]
        return mx.stop_gradient(offset), mx.stop_gradient(scale)
