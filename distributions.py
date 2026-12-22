"""1:1 MLX port of r2dreamer-main/distributions.py."""

import math
import numpy as np
import mlx.core as mx
import mlx.nn as nn

from tools import to_f32, to_i32

_F32_MIN = float(np.finfo(np.float32).min)


def _one_hot(idx: mx.array, num_classes: int, dtype=mx.float32) -> mx.array:
    return (mx.expand_dims(idx.astype(mx.int32), -1) == mx.arange(num_classes, dtype=mx.int32)).astype(dtype)


def _split_by_sizes(x: mx.array, sizes, axis: int = -1):
    if len(sizes) == 1:
        return [x]
    indices = []
    acc = 0
    for s in sizes[:-1]:
        acc += int(s)
        indices.append(acc)
    return mx.split(x, indices, axis=axis)


def symlog(x: mx.array) -> mx.array:
    return mx.sign(x) * mx.log1p(mx.abs(x))


def symexp(x: mx.array) -> mx.array:
    return mx.sign(x) * mx.expm1(mx.abs(x))


def unimix_logits(logits: mx.array, ratio: float) -> mx.array:
    """Mix `ratio` of a uniform into the categorical, returning log-probabilities."""
    probs = mx.softmax(to_f32(logits), axis=-1)
    probs = probs * (1.0 - ratio) + mx.ones_like(probs, dtype=mx.float32) * (ratio / probs.shape[-1])
    return mx.log(probs)


class OneHotDist:
    """1:1 port of OneHotDist (OneHotCategorical with unimix + straight-through)."""

    def __init__(self, logits: mx.array, unimix_ratio: float = 0.0):
        self.logits = nn.log_softmax(unimix_logits(logits, unimix_ratio), axis=-1)
        self.probs = mx.softmax(self.logits, axis=-1)

    @property
    def mean(self) -> mx.array:
        return self.probs

    @property
    def mode(self) -> mx.array:
        probs = mx.softmax(self.logits, axis=-1)
        idx = mx.argmax(mx.stop_gradient(self.logits), axis=-1)
        value = _one_hot(idx, self.logits.shape[-1], dtype=probs.dtype)
        return mx.stop_gradient(value) + (probs - mx.stop_gradient(probs))

    def rsample(self, sample_shape=(), temperature: float = 1.0, key: mx.array | None = None) -> mx.array:
        probs = mx.softmax(self.logits, axis=-1)
        idx = mx.random.categorical(mx.stop_gradient(self.logits), axis=-1, key=key)
        value = _one_hot(idx, probs.shape[-1], dtype=probs.dtype)
        return mx.stop_gradient(value) + (probs - mx.stop_gradient(probs))

    def sample(self, **kwargs):
        raise NotImplementedError

    def log_prob(self, value: mx.array) -> mx.array:
        return mx.sum(value * self.logits, axis=-1)

    def entropy(self) -> mx.array:
        logits = mx.clip(self.logits, a_min=_F32_MIN, a_max=None)
        return -mx.sum(logits * self.probs, axis=-1)


class MultiOneHotDist:
    def __init__(self, logits: mx.array, shape, unimix_ratio: float = 0.0):
        self.shape = tuple(int(s) for s in shape)
        splits = _split_by_sizes(logits, self.shape, axis=-1)
        self.onehots = [OneHotDist(s, unimix_ratio=unimix_ratio) for s in splits]

    @property
    def mode(self) -> mx.array:
        return mx.concatenate([dist.mode for dist in self.onehots], axis=-1)

    def rsample(self, sample_shape=(), key: mx.array | None = None) -> mx.array:
        if key is not None:
            keys = mx.random.split(key, len(self.onehots))
            return mx.concatenate([dist.rsample(key=k) for dist, k in zip(self.onehots, keys)], axis=-1)
        return mx.concatenate([dist.rsample() for dist in self.onehots], axis=-1)

    def sample(self, **kwargs):
        raise NotImplementedError

    def log_prob(self, value: mx.array) -> mx.array:
        splits = _split_by_sizes(value, self.shape, axis=-1)
        return sum(dist.log_prob(s) for dist, s in zip(self.onehots, splits))

    def entropy(self) -> mx.array:
        return sum(dist.entropy() for dist in self.onehots)


class TwoHot:
    def __init__(self, logits: mx.array, bins: mx.array, squash=None, unsquash=None):
        self.logits = to_f32(logits)
        self.bins = bins.astype(mx.float32) if isinstance(bins, mx.array) else mx.array(bins, dtype=mx.float32)
        assert self.logits.shape[-1] == self.bins.shape[0], (self.logits.shape, self.bins.shape)
        self.probs = mx.softmax(self.logits, axis=-1)
        self.squash = squash if squash is not None else (lambda x: x)
        self.unsquash = unsquash if unsquash is not None else (lambda x: x)

    def mode(self) -> mx.array:
        n = self.logits.shape[-1]
        m = n // 2
        p_lo = self.probs[..., :m]
        p_hi = self.probs[..., n - m :][..., ::-1]
        wavg = mx.sum((p_lo - p_hi) * self.bins[..., :m], axis=-1, keepdims=True)
        if n % 2 == 1:
            wavg = wavg + self.probs[..., m : m + 1] * self.bins[..., m : m + 1]
        return self.unsquash(wavg)

    def log_prob(self, target: mx.array) -> mx.array:
        assert target.dtype == self.probs.dtype, (target.dtype, self.probs.dtype)
        target = mx.squeeze(target, axis=-1)
        target_squashed = mx.stop_gradient(self.squash(target))
        num_bins = self.bins.shape[0]
        below = mx.sum((self.bins <= mx.expand_dims(target_squashed, -1)).astype(mx.int32), axis=-1) - 1
        above = num_bins - mx.sum((self.bins > mx.expand_dims(target_squashed, -1)).astype(mx.int32), axis=-1)
        below = mx.clip(below, a_min=0, a_max=num_bins - 1)
        above = mx.clip(above, a_min=0, a_max=num_bins - 1)
        equal = below == above
        dist_to_below = mx.where(
            equal,
            mx.array(1.0, dtype=mx.float32),
            mx.abs(self.bins[below] - target_squashed),
        )
        dist_to_above = mx.where(
            equal,
            mx.array(1.0, dtype=mx.float32),
            mx.abs(self.bins[above] - target_squashed),
        )
        total = dist_to_below + dist_to_above
        weight_below = dist_to_above / total
        weight_above = dist_to_below / total
        oh_below = _one_hot(below, num_bins, dtype=mx.float32)
        oh_above = _one_hot(above, num_bins, dtype=mx.float32)
        mixed_target = oh_below * mx.expand_dims(weight_below, -1) + oh_above * mx.expand_dims(weight_above, -1)
        log_pred = self.logits - mx.logsumexp(self.logits, axis=-1, keepdims=True)
        return mx.sum(mixed_target * log_pred, axis=-1)


class MSEDist:
    def __init__(self, mode: mx.array, agg: str = "sum"):
        self._mode = to_f32(mode)
        self._agg = agg

    def mode(self) -> mx.array:
        return self._mode

    def mean(self) -> mx.array:
        return self._mode

    def log_prob(self, value: mx.array) -> mx.array:
        assert self._mode.shape == value.shape, (self._mode.shape, value.shape)
        assert self._mode.dtype == value.dtype, (self._mode.dtype, value.dtype)
        distance = (self._mode - value) ** 2
        axes = tuple(range(2, distance.ndim))
        if self._agg == "mean":
            loss = mx.mean(distance, axis=axes) if axes else mx.mean(distance)
        elif self._agg == "sum":
            loss = mx.sum(distance, axis=axes) if axes else mx.sum(distance)
        else:
            raise NotImplementedError(self._agg)
        return -loss


class SymlogDist:
    def __init__(self, mode: mx.array, dist: str = "mse", agg: str = "sum", tol: float = 1e-8):
        self._mode = to_f32(mode)
        self._dist = dist
        self._agg = agg
        self._tol = tol

    def mode(self) -> mx.array:
        return symexp(self._mode)

    def mean(self) -> mx.array:
        return symexp(self._mode)

    def log_prob(self, value: mx.array) -> mx.array:
        assert self._mode.shape == value.shape, (self._mode.shape, value.shape)
        assert self._mode.dtype == value.dtype, (self._mode.dtype, value.dtype)
        if self._dist == "mse":
            distance = (self._mode - symlog(value)) ** 2.0
            distance = mx.where(distance < self._tol, mx.zeros_like(distance), distance)
        elif self._dist == "abs":
            distance = mx.abs(self._mode - symlog(value))
            distance = mx.where(distance < self._tol, mx.zeros_like(distance), distance)
        else:
            raise NotImplementedError(self._dist)
        axes = tuple(range(2, distance.ndim))
        if self._agg == "mean":
            loss = mx.mean(distance, axis=axes) if axes else mx.mean(distance)
        elif self._agg == "sum":
            loss = mx.sum(distance, axis=axes) if axes else mx.sum(distance)
        else:
            raise NotImplementedError(self._agg)
        return -loss


class Normal:
    """Minimal equivalent of torch.distributions.Normal."""

    def __init__(self, loc: mx.array, scale: mx.array):
        self.loc = to_f32(loc)
        self.scale = to_f32(scale)

    @property
    def mean(self) -> mx.array:
        return self.loc

    @property
    def mode(self) -> mx.array:
        return self.loc

    def rsample(self, sample_shape=(), key: mx.array | None = None) -> mx.array:
        shape = tuple(sample_shape) + self.loc.shape
        eps = mx.random.normal(shape=shape, dtype=mx.float32, key=key)
        return self.loc + eps * self.scale

    def log_prob(self, value: mx.array) -> mx.array:
        var = self.scale ** 2
        log_scale = mx.log(self.scale)
        return -((value - self.loc) ** 2) / (2.0 * var) - log_scale - math.log(math.sqrt(2.0 * math.pi))

    def entropy(self) -> mx.array:
        return 0.5 + 0.5 * math.log(2.0 * math.pi) + mx.log(self.scale)


class Bernoulli:
    """Minimal equivalent of torch.distributions.Bernoulli(logits=...)."""

    def __init__(self, logits: mx.array):
        self.logits = to_f32(logits)
        self.probs = mx.sigmoid(self.logits)

    @property
    def mean(self) -> mx.array:
        return self.probs

    @property
    def mode(self) -> mx.array:
        return (self.probs >= 0.5).astype(mx.float32)

    def _neg_bce_with_logits(self, target: mx.array) -> mx.array:
        max_val = mx.maximum(-self.logits, 0.0)
        return -((1.0 - target) * self.logits + max_val + mx.log(mx.exp(-max_val) + mx.exp(-self.logits - max_val)))

    def log_prob(self, value: mx.array) -> mx.array:
        return self._neg_bce_with_logits(value)

    def entropy(self) -> mx.array:
        return -self._neg_bce_with_logits(self.probs)


class Independent:
    """Minimal equivalent of torch.distributions.Independent."""

    def __init__(self, base_dist, reinterpreted_batch_ndims: int):
        self._base_dist = base_dist
        self._reinterpreted_batch_ndims = int(reinterpreted_batch_ndims)

    def __getattr__(self, name):
        return getattr(self._base_dist, name)

    @property
    def mean(self) -> mx.array:
        return self._base_dist.mean

    @property
    def mode(self) -> mx.array:
        return self._base_dist.mode

    def rsample(self, sample_shape=(), key: mx.array | None = None) -> mx.array:
        return self._base_dist.rsample(sample_shape=sample_shape, key=key)

    def log_prob(self, value: mx.array) -> mx.array:
        lp = self._base_dist.log_prob(value)
        if self._reinterpreted_batch_ndims == 0:
            return lp
        axes = tuple(range(lp.ndim - self._reinterpreted_batch_ndims, lp.ndim))
        return mx.sum(lp, axis=axes)

    def entropy(self) -> mx.array:
        ent = self._base_dist.entropy()
        if self._reinterpreted_batch_ndims == 0:
            return ent
        axes = tuple(range(ent.ndim - self._reinterpreted_batch_ndims, ent.ndim))
        return mx.sum(ent, axis=axes)


class Bound:
    def __init__(self, dist):
        self._dist = dist

    def __getattr__(self, name):
        return getattr(self._dist, name)

    def entropy(self) -> mx.array:
        return self._dist.entropy()

    @property
    def mode(self) -> mx.array:
        out = self._dist.mean
        return out / mx.stop_gradient(mx.clip(mx.abs(out), a_min=1.0, a_max=None))

    def sample(self, sample_shape=(), key: mx.array | None = None) -> mx.array:
        out = self._dist.rsample(sample_shape=sample_shape, key=key)
        return out / mx.stop_gradient(mx.clip(mx.abs(out), a_min=1.0, a_max=None))

    def log_prob(self, x: mx.array) -> mx.array:
        return self._dist.log_prob(x)


def bounded_normal(x: mx.array, min_std: float, max_std: float, **kwargs) -> Independent:
    mean, std = mx.split(x, 2, axis=-1)
    std = (max_std - min_std) * mx.sigmoid(std + 2.0) + min_std
    return Independent(Normal(mx.tanh(to_f32(mean)), to_f32(std)), 1)


def normal_std_fixed(mean: mx.array, std: mx.array, **kwargs) -> Bound:
    return Bound(Independent(Normal(to_f32(mean), to_f32(std)), 1))


def onehot(mean: mx.array, unimix_ratio: float, **kwargs) -> OneHotDist:
    return OneHotDist(to_f32(mean), unimix_ratio=unimix_ratio)


def multi_onehot(mean: mx.array, unimix_ratio: float, shape, **kwargs) -> MultiOneHotDist:
    return MultiOneHotDist(to_f32(mean), shape, unimix_ratio=unimix_ratio)


def binary(logits: mx.array, **kwargs) -> Independent:
    return Independent(Bernoulli(logits=to_f32(logits)), 1)


def symexp_twohot(logits: mx.array, bin_num: int, **kwargs) -> TwoHot:
    if bin_num % 2 == 1:
        half = mx.linspace(-20.0, 0.0, (bin_num - 1) // 2 + 1, dtype=mx.float32)
        half = symexp(half)
        bins = mx.concatenate([half, -half[:-1][::-1]], axis=0)
    else:
        half = mx.linspace(-20.0, 0.0, bin_num // 2, dtype=mx.float32)
        half = symexp(half)
        bins = mx.concatenate([half, -half[::-1]], axis=0)
    return TwoHot(to_f32(logits), bins)


def symlog_mse(logits: mx.array, **kwargs) -> SymlogDist:
    return SymlogDist(to_f32(logits))


def mse(logits: mx.array, **kwargs) -> MSEDist:
    return MSEDist(to_f32(logits))


def identity(logits: mx.array, **kwargs) -> mx.array:
    return logits


def kl(logits_left: mx.array, logits_right: mx.array) -> mx.array:
    logprob_left = nn.log_softmax(logits_left, axis=-1)
    logprob_right = nn.log_softmax(logits_right, axis=-1)
    prob = mx.softmax(logits_left, axis=-1)
    return mx.sum(prob * (logprob_left - logprob_right), axis=-1)
