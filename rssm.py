"""1:1 MLX port of r2dreamer-main/rssm.py.

Note: In MLX nn.Module, attributes starting with '_' are excluded from
parameters()/trainable_parameters(). Trainable submodules therefore omit the
leading underscore (deter_net, obs_net, img_net, dyn_in0..2, dyn_hid, dyn_gru).
"""

import mlx.core as mx
import mlx.nn as nn

import distributions as dists
from networks import BlockLinear, LambdaLayer, _get_act, _init_modules
from tools import rpad


class Deter(nn.Module):
    def __init__(self, deter: int, stoch: int, act_dim: int, hidden: int, blocks: int, dynlayers: int, act: str = "SiLU"):
        super().__init__()
        self.blocks = int(blocks)
        self.dynlayers = int(dynlayers)
        act_cls = _get_act(act)
        self.dyn_in0 = nn.Sequential(nn.Linear(deter, hidden, bias=True), nn.RMSNorm(hidden, eps=1e-4), act_cls())
        self.dyn_in1 = nn.Sequential(nn.Linear(stoch, hidden, bias=True), nn.RMSNorm(hidden, eps=1e-4), act_cls())
        self.dyn_in2 = nn.Sequential(nn.Linear(act_dim, hidden, bias=True), nn.RMSNorm(hidden, eps=1e-4), act_cls())

        dyn_hid_layers = []
        in_ch = (3 * hidden + deter // self.blocks) * self.blocks
        for _ in range(self.dynlayers):
            dyn_hid_layers.append(BlockLinear(in_ch, deter, self.blocks))
            dyn_hid_layers.append(nn.RMSNorm(deter, eps=1e-4))
            dyn_hid_layers.append(act_cls())
            in_ch = deter
        self.dyn_hid = nn.Sequential(*dyn_hid_layers)
        self.dyn_gru = BlockLinear(in_ch, 3 * deter, self.blocks)
        self.flat2group = lambda x: mx.reshape(x, (*x.shape[:-1], self.blocks, -1))
        self.group2flat = lambda x: mx.reshape(x, (*x.shape[:-2], -1))

    def __call__(self, stoch: mx.array, deter: mx.array, action: mx.array) -> mx.array:
        B = action.shape[0]
        stoch = mx.reshape(stoch, (B, -1))
        action = action / mx.stop_gradient(mx.clip(mx.abs(action), a_min=1.0, a_max=None))

        x0 = self.dyn_in0(deter)
        x1 = self.dyn_in1(stoch)
        x2 = self.dyn_in2(action)

        x = mx.concatenate([x0, x1, x2], axis=-1)
        x = mx.broadcast_to(mx.expand_dims(x, -2), (x.shape[0], self.blocks, x.shape[-1]))
        x = self.group2flat(mx.concatenate([self.flat2group(deter), x], axis=-1))

        x = self.dyn_hid(x)
        x = self.dyn_gru(x)

        gates = mx.split(self.flat2group(x), 3, axis=-1)
        reset, cand, update = (self.group2flat(g) for g in gates)
        reset = mx.sigmoid(reset)
        cand = mx.tanh(reset * cand)
        update = mx.sigmoid(update - 1.0)
        return update * cand + (1.0 - update) * deter


class RSSM(nn.Module):
    def __init__(self, config, embed_size: int, act_dim: int):
        super().__init__()
        self._stoch = int(config.stoch)
        self._deter = int(config.deter)
        self._hidden = int(config.hidden)
        self._discrete = int(config.discrete)
        act_cls = _get_act(config.act)
        self._unimix_ratio = float(config.unimix_ratio)
        self._initial = str(config.initial)
        self._act_dim = int(act_dim)
        self._obs_layers = int(config.obs_layers)
        self._img_layers = int(config.img_layers)
        self._dyn_layers = int(config.dyn_layers)
        self._blocks = int(config.blocks)
        self.flat_stoch = self._stoch * self._discrete
        self.feat_size = self.flat_stoch + self._deter

        self.deter_net = Deter(
            self._deter,
            self.flat_stoch,
            self._act_dim,
            self._hidden,
            blocks=self._blocks,
            dynlayers=self._dyn_layers,
            act=config.act,
        )

        obs_layers = []
        inp_dim = self._deter + int(embed_size)
        for _ in range(self._obs_layers):
            obs_layers.append(nn.Linear(inp_dim, self._hidden, bias=True))
            obs_layers.append(nn.RMSNorm(self._hidden, eps=1e-4))
            obs_layers.append(act_cls())
            inp_dim = self._hidden
        obs_layers.append(nn.Linear(inp_dim, self._stoch * self._discrete, bias=True))
        obs_layers.append(LambdaLayer(lambda x: mx.reshape(x, (*x.shape[:-1], self._stoch, self._discrete))))
        self.obs_net = nn.Sequential(*obs_layers)

        img_layers = []
        inp_dim = self._deter
        for _ in range(self._img_layers):
            img_layers.append(nn.Linear(inp_dim, self._hidden, bias=True))
            img_layers.append(nn.RMSNorm(self._hidden, eps=1e-4))
            img_layers.append(act_cls())
            inp_dim = self._hidden
        img_layers.append(nn.Linear(inp_dim, self._stoch * self._discrete, bias=True))
        img_layers.append(LambdaLayer(lambda x: mx.reshape(x, (*x.shape[:-1], self._stoch, self._discrete))))
        self.img_net = nn.Sequential(*img_layers)

        _init_modules(self)

    def initial(self, batch_size: int) -> tuple[mx.array, mx.array]:
        deter = mx.zeros((batch_size, self._deter), dtype=mx.float32)
        stoch = mx.zeros((batch_size, self._stoch, self._discrete), dtype=mx.float32)
        return stoch, deter

    def observe(self, embed: mx.array, action: mx.array, initial, reset: mx.array, key: mx.array | None = None, sample_fn=None):
        L = action.shape[1]
        stoch, deter = initial
        keys = mx.random.split(key, L) if (key is not None and sample_fn is None) else [None] * L
        stochs, deters, logits = [], [], []
        for i in range(L):
            stoch, deter, logit = self.obs_step(
                stoch, deter, action[:, i], embed[:, i], reset[:, i], key=keys[i], sample_fn=sample_fn
            )
            stochs.append(stoch)
            deters.append(deter)
            logits.append(logit)
        return mx.stack(stochs, axis=1), mx.stack(deters, axis=1), mx.stack(logits, axis=1)

    def obs_step(self, stoch: mx.array, deter: mx.array, prev_action: mx.array, embed: mx.array, reset: mx.array, key: mx.array | None = None, sample_fn=None):
        reset_bool = reset.astype(mx.bool_)
        stoch = mx.where(rpad(reset_bool, stoch.ndim - reset_bool.ndim), mx.zeros_like(stoch), stoch)
        deter = mx.where(rpad(reset_bool, deter.ndim - reset_bool.ndim), mx.zeros_like(deter), deter)
        prev_action = mx.where(rpad(reset_bool, prev_action.ndim - reset_bool.ndim), mx.zeros_like(prev_action), prev_action)

        deter = self.deter_net(stoch, deter, prev_action)
        x = mx.concatenate([deter, embed], axis=-1)
        logit = self.obs_net(x)
        dist = self.get_dist(logit)
        stoch = sample_fn(dist) if sample_fn is not None else dist.rsample(key=key)
        return stoch, deter, logit

    def img_step(self, stoch: mx.array, deter: mx.array, prev_action: mx.array, key: mx.array | None = None, sample_fn=None):
        deter = self.deter_net(stoch, deter, prev_action)
        stoch, _ = self.prior(deter, key=key, sample_fn=sample_fn)
        return stoch, deter

    def prior(self, deter: mx.array, key: mx.array | None = None, sample_fn=None):
        logit = self.img_net(deter)
        dist = self.get_dist(logit)
        stoch = sample_fn(dist) if sample_fn is not None else dist.rsample(key=key)
        return stoch, logit

    def imagine_with_action(self, stoch: mx.array, deter: mx.array, actions: mx.array, key: mx.array | None = None, sample_fn=None):
        L = actions.shape[1]
        keys = mx.random.split(key, L) if (key is not None and sample_fn is None) else [None] * L
        stochs, deters = [], []
        for i in range(L):
            stoch, deter = self.img_step(stoch, deter, actions[:, i], key=keys[i], sample_fn=sample_fn)
            stochs.append(stoch)
            deters.append(deter)
        return mx.stack(stochs, axis=1), mx.stack(deters, axis=1)

    def get_feat(self, stoch: mx.array, deter: mx.array) -> mx.array:
        stoch = mx.reshape(stoch, (*stoch.shape[:-2], self._stoch * self._discrete))
        return mx.concatenate([stoch, deter], axis=-1)

    def get_dist(self, logit: mx.array) -> dists.Independent:
        return dists.Independent(dists.OneHotDist(logit, unimix_ratio=self._unimix_ratio), 1)

    def kl_loss(self, post_logit: mx.array, prior_logit: mx.array, free: float) -> tuple[mx.array, mx.array]:
        post_logit = dists.unimix_logits(post_logit, self._unimix_ratio)
        prior_logit = dists.unimix_logits(prior_logit, self._unimix_ratio)
        rep_loss = mx.sum(dists.kl(post_logit, mx.stop_gradient(prior_logit)), axis=-1)
        dyn_loss = mx.sum(dists.kl(mx.stop_gradient(post_logit), prior_logit), axis=-1)
        rep_loss = mx.clip(rep_loss, a_min=free, a_max=None)
        dyn_loss = mx.clip(dyn_loss, a_min=free, a_max=None)
        return dyn_loss, rep_loss
