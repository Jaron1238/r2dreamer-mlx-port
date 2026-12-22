"""1:1 MLX port of r2dreamer-main/dreamer.py (r2dreamer path, float32, optional mx.compile)."""

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten, tree_map, tree_unflatten

import networks
import rssm
import tools
from networks import Projector
from optim import LaProp, clip_grad_agc
from tools import to_f32

MAX_CONSECUTIVE_NONFINITE = 1000


class Dreamer(nn.Module):
    def __init__(self, config, obs_space, act_space):
        super().__init__()
        if str(config.rep_loss) != "r2dreamer":
            raise NotImplementedError(f"This lean MLX port implements only rep_loss='r2dreamer', got {config.rep_loss!r}.")

        self.act_entropy = float(config.act_entropy)
        self.kl_free = float(config.kl_free)
        self.imag_horizon = int(config.imag_horizon)
        self.horizon = int(config.horizon)
        self.lamb = float(config.lamb)
        self.act_dim = act_space.n if hasattr(act_space, "n") else sum(act_space.shape)
        self.rep_loss = "r2dreamer"
        self.barlow_lambd = float(config.r2dreamer.lambd)

        self._use_compile = bool(getattr(config, "compile", False))
        self._compiled_step = None
        self._compiled_det_entry = None
        self._param_paths = None
        self._slow_paths = None
        self._compile_rng_key = mx.random.key(0)

        shapes = {k: tuple(v.shape) for k, v in obs_space.spaces.items()}
        self.encoder = networks.MultiEncoder(config.encoder, shapes)
        self.embed_size = self.encoder.out_dim
        self.rssm = rssm.RSSM(config.rssm, self.embed_size, self.act_dim)
        self.reward = networks.MLPHead(config.reward, self.rssm.feat_size)
        self.cont = networks.MLPHead(config.cont, self.rssm.feat_size)

        config.actor.shape = (act_space.n,) if hasattr(act_space, "n") else tuple(map(int, act_space.shape))
        self.act_discrete = False
        if hasattr(act_space, "multi_discrete"):
            config.actor.dist = config.actor.dist.multi_disc
            self.act_discrete = True
        elif hasattr(act_space, "discrete"):
            config.actor.dist = config.actor.dist.disc
            self.act_discrete = True
        else:
            config.actor.dist = config.actor.dist.cont

        self.actor = networks.MLPHead(config.actor, self.rssm.feat_size)
        self.value = networks.MLPHead(config.critic, self.rssm.feat_size)
        self.slow_target_update = int(config.slow_target_update)
        self.slow_target_fraction = float(config.slow_target_fraction)
        # Leading '_' keeps _slow_value excluded from Dreamer.trainable_parameters() in MLX.
        self._slow_value = networks.MLPHead(config.critic, self.rssm.feat_size)
        self._slow_value.update(tree_map(lambda a: mx.array(a), self.value.parameters()))
        self._slow_value.freeze()
        self._slow_value_updates = 0

        self.prj = Projector(self.rssm.feat_size, self.embed_size)

        self.return_ema = networks.ReturnEMA()
        self._loss_scales = dict(config.loss_scales)
        self._log_grads = bool(config.log_grads)
        self._agc_clip = float(config.agc)
        self._agc_pmin = float(config.pmin)
        self._base_lr = float(config.lr)
        self._warmup = int(config.warmup) if config.warmup else 0
        self._sched_step = 0
        self._optimizer = LaProp(
            lr=self._base_lr,
            betas=(float(config.beta1), float(config.beta2)),
            eps=float(config.eps),
        )
        self._nf_tensors = 0
        self._nf_skipped = 0
        self._nf_streak = 0

    def _get_lr(self) -> float:
        if self._warmup:
            return self._base_lr * min(1.0, (self._sched_step + 1) / self._warmup)
        return self._base_lr

    def _update_slow_target(self) -> None:
        if self._slow_value_updates % self.slow_target_update == 0:
            mix = self.slow_target_fraction
            updated = tree_map(
                lambda v, s: mx.stop_gradient(mix * v + (1.0 - mix) * s),
                self.value.parameters(),
                self._slow_value.parameters(),
            )
            self._slow_value.update(updated)
        self._slow_value_updates += 1

    def preprocess(self, data: dict) -> dict:
        out = dict(data)
        if "image" in out:
            out["image"] = to_f32(out["image"]) / 255.0
        return out

    def get_initial_state(self, B: int) -> dict:
        stoch, deter = self.rssm.initial(B)
        action = mx.zeros((B, self.act_dim), dtype=mx.float32)
        return {"stoch": stoch, "deter": deter, "prev_action": action}

    def act(self, obs: dict, state: dict, eval: bool = False, key: mx.array | None = None):
        p_obs = self.preprocess(obs)
        embed = mx.stop_gradient(self.encoder(p_obs))
        stoch, deter, _ = self.rssm.obs_step(
            state["stoch"], state["deter"], state["prev_action"], embed, obs["is_first"], key=key
        )
        feat = mx.stop_gradient(self.rssm.get_feat(stoch, deter))
        action_dist = self.actor(feat)
        action = action_dist.mode if eval else action_dist.rsample(key=key)
        action = mx.stop_gradient(action)
        return action, {"stoch": mx.stop_gradient(stoch), "deter": mx.stop_gradient(deter), "prev_action": action}

    def _imagine(self, start, imag_horizon: int, key: mx.array | None = None, sample_fn=None):
        feats = []
        actions = []
        stoch, deter = start
        keys = mx.random.split(key, imag_horizon * 2) if (key is not None and sample_fn is None) else [None] * (imag_horizon * 2)
        for i in range(imag_horizon):
            feat = mx.stop_gradient(self.rssm.get_feat(stoch, deter))
            act_dist = self.actor(feat)
            action = mx.stop_gradient(sample_fn(act_dist) if sample_fn is not None else act_dist.rsample(key=keys[2 * i]))
            feats.append(feat)
            actions.append(action)
            stoch, deter = self.rssm.img_step(stoch, deter, action, key=keys[2 * i + 1], sample_fn=sample_fn)
            stoch, deter = mx.stop_gradient(stoch), mx.stop_gradient(deter)
        return mx.stack(feats, axis=1), mx.stack(actions, axis=1)

    def _lambda_return(self, last, term, reward, value, boot, disc: float, lamb: float) -> mx.array:
        assert last.shape == term.shape == reward.shape == value.shape == boot.shape
        live = (1.0 - to_f32(term))[:, 1:] * disc
        cont = (1.0 - to_f32(last))[:, 1:] * lamb
        interm = reward[:, 1:] + (1.0 - cont) * live * boot[:, 1:]
        out = [boot[:, -1]]
        for i in reversed(range(live.shape[1])):
            out.append(interm[:, i] + live[:, i] * cont[:, i] * out[-1])
        return mx.stack(list(reversed(out))[:-1], axis=1)

    def _compute_losses(self, data: dict, initial, key: mx.array | None = None, sample_fn=None):
        losses = {}
        metrics = {}
        B, T = data["action"].shape[:2]

        k_obs, k_img = (mx.random.split(key, 2) if (key is not None and sample_fn is None) else (None, None))

        embed = self.encoder(data)
        post_stoch, post_deter, post_logit = self.rssm.observe(
            embed, data["action"], initial, data["is_first"], key=k_obs, sample_fn=sample_fn
        )
        _, prior_logit = self.rssm.prior(post_deter, sample_fn=sample_fn)
        dyn_loss, rep_loss = self.rssm.kl_loss(post_logit, prior_logit, self.kl_free)
        losses["dyn"] = mx.mean(dyn_loss)
        losses["rep"] = mx.mean(rep_loss)

        feat = self.rssm.get_feat(post_stoch, post_deter)
        x1 = self.prj(mx.reshape(feat, (B * T, -1)))
        x2 = mx.stop_gradient(mx.reshape(embed, (B * T, -1)))
        x1_norm = (x1 - mx.mean(x1, axis=0)) / (mx.std(x1, axis=0, ddof=1) + 1e-8)
        x2_norm = (x2 - mx.mean(x2, axis=0)) / (mx.std(x2, axis=0, ddof=1) + 1e-8)
        c = mx.matmul(x1_norm.T, x2_norm) / (B * T)
        invariance_loss = mx.sum((mx.diag(c) - 1.0) ** 2)
        off_diag_mask = 1.0 - mx.eye(x1.shape[-1], dtype=mx.float32)
        redundancy_loss = mx.sum((c * off_diag_mask) ** 2)
        losses["barlow"] = invariance_loss + self.barlow_lambd * redundancy_loss

        losses["rew"] = mx.mean(-self.reward(feat).log_prob(to_f32(data["reward"])))
        cont_tar = 1.0 - to_f32(data["is_terminal"])
        losses["con"] = mx.mean(-self.cont(feat).log_prob(cont_tar))

        metrics["dyn_entropy"] = mx.stop_gradient(mx.mean(self.rssm.get_dist(prior_logit).entropy()))
        metrics["rep_entropy"] = mx.stop_gradient(mx.mean(self.rssm.get_dist(post_logit).entropy()))

        start = (
            mx.stop_gradient(mx.reshape(post_stoch, (-1, *post_stoch.shape[2:]))),
            mx.stop_gradient(mx.reshape(post_deter, (-1, *post_deter.shape[2:]))),
        )
        imag_feat, imag_action = self._imagine(start, self.imag_horizon + 1, key=k_img, sample_fn=sample_fn)
        imag_feat = mx.stop_gradient(imag_feat)
        imag_action = mx.stop_gradient(imag_action)

        imag_reward = mx.stop_gradient(self.reward(imag_feat).mode())
        imag_cont = mx.stop_gradient(self.cont(imag_feat).mean)
        imag_value = mx.stop_gradient(self.value(imag_feat).mode())
        imag_slow_value = mx.stop_gradient(self._slow_value(imag_feat).mode())
        disc = 1.0 - 1.0 / self.horizon
        weight = mx.stop_gradient(mx.cumprod(imag_cont * disc, axis=1))
        last = mx.zeros_like(imag_cont)
        term = 1.0 - imag_cont
        ret = mx.stop_gradient(self._lambda_return(last, term, imag_reward, imag_value, imag_value, disc, self.lamb))
        ret_offset, ret_scale = self.return_ema(ret)
        adv = mx.stop_gradient((ret - imag_value[:, :-1]) / ret_scale)

        policy = self.actor(imag_feat)
        logpi = mx.expand_dims(policy.log_prob(imag_action)[:, :-1], -1)
        entropy = mx.expand_dims(policy.entropy()[:, :-1], -1)
        losses["policy"] = mx.mean(weight[:, :-1] * -(logpi * adv + self.act_entropy * entropy))

        imag_value_dist = self.value(imag_feat)
        tar_padded = mx.stop_gradient(mx.concatenate([ret, mx.zeros_like(ret[:, -1:])], axis=1))
        losses["value"] = mx.mean(
            weight[:, :-1]
            * mx.expand_dims(
                (-imag_value_dist.log_prob(tar_padded) - imag_value_dist.log_prob(imag_slow_value))[:, :-1], -1
            )
        )

        r_last = to_f32(data["is_last"])
        r_term = to_f32(data["is_terminal"])
        r_rew = to_f32(data["reward"])
        boot = mx.stop_gradient(mx.reshape(ret[:, 0], (B, T, 1)))
        r_val = mx.stop_gradient(self.value(feat).mode())
        r_slow_val = mx.stop_gradient(self._slow_value(feat).mode())
        r_weight = 1.0 - r_last
        r_ret = mx.stop_gradient(self._lambda_return(r_last, r_term, r_rew, r_val, boot, disc, self.lamb))
        r_ret_padded = mx.stop_gradient(mx.concatenate([r_ret, mx.zeros_like(r_ret[:, -1:])], axis=1))

        value_dist = self.value(feat)
        losses["repval"] = mx.mean(
            r_weight[:, :-1]
            * mx.expand_dims(
                (-value_dist.log_prob(r_ret_padded) - value_dist.log_prob(r_slow_val))[:, :-1], -1
            )
        )

        total_loss = sum(v * self._loss_scales[k] for k, v in losses.items())

        metrics["ret"] = mx.stop_gradient(mx.mean((ret - ret_offset) / ret_scale))
        metrics["ret_005"] = mx.stop_gradient(self.return_ema.ema_vals[0])
        metrics["ret_095"] = mx.stop_gradient(self.return_ema.ema_vals[1])
        metrics["adv"] = mx.stop_gradient(mx.mean(adv))
        metrics["con"] = mx.stop_gradient(mx.mean(imag_cont))
        metrics["rew"] = mx.stop_gradient(mx.mean(imag_reward))
        metrics["val"] = mx.stop_gradient(mx.mean(imag_value))
        metrics["tar"] = mx.stop_gradient(mx.mean(ret))
        metrics["slowval"] = mx.stop_gradient(mx.mean(imag_slow_value))
        metrics["weight"] = mx.stop_gradient(mx.mean(weight))
        metrics["action_entropy"] = mx.stop_gradient(mx.mean(entropy))
        metrics.update(tools.tensorstats(mx.stop_gradient(imag_action), "action"))
        metrics.update(tools.tensorstats(r_ret, "ret_replay"))
        metrics.update(tools.tensorstats(r_val, "value_replay"))
        metrics.update(tools.tensorstats(r_slow_val, "slow_value_replay"))
        metrics.update({f"loss/{k}": mx.stop_gradient(v) for k, v in losses.items()})
        metrics["opt/loss"] = mx.stop_gradient(total_loss)
        return total_loss, (mx.stop_gradient(post_stoch), mx.stop_gradient(post_deter), metrics)

    def _init_opt_state_if_needed(self) -> None:
        flat_p = tree_flatten(self.trainable_parameters())
        self._param_paths = [k for k, _ in flat_p]
        self._slow_paths = [k for k, _ in tree_flatten(self._slow_value.parameters())]
        for k, p in flat_p:
            if k not in self._optimizer.state:
                self._optimizer.state[k] = {
                    "step": 0,
                    "exp_avg": mx.zeros_like(p),
                    "exp_avg_lr_1": 0.0,
                    "exp_avg_lr_2": 0.0,
                    "exp_avg_sq": mx.zeros_like(p),
                }

    def _build_compiled_step(self, sample_fn=None):
        beta1, beta2 = self._optimizer.betas
        eps = self._optimizer.eps
        wd = self._optimizer.weight_decay
        agc_clip = self._agc_clip
        agc_pmin = self._agc_pmin
        param_paths = self._param_paths
        slow_paths = self._slow_paths
        idx_by_path = {k: i for i, k in enumerate(param_paths)}
        slow_src_indices = [idx_by_path[f"value.{sk}"] for sk in slow_paths]

        def pure_step(
            p_list,
            slow_list,
            ema_vals,
            ea_list,
            easq_list,
            active_lr,
            step_size,
            bias_corr2,
            slow_mix,
            p_data,
            initial,
            key,
        ):
            new_slow_list = [
                mx.stop_gradient(slow_mix * p_list[src_i] + (1.0 - slow_mix) * s)
                for src_i, s in zip(slow_src_indices, slow_list)
            ]

            def loss_fn(pl):
                self.update(tree_unflatten(list(zip(param_paths, pl))))
                self._slow_value.update(tree_unflatten(list(zip(slow_paths, new_slow_list))))
                self.return_ema.ema_vals = ema_vals
                total_loss, (ps, pd, metrics) = self._compute_losses(p_data, initial, key=key, sample_fn=sample_fn)
                return total_loss, (ps, pd, self.return_ema.ema_vals, metrics)

            (_, (post_stoch, post_deter, cand_ema, metrics)), g_list = mx.value_and_grad(loss_fn)(p_list)

            g_sg = [mx.stop_gradient(g) for g in g_list]
            norms = [mx.linalg.norm(mx.reshape(g, (-1,))) for g in g_sg]
            n_bad = mx.sum((~mx.isfinite(mx.stack(norms))).astype(mx.int32))
            has_bad = n_bad > 0

            new_p_list, new_ea_list, new_easq_list = [], [], []
            for p, g, gn, ea, easq in zip(p_list, g_sg, norms, ea_list, easq_list):
                pnorm = mx.linalg.norm(mx.reshape(mx.stop_gradient(p), (-1,)))
                upper = agc_clip * mx.maximum(agc_pmin, pnorm)
                scale = 1.0 / mx.maximum(1.0, gn / upper)
                gc = g * scale

                easq_n = easq * beta2 + (1.0 - beta2) * (gc * gc)
                denom = mx.sqrt(easq_n / bias_corr2) + eps
                ea_n = ea * beta1 + (1.0 - beta1) * active_lr * (gc / denom)
                p_n = p - step_size * ea_n
                if wd != 0.0:
                    p_n = p_n - wd * p_n

                new_p_list.append(mx.where(has_bad, p, p_n))
                new_ea_list.append(mx.where(has_bad, ea, ea_n))
                new_easq_list.append(mx.where(has_bad, easq, easq_n))

            new_ema_vals = mx.where(has_bad, ema_vals, cand_ema)
            return (
                new_p_list,
                new_slow_list,
                new_ema_vals,
                new_ea_list,
                new_easq_list,
                post_stoch,
                post_deter,
                n_bad,
                metrics,
            )

        return mx.compile(pure_step)

    def _update_batch_compiled(self, p_data: dict, initial, key: mx.array | None = None, sample_fn=None):
        self._init_opt_state_if_needed()
        if sample_fn is None:
            if self._compiled_step is None:
                self._compiled_step = self._build_compiled_step(sample_fn=None)
            fn = self._compiled_step
        else:
            if self._compiled_det_entry is None or self._compiled_det_entry[0] is not sample_fn:
                self._compiled_det_entry = (sample_fn, self._build_compiled_step(sample_fn=sample_fn))
            fn = self._compiled_det_entry[1]

        if key is None:
            key, self._compile_rng_key = mx.random.split(self._compile_rng_key)

        flat_p = dict(tree_flatten(self.trainable_parameters()))
        flat_s = dict(tree_flatten(self._slow_value.parameters()))
        p_list = [flat_p[k] for k in self._param_paths]
        slow_list = [flat_s[k] for k in self._slow_paths]
        ea_list = [self._optimizer.state[k]["exp_avg"] for k in self._param_paths]
        easq_list = [self._optimizer.state[k]["exp_avg_sq"] for k in self._param_paths]

        beta1, beta2 = self._optimizer.betas
        lr = self._get_lr()
        ref_st = self._optimizer.state[self._param_paths[0]]
        next_lr1 = ref_st["exp_avg_lr_1"] * beta1 + (1.0 - beta1) * lr
        next_lr2 = ref_st["exp_avg_lr_2"] * beta2 + (1.0 - beta2)
        bc1 = next_lr1 / lr if lr != 0.0 else 1.0
        step_size = 1.0 / bc1
        slow_mix = self.slow_target_fraction if (self._slow_value_updates % self.slow_target_update == 0) else 0.0
        self._slow_value_updates += 1

        # Pass scalars as 0-D mx.arrays so MLX compiles exactly once across LR warmup!
        (
            new_p_list,
            new_slow_list,
            new_ema_vals,
            new_ea_list,
            new_easq_list,
            post_stoch,
            post_deter,
            n_bad_arr,
            metrics,
        ) = fn(
            p_list,
            slow_list,
            self.return_ema.ema_vals,
            ea_list,
            easq_list,
            mx.array(lr, dtype=mx.float32),
            mx.array(step_size, dtype=mx.float32),
            mx.array(next_lr2, dtype=mx.float32),
            mx.array(slow_mix, dtype=mx.float32),
            p_data,
            initial,
            key,
        )

        # Single sync at end of step
        mx.eval(
            new_p_list,
            new_slow_list,
            new_ema_vals,
            new_ea_list,
            new_easq_list,
            post_stoch,
            post_deter,
            n_bad_arr,
            metrics,
        )

        self.update(tree_unflatten(list(zip(self._param_paths, new_p_list))))
        self._slow_value.update(tree_unflatten(list(zip(self._slow_paths, new_slow_list))))
        self.return_ema.ema_vals = new_ema_vals
        for k, ea, easq in zip(self._param_paths, new_ea_list, new_easq_list):
            self._optimizer.state[k]["exp_avg"] = ea
            self._optimizer.state[k]["exp_avg_sq"] = easq

        n_bad = int(n_bad_arr.item())
        self._nf_tensors += n_bad
        if n_bad:
            self._nf_streak += 1
            self._nf_skipped += 1
            if self._nf_streak > MAX_CONSECUTIVE_NONFINITE:
                raise RuntimeError(
                    f"{self._nf_streak} consecutive updates had non-finite gradients "
                    f"(limit {MAX_CONSECUTIVE_NONFINITE}); refusing to continue."
                )
        else:
            self._nf_streak = 0
            self._sched_step += 1
            for k in self._param_paths:
                st = self._optimizer.state[k]
                st["step"] += 1
                st["exp_avg_lr_1"] = next_lr1
                st["exp_avg_lr_2"] = next_lr2

        metrics["opt/nonfinite_grads"] = float(n_bad)
        metrics["opt/grad_overflow"] = float(n_bad > 0)
        metrics["opt/nonfinite_tensors_total"] = float(self._nf_tensors)
        metrics["opt/nonfinite_streak"] = float(self._nf_streak)
        metrics["opt/updates_skipped"] = float(self._nf_skipped)
        metrics["opt/lr"] = lr
        return (post_stoch, post_deter), metrics

    def update_batch(self, data: dict, initial, key: mx.array | None = None, sample_fn=None):
        p_data = self.preprocess(data)
        if (
            self._use_compile
            and not self._log_grads
            and not self._optimizer.centered
            and not self._optimizer.amsgrad
        ):
            return self._update_batch_compiled(p_data, initial, key=key, sample_fn=sample_fn)

        self._update_slow_target()

        def loss_fn():
            return self._compute_losses(p_data, initial, key=key, sample_fn=sample_fn)

        (total_loss, (post_stoch, post_deter, metrics)), grads = nn.value_and_grad(self, loss_fn)()

        if self._log_grads:
            old_params = [mx.array(p) for _, p in tree_flatten(self.trainable_parameters())]
            g_list = [g for _, g in tree_flatten(grads) if g is not None]
            metrics["opt/grad_norm"] = tools.compute_global_norm(g_list)
            metrics["opt/grad_rms"] = tools.compute_rms(g_list)

        flat_grads = tree_flatten(grads)
        norms = [mx.linalg.norm(mx.reshape(g, (-1,))) for _, g in flat_grads if g is not None]
        n_bad = int(mx.sum((~mx.isfinite(mx.stack(norms))).astype(mx.int32)).item()) if norms else 0
        self._nf_tensors += n_bad
        if n_bad:
            self._nf_streak += 1
            self._nf_skipped += 1
            if self._nf_streak > MAX_CONSECUTIVE_NONFINITE:
                raise RuntimeError(
                    f"{self._nf_streak} consecutive updates had non-finite gradients "
                    f"(limit {MAX_CONSECUTIVE_NONFINITE}); refusing to continue."
                )
        else:
            self._nf_streak = 0

        metrics["opt/nonfinite_grads"] = float(n_bad)
        metrics["opt/grad_overflow"] = float(n_bad > 0)
        metrics["opt/nonfinite_tensors_total"] = float(self._nf_tensors)
        metrics["opt/nonfinite_streak"] = float(self._nf_streak)
        metrics["opt/updates_skipped"] = float(self._nf_skipped)

        lr = self._get_lr()
        if not n_bad:
            grads = clip_grad_agc(grads, self.trainable_parameters(), self._agc_clip, self._agc_pmin)
            self._optimizer.update(self, grads, lr=lr)
            self._sched_step += 1
        metrics["opt/lr"] = lr

        if self._log_grads:
            new_params = [p for _, p in tree_flatten(self.trainable_parameters())]
            updates = [n - o for n, o in zip(new_params, old_params)]
            metrics["opt/update_rms"] = tools.compute_rms(updates)
            metrics["opt/param_rms"] = tools.compute_rms(new_params)

        opt_arrays = [v for s in self._optimizer.state.values() for v in s.values() if isinstance(v, mx.array)]
        mx.eval(self.parameters(), self._slow_value.parameters(), opt_arrays, self.return_ema.ema_vals, post_stoch, post_deter)
        return (post_stoch, post_deter), metrics

    def train_step(self, replay_buffer, key: mx.array | None = None):
        data, index, initial = replay_buffer.sample()
        (stoch, deter), metrics = self.update_batch(data, initial, key=key)
        replay_buffer.update(index, stoch, deter)
        return metrics
