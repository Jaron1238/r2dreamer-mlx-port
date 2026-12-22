"""1:1 functional MLX port of r2dreamer-main/optim/laprop.py."""

import mlx.core as mx
from mlx.utils import tree_flatten, tree_unflatten


class LaProp:
    def __init__(
        self,
        lr: float = 4e-4,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-15,
        weight_decay: float = 0.0,
        amsgrad: bool = False,
        centered: bool = False,
    ):
        self.steps_before_using_centered = 10
        if not 0.0 <= lr:
            raise ValueError(f"Invalid learning rate: {lr}")
        if not 0.0 <= eps:
            raise ValueError(f"Invalid epsilon value: {eps}")
        if not 0.0 <= betas[0] < 1.0:
            raise ValueError(f"Invalid beta parameter at index 0: {betas[0]}")
        if not 0.0 <= betas[1] < 1.0:
            raise ValueError(f"Invalid beta parameter at index 1: {betas[1]}")

        self.lr = float(lr)
        self.betas = (float(betas[0]), float(betas[1]))
        self.eps = float(eps)
        self.weight_decay = float(weight_decay)
        self.amsgrad = bool(amsgrad)
        self.centered = bool(centered)
        self.state: dict[str, dict] = {}

    def apply_gradients(self, grads, params, lr: float | None = None):
        """Return updated parameter tree matching r2dreamer-main/optim/laprop.py."""
        active_lr = self.lr if lr is None else float(lr)
        beta1, beta2 = self.betas

        flat_params = tree_flatten(params)
        flat_grads = dict(tree_flatten(grads))
        updated = []

        for path, p in flat_params:
            g = flat_grads.get(path, None)
            if g is None:
                updated.append((path, p))
                continue

            g = mx.stop_gradient(g)
            state = self.state.get(path)
            if state is None:
                state = {
                    "step": 0,
                    "exp_avg": mx.zeros_like(p),
                    "exp_avg_lr_1": 0.0,
                    "exp_avg_lr_2": 0.0,
                    "exp_avg_sq": mx.zeros_like(p),
                }
                if self.centered:
                    state["exp_mean_avg_beta2"] = mx.zeros_like(p)
                if self.amsgrad:
                    state["max_exp_avg_sq"] = mx.zeros_like(p)
                self.state[path] = state

            state["step"] += 1

            exp_avg_sq = state["exp_avg_sq"] * beta2 + (1.0 - beta2) * (g * g)
            state["exp_avg_sq"] = exp_avg_sq

            state["exp_avg_lr_1"] = state["exp_avg_lr_1"] * beta1 + (1.0 - beta1) * active_lr
            state["exp_avg_lr_2"] = state["exp_avg_lr_2"] * beta2 + (1.0 - beta2)

            bias_correction1 = state["exp_avg_lr_1"] / active_lr if active_lr != 0.0 else 1.0
            step_size = 1.0 / bias_correction1
            bias_correction2 = state["exp_avg_lr_2"]

            denom = exp_avg_sq
            if self.centered:
                exp_mean_avg_beta2 = state["exp_mean_avg_beta2"] * beta2 + (1.0 - beta2) * g
                state["exp_mean_avg_beta2"] = exp_mean_avg_beta2
                if state["step"] > self.steps_before_using_centered:
                    denom = denom - (exp_mean_avg_beta2 ** 2)

            if self.amsgrad and not (self.centered and state["step"] <= self.steps_before_using_centered):
                max_exp_avg_sq = mx.maximum(state["max_exp_avg_sq"], denom)
                state["max_exp_avg_sq"] = max_exp_avg_sq
                denom = max_exp_avg_sq

            denom = mx.sqrt(denom / bias_correction2) + self.eps
            step_of_this_grad = g / denom
            exp_avg = state["exp_avg"] * beta1 + (1.0 - beta1) * active_lr * step_of_this_grad
            state["exp_avg"] = exp_avg

            new_p = p - step_size * exp_avg
            if self.weight_decay != 0.0:
                new_p = new_p - self.weight_decay * new_p

            updated.append((path, new_p))

        return tree_unflatten(updated)

    def update(self, model, grads, lr: float | None = None) -> None:
        model.update(self.apply_gradients(grads, model.trainable_parameters(), lr=lr))
