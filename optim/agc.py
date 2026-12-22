"""1:1 functional MLX port of r2dreamer-main/optim/agc.py."""

import mlx.core as mx
from mlx.utils import tree_flatten, tree_unflatten


def clip_grad_agc(grads, params, clip: float, pmin: float):
    """Adaptive Gradient Clipping matching r2dreamer-main/optim/agc.py."""
    flat_g = tree_flatten(grads)
    flat_p = dict(tree_flatten(params))

    new_flat = []
    for path, g in flat_g:
        if g is None:
            new_flat.append((path, None))
            continue
        p_sg = mx.stop_gradient(flat_p[path])
        g_sg = mx.stop_gradient(g)
        pnorm = mx.linalg.norm(mx.reshape(p_sg, (-1,)))
        gnorm = mx.linalg.norm(mx.reshape(g_sg, (-1,)))
        upper = clip * mx.maximum(pmin, pnorm)
        scale = 1.0 / mx.maximum(1.0, gnorm / upper)
        new_flat.append((path, g_sg * scale))

    return tree_unflatten(new_flat)
