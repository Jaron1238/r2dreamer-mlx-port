"""Base configs mirroring r2dreamer-main/configs/ (r2dreamer path, float32)."""

from types import SimpleNamespace

BASE_TRAIN_CONFIG = {
    "batch_size": 16,
    "batch_length": 64,
    "max_size": 500_000,
    "train_ratio": 512.0,
    "action_repeat": 2,
    "imag_horizon": 15,
}

# Exact sizes from r2dreamer-main/configs/model/size*.yaml
MODEL_SIZES = {
    "size12M":  dict(deter=2048,  hidden=256,  discrete=16, depth=16, units=256,  act="SiLU", norm=True),
    "size25M":  dict(deter=3072,  hidden=384,  discrete=24, depth=24, units=384,  act="SiLU", norm=True),
    "size50M":  dict(deter=4096,  hidden=512,  discrete=32, depth=32, units=512,  act="SiLU", norm=True),
    "size100M": dict(deter=6144,  hidden=768,  discrete=48, depth=48, units=768,  act="SiLU", norm=True),
    "size200M": dict(deter=8192,  hidden=1024, discrete=64, depth=64, units=1024, act="SiLU", norm=True),
    "size400M": dict(deter=12288, hidden=1536, discrete=96, depth=96, units=1536, act="SiLU", norm=True),
}


def make_config(
    model_size: str = "size12M",
    *,
    rep_loss: str = "r2dreamer",
    deter: int | None = None,
    hidden: int | None = None,
    stoch: int = 32,
    discrete: int | None = None,
    depth: int | None = None,
    units: int | None = None,
    mults=(2, 3, 4, 4),
    blocks: int = 8,
    imag_horizon: int = 15,
    cnn_keys: str = "image",
    mlp_keys: str = "$^",
    act: str | None = None,
    norm: bool | None = None,
    device: str = "cpu",
) -> SimpleNamespace:
    """Build a model config matching r2dreamer-main/configs/model/_base_.yaml + size*.yaml."""
    if model_size not in MODEL_SIZES:
        raise ValueError(f"Unknown model_size {model_size!r}. Choose from: {list(MODEL_SIZES)}")
    sz = MODEL_SIZES[model_size]
    deter = sz["deter"] if deter is None else int(deter)
    hidden = sz["hidden"] if hidden is None else int(hidden)
    discrete = sz["discrete"] if discrete is None else int(discrete)
    depth = sz["depth"] if depth is None else int(depth)
    units = sz["units"] if units is None else int(units)
    act = sz["act"] if act is None else str(act)
    norm = sz["norm"] if norm is None else bool(norm)

    return SimpleNamespace(
        act_entropy=3e-4,
        kl_free=1.0,
        imag_horizon=int(imag_horizon),
        horizon=333,
        lamb=0.95,
        compile=False,
        log_grads=False,
        device=device,
        rep_loss=rep_loss,
        lr=4e-5,
        agc=0.3,
        pmin=1e-3,
        eps=1e-20,
        beta1=0.9,
        beta2=0.999,
        warmup=1000,
        slow_target_update=1,
        slow_target_fraction=0.02,
        loss_scales={
            "barlow": 0.05,
            "rew": 1.0,
            "con": 1.0,
            "dyn": 1.0,
            "rep": 0.1,
            "policy": 1.0,
            "value": 1.0,
            "repval": 0.3,
        },
        r2dreamer=SimpleNamespace(lambd=5e-4),
        rssm=SimpleNamespace(
            stoch=int(stoch),
            deter=deter,
            hidden=hidden,
            discrete=discrete,
            img_layers=2,
            obs_layers=1,
            dyn_layers=1,
            blocks=int(blocks),
            act=act,
            norm=norm,
            unimix_ratio=0.01,
            initial="learned",
            device=device,
        ),
        encoder=SimpleNamespace(
            mlp_keys=mlp_keys,
            cnn_keys=cnn_keys,
            mlp=SimpleNamespace(
                shape=None,
                layers=3,
                units=units,
                act=act,
                norm=norm,
                device=device,
                outscale=None,
                symlog_inputs=True,
                name="mlp_encoder",
            ),
            cnn=SimpleNamespace(
                act=act,
                norm=norm,
                kernel_size=5,
                minres=4,
                depth=depth,
                mults=list(mults),
            ),
        ),
        reward=SimpleNamespace(
            shape=[255],
            layers=1,
            units=units,
            act=act,
            norm=norm,
            dist=SimpleNamespace(name="symexp_twohot", bin_num=255),
            outscale=0.0,
            device=device,
            symlog_inputs=False,
            name="reward",
        ),
        cont=SimpleNamespace(
            shape=[1],
            layers=1,
            units=units,
            act=act,
            norm=norm,
            dist=SimpleNamespace(name="binary"),
            outscale=1.0,
            device=device,
            symlog_inputs=False,
            name="cont",
        ),
        actor=SimpleNamespace(
            shape=None,
            layers=3,
            units=units,
            act=act,
            norm=norm,
            device=device,
            dist=SimpleNamespace(
                cont=SimpleNamespace(name="bounded_normal", min_std=0.1, max_std=1.0),
                disc=SimpleNamespace(name="onehot", unimix_ratio=0.01),
                multi_disc=SimpleNamespace(name="multi_onehot", unimix_ratio=0.01),
            ),
            outscale=0.01,
            symlog_inputs=False,
            name="actor",
        ),
        critic=SimpleNamespace(
            shape=[255],
            layers=3,
            units=units,
            act=act,
            norm=norm,
            device=device,
            dist=SimpleNamespace(name="symexp_twohot", bin_num=255),
            outscale=0.0,
            symlog_inputs=False,
            name="value",
        ),
    )


# Exact env presets from r2dreamer-main/configs/env/*.yaml (IsaacLab excluded: CUDA-only).
ENV_CONFIGS = {
    "dmc_vision": dict(
        task="dmc_walker_walk",
        steps=1_010_000,
        env_num=16,
        eval_episode_num=10,
        action_repeat=2,
        train_ratio=512.0,
        time_limit=1000,
        size=(64, 64),
        cnn_keys="image",
        mlp_keys="$^",
    ),
    "dmc_proprio": dict(
        task="dmc_walker_walk",
        steps=510_000,
        env_num=16,
        eval_episode_num=10,
        action_repeat=2,
        train_ratio=512.0,
        time_limit=1000,
        size=(64, 64),
        cnn_keys="$^",
        mlp_keys=".*",
    ),
    "atari100k": dict(
        task="atari_alien",
        steps=410_000,
        env_num=1,
        eval_episode_num=100,
        action_repeat=4,
        train_ratio=128.0,
        time_limit=108_000,
        size=(64, 64),
        cnn_keys="image",
        mlp_keys="$^",
        gray=False,
        noops=30,
        lives="unused",
        sticky=False,
        actions="needed",
        pooling=2,
        aggregate="max",
        resize="pillow",
        autostart=False,
        clip_reward=False,
    ),
    "crafter": dict(
        task="crafter_reward",
        steps=1_010_000,
        env_num=1,
        eval_episode_num=10,
        action_repeat=1,
        train_ratio=512.0,
        time_limit=1000,
        size=(64, 64),
        cnn_keys="image",
        mlp_keys="$^",
    ),
    "metaworld": dict(
        task="metaworld_reach",
        steps=1_010_000,
        env_num=16,
        eval_episode_num=10,
        action_repeat=2,
        train_ratio=512.0,
        time_limit=500,
        size=(64, 64),
        camera="corner2",
        cnn_keys="image",
        mlp_keys="$^",
    ),
    "memorymaze": dict(
        task="memorymaze_9x9",
        steps=100_100_000,
        env_num=1,
        eval_episode_num=10,
        action_repeat=2,
        train_ratio=512.0,
        time_limit=4000,
        size=(64, 64),
        cnn_keys="image",
        mlp_keys="$^",
    ),
}


def make_env_config(name: str, seed: int = 0, **overrides) -> SimpleNamespace:
    if name not in ENV_CONFIGS:
        raise ValueError(f"Unknown env config {name!r}. Choose from: {list(ENV_CONFIGS)}")
    cfg = dict(ENV_CONFIGS[name])
    cfg["seed"] = int(seed)
    for k, v in overrides.items():
        if v is not None:
            cfg[k] = v
    return SimpleNamespace(**cfg)
