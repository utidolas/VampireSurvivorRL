"""
Phase 1: PPO baseline with discrete action space.

Usage:
    python training/train_ppo.py
    python training/train_ppo.py --timesteps 5_000_000 --n_envs 4 --run_name my_run

Notes:
    - Start with n_envs=1 until env is verified stable.
    - MultiprocessEnv requires the game to be launchable N times (one instance per env).
      For single-machine testing, use n_envs=1.
    - Checkpoints saved to models/checkpoints/ppo_<run_name>/
    - TensorBoard logs to runs/ppo_<run_name>/
"""

import argparse
import re
import sys
from pathlib import Path

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import VecNormalize, DummyVecEnv
from stable_baselines3.common.callbacks import (
    CheckpointCallback,
    EvalCallback,
)
from stable_baselines3.common.monitor import Monitor

from env.vampire_env import VampireSurvivorsEnv


def find_latest_checkpoint(ckpt_dir: Path) -> tuple[Path, Path, int] | None:
    """Returns (model_path, vecnormalize_path, step_count) for newest checkpoint, or None."""
    if not ckpt_dir.exists():
        return None
    pattern = re.compile(r"ppo_vs_(\d+)_steps\.zip$")
    best = None
    for p in ckpt_dir.iterdir():
        m = pattern.match(p.name)
        if m:
            step = int(m.group(1))
            if best is None or step > best[2]:
                vec_path = ckpt_dir / f"ppo_vs_vecnormalize_{step}_steps.pkl"
                best = (p, vec_path, step)
    return best


def make_env(rank: int = 0):
    def _init():
        env = VampireSurvivorsEnv()
        env = Monitor(env)
        return env
    return _init


def train(args):
    run_name   = args.run_name
    ckpt_dir   = ROOT / "models" / "checkpoints" / f"ppo_{run_name}"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    log_dir    = ROOT / "runs" / f"ppo_{run_name}"
    log_dir.mkdir(parents=True, exist_ok=True)

    print(f"[PPO] run={run_name}  timesteps={args.timesteps}  n_envs={args.n_envs}")

    # n_envs=1 uses DummyVecEnv (in-process); >1 spawns subprocesses.
    # Only use n_envs>1 if you have multiple game instances available.
    vec_env = make_vec_env(make_env(), n_envs=args.n_envs, vec_env_cls=DummyVecEnv)

    latest = find_latest_checkpoint(ckpt_dir) if args.resume else None
    if latest is not None:
        model_path, vec_path, step = latest
        print(f"[PPO] RESUME from {model_path.name} (step={step})")
        if vec_path.exists():
            vec_env = VecNormalize.load(str(vec_path), vec_env)
        else:
            vec_env = VecNormalize(vec_env, norm_obs=True, norm_reward=True, clip_obs=10.0)

        # Two compat issues with SB3 2.8 + torch 2.10:
        #   1. torch.load defaults weights_only=True, but SB3 ckpts have pickled classes
        #   2. SB3 passes a non-seekable ZipExtFile, but torch's PyTorchFileReader
        #      needs a seekable stream → "PytorchStreamReader failed reading
        #      .data/serialization_id" error
        # Patch torch.load to force weights_only=False AND wrap streams in BytesIO.
        import io as _io
        import torch as _torch
        _orig_load = _torch.load
        def _patched_load(*a, **kw):
            kw["weights_only"] = False
            if a and not isinstance(a[0], (str, bytes)) and hasattr(a[0], "read"):
                a = (_io.BytesIO(a[0].read()),) + a[1:]
            return _orig_load(*a, **kw)
        _torch.load = _patched_load
        try:
            model = PPO.load(str(model_path), env=vec_env, device=args.device)
        finally:
            _torch.load = _orig_load

        # Apply tuned hyperparams on resume
        model.n_epochs   = 4
        model.vf_coef    = 1.0
        model.batch_size = 128
        model.ent_coef   = 0.03  # entropy at 75k was -1.95, agent over-committing too early
        reset_num_timesteps = False
    else:
        vec_env = VecNormalize(vec_env, norm_obs=True, norm_reward=True, clip_obs=10.0)

        # Bigger network for 103-dim spatial observation. Default [64,64] underfits
        # complex enemy/gem position patterns; [256,256] is standard for this scale.
        policy_kwargs = dict(net_arch=dict(pi=[256, 256], vf=[256, 256]))

        model = PPO(
            policy="MlpPolicy",
            env=vec_env,
            learning_rate=3e-4,
            n_steps=2048,
            batch_size=128,       # bumped from 64: less noisy gradients
            n_epochs=4,           # was 10: clip_fraction was hitting 0.34, too aggressive
            gamma=0.99,
            gae_lambda=0.95,
            clip_range=0.2,
            ent_coef=0.03,        # was 0.01: entropy dropped to -1.95 at 75k, agent over-committing early
            vf_coef=1.0,          # was 0.5: explained_variance ~0, boost value learning
            max_grad_norm=0.5,
            policy_kwargs=policy_kwargs,
            tensorboard_log=str(log_dir),
            verbose=1,
            device=args.device,
        )
        reset_num_timesteps = True

    checkpoint_cb = CheckpointCallback(
        save_freq=max(25_000 // args.n_envs, 1),
        save_path=str(ckpt_dir),
        name_prefix="ppo_vs",
        save_vecnormalize=True,
    )

    model.learn(
        total_timesteps=args.timesteps,
        callback=checkpoint_cb,
        progress_bar=True,
        reset_num_timesteps=reset_num_timesteps,
    )

    model.save(str(ckpt_dir / "final"))
    vec_env.save(str(ckpt_dir / "vecnormalize.pkl"))
    print(f"[PPO] Saved to {ckpt_dir}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--timesteps", type=int,  default=2_000_000)
    parser.add_argument("--n_envs",    type=int,  default=1)
    parser.add_argument("--run_name",  type=str,  default="v1")
    parser.add_argument("--device",    type=str,  default="auto")
    parser.add_argument("--resume",    action="store_true",
                        help="Continue from latest checkpoint in models/checkpoints/ppo_<run_name>/")
    args = parser.parse_args()
    train(args)


if __name__ == "__main__":
    main()
