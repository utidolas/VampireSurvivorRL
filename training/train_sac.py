"""
Phase 2: SAC with hybrid action space (continuous movement + discrete upgrade).

Approach: flatten the hybrid Dict action into a single Box vector, then decode
inside a custom wrapper. SB3's SAC requires Box action spaces.

Action vector layout (dim=6):
    [0:2]  movement (vx, vy) ∈ [-1, 1]²
    [2:6]  upgrade logits (softmax → argmax for discrete selection)

The wrapper decodes this back to the Dict space expected by HybridVampireEnv.

Usage:
    python training/train_sac.py
    python training/train_sac.py --timesteps 20_000_000 --run_name sac_v1
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import gymnasium as gym
from gymnasium import spaces

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from stable_baselines3 import SAC
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.callbacks import CheckpointCallback

from env.vampire_env import HybridVampireEnv


ACTION_DIM = 6  # 2 movement + 4 upgrade logits


class FlattenHybridWrapper(gym.Wrapper):
    """
    Converts HybridVampireEnv's Dict action space to a flat Box so SB3's SAC
    can consume it. Decodes the flat vector back to Dict before calling step().
    """

    def __init__(self, env: HybridVampireEnv):
        super().__init__(env)
        self.action_space = spaces.Box(
            low=-1.0, high=1.0, shape=(ACTION_DIM,), dtype=np.float32
        )

    def step(self, action: np.ndarray):
        movement = action[:2].clip(-1.0, 1.0)
        upgrade_logits = action[2:6]
        upgrade_idx = int(np.argmax(upgrade_logits))
        dict_action = {"movement": movement, "upgrade": upgrade_idx}
        return self.env.step(dict_action)

    def reset(self, **kwargs):
        return self.env.reset(**kwargs)


def make_env():
    def _init():
        env = HybridVampireEnv()
        env = FlattenHybridWrapper(env)
        env = Monitor(env)
        return env
    return _init


def train(args):
    run_name = args.run_name
    ckpt_dir = ROOT / "models" / "checkpoints" / f"sac_{run_name}"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    log_dir  = ROOT / "runs" / f"sac_{run_name}"
    log_dir.mkdir(parents=True, exist_ok=True)

    print(f"[SAC] run={run_name}  timesteps={args.timesteps}  device={args.device}")

    vec_env = DummyVecEnv([make_env()])
    vec_env = VecNormalize(vec_env, norm_obs=True, norm_reward=True, clip_obs=10.0)

    model = SAC(
        policy="MlpPolicy",
        env=vec_env,
        learning_rate=3e-4,
        buffer_size=500_000,
        batch_size=256,
        gamma=0.99,
        tau=0.005,
        ent_coef="auto",          # auto-tune entropy coefficient
        target_update_interval=1,
        gradient_steps=1,
        train_freq=1,
        learning_starts=5_000,    # collect 5K steps before first gradient update
        tensorboard_log=str(log_dir),
        verbose=1,
        device=args.device,
        policy_kwargs=dict(net_arch=[256, 256]),
    )

    # Load PPO weights as starting point if available (optional warm-start)
    ppo_ckpt = ROOT / "models" / "checkpoints" / "ppo_v1" / "final.zip"
    if ppo_ckpt.exists() and args.warm_start:
        print(f"[SAC] Warm-start not supported across algorithm types. Skipping PPO load.")

    checkpoint_cb = CheckpointCallback(
        save_freq=100_000,
        save_path=str(ckpt_dir),
        name_prefix="sac_vs",
        save_vecnormalize=True,
    )

    model.learn(
        total_timesteps=args.timesteps,
        callback=checkpoint_cb,
        progress_bar=True,
    )

    model.save(str(ckpt_dir / "final"))
    vec_env.save(str(ckpt_dir / "vecnormalize.pkl"))
    print(f"[SAC] Saved to {ckpt_dir}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--timesteps",  type=int,  default=10_000_000)
    parser.add_argument("--run_name",   type=str,  default="v1")
    parser.add_argument("--device",     type=str,  default="auto")
    parser.add_argument("--warm_start", action="store_true")
    args = parser.parse_args()
    train(args)


if __name__ == "__main__":
    main()
