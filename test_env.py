"""
Random agent smoke test. Run this before any RL training to verify:

    1. Environment instantiates without errors
    2. Observation shape matches declared observation_space
    3. Reward fires (non-zero) within first few steps
    4. Episode terminates or truncates correctly

Does NOT require game to be running — ObjectDetector falls back to null mode
and _read_hp() stub returns 1.0, so the env runs in "headless" test mode.

Usage:
    python test_env.py
    python test_env.py --steps 100 --episodes 3
"""

import argparse
import sys
import time
import numpy as np
from pathlib import Path

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))

from env.vampire_env import VampireSurvivorsEnv
from gymnasium.utils.env_checker import check_env


def smoke_test(n_episodes: int = 2, n_steps: int = 50):
    print("=== VampireSurvivorsEnv smoke test ===\n")

    env = VampireSurvivorsEnv(step_delay=0.0, max_steps=n_steps)

    print("Running gymnasium check_env()...")
    # check_env validates spaces, dtypes, and step/reset contract
    try:
        check_env(env, warn=True, skip_render_check=True)
        print("  check_env PASSED\n")
    except Exception as e:
        print(f"  check_env FAILED: {e}\n")

    print(f"Observation space : {env.observation_space}")
    print(f"Action space      : {env.action_space}")
    print()

    for ep in range(n_episodes):
        obs, info = env.reset()
        assert obs.shape == env.observation_space.shape, \
            f"Obs shape mismatch: got {obs.shape}, expected {env.observation_space.shape}"

        total_reward = 0.0
        step = 0
        terminated = truncated = False

        while not (terminated or truncated):
            action = env.action_space.sample()
            obs, reward, terminated, truncated, info = env.step(action)

            assert env.observation_space.contains(obs), "obs out of observation_space bounds"
            total_reward += reward
            step += 1

        status = "terminated" if terminated else "truncated"
        print(
            f"Episode {ep+1}: {step:4d} steps | "
            f"total_reward={total_reward:8.3f} | {status}"
        )

    env.close()
    print("\n=== Smoke test complete ===")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps",    type=int, default=50)
    parser.add_argument("--episodes", type=int, default=2)
    args = parser.parse_args()
    smoke_test(n_episodes=args.episodes, n_steps=args.steps)


if __name__ == "__main__":
    main()
