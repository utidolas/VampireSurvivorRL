"""
Live diagnostic: runs the env with random actions and prints what the agent
sees, what rewards it gets, and whether YOLO is detecting anything.

Run this BEFORE training to verify the perception pipeline works.

Usage:
    python eval/live_debug.py

With game running — watch the terminal output.
If observations are all zeros → YOLO not detecting anything → model can't learn.
"""

import sys
import time
from pathlib import Path

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from env.vampire_env import VampireSurvivorsEnv


def main():
    env = VampireSurvivorsEnv(step_delay=0.15)
    obs, info = env.reset()

    total_reward = 0.0
    step = 0

    print("=" * 70)
    print("LIVE DIAGNOSTIC — press Ctrl+C to stop")
    print("=" * 70)

    try:
        while True:
            action = env.action_space.sample()
            obs, reward, terminated, truncated, info = env.step(action)
            total_reward += reward
            step += 1

            # Decode observation for display
            player_xy = obs[0:2]
            n_enemies_detected = sum(1 for i in range(20) if obs[2 + i*2] > 0)
            n_gems_detected    = sum(1 for i in range(30) if obs[42 + i*2] > 0)
            level_up           = obs[-1] > 0.5

            action_name = (
                f"move={action}" if action <= 8
                else f"upgrade={action - 9}"
            )

            print(
                f"step={step:5d}  "
                f"act={action_name:<12s}  "
                f"rew={reward:+6.3f}  "
                f"total={total_reward:+8.2f}  "
                f"hp={info.get('hp', '?'):>5}  "
                f"player=({player_xy[0]:.2f},{player_xy[1]:.2f})  "
                f"enemies={n_enemies_detected:2d}  "
                f"gems={n_gems_detected:2d}  "
                f"lvlup={'YES' if level_up else 'no ':>3s}"
            )

            if terminated or truncated:
                print(f"\n--- EPISODE ENDED ({'death' if terminated else 'timeout'}) "
                      f"after {step} steps, total_reward={total_reward:+.2f} ---\n")
                total_reward = 0.0
                step = 0
                obs, info = env.reset()

    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        env.close()


if __name__ == "__main__":
    main()
