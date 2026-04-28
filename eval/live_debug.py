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
    env = VampireSurvivorsEnv()
    obs, info = env.reset()

    total_reward = 0.0
    step = 0

    print("=" * 70)
    print("LIVE DIAGNOSTIC — press Ctrl+C to stop")
    print("=" * 70)

    # Obs layout (103 dims — Fix D: player x,y removed):
    #   [0:40]     20 enemies × 2 (x, y)
    #   [40:100]   30 gems × 2 (x, y)
    #   [100]      level_up flag
    #   [101]      HP
    #   [102]      elapsed time normalised

    try:
        while True:
            action = env.action_space.sample()
            obs, reward, terminated, truncated, info = env.step(action)
            total_reward += reward
            step += 1

            n_enemies = sum(1 for i in range(20) if obs[i*2] > 0)
            n_gems    = sum(1 for i in range(30) if obs[40 + i*2] > 0)
            level_up  = obs[100] > 0.5
            hp_obs    = obs[101]
            t_norm    = obs[102]

            action_name = f"move={action}"

            print(
                f"step={step:5d}  "
                f"act={action_name:<8s}  "
                f"rew={reward:+6.3f}  "
                f"total={total_reward:+8.2f}  "
                f"hp={hp_obs:.2f}  "
                f"t={t_norm:.3f}  "
                f"enemies={n_enemies:2d}  "
                f"gems={n_gems:2d}  "
                f"kills={info.get('kills', 0):3d}  "
                f"danger={info.get('danger', 0):.2f}  "
                f"lvlup={'YES' if level_up else 'no '}"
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
