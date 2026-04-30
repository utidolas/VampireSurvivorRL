"""
Evaluation script: run a trained model for N episodes and report stats.

Usage:
    # Evaluate PPO model
    python eval/evaluate.py --algo ppo --model models/checkpoints/ppo_v1/final

    # Evaluate SAC model
    python eval/evaluate.py --algo sac --model models/checkpoints/sac_v1/final --record
"""

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))


def evaluate(args):
    from stable_baselines3 import PPO, SAC
    from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

    model_path = Path(args.model)
    vecnorm_path = model_path.parent / "vecnormalize.pkl"

    if args.algo == "ppo":
        from env.vampire_env import VampireSurvivorsEnv
        def make(): return VampireSurvivorsEnv()
        vec_env = DummyVecEnv([make])
        if vecnorm_path.exists():
            vec_env = VecNormalize.load(str(vecnorm_path), vec_env)
            vec_env.training = False
            vec_env.norm_reward = False
        model = PPO.load(str(model_path), env=vec_env)

    elif args.algo == "sac":
        from env.vampire_env import HybridVampireEnv
        from training.train_sac import FlattenHybridWrapper
        def make():
            env = HybridVampireEnv()
            return FlattenHybridWrapper(env)
        vec_env = DummyVecEnv([make])
        if vecnorm_path.exists():
            vec_env = VecNormalize.load(str(vecnorm_path), vec_env)
            vec_env.training = False
            vec_env.norm_reward = False
        model = SAC.load(str(model_path), env=vec_env)

    else:
        raise ValueError(f"Unknown algo: {args.algo}")

    frames = []
    episode_returns  = []
    episode_lengths  = []
    episode_levels   = []
    episode_kills    = []

    for ep in range(args.n_episodes):
        obs = vec_env.reset()
        done = False
        ep_return = 0.0
        ep_steps  = 0
        ep_info   = {}

        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, done, info = vec_env.step(action)
            ep_return += float(reward[0])
            ep_steps  += 1
            ep_info    = info[0] if info else {}

            if args.record and hasattr(vec_env, "render"):
                frame = vec_env.render()
                if frame is not None:
                    frames.append(frame)

        episode_returns.append(ep_return)
        episode_lengths.append(ep_steps)
        episode_levels.append(ep_info.get("level", 0))
        episode_kills.append(ep_info.get("kills", 0))

        print(
            f"Episode {ep+1:3d}/{args.n_episodes}  "
            f"return={ep_return:8.2f}  steps={ep_steps:6d}  "
            f"level={ep_info.get('level', '?')}  kills={ep_info.get('kills', '?')}"
        )

    PHASE1_EXIT_STEPS = 4200  # median ≥ 4200 steps (~10 min at 7fps) = Phase 1 complete

    median_steps = float(np.median(episode_lengths))
    phase1_pass = median_steps >= PHASE1_EXIT_STEPS

    print("\n--- Summary ---")
    print(f"Mean return  : {np.mean(episode_returns):.2f} ± {np.std(episode_returns):.2f}")
    print(f"Mean steps   : {np.mean(episode_lengths):.0f}")
    print(f"Median steps : {median_steps:.0f}  {'✓ PHASE 1 COMPLETE' if phase1_pass else f'✗ need {PHASE1_EXIT_STEPS} (gap: {PHASE1_EXIT_STEPS - median_steps:.0f})'}")
    print(f"Mean level   : {np.mean(episode_levels):.1f}")
    print(f"Mean kills   : {np.mean(episode_kills):.0f}")

    if args.record and frames:
        import imageio
        out_path = ROOT / "eval" / f"{args.algo}_eval.mp4"
        imageio.mimwrite(str(out_path), frames, fps=10)
        print(f"Video saved to {out_path}")

    vec_env.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--algo",       type=str, required=True, choices=["ppo", "sac"])
    parser.add_argument("--model",      type=str, required=True)
    parser.add_argument("--n_episodes", type=int, default=10)
    parser.add_argument("--record",     action="store_true")
    args = parser.parse_args()
    evaluate(args)


if __name__ == "__main__":
    main()
