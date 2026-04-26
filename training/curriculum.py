"""
Curriculum scheduler for Vampire Survivors RL training.

Three phases based on total timesteps elapsed:

    Phase A (0 → phase_b_start):
        Enemy spawn rate 25% of normal.
        Goal: agent learns basic survival and gem collection.

    Phase B (phase_b_start → phase_c_start):
        Enemy spawn rate 50%.
        Weapon evolutions unlocked (agent sees more complex upgrade trees).
        Goal: agent learns upgrade synergies and mid-game survival.

    Phase C (phase_c_start → ∞):
        Full game. All enemies, full spawn rate.
        Goal: 30-minute clears.

In practice, spawn rate is controlled via:
    - In-game cheat/mod (MelonLoader) to set spawn multiplier, OR
    - Playing on "Hurry Mode" (2× speed) to shorten episodes during early training.

Without modding access, use PHASE_CONTROL_METHOD = "episode_limit" to simply
cap episode length during early phases (agent sees fewer enemies due to time limit).
"""

from __future__ import annotations
from dataclasses import dataclass
from enum import IntEnum


class Phase(IntEnum):
    A = 0   # easy
    B = 1   # medium
    C = 2   # full game


@dataclass
class PhaseConfig:
    phase: Phase
    max_episode_steps: int   # cap episode length (lower = fewer enemies = easier)
    spawn_multiplier: float  # 1.0 = normal; <1.0 = fewer enemies (requires mod)
    reward_scale: float      # optionally scale rewards for stability


PHASE_CONFIGS = {
    Phase.A: PhaseConfig(phase=Phase.A, max_episode_steps=3_000,  spawn_multiplier=0.25, reward_scale=1.0),
    Phase.B: PhaseConfig(phase=Phase.B, max_episode_steps=9_000,  spawn_multiplier=0.50, reward_scale=1.0),
    Phase.C: PhaseConfig(phase=Phase.C, max_episode_steps=18_000, spawn_multiplier=1.00, reward_scale=1.0),
}


class CurriculumScheduler:
    """
    Tracks total training timesteps and returns current PhaseConfig.

    Usage:
        scheduler = CurriculumScheduler(phase_b_start=500_000, phase_c_start=2_000_000)

        # In training loop:
        config = scheduler.get_config(total_timesteps)
        env.set_max_steps(config.max_episode_steps)
    """

    def __init__(
        self,
        phase_b_start: int = 500_000,
        phase_c_start: int = 2_000_000,
    ):
        self.phase_b_start = phase_b_start
        self.phase_c_start = phase_c_start
        self._current_phase = Phase.A

    def get_phase(self, timesteps: int) -> Phase:
        if timesteps < self.phase_b_start:
            return Phase.A
        elif timesteps < self.phase_c_start:
            return Phase.B
        else:
            return Phase.C

    def get_config(self, timesteps: int) -> PhaseConfig:
        return PHASE_CONFIGS[self.get_phase(timesteps)]

    def phase_changed(self, timesteps: int) -> bool:
        """Returns True if phase changed since last call. Useful for logging."""
        new_phase = self.get_phase(timesteps)
        changed = new_phase != self._current_phase
        self._current_phase = new_phase
        return changed


class CurriculumCallback:
    """
    Thin SB3-compatible callback adapter.
    Plug into training loop to update env episode limits per phase.

    Usage in train_ppo.py:
        curriculum_cb = CurriculumCallback(vec_env, scheduler)
        model.learn(..., callback=[checkpoint_cb, curriculum_cb])
    """

    def __init__(self, vec_env, scheduler: CurriculumScheduler):
        self._env = vec_env
        self._scheduler = scheduler

    def _on_step(self, num_timesteps: int) -> bool:
        if self._scheduler.phase_changed(num_timesteps):
            config = self._scheduler.get_config(num_timesteps)
            phase_name = config.phase.name
            print(f"\n[Curriculum] → Phase {phase_name} at {num_timesteps:,} steps")
            print(f"             max_steps={config.max_episode_steps}  spawn_mult={config.spawn_multiplier}")
        return True
