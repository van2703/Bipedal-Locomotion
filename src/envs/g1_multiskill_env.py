"""Multi-Skill Flat-Terrain Wrapper for Unitree G1 (MuJoCo Playground).

Extends `G1JoystickFlatTerrain` (103-D state / 216-D privileged_state) with:
- 4-D one-hot `skill_mode` command (`107-D` state / `220-D` privileged_state):
    0: `walk_run`  — fast walking, running, backward walking, strafing, sharp turns & U-turns
    1: `jump`      — in-place jumping and walking/running jumps (dual-foot flight)
    2: `hop_left`  — one-leg hopping on the left foot (right foot lifted)
    3: `hop_right` — one-leg hopping on the right foot (left foot lifted)
- Upper-body balance coordination:
    Relaxes static pose stiffness on waist/shoulder/elbow joints and rewards
    natural arm-leg counter-swing + smooth upper-body stabilization.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Optional, Sequence, Tuple

SKILL_NAMES: Tuple[str, ...] = ("walk_run", "jump", "hop_left", "hop_right")
NUM_SKILLS: int = len(SKILL_NAMES)


@dataclass
class MultiSkillConfig:
    """Configuration for G1 multi-skill flat-terrain locomotion."""

    # Sampling probabilities across [walk_run, jump, hop_left, hop_right]
    skill_probs: Tuple[float, float, float, float] = (0.45, 0.25, 0.15, 0.15)

    # Resample skill & velocity command every N policy steps (250 @ 50Hz = 5s)
    command_resample_steps: int = 250

    # Per-skill velocity command bounds: (vx_min, vx_max), (vy_min, vy_max), (yaw_min, yaw_max)
    walk_run_vx: Tuple[float, float] = (-1.5, 2.5)
    walk_run_vy: Tuple[float, float] = (-0.8, 0.8)
    walk_run_yaw: Tuple[float, float] = (-2.2, 2.2)

    jump_vx: Tuple[float, float] = (-0.5, 1.8)
    jump_vy: Tuple[float, float] = (-0.4, 0.4)
    jump_yaw: Tuple[float, float] = (-1.0, 1.0)

    hop_vx: Tuple[float, float] = (-0.4, 1.2)
    hop_vy: Tuple[float, float] = (-0.4, 0.4)
    hop_yaw: Tuple[float, float] = (-1.0, 1.0)

    # Cycle frequencies (Hz)
    jump_freq_hz: float = 1.4
    hop_freq_hz: float = 1.6

    # Physical height thresholds (meters)
    foot_air_height_jump: float = 0.08
    foot_lift_target_hop: float = 0.14
    stance_foot_air_hop: float = 0.05
    nominal_pelvis_z: float = 0.75

    # Reward scales
    fast_tracking_scale: float = 1.2
    running_air_scale: float = 0.6
    jump_flight_scale: float = 2.5
    jump_pelvis_lift_scale: float = 1.5
    jump_landing_scale: float = 0.5
    hop_lifted_foot_scale: float = 2.2
    hop_stance_cycle_scale: float = 1.5
    hop_touchdown_penalty: float = -1.5

    # Upper-body coordination (arms, shoulders, waist)
    upper_body_freedom_scale: float = 0.08
    arm_counter_swing_scale: float = 0.45
    upper_body_balance_scale: float = 0.35
    arm_action_rate_penalty: float = -0.02

    # Optional fixed skill index for deterministic demo / evaluation (None = sample randomly)
    fixed_skill_id: Optional[int] = None

    @classmethod
    def from_dict(cls, data: Optional[Dict[str, Any]]) -> "MultiSkillConfig":
        if not data:
            return cls()
        kwargs: Dict[str, Any] = {}
        for f_name in cls.__dataclass_fields__:
            if f_name in data and data[f_name] is not None:
                val = data[f_name]
                if isinstance(val, list):
                    val = tuple(float(x) for x in val)
                kwargs[f_name] = val
        return cls(**kwargs)


def _find_joint_indices(mj_model: Any) -> Dict[str, Any]:
    """Extracts actuated joint indices (0..28) for hips, shoulders, and upper body."""
    actuated_names = []
    for i in range(mj_model.njnt):
        name = mj_model.joint(i).name
        if name == "floating_base_joint" or i == 0:
            continue
        actuated_names.append(name)

    def _idx(substr: str, fallback: int) -> int:
        for idx, n in enumerate(actuated_names):
            if substr in n:
                return idx
        return fallback

    upper_mask = [
        1.0 if any(k in n for k in ("waist", "shoulder", "elbow", "wrist")) else 0.0
        for n in actuated_names
    ]
    arm_mask = [
        1.0 if any(k in n for k in ("shoulder", "elbow", "wrist")) else 0.0
        for n in actuated_names
    ]

    return {
        "left_hip_pitch": _idx("left_hip_pitch", 0),
        "right_hip_pitch": _idx("right_hip_pitch", 6),
        "left_shoulder_pitch": _idx("left_shoulder_pitch", 15),
        "right_shoulder_pitch": _idx("right_shoulder_pitch", 22),
        "upper_body_mask": upper_mask,
        "arm_mask": arm_mask,
    }


def _find_foot_site_ids(env: Any) -> Tuple[int, int]:
    """Resolves (left_foot_site_id, right_foot_site_id) from the MuJoCo model."""
    feet_ids = getattr(env, "_feet_site_id", None)
    if feet_ids is not None and len(feet_ids) >= 2:
        return int(feet_ids[0]), int(feet_ids[1])

    mj_model = env.mj_model
    left_id, right_id = 1, 2
    for i in range(mj_model.nsite):
        name = mj_model.site(i).name.lower()
        if "left" in name and "foot" in name:
            left_id = i
        elif "right" in name and "foot" in name:
            right_id = i
    return left_id, right_id


class G1MultiSkillFlatWrapper:
    """JAX-JIT-compatible wrapper adding multi-skill commands and upper-body balance."""

    def __init__(self, base_env: Any, config: Optional[MultiSkillConfig] = None):
        import jax.numpy as jp

        self._env = base_env
        self.ms_cfg = config or MultiSkillConfig()
        self._dt = float(getattr(base_env, "dt", 0.02))

        probs = jp.array(self.ms_cfg.skill_probs, dtype=jp.float32)
        self._skill_probs = probs / jp.sum(probs)

        jnt_info = _find_joint_indices(base_env.mj_model)
        self._left_hip_pitch = jnt_info["left_hip_pitch"]
        self._right_hip_pitch = jnt_info["right_hip_pitch"]
        self._left_shoulder_pitch = jnt_info["left_shoulder_pitch"]
        self._right_shoulder_pitch = jnt_info["right_shoulder_pitch"]
        self._upper_body_mask = jp.array(jnt_info["upper_body_mask"], dtype=jp.float32)
        self._arm_mask = jp.array(jnt_info["arm_mask"], dtype=jp.float32)

        self._left_foot_site, self._right_foot_site = _find_foot_site_ids(base_env)

        # Default pose for upper-body pose-freedom offset
        default_pose = getattr(base_env, "_default_pose", None)
        if default_pose is not None:
            self._default_pose = jp.asarray(default_pose, dtype=jp.float32)
        else:
            self._default_pose = jp.zeros((int(base_env.action_size),), dtype=jp.float32)

        # Pre-compute extended observation_size (+4 for skill_mode one-hot)
        base_obs_size = base_env.observation_size
        if isinstance(base_obs_size, dict):
            self._observation_size = {
                k: (v[0] + NUM_SKILLS,) if isinstance(v, tuple) else int(v) + NUM_SKILLS
                for k, v in base_obs_size.items()
            }
        else:
            self._observation_size = int(base_obs_size) + NUM_SKILLS

    @property
    def observation_size(self) -> Any:
        return self._observation_size

    @property
    def action_size(self) -> int:
        return int(self._env.action_size)

    @property
    def dt(self) -> float:
        return self._dt

    @property
    def sim_dt(self) -> float:
        return float(getattr(self._env, "sim_dt", 0.002))

    @property
    def unwrapped(self) -> Any:
        return self._env

    def __getattr__(self, name: str) -> Any:
        return getattr(self._env, name)

    def _sample_skill_and_command(self, rng: Any) -> Tuple[Any, Any]:
        """Samples a skill ID in {0, 1, 2, 3} and matching [vx, vy, yaw] command."""
        import jax
        import jax.numpy as jp

        rng_skill, rng_vx, rng_vy, rng_yaw = jax.random.split(rng, 4)

        if self.ms_cfg.fixed_skill_id is not None:
            skill_id = jp.int32(self.ms_cfg.fixed_skill_id)
        else:
            skill_id = jax.random.choice(
                rng_skill,
                jp.arange(NUM_SKILLS, dtype=jp.int32),
                p=self._skill_probs,
            )

        # Sample velocity bounds per skill and select via JAX indexing (JIT-safe)
        vx_mins = jp.array([
            self.ms_cfg.walk_run_vx[0],
            self.ms_cfg.jump_vx[0],
            self.ms_cfg.hop_vx[0],
            self.ms_cfg.hop_vx[0],
        ], dtype=jp.float32)
        vx_maxs = jp.array([
            self.ms_cfg.walk_run_vx[1],
            self.ms_cfg.jump_vx[1],
            self.ms_cfg.hop_vx[1],
            self.ms_cfg.hop_vx[1],
        ], dtype=jp.float32)

        vy_mins = jp.array([
            self.ms_cfg.walk_run_vy[0],
            self.ms_cfg.jump_vy[0],
            self.ms_cfg.hop_vy[0],
            self.ms_cfg.hop_vy[0],
        ], dtype=jp.float32)
        vy_maxs = jp.array([
            self.ms_cfg.walk_run_vy[1],
            self.ms_cfg.jump_vy[1],
            self.ms_cfg.hop_vy[1],
            self.ms_cfg.hop_vy[1],
        ], dtype=jp.float32)

        yaw_mins = jp.array([
            self.ms_cfg.walk_run_yaw[0],
            self.ms_cfg.jump_yaw[0],
            self.ms_cfg.hop_yaw[0],
            self.ms_cfg.hop_yaw[0],
        ], dtype=jp.float32)
        yaw_maxs = jp.array([
            self.ms_cfg.walk_run_yaw[1],
            self.ms_cfg.jump_yaw[1],
            self.ms_cfg.hop_yaw[1],
            self.ms_cfg.hop_yaw[1],
        ], dtype=jp.float32)

        vx = jax.random.uniform(rng_vx, (), minval=vx_mins[skill_id], maxval=vx_maxs[skill_id])
        vy = jax.random.uniform(rng_vy, (), minval=vy_mins[skill_id], maxval=vy_maxs[skill_id])
        yaw = jax.random.uniform(rng_yaw, (), minval=yaw_mins[skill_id], maxval=yaw_maxs[skill_id])

        cmd = jp.array([vx, vy, yaw], dtype=jp.float32)
        return skill_id, cmd

    @staticmethod
    def _augment_obs(obs: Any, skill_onehot: Any) -> Any:
        import jax.numpy as jp

        if isinstance(obs, dict):
            return {
                k: jp.concatenate([v, skill_onehot], axis=-1)
                for k, v in obs.items()
            }
        return jp.concatenate([obs, skill_onehot], axis=-1)

    def reset(self, rng: Any) -> Any:
        import jax
        import jax.numpy as jp

        rng_env, rng_ms = jax.random.split(rng)
        state = self._env.reset(rng_env)

        skill_id, cmd = self._sample_skill_and_command(rng_ms)
        skill_onehot = jax.nn.one_hot(skill_id, NUM_SKILLS, dtype=jp.float32)

        new_info = dict(state.info)
        new_info["command"] = cmd
        new_info["skill_id"] = skill_id
        new_info["skill_onehot"] = skill_onehot
        new_info["skill_command"] = cmd
        new_info["skill_phase"] = jp.float32(0.0)
        new_info["ms_step"] = jp.int32(0)
        new_info["prev_arm_action"] = jp.zeros((self.action_size,), dtype=jp.float32)

        new_metrics = dict(state.metrics)
        new_metrics["reward/ms_bonus"] = jp.float32(0.0)
        new_metrics["reward/ms_upper_body"] = jp.float32(0.0)
        new_metrics["reward/ms_skill_specific"] = jp.float32(0.0)

        new_obs = self._augment_obs(state.obs, skill_onehot)
        return state.replace(obs=new_obs, info=new_info, metrics=new_metrics)

    def _compute_multiskill_reward(
        self,
        state: Any,
        action: Any,
        skill_id: Any,
        cmd: Any,
        skill_phase: Any,
        prev_arm_action: Any,
    ) -> Tuple[Any, Any, Any]:
        """Computes skill-specific leg rewards + upper-body balance coordination rewards."""
        import jax.numpy as jp

        data = state.data
        qpos = data.qpos
        qvel = data.qvel
        joint_pos = qpos[7 : 7 + self.action_size]
        pelvis_z = qpos[2]
        pelvis_vz = qvel[2]

        # Root linear velocity in world frame (approx) & angular velocity
        lin_vel_xy = qvel[0:2]
        ang_vel_xy = qvel[3:5]
        ang_vel_z = qvel[5]

        # Foot heights from MuJoCo sites
        left_foot_z = data.site_xpos[self._left_foot_site, 2]
        right_foot_z = data.site_xpos[self._right_foot_site, 2]
        min_foot_z = jp.minimum(left_foot_z, right_foot_z)

        # Contact flags from base env (fallback to height threshold if missing)
        last_contact = state.info.get("last_contact", None)
        if last_contact is not None:
            left_contact = last_contact[0].astype(jp.float32)
            right_contact = last_contact[1].astype(jp.float32)
        else:
            left_contact = (left_foot_z < 0.04).astype(jp.float32)
            right_contact = (right_foot_z < 0.04).astype(jp.float32)

        # ------------------------------------------------------------------
        # 1. Mode 0: walk_run (fast walk, running, backward, sharp turns)
        # ------------------------------------------------------------------
        cmd_speed = jp.linalg.norm(cmd[0:2])
        lin_err_sq = jp.sum(jp.square(lin_vel_xy - cmd[0:2]))
        yaw_err_sq = jp.square(ang_vel_z - cmd[2])
        fast_track = (
            jp.exp(-lin_err_sq / 0.35) + 0.5 * jp.exp(-yaw_err_sq / 0.5)
        ) * jp.clip(cmd_speed / 1.2 + jp.abs(cmd[2]) / 1.5, 0.0, 1.5)

        # Running flight / swing clearance bonus when commanded speed > 1.3 m/s
        is_running_cmd = jp.clip((cmd_speed - 1.2) / 0.8, 0.0, 1.0)
        both_air = ((1.0 - left_contact) * (1.0 - right_contact))
        max_foot_z = jp.maximum(left_foot_z, right_foot_z)
        running_bonus = is_running_cmd * (
            0.5 * both_air + 0.5 * jp.clip(max_foot_z / 0.14, 0.0, 1.0)
        )
        r_walk_run = (
            self.ms_cfg.fast_tracking_scale * fast_track
            + self.ms_cfg.running_air_scale * running_bonus
        )

        # ------------------------------------------------------------------
        # 2. Mode 1: jump (in-place jump + walk/run-and-jump)
        # ------------------------------------------------------------------
        # sin(phase) > 0 => flight window; sin(phase) <= 0 => stance/landing window
        in_flight_window = (jp.sin(skill_phase) > 0.0).astype(jp.float32)
        dual_foot_lift = jp.clip(min_foot_z / self.ms_cfg.foot_air_height_jump, 0.0, 1.5)
        pelvis_lift = jp.clip((pelvis_z - self.ms_cfg.nominal_pelvis_z) / 0.12, 0.0, 1.5)
        takeoff_vz = jp.clip(pelvis_vz, 0.0, 1.5) * 0.4

        flight_reward = in_flight_window * (
            self.ms_cfg.jump_flight_scale * (0.5 * both_air + 0.5 * dual_foot_lift)
            + self.ms_cfg.jump_pelvis_lift_scale * (pelvis_lift + takeoff_vz)
        )
        both_grounded = left_contact * right_contact
        landing_reward = (1.0 - in_flight_window) * self.ms_cfg.jump_landing_scale * both_grounded
        r_jump = flight_reward + landing_reward

        # ------------------------------------------------------------------
        # 3. Mode 2: hop_left (right foot lifted, hopping on left foot)
        # ------------------------------------------------------------------
        right_lifted = jp.clip(right_foot_z / self.ms_cfg.foot_lift_target_hop, 0.0, 1.2)
        right_touchdown_pen = self.ms_cfg.hop_touchdown_penalty * right_contact
        left_hop_air = in_flight_window * jp.clip(left_foot_z / self.ms_cfg.stance_foot_air_hop, 0.0, 1.5)
        left_hop_stance = (1.0 - in_flight_window) * left_contact
        r_hop_left = (
            self.ms_cfg.hop_lifted_foot_scale * right_lifted * (1.0 - right_contact)
            + self.ms_cfg.hop_stance_cycle_scale * (left_hop_air + 0.4 * left_hop_stance)
            + right_touchdown_pen
        )

        # ------------------------------------------------------------------
        # 4. Mode 3: hop_right (left foot lifted, hopping on right foot)
        # ------------------------------------------------------------------
        left_lifted = jp.clip(left_foot_z / self.ms_cfg.foot_lift_target_hop, 0.0, 1.2)
        left_touchdown_pen = self.ms_cfg.hop_touchdown_penalty * left_contact
        right_hop_air = in_flight_window * jp.clip(right_foot_z / self.ms_cfg.stance_foot_air_hop, 0.0, 1.5)
        right_hop_stance = (1.0 - in_flight_window) * right_contact
        r_hop_right = (
            self.ms_cfg.hop_lifted_foot_scale * left_lifted * (1.0 - left_contact)
            + self.ms_cfg.hop_stance_cycle_scale * (right_hop_air + 0.4 * right_hop_stance)
            + left_touchdown_pen
        )

        # Select active skill reward cleanly
        skill_rewards = jp.array([r_walk_run, r_jump, r_hop_left, r_hop_right], dtype=jp.float32)
        r_skill = skill_rewards[skill_id]

        # ------------------------------------------------------------------
        # 5. Upper-Body Balance Coordination (arms, shoulders, waist)
        # ------------------------------------------------------------------
        # (a) Offset static pose stiffness on waist/shoulder/elbow during dynamic motion
        upper_dev = jp.sum(jp.square((joint_pos - self._default_pose) * self._upper_body_mask))
        dynamic_factor = jp.where(
            skill_id == 0,
            jp.clip(cmd_speed / 1.0 + jp.abs(cmd[2]) / 1.2, 0.0, 1.0),
            jp.float32(1.0),
        )
        # Capped offset so arms can swing/spread freely without rewarding extreme contortions
        r_upper_freedom = self.ms_cfg.upper_body_freedom_scale * dynamic_factor * jp.minimum(upper_dev, 2.0)

        # (b) Natural arm-leg counter-swing during walk_run
        l_hip = joint_pos[self._left_hip_pitch] - self._default_pose[self._left_hip_pitch]
        r_hip = joint_pos[self._right_hip_pitch] - self._default_pose[self._right_hip_pitch]
        l_sh = joint_pos[self._left_shoulder_pitch] - self._default_pose[self._left_shoulder_pitch]
        r_sh = joint_pos[self._right_shoulder_pitch] - self._default_pose[self._right_shoulder_pitch]
        counter_swing = jp.clip(-(l_hip * l_sh + r_hip * r_sh), -0.5, 0.8)
        r_counter_swing = jp.where(
            skill_id == 0,
            self.ms_cfg.arm_counter_swing_scale * jp.clip(cmd_speed, 0.0, 1.5) * counter_swing,
            jp.float32(0.0),
        )

        # (c) Torso stability bonus when actively using arms/waist during jumps, hops, or sharp turns
        torso_stable = jp.exp(-jp.sum(jp.square(ang_vel_xy)) / 1.5)
        r_balance = self.ms_cfg.upper_body_balance_scale * dynamic_factor * torso_stable

        # (d) Gentle arm action-rate smoothness so arms balance smoothly instead of jittering
        arm_delta_sq = jp.sum(jp.square((action - prev_arm_action) * self._arm_mask))
        r_arm_smooth = self.ms_cfg.arm_action_rate_penalty * arm_delta_sq

        r_upper_body = r_upper_freedom + r_counter_swing + r_balance + r_arm_smooth
        total_bonus = r_skill + r_upper_body
        return total_bonus, r_skill, r_upper_body

    def step(self, state: Any, action: Any) -> Any:
        import jax
        import jax.numpy as jp

        # Preserve multiskill info before calling base env step
        skill_id = state.info["skill_id"]
        skill_onehot = state.info["skill_onehot"]
        skill_cmd = state.info["skill_command"]
        skill_phase = state.info["skill_phase"]
        ms_step = state.info["ms_step"] + 1
        prev_arm_action = state.info["prev_arm_action"]

        # Enforce our multiskill command before stepping physics
        pre_info = dict(state.info)
        pre_info["command"] = skill_cmd
        base_state = self._env.step(state.replace(info=pre_info), action)

        # Advance skill phase clock (for jump / hop cycles)
        freq = jp.where(skill_id == 1, self.ms_cfg.jump_freq_hz, self.ms_cfg.hop_freq_hz)
        next_phase = (skill_phase + 2.0 * jp.pi * freq * self._dt) % (2.0 * jp.pi)

        # Compute multiskill + upper-body balance reward bonus
        bonus, r_skill, r_upper = self._compute_multiskill_reward(
            base_state, action, skill_id, skill_cmd, next_phase, prev_arm_action
        )

        # Periodically resample skill & velocity command mid-episode for smooth skill transitions
        rng_next, rng_resample = jax.random.split(base_state.info["rng"])
        should_resample = (
            (self.ms_cfg.command_resample_steps > 0)
            & ((ms_step % self.ms_cfg.command_resample_steps) == 0)
            & (self.ms_cfg.fixed_skill_id is None)
        )
        sampled_skill, sampled_cmd = self._sample_skill_and_command(rng_resample)
        next_skill_id = jp.where(should_resample, sampled_skill, skill_id)
        next_cmd = jp.where(should_resample, sampled_cmd, skill_cmd)
        next_onehot = jax.nn.one_hot(next_skill_id, NUM_SKILLS, dtype=jp.float32)

        new_info = dict(base_state.info)
        new_info["rng"] = rng_next
        new_info["command"] = next_cmd
        new_info["skill_id"] = next_skill_id
        new_info["skill_onehot"] = next_onehot
        new_info["skill_command"] = next_cmd
        new_info["skill_phase"] = jp.where(should_resample, jp.float32(0.0), next_phase)
        new_info["ms_step"] = ms_step
        new_info["prev_arm_action"] = action

        new_metrics = dict(base_state.metrics)
        new_metrics["reward/ms_bonus"] = bonus
        new_metrics["reward/ms_skill_specific"] = r_skill
        new_metrics["reward/ms_upper_body"] = r_upper

        # Scale bonus by dt to match Brax/Playground per-step reward scale
        total_reward = base_state.reward + bonus * self._dt
        new_obs = self._augment_obs(base_state.obs, next_onehot)

        return base_state.replace(
            obs=new_obs,
            reward=total_reward,
            info=new_info,
            metrics=new_metrics,
        )
