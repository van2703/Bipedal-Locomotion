"""Procedural Non-Flat Terrain Injection & Wrapper for Unitree G1 (MuJoCo Playground / MJX).

Replaces the mild 5 cm default heightfield inside `G1JoystickRoughTerrain` with
any procedural terrain defined in `configs/terrain.yaml` & `src/envs/terrain.py`:
- `gentle_slopes`          (Level 1: linear incline ~2.3 deg to ~10.2 deg)
- `rolling_hills`          (Level 2: multi-octave harmonic waves 8 cm to 40 cm)
- `rough_terrain`          (Level 3: high-frequency stepped noise 2 cm to 10 cm)
- `steep_slopes_obstacles` (Level 4: steep incline + transverse stairs + 3D obstacle boxes)
- `mixed_terrains`         (4-quadrant arena combining all 4 non-flat terrains simultaneously)

Also wraps `reset()` and `step()` so:
1. The robot always spawns at the exact local surface elevation `ground_z(x, y)`.
2. `state.info` exposes `ground_z_pelvis`, `ground_z_left_foot`, and `ground_z_right_foot`
   for downstream wrappers (e.g., `G1MultiSkillFlatWrapper`).
3. World-frame `feet_phase` reward is compensated to be ground-relative on slopes/hills/stairs.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional, Tuple
import numpy as np
import yaml

from src.envs.terrain import (
    TerrainGenerator,
    generate_gentle_slopes,
    generate_rolling_hills,
    generate_rough_terrain,
    generate_steep_slopes_obstacles,
)

SUPPORTED_CUSTOM_TERRAINS: Tuple[str, ...] = (
    "flat",
    "gentle_slopes",
    "rolling_hills",
    "rough_terrain",
    "steep_slopes_obstacles",
    "mixed_terrains",
)


@dataclass
class CustomTerrainConfig:
    """Configuration for injecting procedural non-flat terrains into MuJoCo Playground."""

    enabled: bool = True
    category: str = "mixed_terrains"
    difficulty: float = 0.45
    terrain_config_path: str = "configs/terrain.yaml"
    arena_half_size_xy: float = 16.0  # 32m x 32m arena on the 256x256 hfield (~12.5 cm/cell)
    seed: int = 42
    spawn_margin: float = 4.0  # Keep spawn at least 4m away from arena borders
    compensate_feet_phase: bool = True

    @classmethod
    def from_dict(cls, data: Optional[Dict[str, Any]]) -> "CustomTerrainConfig":
        if not data:
            return cls(enabled=False)
        kwargs: Dict[str, Any] = {}
        for f_name in cls.__dataclass_fields__:
            if f_name in data and data[f_name] is not None:
                kwargs[f_name] = data[f_name]
        return cls(**kwargs)


def _generate_mixed_terrains_grid(
    nx: int,
    ny: int,
    horizontal_scale: float,
    difficulty: float,
    seed: int,
    categories_cfg: Dict[str, Any],
) -> np.ndarray:
    """Builds a 4-quadrant arena combining all 4 non-flat terrain categories.

    Quadrant layout (x along axis 0, y along axis 1):
    - (x < 0, y < 0): gentle_slopes (centered around 0)
    - (x >= 0, y < 0): rolling_hills
    - (x < 0, y >= 0): rough_terrain
    - (x >= 0, y >= 0): steep_slopes_obstacles (capped incline so quadrant stays smooth)

    Smooth cosine blending along the central x=0 and y=0 seams prevents cliff edges.
    """
    d = float(np.clip(difficulty, 0.0, 1.0))
    rng = np.random.default_rng(seed)

    gs_cfg = categories_cfg.get("gentle_slopes", {})
    rh_cfg = categories_cfg.get("rolling_hills", {})
    rt_cfg = categories_cfg.get("rough_terrain", {})
    st_cfg = categories_cfg.get("steep_slopes_obstacles", {})

    # Generate each terrain across the full grid, centered to zero mean
    q_gentle = generate_gentle_slopes(
        nx, ny, horizontal_scale, d,
        slope_min=float(gs_cfg.get("slope_min", 0.04)),
        slope_max=float(gs_cfg.get("slope_max", 0.18)),
        direction="pyramid",  # Up-and-down ridge so height stays bounded
    )
    q_gentle -= np.mean(q_gentle)

    q_hills = generate_rolling_hills(
        nx, ny, horizontal_scale, d, rng,
        amp_min=float(rh_cfg.get("amplitude_min", 0.08)),
        amp_max=float(rh_cfg.get("amplitude_max", 0.40)),
        wave_min=float(rh_cfg.get("wavelength_min", 4.0)),
        wave_max=float(rh_cfg.get("wavelength_max", 10.0)),
        octaves=int(rh_cfg.get("octaves", 3)),
    )
    q_hills -= np.mean(q_hills)

    q_rough = generate_rough_terrain(
        nx, ny, d, rng,
        noise_min=float(rt_cfg.get("noise_amplitude_min", 0.02)),
        noise_max=float(rt_cfg.get("noise_amplitude_max", 0.10)),
        step_size=float(rt_cfg.get("step_size", 0.005)),
    )
    q_rough -= np.mean(q_rough)

    # For steep_slopes_obstacles in a quadrant, use local coordinate within quadrant
    # and cap total rise so the transition seam stays smooth and traversable
    q_steep = generate_steep_slopes_obstacles(
        nx, ny, horizontal_scale, d, rng,
        steep_min=float(st_cfg.get("steep_slope_min", 0.10)) * 0.7,
        steep_max=float(st_cfg.get("steep_slope_max", 0.25)) * 0.7,
        obs_height_min=float(st_cfg.get("obstacle_height_min", 0.06)),
        obs_height_max=float(st_cfg.get("obstacle_height_max", 0.22)),
    )
    # Remove linear global offset at the center seam (nx//2, ny//2)
    q_steep -= q_steep[nx // 2, ny // 2]
    q_steep = np.clip(q_steep, -1.5, 2.5)

    # Smooth sigmoid blending weights along x and y axes (transition width ~1.6m)
    x_coords = (np.arange(nx) - nx / 2.0) * horizontal_scale
    y_coords = (np.arange(ny) - ny / 2.0) * horizontal_scale
    wx = 1.0 / (1.0 + np.exp(-x_coords / 0.8))  # 0 for x<0, 1 for x>0
    wy = 1.0 / (1.0 + np.exp(-y_coords / 0.8))  # 0 for y<0, 1 for y>0

    wx2 = wx[:, None]
    wy2 = wy[None, :]

    blended = (
        (1.0 - wx2) * (1.0 - wy2) * q_gentle
        + wx2 * (1.0 - wy2) * q_hills
        + (1.0 - wx2) * wy2 * q_rough
        + wx2 * wy2 * q_steep
    )
    return blended.astype(np.float32)


def build_heightfield_grid_xy(
    cfg: CustomTerrainConfig,
    nx: int,
    ny: int,
) -> np.ndarray:
    """Generates a `(nx, ny)` height grid in meters (axis 0 = x, axis 1 = y)."""
    if cfg.category not in SUPPORTED_CUSTOM_TERRAINS:
        raise ValueError(
            f"Unsupported custom terrain category '{cfg.category}'. "
            f"Expected one of {SUPPORTED_CUSTOM_TERRAINS}"
        )

    t_cfg_path = Path(cfg.terrain_config_path)
    raw_cfg: Dict[str, Any] = {}
    if t_cfg_path.exists():
        with open(t_cfg_path, "r", encoding="utf-8") as f:
            raw_cfg = yaml.safe_load(f) or {}

    size_x = 2.0 * float(cfg.arena_half_size_xy)
    size_y = 2.0 * float(cfg.arena_half_size_xy)
    h_scale = size_x / float(max(1, nx - 1))

    if cfg.category == "mixed_terrains":
        heights_xy = _generate_mixed_terrains_grid(
            nx=nx,
            ny=ny,
            horizontal_scale=h_scale,
            difficulty=cfg.difficulty,
            seed=cfg.seed,
            categories_cfg=raw_cfg.get("terrain", {}).get("categories", {}),
        )
    else:
        # Override arena size & scale so TerrainGenerator matches the MuJoCo hfield grid
        patched_cfg = dict(raw_cfg)
        t_section = dict(patched_cfg.get("terrain", {}))
        t_section["arena_size"] = {"x": size_x, "y": size_y}
        t_section["horizontal_scale"] = size_x / float(nx)
        t_section["seed"] = cfg.seed
        patched_cfg["terrain"] = t_section

        gen = TerrainGenerator(patched_cfg)
        arena = gen.generate(category=cfg.category, difficulty=cfg.difficulty, seed=cfg.seed)
        heights_xy = arena.heights.astype(np.float32)

        # Resize/crop cleanly if rounding produced nx +/- 1
        if heights_xy.shape != (nx, ny):
            xs = np.linspace(0, heights_xy.shape[0] - 1, nx).astype(int)
            ys = np.linspace(0, heights_xy.shape[1] - 1, ny).astype(int)
            heights_xy = heights_xy[np.ix_(xs, ys)]

    # Shift so minimum height is 0.0 m (MuJoCo hfield_data must be in [0, 1])
    heights_xy = heights_xy - float(np.min(heights_xy))
    return heights_xy.astype(np.float32)


def inject_procedural_terrain_into_playground_env(
    base_env: Any,
    cfg: CustomTerrainConfig,
) -> Dict[str, Any]:
    """Mutates `base_env._mj_model` and refreshes `base_env._mjx_model` with the custom hfield.

    Requires `base_env` to have an existing hfield (i.e., loaded from `G1JoystickRoughTerrain`).
    Returns metadata including the `(nrow, ncol)` height array in meters (`row -> y`, `col -> x`).
    """
    from mujoco import mjx

    mj_model = base_env._mj_model
    if mj_model.nhfield < 1:
        raise RuntimeError(
            "Base Playground environment has no hfield asset. "
            "Load `G1JoystickRoughTerrain` as the base env when using custom_terrain."
        )

    nrow = int(mj_model.hfield_nrow[0])  # Y axis
    ncol = int(mj_model.hfield_ncol[0])  # X axis

    heights_xy_m = build_heightfield_grid_xy(cfg, nx=ncol, ny=nrow)
    # Transpose (nx, ny) -> (nrow=ny, ncol=nx) to match MuJoCo's (row=y, col=x) convention
    heights_yx_m = heights_xy_m.T.copy()

    max_h = float(np.max(heights_yx_m))
    elev_z = max(0.05, max_h)
    base_z = 0.5
    norm_grid = np.clip(heights_yx_m / elev_z, 0.0, 1.0).astype(np.float32)

    half_x = float(cfg.arena_half_size_xy)
    half_y = float(cfg.arena_half_size_xy)

    adr = int(mj_model.hfield_adr[0])
    count = nrow * ncol
    mj_model.hfield_size[0] = np.array([half_x, half_y, elev_z, base_z], dtype=np.float64)
    mj_model.hfield_data[adr : adr + count] = norm_grid.ravel()

    # Refresh MJX model on device so JAX physics uses the new terrain
    base_env._mjx_model = mjx.put_model(mj_model)

    return {
        "category": cfg.category,
        "difficulty": float(cfg.difficulty),
        "nrow": nrow,
        "ncol": ncol,
        "half_x": half_x,
        "half_y": half_y,
        "min_height_m": float(np.min(heights_yx_m)),
        "max_height_m": max_h,
        "elev_z": elev_z,
        "heights_yx_m": heights_yx_m,
    }


def query_ground_height_jax(
    heights_yx_m: Any,
    x: Any,
    y: Any,
    half_x: float,
    half_y: float,
) -> Any:
    """Bilinearly interpolates terrain height (meters) at world `(x, y)` in pure JAX."""
    import jax.numpy as jp

    nrow, ncol = heights_yx_m.shape
    u = jp.clip((x + half_x) / (2.0 * half_x), 0.0, 1.0) * (ncol - 1)
    v = jp.clip((y + half_y) / (2.0 * half_y), 0.0, 1.0) * (nrow - 1)

    c0 = jp.floor(u).astype(jp.int32)
    r0 = jp.floor(v).astype(jp.int32)
    c1 = jp.minimum(c0 + 1, ncol - 1)
    r1 = jp.minimum(r0 + 1, nrow - 1)

    du = u - c0
    dv = v - r0

    h00 = heights_yx_m[r0, c0]
    h01 = heights_yx_m[r0, c1]
    h10 = heights_yx_m[r1, c0]
    h11 = heights_yx_m[r1, c1]

    return (
        (1.0 - dv) * (1.0 - du) * h00
        + (1.0 - dv) * du * h01
        + dv * (1.0 - du) * h10
        + dv * du * h11
    )


class G1CustomTerrainWrapper:
    """JAX-JIT-compatible wrapper for procedural non-flat terrains on Unitree G1."""

    def __init__(
        self,
        base_env: Any,
        config: Optional[CustomTerrainConfig] = None,
    ):
        import jax.numpy as jp

        self._env = base_env
        self.terrain_cfg = config or CustomTerrainConfig()
        self.terrain_meta = inject_procedural_terrain_into_playground_env(
            base_env, self.terrain_cfg
        )

        self._heights_yx = jp.asarray(self.terrain_meta["heights_yx_m"], dtype=jp.float32)
        self._half_x = float(self.terrain_meta["half_x"])
        self._half_y = float(self.terrain_meta["half_y"])
        self._dt = float(getattr(base_env, "dt", 0.02))

        feet_ids = getattr(base_env, "_feet_site_id", None)
        if feet_ids is not None and len(feet_ids) >= 2:
            self._left_foot_site = int(feet_ids[0])
            self._right_foot_site = int(feet_ids[1])
        else:
            self._left_foot_site, self._right_foot_site = 1, 2

        self._feet_phase_scale = float(
            getattr(getattr(getattr(base_env, "_config", None), "reward_config", None), "scales", {}).get("feet_phase", 1.0)
        )
        self._max_foot_height = float(
            getattr(getattr(getattr(base_env, "_config", None), "reward_config", None), "max_foot_height", 0.15)
        )

    @property
    def observation_size(self) -> Any:
        return self._env.observation_size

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

    def _ground_z(self, x: Any, y: Any) -> Any:
        return query_ground_height_jax(self._heights_yx, x, y, self._half_x, self._half_y)

    def _attach_ground_info(self, state: Any) -> Any:
        data = state.data
        pelvis_gz = self._ground_z(data.qpos[0], data.qpos[1])
        lf_pos = data.site_xpos[self._left_foot_site]
        rf_pos = data.site_xpos[self._right_foot_site]
        lf_gz = self._ground_z(lf_pos[0], lf_pos[1])
        rf_gz = self._ground_z(rf_pos[0], rf_pos[1])

        new_info = dict(state.info)
        new_info["ground_z_pelvis"] = pelvis_gz
        new_info["ground_z_left_foot"] = lf_gz
        new_info["ground_z_right_foot"] = rf_gz
        return state.replace(info=new_info)

    def reset(self, rng: Any) -> Any:
        import jax
        import jax.numpy as jp
        from mujoco_playground._src import mjx_env

        rng_base, rng_spawn, rng_yaw = jax.random.split(rng, 3)
        state = self._env.reset(rng_base)

        margin = float(self.terrain_cfg.spawn_margin)
        max_x = max(1.0, self._half_x - margin)
        max_y = max(1.0, self._half_y - margin)

        if self.terrain_cfg.category == "steep_slopes_obstacles":
            # Map safe spawn zone x in [5, 12]m, y in [25, 55]m (before x=14m obstacles) for large arenas;
            # on compact 32m arenas (half_x <= 20m), spawn just ahead of the obstacles facing uphill (+x).
            if self._half_x >= 30.0:
                x_lo, x_hi = -self._half_x + 5.0, -self._half_x + 12.0
                y_lo = max(-max_y, -self._half_y + 25.0)
                y_hi = min(max_y, -self._half_y + 55.0)
            else:
                x_lo, x_hi = -2.5, 3.0
                y_lo, y_hi = -max_y * 0.7, max_y * 0.7
            spawn_x = jax.random.uniform(rng_spawn, (), minval=x_lo, maxval=x_hi)
            rng_spawn, rng_y = jax.random.split(rng_spawn)
            spawn_y = jax.random.uniform(rng_y, (), minval=y_lo, maxval=y_hi)
            yaw = jax.random.uniform(rng_yaw, (), minval=-0.35, maxval=0.35)
        elif self.terrain_cfg.category == "gentle_slopes":
            # Spawn toward the lower (-x) side facing generally uphill (+x)
            if self._half_x >= 30.0:
                x_lo, x_hi = -self._half_x + 5.0, -self._half_x + 12.0
                y_lo = max(-max_y, -self._half_y + 25.0)
                y_hi = min(max_y, -self._half_y + 55.0)
            else:
                x_lo, x_hi = -max_x, -max_x * 0.25
                y_lo, y_hi = -max_y, max_y
            spawn_x = jax.random.uniform(rng_spawn, (), minval=x_lo, maxval=x_hi)
            rng_spawn, rng_y = jax.random.split(rng_spawn)
            spawn_y = jax.random.uniform(rng_y, (), minval=y_lo, maxval=y_hi)
            yaw = jax.random.uniform(rng_yaw, (), minval=-0.4, maxval=0.4)
        else:
            # Uniform safe spawn across the arena (covers all 4 quadrants in mixed_terrains)
            rng_x, rng_y = jax.random.split(rng_spawn)
            spawn_x = jax.random.uniform(rng_x, (), minval=-max_x, maxval=max_x)
            spawn_y = jax.random.uniform(rng_y, (), minval=-max_y, maxval=max_y)
            yaw = jax.random.uniform(rng_yaw, (), minval=-jp.pi, maxval=jp.pi)

        gz = self._ground_z(spawn_x, spawn_y)
        init_z = self._env._init_q[2]
        qpos = state.data.qpos
        qpos = qpos.at[0].set(spawn_x)
        qpos = qpos.at[1].set(spawn_y)
        qpos = qpos.at[2].set(init_z + gz + 0.03)

        # Rotate base quaternion by yaw around +Z in pure JAX (no private math imports)
        w1, x1, y1, z1 = self._env._init_q[3], self._env._init_q[4], self._env._init_q[5], self._env._init_q[6]
        w2, z2 = jp.cos(0.5 * yaw), jp.sin(0.5 * yaw)
        new_quat = jp.array([
            w1 * w2 - z1 * z2,
            x1 * w2 + y1 * z2,
            y1 * w2 - x1 * z2,
            z1 * w2 + w1 * z2,
        ], dtype=jp.float32)
        qpos = qpos.at[3:7].set(new_quat)

        new_data = mjx_env.init(
            self._env.mjx_model,
            qpos=qpos,
            qvel=state.data.qvel,
            ctrl=state.data.ctrl,
        )
        state = state.replace(data=new_data)
        return self._attach_ground_info(state)

    def step(self, state: Any, action: Any) -> Any:
        import jax.numpy as jp
        from mujoco_playground._src import gait

        next_state = self._env.step(state, action)
        next_state = self._attach_ground_info(next_state)

        if self.terrain_cfg.compensate_feet_phase and self._feet_phase_scale != 0.0:
            data = next_state.data
            lf_z_rel = data.site_xpos[self._left_foot_site, 2] - next_state.info["ground_z_left_foot"]
            rf_z_rel = data.site_xpos[self._right_foot_site, 2] - next_state.info["ground_z_right_foot"]
            foot_z_rel = jp.array([lf_z_rel, rf_z_rel], dtype=jp.float32)

            rz = gait.get_rz(next_state.info["phase"], swing_height=self._max_foot_height)
            rel_err = jp.sum(jp.square(foot_z_rel - rz))
            rel_feet_phase = jp.exp(-rel_err / 0.01)

            cmd = next_state.info.get("command", jp.zeros(3))
            body_linvel = self._env.get_global_linvel(data, "pelvis")[:2]
            body_angvel = self._env.get_global_angvel(data, "pelvis")[2]
            mask = jp.logical_or(
                jp.logical_or(jp.linalg.norm(body_linvel) > 0.1, jp.abs(body_angvel) > 0.1),
                jp.linalg.norm(cmd) > 0.01,
            )
            rel_feet_phase = rel_feet_phase * mask * self._feet_phase_scale

            old_feet_phase = next_state.metrics.get("reward/feet_phase", jp.float32(0.0))
            delta = rel_feet_phase - old_feet_phase

            new_metrics = dict(next_state.metrics)
            new_metrics["reward/feet_phase"] = rel_feet_phase
            next_state = next_state.replace(
                reward=next_state.reward + delta * self._dt,
                metrics=new_metrics,
            )

        return next_state
