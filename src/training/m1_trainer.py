"""Brax PPO training pipeline for Model M1 (Standard & Multi-Skill MLP) on MuJoCo Playground.

Implements Phase 2 (environment inspection), Phase 3 (PPO walking baseline),
and Flat Multi-Skill continuation with Zero-Pad Warm-Start (103-D -> 107-D).
"""

from __future__ import annotations

import functools
import json
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import yaml


def load_ppo_config(config_path: str | Path) -> Dict[str, Any]:
    """Loads M1 PPO YAML configuration."""
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"PPO config file not found: {path}")
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    return cfg


def build_effective_ppo_params(
    cfg: Dict[str, Any],
    base_playground_params: Optional[Dict[str, Any]] = None,
    *,
    num_envs: Optional[int] = None,
    num_timesteps: Optional[int] = None,
    seed: Optional[int] = None,
    smoke_test: bool = False,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Merges Playground defaults, YAML config, smoke-test preset, and CLI overrides.

    Returns:
        (ppo_training_params, network_factory_kwargs)
    """
    ppo_cfg = dict(cfg.get("ppo", {}))
    use_defaults = bool(ppo_cfg.pop("use_playground_defaults", True))

    merged: Dict[str, Any] = {}
    if use_defaults and base_playground_params:
        merged.update(dict(base_playground_params))

    # Extract network_factory cleanly so we merge dict keys rather than clobbering blindly
    nf_kwargs: Dict[str, Any] = {}
    if "network_factory" in merged and merged["network_factory"] is not None:
        nf_kwargs.update(dict(merged.pop("network_factory")))

    yaml_nf = ppo_cfg.pop("network_factory", None)
    if yaml_nf:
        nf_kwargs.update(dict(yaml_nf))

    # Apply YAML PPO overrides
    for k, v in ppo_cfg.items():
        if v is not None:
            merged[k] = v

    # Apply smoke-test overrides if requested
    if smoke_test:
        smoke_cfg = cfg.get("smoke_test", {})
        for k, v in smoke_cfg.items():
            if v is not None:
                merged[k] = v

    # Apply explicit CLI overrides last (highest priority)
    if num_envs is not None:
        merged["num_envs"] = int(num_envs)
    if num_timesteps is not None:
        merged["num_timesteps"] = int(num_timesteps)
    if seed is not None:
        merged["seed"] = int(seed)

    # Convert list layer sizes to tuples (expected by Brax network factory)
    for layer_key in ("policy_hidden_layer_sizes", "value_hidden_layer_sizes"):
        if layer_key in nf_kwargs and isinstance(nf_kwargs[layer_key], list):
            nf_kwargs[layer_key] = tuple(int(x) for x in nf_kwargs[layer_key])

    return merged, nf_kwargs


def _install_jax_brax_compat_shim() -> None:
    """Provides drop-in shims for JAX APIs removed in JAX 0.12+ still called by Brax 0.14.x."""
    import jax
    import jax.numpy as jnp
    import numpy as np
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

    if not hasattr(jax, "device_put_replicated"):
        def _device_put_replicated(x, devices):
            dev_list = list(devices)
            mesh = Mesh(np.array(dev_list), axis_names=("_rep",))
            sharding = NamedSharding(mesh, P("_rep"))
            return jax.tree.map(
                lambda leaf: jax.device_put(
                    jnp.broadcast_to(
                        jnp.asarray(leaf), (len(dev_list),) + jnp.asarray(leaf).shape
                    ),
                    sharding,
                ),
                x,
            )

        setattr(jax, "device_put_replicated", _device_put_replicated)

    if not hasattr(jax, "device_put_sharded"):
        def _device_put_sharded(shards, devices):
            dev_list = list(devices)
            mesh = Mesh(np.array(dev_list), axis_names=("_shard",))
            sharding = NamedSharding(mesh, P("_shard"))
            stacked = jax.tree.map(lambda *xs: jnp.stack(xs, axis=0), *shards)
            return jax.device_put(stacked, sharding)

        setattr(jax, "device_put_sharded", _device_put_sharded)

    # JAX v0.11+ removed jax.core.get_opaque_trace_state (still called by Flax on Python 3.13 Colab)
    if "get_opaque_trace_state" not in getattr(jax.core, "__dict__", {}):
        try:
            from jax.extend import core as _jax_extend_core
            if hasattr(_jax_extend_core, "get_opaque_trace_state"):
                setattr(jax.core, "get_opaque_trace_state", _jax_extend_core.get_opaque_trace_state)
        except Exception:
            pass


def _resolve_playground_loader():
    """Returns the MuJoCo Playground loader module (supports both 1.x `locomotion` and 0.x `registry`)."""
    import mujoco_playground

    for mod_name in ("locomotion", "registry"):
        mod = getattr(mujoco_playground, mod_name, None)
        if mod is not None and hasattr(mod, "load"):
            return mod
    try:
        from mujoco_playground import locomotion
        if hasattr(locomotion, "load"):
            return locomotion
    except ImportError:
        pass
    from mujoco_playground import registry
    return registry


def inspect_playground_g1_env(env_name: str = "G1JoystickFlatTerrain") -> Dict[str, Any]:
    """Loads and inspects a MuJoCo Playground G1 locomotion environment."""
    loader = _resolve_playground_loader()

    env = loader.load(env_name)
    env_cfg = loader.get_default_config(env_name) if hasattr(loader, "get_default_config") else {}
    randomizer = (
        loader.get_domain_randomizer(env_name)
        if hasattr(loader, "get_domain_randomizer")
        else None
    )

    obs_size = env.observation_size
    if isinstance(obs_size, dict):
        obs_summary = {k: tuple(v) if hasattr(v, "__iter__") else int(v) for k, v in obs_size.items()}
    else:
        obs_summary = int(obs_size)

    info = {
        "env_name": env_name,
        "loader_module": getattr(loader, "__name__", str(loader)),
        "observation_size": obs_summary,
        "action_size": int(env.action_size),
        "ctrl_dt": float(getattr(env, "dt", env_cfg.get("ctrl_dt", 0.02) if hasattr(env_cfg, "get") else 0.02)),
        "sim_dt": float(getattr(env, "sim_dt", env_cfg.get("sim_dt", 0.002) if hasattr(env_cfg, "get") else 0.002)),
        "has_domain_randomizer": randomizer is not None,
    }
    return info


def _pad_normalizer_state(normalizer_params: Any, extra_dims: int) -> Any:
    """Extends RunningStatisticsState arrays by `extra_dims` (mean=0, var=0, std=1)."""
    if extra_dims <= 0:
        return normalizer_params
    import numpy as np

    def _pad_tree(tree: Any, fill_value: float) -> Any:
        if isinstance(tree, dict):
            return {k: _pad_tree(v, fill_value) for k, v in tree.items()}
        arr = np.asarray(tree)
        if arr.ndim == 0:
            return tree
        pad_shape = arr.shape[:-1] + (extra_dims,)
        pad_arr = np.full(pad_shape, fill_value, dtype=arr.dtype)
        return np.concatenate([arr, pad_arr], axis=-1)

    updates: Dict[str, Any] = {}
    if hasattr(normalizer_params, "mean"):
        updates["mean"] = _pad_tree(normalizer_params.mean, 0.0)
    if hasattr(normalizer_params, "summed_variance"):
        updates["summed_variance"] = _pad_tree(normalizer_params.summed_variance, 0.0)
    if hasattr(normalizer_params, "std"):
        updates["std"] = _pad_tree(normalizer_params.std, 1.0)

    if hasattr(normalizer_params, "replace"):
        return normalizer_params.replace(**updates)
    if hasattr(normalizer_params, "_replace"):
        return normalizer_params._replace(**updates)
    return normalizer_params


def _pad_mlp_input_layer(net_params: Dict[str, Any], extra_dims: int) -> Dict[str, Any]:
    """Zero-pads the first Dense layer kernel (`hidden_0.kernel`) along axis 0."""
    if extra_dims <= 0 or not isinstance(net_params, dict):
        return net_params
    import numpy as np

    out = {k: (dict(v) if isinstance(v, dict) else v) for k, v in net_params.items()}
    inner = out.get("params", out)
    if isinstance(inner, dict) and "hidden_0" in inner and isinstance(inner["hidden_0"], dict):
        h0 = dict(inner["hidden_0"])
        if "kernel" in h0:
            kernel = np.asarray(h0["kernel"])
            pad = np.zeros((extra_dims, kernel.shape[1]), dtype=kernel.dtype)
            h0["kernel"] = np.concatenate([kernel, pad], axis=0)
        if "params" in out:
            new_inner = dict(out["params"])
            new_inner["hidden_0"] = h0
            out["params"] = new_inner
        else:
            out["hidden_0"] = h0
    return out


def expand_warm_start_params(params: Any, extra_obs_dims: int = 0) -> Any:
    """Expands saved Brax PPO params `(norm, policy[, value])` by `extra_obs_dims`.

    Copies all pretrained weights verbatim and zero-initializes the newly added
    input columns so policy outputs at step 0 match the pretrained baseline exactly.
    """
    if extra_obs_dims <= 0:
        return params
    if not isinstance(params, (tuple, list)) or len(params) < 2:
        raise ValueError(f"Expected Brax PPO params tuple of length 2 or 3, got {type(params)}")

    norm_params = _pad_normalizer_state(params[0], extra_obs_dims)
    policy_params = _pad_mlp_input_layer(params[1], extra_obs_dims)
    if len(params) >= 3:
        value_params = _pad_mlp_input_layer(params[2], extra_obs_dims)
        return (norm_params, policy_params, value_params, *params[3:])
    return (norm_params, policy_params)


def train_m1_playground_ppo(
    config_path: str | Path,
    output_dir: str | Path,
    *,
    env_name_override: Optional[str] = None,
    num_envs: Optional[int] = None,
    num_timesteps: Optional[int] = None,
    seed: Optional[int] = None,
    smoke_test: bool = False,
    warm_start_params_path: Optional[str | Path] = None,
    terrain_category_override: Optional[str] = None,
    terrain_difficulty_override: Optional[float] = None,
) -> Dict[str, Any]:
    """Trains Model M1 (Standard or Multi-Skill PPO MLP) using MuJoCo Playground + Brax PPO."""
    import jax
    from brax.io import model as brax_model
    from brax.training.agents.ppo import networks as ppo_networks
    from brax.training.agents.ppo import train as ppo
    from mujoco_playground import wrapper

    from src.envs.g1_custom_terrain_wrapper import CustomTerrainConfig, G1CustomTerrainWrapper
    from src.envs.g1_multiskill_env import G1MultiSkillFlatWrapper, MultiSkillConfig
    from src.envs.g1_robustness import (
        G1RobustnessWrapper,
        RobustnessConfig,
        make_robust_domain_randomizer,
    )

    cfg = load_ppo_config(config_path)
    env_cfg_section = cfg.get("environment", {})
    log_cfg = cfg.get("logging", {})
    ms_cfg_section = cfg.get("multiskill", {})
    ws_cfg_section = cfg.get("warm_start", {})
    ct_cfg_section = dict(cfg.get("custom_terrain", {}))
    rob_cfg_section = dict(cfg.get("robustness", {}))

    if terrain_category_override is not None:
        ct_cfg_section["category"] = terrain_category_override
        if terrain_category_override != "flat":
            ct_cfg_section["enabled"] = True
    if terrain_difficulty_override is not None:
        ct_cfg_section["difficulty"] = float(terrain_difficulty_override)

    use_custom_terrain = bool(ct_cfg_section.get("enabled", False))
    env_name = env_name_override or env_cfg_section.get(
        "playground_env_name",
        "G1JoystickRoughTerrain" if use_custom_terrain else "G1JoystickFlatTerrain",
    )
    if use_custom_terrain and env_name == "G1JoystickFlatTerrain":
        env_name = "G1JoystickRoughTerrain"

    use_dr = bool(env_cfg_section.get("use_domain_randomization", True))
    use_multiskill = bool(ms_cfg_section.get("enabled", False))

    out_dir = Path(output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = out_dir / "metrics.jsonl"

    print(f"\n[+] Loading MuJoCo Playground environment: {env_name}", flush=True)
    env_info = inspect_playground_g1_env(env_name)

    loader = _resolve_playground_loader()
    env = loader.load(env_name)
    eval_env_cfg = loader.get_default_config(env_name) if hasattr(loader, "get_default_config") else None
    eval_env = loader.load(env_name, config=eval_env_cfg) if eval_env_cfg is not None else loader.load(env_name)

    custom_terrain_meta: Dict[str, Any] = {"enabled": False}
    if use_custom_terrain:
        ct_config = CustomTerrainConfig.from_dict(ct_cfg_section)
        env = G1CustomTerrainWrapper(env, config=ct_config)
        eval_env = G1CustomTerrainWrapper(eval_env, config=ct_config)
        custom_terrain_meta = {
            "enabled": True,
            "category": ct_config.category,
            "difficulty": float(ct_config.difficulty),
            "terrain_config_path": ct_config.terrain_config_path,
            "arena_half_size_xy": float(ct_config.arena_half_size_xy),
            "seed": int(ct_config.seed),
            "spawn_margin": float(ct_config.spawn_margin),
            "compensate_feet_phase": bool(ct_config.compensate_feet_phase),
            "max_height_m": float(env.terrain_meta["max_height_m"]),
        }
        print(
            f"[+] Custom procedural terrain injected: category={ct_config.category}, "
            f"d={ct_config.difficulty:.2f}, arena={2*ct_config.arena_half_size_xy:.0f}m x "
            f"{2*ct_config.arena_half_size_xy:.0f}m, max_h={env.terrain_meta['max_height_m']:.2f}m",
            flush=True,
        )

    use_robustness = bool(rob_cfg_section.get("enabled", False))
    robustness_meta: Dict[str, Any] = {"enabled": False}
    rob_config: Optional[RobustnessConfig] = None
    if use_robustness:
        rob_config = RobustnessConfig.from_dict(rob_cfg_section)
        env = G1RobustnessWrapper(env, config=rob_config)
        eval_env = G1RobustnessWrapper(eval_env, config=rob_config)
        robustness_meta = {
            "enabled": True,
            "push_enabled": bool(rob_config.push_enabled),
            "push_interval_range": list(rob_config.push_interval_range),
            "push_magnitude_range": list(rob_config.push_magnitude_range),
            "friction_range": list(rob_config.friction_range),
            "torso_mass_range": list(rob_config.torso_mass_range),
            "recovery_bonus_scale": float(rob_config.recovery_bonus_scale),
        }
        print(
            f"[+] Robustness wrapper enabled: push={rob_config.push_magnitude_range} m/s "
            f"every {rob_config.push_interval_range}s, friction={rob_config.friction_range}, "
            f"torso_mass={rob_config.torso_mass_range} kg",
            flush=True,
        )

    if use_multiskill:
        ms_config = MultiSkillConfig.from_dict(ms_cfg_section)
        env = G1MultiSkillFlatWrapper(env, config=ms_config)
        eval_env = G1MultiSkillFlatWrapper(eval_env, config=ms_config)
        obs_size = env.observation_size
        env_info["observation_size"] = (
            {k: tuple(v) if hasattr(v, "__iter__") else int(v) for k, v in obs_size.items()}
            if isinstance(obs_size, dict)
            else int(obs_size)
        )
        env_info["multiskill_enabled"] = True

    print(f"    Loader module:    {env_info['loader_module']}", flush=True)
    print(f"    Observation size: {env_info['observation_size']}", flush=True)
    print(f"    Action size:      {env_info['action_size']}", flush=True)
    print(f"    Control dt:       {env_info['ctrl_dt']}s ({1.0 / env_info['ctrl_dt']:.0f} Hz)", flush=True)
    print(f"    Physics sim dt:   {env_info['sim_dt']}s ({1.0 / env_info['sim_dt']:.0f} Hz)", flush=True)
    print(f"    Domain randomizer available: {env_info['has_domain_randomizer']} (enabled={use_dr})", flush=True)
    print(f"    Multi-Skill wrapper enabled: {use_multiskill}", flush=True)

    if use_dr and use_robustness and rob_config is not None:
        randomizer = make_robust_domain_randomizer(rob_config)
    elif use_dr and hasattr(loader, "get_domain_randomizer"):
        randomizer = loader.get_domain_randomizer(env_name)
    else:
        randomizer = None

    # Resolve optional warm-start params (supports Zero-Pad input expansion 103->107)
    resolved_ws_path: Optional[Path] = None
    restore_params = None
    ws_extra_dims = int(ws_cfg_section.get("extra_obs_dims", 4 if use_multiskill else 0))
    if warm_start_params_path is not None:
        resolved_ws_path = Path(warm_start_params_path)
    elif bool(ws_cfg_section.get("enabled", False)) and ws_cfg_section.get("params_path"):
        resolved_ws_path = Path(ws_cfg_section["params_path"])

    if resolved_ws_path is not None:
        if not resolved_ws_path.exists():
            raise FileNotFoundError(f"Warm-start params file not found: {resolved_ws_path}")
        raw_params = brax_model.load_params(str(resolved_ws_path))
        restore_params = expand_warm_start_params(raw_params, extra_obs_dims=ws_extra_dims)
        print(
            f"[+] Warm-start loaded from {resolved_ws_path} (extra_obs_dims=+{ws_extra_dims})",
            flush=True,
        )

    base_ppo: Dict[str, Any] = {}
    try:
        from mujoco_playground.config import locomotion_params
        base_ppo = dict(locomotion_params.brax_ppo_config(env_name))
    except Exception as exc:
        print(f"[!] Note: brax_ppo_config fallback ({exc}); using YAML hyperparameters.", flush=True)

    ppo_training_params, nf_kwargs = build_effective_ppo_params(
        cfg,
        base_playground_params=base_ppo,
        num_envs=num_envs,
        num_timesteps=num_timesteps,
        seed=seed,
        smoke_test=smoke_test,
    )

    print("\n[+] Effective M1 PPO Hyperparameters:", flush=True)
    for key in sorted(ppo_training_params.keys()):
        print(f"    {key}: {ppo_training_params[key]}", flush=True)
    print(f"    network_factory: {nf_kwargs}", flush=True)

    # Save resolved run config for reproducibility (PLAN-1.md Phase 9)
    resolved_meta = {
        "model_id": "M1",
        "timestamp": datetime.now().isoformat(),
        "env_info": env_info,
        "custom_terrain": custom_terrain_meta,
        "robustness": robustness_meta,
        "multiskill": ms_cfg_section if use_multiskill else {"enabled": False},
        "warm_start": {
            "enabled": restore_params is not None,
            "params_path": str(resolved_ws_path) if resolved_ws_path is not None else None,
            "extra_obs_dims": ws_extra_dims if restore_params is not None else 0,
        },
        "smoke_test": smoke_test,
        "jax_devices": [f"{d.device_kind} ({d.platform}:{d.id})" for d in jax.devices()],
        "ppo_params": {k: (list(v) if isinstance(v, tuple) else v) for k, v in ppo_training_params.items()},
        "network_factory": {k: (list(v) if isinstance(v, tuple) else v) for k, v in nf_kwargs.items()},
    }
    with open(out_dir / "resolved_config.json", "w", encoding="utf-8") as f:
        json.dump(resolved_meta, f, indent=2)

    network_factory = (
        functools.partial(ppo_networks.make_ppo_networks, **nf_kwargs)
        if nf_kwargs
        else ppo_networks.make_ppo_networks
    )

    times = [time.perf_counter()]
    history = []

    def progress_fn(num_steps: int, metrics: Dict[str, Any]) -> None:
        now = time.perf_counter()
        elapsed = now - times[0]
        times.append(now)

        reward = float(metrics.get("eval/episode_reward", float("nan")))
        reward_std = float(metrics.get("eval/episode_reward_std", float("nan")))
        ep_len = float(metrics.get("eval/avg_episode_length", float("nan")))

        print(
            f"[Step {num_steps:>10,d} | {elapsed:>6.1f}s] "
            f"eval/reward = {reward:>8.3f} +/- {reward_std:>6.3f} | avg_len = {ep_len:>6.1f}",
            flush=True,
        )

        record = {
            "num_steps": int(num_steps),
            "elapsed_sec": round(elapsed, 3),
            **{k: float(v) for k, v in metrics.items() if hasattr(v, "__float__")},
        }
        history.append(record)

        if log_cfg.get("save_metrics_jsonl", True):
            with open(metrics_path, "a", encoding="utf-8") as mf:
                mf.write(json.dumps(record) + "\n")

    train_kwargs: Dict[str, Any] = dict(ppo_training_params)
    if log_cfg.get("save_checkpoints", True):
        train_kwargs["save_checkpoint_path"] = str(ckpt_dir)
    if restore_params is not None:
        train_kwargs["restore_params"] = restore_params
        train_kwargs["restore_value_fn"] = True

    train_fn = functools.partial(
        ppo.train,
        **train_kwargs,
        network_factory=network_factory,
        randomization_fn=randomizer,
        progress_fn=progress_fn,
    )

    _install_jax_brax_compat_shim()
    print("\n[+] Starting M1 Brax PPO training (first step includes JAX JIT compilation)...", flush=True)
    t_start = time.perf_counter()
    make_inference_fn, params, final_metrics = train_fn(
        environment=env,
        eval_env=eval_env,
        wrap_env_fn=wrapper.wrap_for_brax_training,
    )
    total_wall_s = time.perf_counter() - t_start

    # Persist final policy parameters in Brax format for easy evaluation/rendering
    params_path = out_dir / "m1_final_params"
    brax_model.save_params(str(params_path), params)

    jit_time_s = (times[1] - times[0]) if len(times) > 1 else 0.0
    summary = {
        "model_id": "M1",
        "env_name": env_name,
        "multiskill_enabled": use_multiskill,
        "warm_start_params": str(resolved_ws_path) if resolved_ws_path is not None else None,
        "smoke_test": smoke_test,
        "total_wall_time_sec": round(total_wall_s, 2),
        "jit_compile_approx_sec": round(jit_time_s, 2),
        "final_params_path": str(params_path),
        "checkpoints_dir": str(ckpt_dir),
        "metrics_jsonl": str(metrics_path),
        "final_metrics": {k: float(v) for k, v in final_metrics.items() if hasattr(v, "__float__")},
        "num_eval_points": len(history),
    }

    if log_cfg.get("save_summary_json", True):
        with open(out_dir / "training_summary.json", "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)

    print("\n==================================================================", flush=True)
    print(f"[✓] M1 Training Completed in {total_wall_s:.1f}s (JIT ~{jit_time_s:.1f}s)", flush=True)
    print(f"[✓] Final params saved to: {params_path}", flush=True)
    print(f"[✓] Checkpoints saved in:  {ckpt_dir}", flush=True)
    print(f"[✓] Metrics log saved to:  {metrics_path}", flush=True)
    print("==================================================================", flush=True)
    return summary
