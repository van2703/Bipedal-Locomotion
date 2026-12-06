"""Kaggle Dual-T4 Training Entrypoint for Unitree G1 Locomotion.

Optimized for 2x NVIDIA Tesla T4 (16GB VRAM each) and AWS A10G (24GB).
Supports:
- Model selection: M1 (Baseline PPO), M2 (Large MLP), M3 (History Stacking), M4 (Encoder)
- Procedural singular terrain heightfield integration
- Real MuJoCo Playground + Brax PPO training for M1 (Phase 2 & Phase 3)
- Fast `--smoke-test`, `--inspect-only`, and local `--dry-run` modes
"""

import argparse
import os
import sys
from pathlib import Path

# Ensure repository root is importable when invoked as `python scripts/train_kaggle.py`
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

# Configure XLA memory management before JAX imports
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.85")
os.environ.setdefault("TF_FORCE_GPU_ALLOW_GROWTH", "true")

try:
    import jax
except ImportError:
    jax = None

from src.envs.g1_terrain_env import G1EnvConfig, UnifiedG1TerrainEnv
from src.envs.terrain_utils import export_heightfield_to_mujoco_asset
from src.training.m1_trainer import (
    build_effective_ppo_params,
    inspect_playground_g1_env,
    load_ppo_config,
    train_m1_playground_ppo,
)


def main():
    parser = argparse.ArgumentParser(description="Train Unitree G1 Locomotion on Kaggle Dual-T4")
    parser.add_argument(
        "--model",
        type=str,
        default="M1",
        choices=["M1", "M2", "M3", "M4"],
        help="Policy architecture: M1 (baseline), M2, M3, or M4",
    )
    parser.add_argument(
        "--category",
        type=str,
        default=None,
        choices=["flat", "gentle_slopes", "rolling_hills", "rough_terrain", "steep_slopes_obstacles"],
        help="Singular terrain category for local terrain/curriculum tracking",
    )
    parser.add_argument(
        "--difficulty",
        type=float,
        default=0.0,
        help="Initial curriculum difficulty d in [0, 1]",
    )
    parser.add_argument(
        "--terrain-config",
        type=str,
        default="configs/terrain.yaml",
        help="Path to terrain configuration YAML",
    )
    parser.add_argument(
        "--ppo-config",
        type=str,
        default="configs/ppo_baseline.yaml",
        help="Path to PPO training configuration YAML (used for M1)",
    )
    parser.add_argument(
        "--env-name",
        type=str,
        default=None,
        help="Override MuJoCo Playground env name (default from YAML: G1JoystickFlatTerrain)",
    )
    parser.add_argument(
        "--num-envs",
        type=int,
        default=None,
        help="Override parallel environment count (default from YAML: 2048)",
    )
    parser.add_argument(
        "--num-timesteps",
        type=int,
        default=None,
        help="Override total PPO environment steps (default from YAML)",
    )
    parser.add_argument(
        "--history-len",
        type=int,
        default=5,
        help="Number of history timesteps (k) for M3/M4",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Override master PRNG seed (default from YAML: 42)",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="results/m1_flat_seed42",
        help="Checkpoint and logs output directory",
    )
    parser.add_argument(
        "--warm-start-params",
        type=str,
        default=None,
        help="Optional path to pretrained Brax params for warm-start (overrides YAML warm_start.params_path)",
    )
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="Run a short 2-3 minute smoke training run on GPU to verify the full PPO pipeline",
    )
    parser.add_argument(
        "--inspect-only",
        action="store_true",
        help="Load and inspect the MuJoCo Playground G1 environment without training",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Verify terrain setup and M1 PPO config resolution locally without requiring JAX/GPU",
    )
    args = parser.parse_args()

    print("==================================================================")
    print(" Unitree G1 Adaptive Locomotion Training (Kaggle Dual-T4)")
    print("==================================================================")

    # 1. Device Inspection
    effective_num_envs = args.num_envs if args.num_envs is not None else 2048
    if jax is not None:
        devices = jax.devices()
        print(f"[+] Active JAX Devices ({len(devices)}):")
        for i, dev in enumerate(devices):
            print(f"    GPU {i}: {dev.device_kind} (platform={dev.platform}, id={dev.id})")

        if len(devices) >= 2:
            print(f"[✓] Dual-device setup detected: ~{effective_num_envs // 2} envs per T4 GPU.")
        else:
            print(f"[!] Running on {len(devices)} device(s): {effective_num_envs} envs on device.")
    else:
        print("[!] JAX not installed in current Python environment (CPU/local mode).")

    # 2. Optional Environment Inspection Mode (Phase 2)
    if args.inspect_only:
        cfg = load_ppo_config(args.ppo_config)
        env_name = args.env_name or cfg.get("environment", {}).get("playground_env_name", "G1JoystickFlatTerrain")
        info = inspect_playground_g1_env(env_name)
        print("\n[+] MuJoCo Playground G1 Environment Inspection:")
        for k, v in info.items():
            print(f"    {k}: {v}")
        print("==================================================================")
        return

    # 3. Build Procedural Terrain & Export Heightfield Asset
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("\n[+] Generating singular terrain environment...")
    env_cfg = G1EnvConfig(
        model_id=args.model,
        category=args.category,
        difficulty=args.difficulty,
        terrain_config_path=args.terrain_config,
        num_envs=effective_num_envs,
        history_length=args.history_len,
    )
    env = UnifiedG1TerrainEnv(env_cfg)

    hfield_bin, hfield_attrs = export_heightfield_to_mujoco_asset(
        arena=env.terrain_arena,
        output_dir=out_dir / "terrain_assets",
        asset_name=f"g1_{env.terrain_arena.category}_hfield",
    )
    print("[✓] Singular terrain environment generated:")
    print(f"    Category:   {env.terrain_arena.category}")
    print(f"    Difficulty: d = {env.terrain_arena.difficulty:.2f}")
    print(f"    Dimensions: {env.terrain_arena.size_x:.1f}m x {env.terrain_arena.size_y:.1f}m")
    print(f"    Grid:       {hfield_attrs['nrow']} x {hfield_attrs['ncol']} points")
    print(f"    Asset:      {hfield_bin}")

    initial_obs = env.reset()
    if isinstance(initial_obs, tuple):
        print(f"[✓] Model: {args.model} (Encoder Mode) - Obs: {initial_obs[0].shape}, Hist: {initial_obs[1][0].shape}")
    else:
        print(f"[✓] Model: {args.model} - Local wrapper input shape: {initial_obs.shape}")

    # 4. Dry-run Mode (safe on MacBook without JAX/CUDA)
    if args.dry_run:
        cfg = load_ppo_config(args.ppo_config)
        ppo_params, nf_kwargs = build_effective_ppo_params(
            cfg,
            num_envs=args.num_envs,
            num_timesteps=args.num_timesteps,
            seed=args.seed,
            smoke_test=args.smoke_test,
        )
        print("\n[✓] DRY-RUN PASSED — Resolved M1 PPO Configuration:")
        for k in sorted(ppo_params.keys()):
            print(f"    {k}: {ppo_params[k]}")
        print(f"    network_factory: {nf_kwargs}")
        print("==================================================================")
        return

    # 5. Launch Real Training
    if args.model == "M1":
        if jax is None:
            raise RuntimeError(
                "JAX / MuJoCo Playground is required for real M1 PPO training. "
                "Run `bash setup_kaggle.sh` on Kaggle GPU (or use `--dry-run` on MacBook)."
            )
        train_m1_playground_ppo(
            config_path=args.ppo_config,
            output_dir=out_dir,
            env_name_override=args.env_name,
            num_envs=args.num_envs,
            num_timesteps=args.num_timesteps,
            seed=args.seed,
            smoke_test=args.smoke_test,
            warm_start_params_path=args.warm_start_params,
        )
    else:
        print(
            f"\n[!] Full Brax PPO training loop is currently wired for M1 (Phase 3 baseline). "
            f"Complete M1 baseline and freeze Environment v1 (Phase 4) before running {args.model}."
        )
        print("==================================================================")


if __name__ == "__main__":
    main()
