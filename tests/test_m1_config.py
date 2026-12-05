"""Unit tests for M1 PPO baseline configuration and dry-run CLI."""

import subprocess
import sys
from pathlib import Path

from src.envs.g1_terrain_env import G1EnvConfig, UnifiedG1TerrainEnv
from src.training.m1_trainer import build_effective_ppo_params, load_ppo_config


ROOT_DIR = Path(__file__).resolve().parent.parent


def test_load_m1_ppo_baseline_config():
    cfg = load_ppo_config(ROOT_DIR / "configs/ppo_baseline.yaml")
    assert cfg["model"]["id"] == "M1"
    assert cfg["model"]["input_dim"] == 67
    assert cfg["model"]["action_dim"] == 29
    assert cfg["model"]["use_history"] is False
    assert cfg["environment"]["playground_env_name"] == "G1JoystickFlatTerrain"
    assert cfg["ppo"]["num_timesteps"] > 0
    assert cfg["ppo"]["num_envs"] > 0
    assert cfg["ppo"]["max_devices_per_host"] == 1
    assert cfg["ppo"]["network_factory"]["policy_hidden_layer_sizes"] == [512, 256, 128]
    assert cfg["ppo"]["network_factory"]["value_hidden_layer_sizes"] == [512, 256, 128]

    env = UnifiedG1TerrainEnv(G1EnvConfig(model_id="M1", category="flat", difficulty=0.0, num_envs=4))
    assert env.action_dim == 29
    obs = env.reset()
    assert obs.shape == (4, 67)


def test_build_effective_ppo_params_smoke_and_cli_overrides():
    cfg = load_ppo_config(ROOT_DIR / "configs/ppo_baseline.yaml")
    base_playground = {
        "num_timesteps": 200_000_000,
        "num_envs": 8192,
        "learning_rate": 1e-4,
        "network_factory": {
            "policy_hidden_layer_sizes": (256, 256),
            "value_hidden_layer_sizes": (256, 256),
        },
    }

    ppo_params, nf_kwargs = build_effective_ppo_params(
        cfg,
        base_playground_params=base_playground,
        smoke_test=True,
        num_envs=256,
        seed=123,
    )

    assert ppo_params["num_timesteps"] == cfg["smoke_test"]["num_timesteps"]
    assert ppo_params["num_envs"] == 256
    assert ppo_params["seed"] == 123
    assert isinstance(nf_kwargs["policy_hidden_layer_sizes"], tuple)
    assert nf_kwargs["policy_hidden_layer_sizes"] == (512, 256, 128)


def test_train_kaggle_dry_run_m1(tmp_path):
    cmd = [
        sys.executable,
        str(ROOT_DIR / "scripts/train_kaggle.py"),
        "--model",
        "M1",
        "--category",
        "flat",
        "--difficulty",
        "0.0",
        "--smoke-test",
        "--dry-run",
        "--output-dir",
        str(tmp_path / "m1_dry_run"),
    ]
    res = subprocess.run(cmd, cwd=str(ROOT_DIR), capture_output=True, text=True, check=False)
    assert res.returncode == 0, f"Dry-run failed:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
    assert "DRY-RUN PASSED" in res.stdout
    assert (tmp_path / "m1_dry_run" / "terrain_assets" / "g1_flat_hfield.bin").exists()
