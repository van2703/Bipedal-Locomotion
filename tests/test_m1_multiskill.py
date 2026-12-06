"""Unit tests for M1 Multi-Skill Flat Wrapper, Upper-Body Balance, and Zero-Pad Warm-Start."""

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from src.envs.g1_multiskill_env import G1MultiSkillFlatWrapper, MultiSkillConfig, NUM_SKILLS, SKILL_NAMES
from src.training.m1_trainer import expand_warm_start_params, load_ppo_config


ROOT_DIR = Path(__file__).resolve().parent.parent


def test_multiskill_config_loading():
    cfg = load_ppo_config(ROOT_DIR / "configs/ppo_m1_multiskill_flat.yaml")
    assert cfg["model"]["input_dim"] == 107
    assert cfg["model"]["privileged_input_dim"] == 220
    assert cfg["multiskill"]["enabled"] is True
    assert cfg["warm_start"]["enabled"] is True
    assert cfg["warm_start"]["extra_obs_dims"] == 4
    assert cfg["ppo"]["num_timesteps"] == 150_000_000
    assert cfg["ppo"]["network_factory"]["policy_hidden_layer_sizes"] == [512, 256, 128]


def test_warm_start_zero_pad_lossless_on_real_checkpoint():
    """Verifies 103->107 / 216->220 zero-pad expansion preserves exact step-0 policy output."""
    params_path = ROOT_DIR / "assets/checkpoints/m1_flat_150m_seed42_params"
    if not params_path.exists():
        pytest.skip("Pretrained m1_flat_150m_seed42_params checkpoint not present")

    import jax
    import jax.numpy as jp
    from brax.io import model as brax_model
    from brax.training.acme import running_statistics
    from brax.training.agents.ppo import networks as ppo_networks

    raw_params = brax_model.load_params(str(params_path))
    expanded_params = expand_warm_start_params(raw_params, extra_obs_dims=NUM_SKILLS)

    # Verify shapes
    assert expanded_params[0].mean["state"].shape == (107,)
    assert expanded_params[0].std["state"].shape == (107,)
    assert expanded_params[0].mean["privileged_state"].shape == (220,)
    assert expanded_params[1]["params"]["hidden_0"]["kernel"].shape == (107, 512)
    assert expanded_params[2]["params"]["hidden_0"]["kernel"].shape == (220, 512)

    # Verify exact numerical equivalence of deterministic action output at step 0
    net_103 = ppo_networks.make_ppo_networks(
        observation_size={"state": (103,), "privileged_state": (216,)},
        action_size=29,
        preprocess_observations_fn=running_statistics.normalize,
        policy_hidden_layer_sizes=(512, 256, 128),
        value_hidden_layer_sizes=(512, 256, 128),
        policy_obs_key="state",
        value_obs_key="privileged_state",
    )
    net_107 = ppo_networks.make_ppo_networks(
        observation_size={"state": (107,), "privileged_state": (220,)},
        action_size=29,
        preprocess_observations_fn=running_statistics.normalize,
        policy_hidden_layer_sizes=(512, 256, 128),
        value_hidden_layer_sizes=(512, 256, 128),
        policy_obs_key="state",
        value_obs_key="privileged_state",
    )

    inf_103 = ppo_networks.make_inference_fn(net_103)(raw_params, deterministic=True)
    inf_107 = ppo_networks.make_inference_fn(net_107)(expanded_params, deterministic=True)

    rng = jax.random.PRNGKey(0)
    obs_103 = {"state": jp.ones((103,), dtype=jp.float32) * 0.1, "privileged_state": jp.zeros((216,), dtype=jp.float32)}
    skill_oh = jp.array([0.0, 1.0, 0.0, 0.0], dtype=jp.float32)
    obs_107 = {
        "state": jp.concatenate([obs_103["state"], skill_oh]),
        "privileged_state": jp.concatenate([obs_103["privileged_state"], skill_oh]),
    }

    act_103, _ = inf_103(obs_103, rng)
    act_107, _ = inf_107(obs_107, rng)
    np.testing.assert_allclose(np.asarray(act_103), np.asarray(act_107), atol=1e-5)


def test_multiskill_wrapper_jit_reset_and_step_all_skills():
    """Verifies G1MultiSkillFlatWrapper compiles under JAX JIT and runs all 4 skills cleanly."""
    jax = pytest.importorskip("jax")
    import jax.numpy as jp
    from mujoco_playground import locomotion

    base_env = locomotion.load("G1JoystickFlatTerrain")

    for skill_id, skill_name in enumerate(SKILL_NAMES):
        cfg = MultiSkillConfig(fixed_skill_id=skill_id)
        env = G1MultiSkillFlatWrapper(base_env, config=cfg)

        assert env.observation_size["state"] == (107,)
        assert env.observation_size["privileged_state"] == (220,)
        assert env.action_size == 29

        state = jax.jit(env.reset)(jax.random.PRNGKey(skill_id))
        assert state.obs["state"].shape == (107,)
        assert state.obs["privileged_state"].shape == (220,)
        assert int(state.info["skill_id"]) == skill_id
        assert float(state.obs["state"][103 + skill_id]) == 1.0

        next_state = jax.jit(env.step)(state, jp.zeros((29,), dtype=jp.float32))
        assert next_state.obs["state"].shape == (107,)
        assert np.isfinite(float(next_state.reward)), f"Non-finite reward for skill={skill_name}"
        assert "reward/ms_upper_body" in next_state.metrics
        assert "reward/ms_skill_specific" in next_state.metrics


def test_train_kaggle_dry_run_multiskill(tmp_path):
    cmd = [
        sys.executable,
        str(ROOT_DIR / "scripts/train_kaggle.py"),
        "--model",
        "M1",
        "--category",
        "flat",
        "--difficulty",
        "0.0",
        "--ppo-config",
        "configs/ppo_m1_multiskill_flat.yaml",
        "--dry-run",
        "--output-dir",
        str(tmp_path / "m1_ms_dry_run"),
    ]
    res = subprocess.run(cmd, cwd=str(ROOT_DIR), capture_output=True, text=True, check=False)
    assert res.returncode == 0, f"Dry-run failed:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
    assert "DRY-RUN PASSED" in res.stdout
