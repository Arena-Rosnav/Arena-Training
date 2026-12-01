"""A velocity arm action is integrated into a clipped absolute joint target from the best available base."""

from __future__ import annotations

import numpy as np
from rosnav_rl.cfg.action_spaces import ManipulatorActionSpace

from arena_training.arena_rosnav_rl.utils.envs import joint_target_from_velocity


def _arm(stow_positions: list[float] | None = None) -> ManipulatorActionSpace:
    return ManipulatorActionSpace(
        joint_names=["shoulder", "elbow"],
        position_limits=[(-1.0, 1.0), (-2.0, 2.0)],
        velocity_limits=[1.0, 1.0],
        controller="arm_controller",
        tip_link="tool",
        stow_positions=stow_positions,
    )


def test_the_target_integrates_the_velocity_from_the_measured_positions():
    target = joint_target_from_velocity(_arm(), np.array([1.0, -0.5]), np.array([0.0, 0.5], dtype=np.float32), None, 0.2)
    np.testing.assert_allclose(target, [0.2, 0.4], atol=1e-6)


def test_the_target_is_clipped_to_the_position_limits():
    target = joint_target_from_velocity(_arm(), np.array([1.0, -1.0]), np.array([0.95, -1.95], dtype=np.float32), None, 0.5)
    np.testing.assert_allclose(target, [1.0, -2.0], atol=1e-6)


def test_the_target_integrates_from_the_last_target_without_measured_positions():
    target = joint_target_from_velocity(_arm([0.0, 0.0]), np.array([1.0, 1.0]), None, np.array([0.5, 0.5], dtype=np.float32), 0.1)
    np.testing.assert_allclose(target, [0.6, 0.6], atol=1e-6)


def test_the_target_integrates_from_the_stow_pose_without_measured_or_last_target():
    target = joint_target_from_velocity(_arm([0.3, -0.3]), np.array([1.0, 1.0]), None, None, 0.1)
    np.testing.assert_allclose(target, [0.4, -0.2], atol=1e-6)


def test_a_wrongly_shaped_measured_state_falls_back_to_the_last_target():
    target = joint_target_from_velocity(_arm(), np.array([1.0, 1.0]), np.array([0.0], dtype=np.float32), np.array([0.5, 0.5], dtype=np.float32), 0.1)
    np.testing.assert_allclose(target, [0.6, 0.6], atol=1e-6)


def test_there_is_no_target_without_any_base():
    assert joint_target_from_velocity(_arm(), np.array([1.0, 1.0]), None, None, 0.1) is None
