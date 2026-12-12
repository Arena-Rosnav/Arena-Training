"""A lockstep reset advances the held sim until the new episode's observations arrive."""

from __future__ import annotations

from arena_training.environments.base_env import _RESET_MAX_SIM_STEPS, wait_for_episode_stamp


class HeldSim:
    """Publishes a message every `period` steps and only while stepped."""

    def __init__(self, period: int | None) -> None:
        self.period = period
        self.steps = 0
        self.timeouts: list[float | None] = []

    def step(self) -> None:
        self.steps += 1

    def wait(self, stamp: object, timeout: float | None) -> bool:
        self.timeouts.append(timeout)
        return self.period is not None and self.steps >= self.period


def test_a_held_sim_is_stepped_until_the_message_comes():
    sim = HeldSim(period=2)
    assert wait_for_episode_stamp(sim.wait, None, 30.0, sim.step)
    assert sim.steps == 2
    assert 30.0 not in sim.timeouts


def test_a_message_already_there_takes_no_step():
    sim = HeldSim(period=0)
    assert wait_for_episode_stamp(sim.wait, None, 30.0, sim.step)
    assert sim.steps == 0


def test_a_silent_sensor_still_times_out():
    sim = HeldSim(period=None)
    assert not wait_for_episode_stamp(sim.wait, None, 30.0, sim.step)
    assert sim.steps == _RESET_MAX_SIM_STEPS
    assert sim.timeouts[-1] == 30.0


def test_a_free_running_sim_is_only_waited_for():
    sim = HeldSim(period=None)
    assert not wait_for_episode_stamp(sim.wait, None, 30.0)
    assert sim.steps == 0
    assert sim.timeouts == [30.0]
