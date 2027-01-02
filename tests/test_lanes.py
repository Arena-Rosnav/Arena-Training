"""Lanes: one runtime per training env on its own ROS domain, each worker stepping its own sim."""

from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path

import cloudpickle
import gymnasium as gym
import numpy as np
import pytest
import rclpy
import yaml
from gymnasium import spaces
from launch import LaunchContext
from launch.actions import GroupAction, LogInfo, RegisterEventHandler, SetEnvironmentVariable
from launch.events import Shutdown
from launch.utilities import perform_substitutions
from pydantic import ValidationError
from rcl_interfaces.msg import Parameter, ParameterType, ParameterValue
from rcl_interfaces.srv import SetParameters
from rclpy.context import Context
from rclpy.executors import SingleThreadedExecutor

from arena_training.arena_rosnav_rl.cfg.arena_cfg.general import GeneralCfg
from arena_training.arena_rosnav_rl.stable_baselines3.vec_wrapper.delayed_subproc_vec_env import DelayedSubprocVecEnv
from arena_training.arena_rosnav_rl.node import LaneSupervisorNode
from arena_training.arena_rosnav_rl.utils.lane_launch import lane_actions
from arena_training.arena_rosnav_rl.utils.launch_args import book_domains, bound_domains, claimed_domains, config_lanes, domain_claims_dir, free_lane_domains, lane_domains
from arena_training.arena_rosnav_rl.utils.sim_bootstrap import lane_env_namespace

cloudpickle.register_pickle_by_value(sys.modules[__name__])

_LAUNCH = Path(__file__).resolve().parents[1] / "launch" / "training.launch.py"


class _DomainEnv(gym.Env):
    """Observes the ROS domain its worker's rclpy context runs on."""

    lockstep = True

    def __init__(self) -> None:
        self.observation_space = spaces.Box(low=0.0, high=300.0, shape=(1,), dtype=np.float32)
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(1,), dtype=np.float32)
        self._domain = np.array([float(rclpy.get_default_context().get_domain_id())], dtype=np.float32)

    def _initialize_environment(self) -> None:
        return None

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        return self._domain.copy(), {}

    def step(self, action: np.ndarray):
        return self._domain.copy(), 0.0, False, False, {}


class _OwnSimEnv(gym.Env):
    """Counts the sim steps its own runtime advanced."""

    lockstep = True

    def __init__(self) -> None:
        self.observation_space = spaces.Box(low=0.0, high=100.0, shape=(1,), dtype=np.float32)
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(1,), dtype=np.float32)
        self._advanced = 0

    def _initialize_environment(self) -> None:
        return None

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        return np.array([self._advanced], dtype=np.float32), {}

    def apply_action(self, action: np.ndarray) -> None:
        return None

    def step_sim(self) -> None:
        self._advanced += 1

    def step(self, action: np.ndarray):
        self.step_sim()
        return np.array([self._advanced], dtype=np.float32), 0.0, False, False, {}


def _free_domains(n: int) -> list[int]:
    return free_lane_domains(n + 1, 0, bound_domains() | claimed_domains(domain_claims_dir(), None))[1:]


def _write_config(path: Path, general: dict) -> Path:
    path.write_text(yaml.safe_dump({"arena_cfg": {"general": general}}))
    return path


def test_lane_domains_are_the_ones_the_launch_picked():
    assert lane_domains(GeneralCfg(n_envs=3, lanes=True), {"ARENA_LANE_DOMAINS": "40,2,5"}) == [40, 2, 5]
    assert lane_domains(GeneralCfg(n_envs=3), {}) is None
    with pytest.raises(RuntimeError):
        lane_domains(GeneralCfg(n_envs=3, lanes=True), {"ARENA_LANE_DOMAINS": "40,2"})


def test_lanes_after_the_first_skip_interactive_taken_and_trainer_domains():
    assert free_lane_domains(4, 0, {2, 4}) == [0, 3, 5, 6]
    assert free_lane_domains(3, 3, set()) == [3, 2, 4]
    with pytest.raises(RuntimeError):
        free_lane_domains(3, 0, set(range(2, 232)))


def test_lanes_stay_below_the_domains_whose_ports_reach_the_ephemeral_range():
    assert free_lane_domains(2, 0, set(range(2, 100))) == [0, 100]
    with pytest.raises(RuntimeError):
        free_lane_domains(2, 0, set(range(2, 101)))
    assert free_lane_domains(2, 0, set(range(2, 10)), 11) == [0, 10]


def test_claims_book_domains_except_the_run_own(tmp_path):
    for name in ("multi-env__p5__d7.claim", "repos__decouple__d8.claim", "notes.txt"):
        (tmp_path / name).write_text("")
    assert claimed_domains(str(tmp_path), "repos__decouple") == {7}
    assert claimed_domains(str(tmp_path), None) == {7, 8}
    assert claimed_domains(str(tmp_path / "missing"), None) == set()


def test_a_claim_of_another_lane_named_like_a_domain_counts(tmp_path):
    for name in ("voshch__dreamer__d30.claim", "voshch__d31.claim"):
        (tmp_path / name).write_text("")
    assert claimed_domains(str(tmp_path), "voshch") == {30}


def test_a_claim_that_is_not_utf8_counts(tmp_path):
    (tmp_path / "papers__lane__d12.claim").write_bytes(b"\xff\xfe")
    assert claimed_domains(str(tmp_path), None) == {12}


def test_claims_default_to_the_dir_arena_fork_reads():
    assert domain_claims_dir({"HOST_ARENA_WS_DIR": "/srv/box/arena_ws"}) == "/srv/box/tmp/box-lanes"
    assert domain_claims_dir({"HOST_ARENA_WS_DIR": "/srv/box/arena_ws", "ARENA_DOMAIN_CLAIMS_DIR": "/claims"}) == "/claims"
    assert domain_claims_dir({}) == os.path.join(os.path.expanduser("~"), "tmp", "box-lanes")


_BOOK_AND_WAIT = """
import sys, time
from arena_training.arena_rosnav_rl.utils.launch_args import book_domains
book_domains(sys.argv[1], "lanes-killed", [9])
print("booked", flush=True)
time.sleep(600)
"""


def test_a_claim_of_a_killed_launch_no_longer_books_its_domain(tmp_path):
    (tmp_path / "papers__lane__d11.claim").write_text("fork lane, driver pid 999999999\n")
    child = subprocess.Popen([sys.executable, "-c", _BOOK_AND_WAIT, str(tmp_path)], stdout=subprocess.PIPE, text=True, env=_child_env())
    try:
        assert child.stdout.readline() == "booked\n"
        assert claimed_domains(str(tmp_path), None) == {9, 11}
    finally:
        child.kill()
        child.wait()
    assert claimed_domains(str(tmp_path), None) == {11}
    assert sorted(p.name for p in tmp_path.iterdir()) == ["papers__lane__d11.claim"]
    claims = book_domains(str(tmp_path), "lanes-next", [9])
    assert claimed_domains(str(tmp_path), None) == {9, 11}
    for _, fd in claims:
        os.close(fd)


_LANES_AND_HOLD = """
import os, sys, time
from launch import LaunchContext
from launch.actions import LogInfo, SetEnvironmentVariable
from launch.utilities import perform_substitutions
from arena_training.arena_rosnav_rl.utils.lane_launch import lane_actions
print("ready", flush=True)
while not os.path.exists(sys.argv[2]):
    time.sleep(0.001)
actions = lane_actions(3, {"ROS_DOMAIN_ID": sys.argv[3], "ARENA_DOMAIN_CLAIMS_DIR": sys.argv[1]}, os.path.join(sys.argv[1], "log"), lambda: LogInfo(msg="runtime"))
print(next(perform_substitutions(LaunchContext(), a.value) for a in actions if isinstance(a, SetEnvironmentVariable)), flush=True)
sys.stdin.read()
"""


def test_lanes_launches_started_together_book_disjoint_domains(tmp_path):
    for trial in range(5):
        go = tmp_path / f"go{trial}"
        children = [subprocess.Popen([sys.executable, "-c", _LANES_AND_HOLD, str(tmp_path / f"claims{trial}"), str(go), str(40 + i)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, env=_child_env()) for i in range(4)]
        try:
            assert [c.stdout.readline() for c in children] == ["ready\n"] * 4
            go.touch()
            picked = [c.stdout.readline().strip().split(",")[1:] for c in children]
        finally:
            for child in children:
                child.stdin.close()
                child.wait(timeout=30)
        assert all(len(p) == 2 for p in picked)
        assert len({d for p in picked for d in p}) == 8


def test_a_live_lanes_claim_counts_for_a_launch_of_the_same_owner(tmp_path):
    (tmp_path / "lanes-killed__d10.claim").write_text("")
    child = subprocess.Popen([sys.executable, "-c", _BOOK_AND_WAIT, str(tmp_path)], stdout=subprocess.PIPE, text=True, env=_child_env())
    try:
        assert child.stdout.readline() == "booked\n"
        assert claimed_domains(str(tmp_path), "lanes-killed") == {9}
    finally:
        child.kill()
        child.wait()


def test_a_bound_rtps_port_marks_its_domain_taken():
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        domain = next(d for d in range(95, 2, -1) if d not in bound_domains() and _bind_in_domain(sock, d))
        assert domain in bound_domains()
    finally:
        sock.close()


def _bind_in_domain(sock: socket.socket, domain: int) -> bool:
    for port in range(7400 + 250 * domain, 7400 + 250 * domain + 250):
        try:
            sock.bind(("127.0.0.1", port))
        except OSError:
            continue
        return True
    return False


def test_config_lanes_counts_runtimes_only_under_lanes(tmp_path):
    assert config_lanes(_write_config(tmp_path / "lanes.yaml", {"n_envs": 4, "lanes": True})) == 4
    assert config_lanes(_write_config(tmp_path / "shared.yaml", {"n_envs": 4})) == 0
    (tmp_path / "empty.yaml").write_text("")
    assert config_lanes(tmp_path / "empty.yaml") == 0


def test_config_lanes_refuse_dreamerv3_before_any_runtime_starts(tmp_path):
    config = tmp_path / "dreamer.yaml"
    config.write_text(yaml.safe_dump({"agent_config": {"framework": {"name": "dreamerv3"}}, "arena_cfg": {"general": {"n_envs": 2, "lanes": True}}}))
    with pytest.raises(ValueError, match="SB3 vec env only"):
        config_lanes(config)


def test_lanes_refuse_debug_mode():
    with pytest.raises(ValidationError):
        GeneralCfg(n_envs=2, lanes=True, debug_mode=True)


def test_every_worker_joins_its_lane_domain():
    domains = _free_domains(3)
    venv = DelayedSubprocVecEnv([_DomainEnv for _ in range(3)], start_method="forkserver", domains=domains)
    try:
        np.testing.assert_array_equal(venv.reset()[:, 0], domains)
    finally:
        venv.close()


def test_lane_workers_each_advance_their_own_sim():
    domains = _free_domains(3)
    venv = DelayedSubprocVecEnv([_OwnSimEnv for _ in range(3)], start_method="forkserver", domains=domains)
    try:
        venv.reset()
        for _ in range(4):
            obs, _, dones, _ = venv.step(np.zeros((3, 1), dtype=np.float32))
            assert not dones.any()
        np.testing.assert_array_equal(obs[:, 0], [4, 4, 4])
    finally:
        venv.close()


_RUN_LAUNCH = """
import importlib.util, json, os, sys
from launch import LaunchContext
from launch.actions import GroupAction, OpaqueFunction, RegisterEventHandler, SetEnvironmentVariable
from launch.events import Shutdown
from launch.utilities import perform_substitutions
spec = importlib.util.spec_from_file_location("training_launch", sys.argv[1])
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
context = LaunchContext()
context.launch_configurations["train_config"] = sys.argv[2]
actions = [a for e in module.generate_launch_description().entities if isinstance(e, OpaqueFunction) for a in e.execute(context) or []]
env = {}
for action in actions:
    for e in action.get_sub_entities() if isinstance(action, GroupAction) else [action]:
        if isinstance(e, SetEnvironmentVariable):
            env.setdefault(perform_substitutions(context, e.name), []).append(perform_substitutions(context, e.value))
claims_dir = os.environ["ARENA_DOMAIN_CLAIMS_DIR"]
claims = sorted(n for n in os.listdir(claims_dir) if n.endswith(".claim")) if os.path.isdir(claims_dir) else []
for action in actions:
    if isinstance(action, RegisterEventHandler):
        action.event_handler.handle(Shutdown(), context)
print(json.dumps({"actions": len(actions), "groups": sum(isinstance(a, GroupAction) for a in actions), "env": env, "claims": claims}))
"""


def _child_env(**extra: str) -> dict[str, str]:
    return {**os.environ, "PYTHONPATH": os.pathsep.join(filter(None, sys.path)), **extra}


def _runtimes(config: Path, claims_dir: Path) -> dict:
    out = subprocess.run([sys.executable, "-c", _RUN_LAUNCH, str(_LAUNCH), str(config)], capture_output=True, text=True, check=True, env=_child_env(ARENA_DOMAIN_CLAIMS_DIR=str(claims_dir))).stdout
    return json.loads(out.splitlines()[-1])


def _env_values(actions: list, context: LaunchContext, name: str) -> list[str]:
    return [perform_substitutions(context, e.value) for a in actions for e in (a.get_sub_entities() if isinstance(a, GroupAction) else [a]) if isinstance(e, SetEnvironmentVariable) and perform_substitutions(context, e.name) == name]


def test_lane_actions_hand_train_agent_the_domains_the_runtimes_run_on(tmp_path):
    (tmp_path / "multi-env__p5__d2.claim").write_text("")
    environment = {"ROS_DOMAIN_ID": "40", "ARENA_DOMAIN_CLAIMS_DIR": str(tmp_path)}
    actions = lane_actions(3, environment, str(tmp_path / "log"), lambda: LogInfo(msg="runtime"))
    context = LaunchContext()
    picked = _env_values(actions, context, "ARENA_LANE_DOMAINS")[0].split(",")
    assert _env_values(actions, context, "ROS_DOMAIN_ID") == picked
    assert picked[0] == "40" and "2" not in picked and len(set(picked)) == 3
    assert len(set(_env_values(actions, context, "ROS_LOG_DIR"))) == 3


def test_lane_actions_skip_the_domains_of_forks(tmp_path):
    for fork, domain in (("p1", "2"), ("p2", "3"), ("releases", "")):
        (tmp_path / "forks" / fork).mkdir(parents=True)
        if domain:
            (tmp_path / "forks" / fork / "domain").write_text(domain)
    environment = {"ROS_DOMAIN_ID": "40", "ARENA_DOMAIN_CLAIMS_DIR": str(tmp_path / "claims"), "ARENA_FORKS_DIR": str(tmp_path / "forks")}
    actions = lane_actions(3, environment, str(tmp_path / "log"), lambda: LogInfo(msg="runtime"))
    picked = _env_values(actions, LaunchContext(), "ARENA_LANE_DOMAINS")[0].split(",")
    assert not {"2", "3"} & set(picked)
    next(a for a in actions if isinstance(a, RegisterEventHandler)).event_handler.handle(Shutdown(), LaunchContext())


def test_lane_actions_book_the_picked_domains_until_shutdown(tmp_path):
    first = lane_actions(3, {"ROS_DOMAIN_ID": "40", "ARENA_DOMAIN_CLAIMS_DIR": str(tmp_path), "ARENA_DOMAIN_CLAIM_OWNER": "repos__decouple"}, str(tmp_path / "log"), lambda: LogInfo(msg="runtime"))
    context = LaunchContext()
    picked = _env_values(first, context, "ARENA_LANE_DOMAINS")[0].split(",")
    assert sorted(p.name for p in tmp_path.glob("*.claim")) == sorted(f"repos__decouple__d{d}.claim" for d in picked[1:])
    second = lane_actions(3, {"ROS_DOMAIN_ID": "41", "ARENA_DOMAIN_CLAIMS_DIR": str(tmp_path)}, str(tmp_path / "log2"), lambda: LogInfo(msg="runtime"))
    assert not set(_env_values(second, context, "ARENA_LANE_DOMAINS")[0].split(",")) & set(picked)
    assert len(list(tmp_path.glob("*.claim"))) == 4
    for actions in (first, second):
        next(a for a in actions if isinstance(a, RegisterEventHandler)).event_handler.handle(Shutdown(), context)
    assert not list(tmp_path.glob("*.claim"))


def test_lane_actions_book_into_the_default_claims_dir_without_the_variable(tmp_path):
    actions = lane_actions(2, {"ROS_DOMAIN_ID": "40", "HOST_ARENA_WS_DIR": str(tmp_path / "arena_ws"), "ARENA_DOMAIN_CLAIM_OWNER": "repos__chain"}, str(tmp_path / "log"), lambda: LogInfo(msg="runtime"))
    picked = _env_values(actions, LaunchContext(), "ARENA_LANE_DOMAINS")[0].split(",")
    assert [p.name for p in (tmp_path / "tmp" / "box-lanes").glob("*.claim")] == [f"repos__chain__d{picked[1]}.claim"]
    next(a for a in actions if isinstance(a, RegisterEventHandler)).event_handler.handle(Shutdown(), LaunchContext())
    assert not list((tmp_path / "tmp" / "box-lanes").glob("*.claim"))


def test_launch_starts_one_runtime_per_lane_on_the_domains_it_hands_train_agent(tmp_path):
    launched = _runtimes(_write_config(tmp_path / "lanes.yaml", {"n_envs": 3, "lanes": True}), tmp_path / "claims")
    picked = launched["env"]["ARENA_LANE_DOMAINS"][0].split(",")
    assert launched["groups"] == 3
    assert launched["env"]["ROS_DOMAIN_ID"] == picked
    assert picked[0] == os.environ.get("ROS_DOMAIN_ID", "0")
    assert all(int(d) >= 2 for d in picked[1:])
    assert sorted(int(name.rsplit("__d", 1)[1].removesuffix(".claim")) for name in launched["claims"]) == sorted(map(int, picked[1:]))
    assert not list((tmp_path / "claims").glob("*.claim"))


def test_every_lane_logs_into_its_own_directory(tmp_path):
    launched = _runtimes(_write_config(tmp_path / "lanes.yaml", {"n_envs": 3, "lanes": True}), tmp_path / "claims")
    assert len(set(launched["env"]["ROS_LOG_DIR"])) == 3


def test_launch_starts_one_shared_runtime_without_lanes(tmp_path):
    launched = _runtimes(_write_config(tmp_path / "shared.yaml", {"n_envs": 3}), tmp_path / "claims")
    assert launched["actions"] == 2
    assert launched["groups"] == 0
    assert not (tmp_path / "claims").exists()


def test_lane_supervisor_reaches_the_env_node_of_every_lane():
    trainer_domain, env_domain = _free_domains(2)
    env_context = Context()
    rclpy.init(context=env_context, domain_id=env_domain)
    env_node = rclpy.create_node("arena_env_node", namespace=lane_env_namespace(1).rsplit("/", 1)[0], context=env_context)
    env_node.declare_parameter("stage", 0)
    executor = SingleThreadedExecutor(context=env_context)
    executor.add_node(env_node)
    spin_thread = threading.Thread(target=executor.spin, daemon=True)
    spin_thread.start()
    trainer_context = Context()
    rclpy.init(context=trainer_context, domain_id=trainer_domain)
    env_fqn = f"/{lane_env_namespace(1)}"
    supervisor = LaneSupervisorNode("lane_supervisor_test", lanes={env_fqn: env_domain}, context=trainer_context)
    supervisor.start_spinning()
    try:
        client = supervisor.create_client(SetParameters, f"{env_fqn}/set_parameters")
        assert client.wait_for_service(timeout_sec=10.0)
        future = client.call_async(SetParameters.Request(parameters=[Parameter(name="stage", value=ParameterValue(type=ParameterType.PARAMETER_INTEGER, integer_value=3))]))
        deadline = time.monotonic() + 10.0
        while not future.done() and time.monotonic() < deadline:
            time.sleep(0.01)
        assert future.done() and future.result().results[0].successful
        assert env_node.get_parameter("stage").value == 3
        plain = rclpy.create_node("plain_trainer_node", context=trainer_context)
        assert not plain.create_client(SetParameters, f"{env_fqn}/set_parameters").wait_for_service(timeout_sec=1.0)
        plain.destroy_node()
    finally:
        supervisor.destroy_node()
        rclpy.shutdown(context=trainer_context)
        executor.shutdown()
        env_node.destroy_node()
        rclpy.shutdown(context=env_context)
