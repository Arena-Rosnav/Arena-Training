import contextlib
import fcntl
import os
import re
from collections.abc import Mapping
from pathlib import Path

import yaml

from arena_training.arena_rosnav_rl.cfg.arena_cfg.general import GeneralCfg
from arena_training.arena_rosnav_rl.cfg.arena_cfg.robot import RobotCfg


def given_env_count(value: str) -> int | None:
    """The number of envs an `env.n:=` value asks for, None when it is none."""
    return int(value) if value.isdecimal() and int(value) > 0 else None


def config_lanes(config_path: Path, env_n: str = "") -> int:
    """Number of runtimes a training config and a given env.n ask for under lanes, 0 when its envs share one runtime, refusing lanes outside Stable Baselines3."""
    config = yaml.safe_load(config_path.read_text()) or {}
    general = GeneralCfg(**(config.get("arena_cfg") or {}).get("general") or {})
    if not general.lanes:
        return 0
    framework = ((config.get("agent_config") or {}).get("framework") or {}).get("name", "stable_baselines3")
    if framework != "stable_baselines3":
        raise ValueError(f"lanes run on the SB3 vec env only, {config_path} trains with {framework}")
    return given_env_count(env_n) or general.n_envs


LANE_DOMAINS_ENV = "ARENA_LANE_DOMAINS"
_CLAIM_RE = re.compile(r"__d(\d+)\.claim$")
_LANE_CLAIM_RE = re.compile(rb".+ training lanes, pid \d+\n")


def _ephemeral_start() -> int:
    """First port of the ephemeral range, 32768 when unreadable."""
    try:
        return int(Path("/proc/sys/net/ipv4/ip_local_port_range").read_text().split()[0])
    except (OSError, ValueError, IndexError):
        return 32768


def bound_domains() -> set[int]:
    """ROS domains with a bound RTPS port (7400 + 250 * domain + offset) in this network namespace, below the ephemeral port range."""
    ephemeral = _ephemeral_start()
    domains: set[int] = set()
    for table in ("/proc/net/udp", "/proc/net/udp6"):
        try:
            rows = Path(table).read_text().splitlines()[1:]
        except OSError:
            continue
        for row in rows:
            port = int(row.split()[1].rsplit(":", 1)[1], 16)
            if 7400 <= port < ephemeral:
                domains.add((port - 7400) // 250)
    return domains


def domain_claims_dir(environ: Mapping[str, str] = os.environ) -> str:
    """ARENA_DOMAIN_CLAIMS_DIR, else tmp/box-lanes beside HOST_ARENA_WS_DIR (in ~ without it), the claims `arena fork` reads."""
    if claims := environ.get("ARENA_DOMAIN_CLAIMS_DIR"):
        return claims
    ws = environ.get("HOST_ARENA_WS_DIR")
    return os.path.join(os.path.dirname(ws) if ws else os.path.expanduser("~"), "tmp", "box-lanes")


def _held(path: str) -> bool | None:
    """Whether path is a lanes claim whose launch still holds its lock, None for any other claim, removing a lanes claim nobody holds."""
    try:
        with open(path, "rb") as claim:
            if not _LANE_CLAIM_RE.fullmatch(claim.read()):
                return None
            try:
                fcntl.flock(claim, fcntl.LOCK_SH | fcntl.LOCK_NB)
            except BlockingIOError:
                return True
            with contextlib.suppress(OSError):
                if os.path.samestat(os.fstat(claim.fileno()), os.stat(path)):
                    os.unlink(path)
            return False
    except FileNotFoundError:
        return False
    except OSError:
        return None


def claimed_domains(claims_dir: str, own: str | None) -> set[int]:
    """ROS domains the claim files `<owner>__<lane>__d<domain>.claim` in claims_dir book: lanes claims of live launches, and every other claim but those of `own` (`<owner>__<lane>`)."""
    if not os.path.isdir(claims_dir):
        return set()
    domains = set()
    for name in os.listdir(claims_dir):
        if not (m := _CLAIM_RE.search(name)):
            continue
        held = _held(os.path.join(claims_dir, name))
        if held or (held is None and not (own and re.fullmatch(rf"{re.escape(own)}__d\d+\.claim", name))):
            domains.add(int(m[1]))
    return domains


def book_domains(claims_dir: str, owner: str, domains: list[int]) -> list[tuple[Path, int]]:
    """Claim file `<owner>__d<domain>.claim` in claims_dir for every domain, booked while its returned descriptor stays open."""
    os.makedirs(claims_dir, exist_ok=True)
    claims = []
    for domain in domains:
        path = Path(claims_dir) / f"{owner}__d{domain}.claim"
        staged = path.with_name(f"{path.name}.{os.getpid()}")
        fd = os.open(staged, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
        fcntl.flock(fd, fcntl.LOCK_EX)
        os.write(fd, f"{owner} training lanes, pid {os.getpid()}\n".encode())
        os.replace(staged, path)
        claims.append((path, fd))
    return claims


def free_lane_domains(n_lanes: int, base_domain: int, taken: set[int], end: int = 101) -> list[int]:
    """The trainer's domain for lane 0, then the lowest domains from 2 below end that are neither the trainer's nor taken."""
    free = [d for d in range(2, end) if d != base_domain and d not in taken][: n_lanes - 1]
    if len(free) < n_lanes - 1:
        raise RuntimeError(f"lanes need {n_lanes - 1} free ROS domains besides the trainer's {base_domain}, only {len(free)} of 2-{end - 1} are neither bound nor claimed")
    return [base_domain, *free]


def fork_domains(environ: Mapping[str, str] = os.environ) -> set[int]:
    """ROS domains `arena fork` gave its forks in `<fork>/domain` under ARENA_FORKS_DIR, else build/.forks in ARENA_WS_DIR."""
    ws = environ.get("ARENA_WS_DIR")
    root = environ.get("ARENA_FORKS_DIR") or (os.path.join(ws, "build", ".forks") if ws else "")
    domains: set[int] = set()
    for name in os.listdir(root) if root and os.path.isdir(root) else []:
        with contextlib.suppress(OSError, ValueError):
            domains.add(int(Path(root, name, "domain").read_text()))
    return domains


def book_lane_domains(claims_dir: str, owner: str, n_lanes: int, base_domain: int, reserved: set[int]) -> tuple[list[int], list[tuple[Path, int]]]:
    """Lane domains as free_lane_domains picks them besides reserved and their claims, picked and booked under an exclusive lock on claims_dir."""
    os.makedirs(claims_dir, exist_ok=True)
    lock = os.open(os.path.join(claims_dir, ".lanes.lock"), os.O_RDONLY | os.O_CREAT, 0o666)
    try:
        fcntl.flock(lock, fcntl.LOCK_EX)
        domains = free_lane_domains(n_lanes, base_domain, reserved | bound_domains() | claimed_domains(claims_dir, owner), (_ephemeral_start() - 7400) // 250)
        return domains, book_domains(claims_dir, owner, domains[1:])
    finally:
        os.close(lock)


def lane_domains(general: GeneralCfg, environ: Mapping[str, str] = os.environ) -> list[int] | None:
    """ROS domain of every env's runtime under lanes as training.launch.py picked them into ARENA_LANE_DOMAINS, None when all envs share one runtime."""
    if not general.lanes:
        return None
    value = environ.get(LANE_DOMAINS_ENV, "")
    domains = [int(d) for d in value.split(",") if d.strip()]
    if len(domains) != general.n_envs:
        raise RuntimeError(f"lanes need {general.n_envs} ROS domains in {LANE_DOMAINS_ENV}, got '{value}', start lanes through training.launch.py (arena train)")
    return domains


def env_launch_args(general: GeneralCfg, robot: RobotCfg) -> list[list[str]]:
    """Per-env `arena launch` arguments of a training run, one list per env: what the config asks for, general.env_launch_args last."""
    extra_args = general.env_launch_args
    seed = general.env_seed
    return [
        [
            "robot.train:=true",
            *(["env.tf:=global"] if general.debug_mode else []),
            "task.episode.auto_reset:=false",
            robot.launch_arg,
            f"task.episode.spawn.robot_clearance:={general.safety_distance}",
            *([f"run_seed:={seed}-{i}"] if seed is not None else []),
            *(extra_args[i % len(extra_args)] if extra_args else []),
        ]
        for i in range(general.n_envs)
    ]
