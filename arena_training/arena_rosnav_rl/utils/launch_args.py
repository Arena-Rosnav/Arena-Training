import contextlib
import fcntl
import os
import re
from collections.abc import Mapping
from pathlib import Path

import yaml

from arena_training.arena_rosnav_rl.cfg.arena_cfg.general import GeneralCfg
from arena_training.arena_rosnav_rl.cfg.arena_cfg.robot import RobotCfg


def config_lanes(config_path: Path) -> int:
    """Number of runtimes a training config asks for under lanes, 0 when its envs share one runtime."""
    general = GeneralCfg(**((yaml.safe_load(config_path.read_text()) or {}).get("arena_cfg") or {}).get("general") or {})
    return general.n_envs if general.lanes else 0


LANE_DOMAINS_ENV = "ARENA_LANE_DOMAINS"
_CLAIM_RE = re.compile(r"__d(\d+)\.claim$")
_LANE_CLAIM_RE = re.compile(r".+ training lanes, pid \d+\n")


def bound_domains() -> set[int]:
    """ROS domains with a bound RTPS port (7400 + 250 * domain + offset) in this network namespace, below the ephemeral port range."""
    try:
        ephemeral = int(Path("/proc/sys/net/ipv4/ip_local_port_range").read_text().split()[0])
    except (OSError, ValueError, IndexError):
        ephemeral = 32768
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


def _released(path: str) -> bool:
    """Whether path is a lanes claim whose launch no longer holds its lock, removing such a claim."""
    try:
        with open(path) as claim:
            if not _LANE_CLAIM_RE.fullmatch(claim.read()):
                return False
            try:
                fcntl.flock(claim, fcntl.LOCK_SH | fcntl.LOCK_NB)
            except BlockingIOError:
                return False
            with contextlib.suppress(OSError):
                if os.path.samestat(os.fstat(claim.fileno()), os.stat(path)):
                    os.unlink(path)
            return True
    except FileNotFoundError:
        return True
    except OSError:
        return False


def claimed_domains(claims_dir: str, own: str | None) -> set[int]:
    """ROS domains a claim file `<owner>__<lane>__d<domain>.claim` in claims_dir books, except the claims of `own` (`<owner>__<lane>`) and lanes claims of dead launches."""
    if not os.path.isdir(claims_dir):
        return set()
    return {int(m[1]) for name in os.listdir(claims_dir) if (m := _CLAIM_RE.search(name)) and not (own and name.startswith(f"{own}__d")) and not _released(os.path.join(claims_dir, name))}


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


def free_lane_domains(n_lanes: int, base_domain: int, taken: set[int]) -> list[int]:
    """The trainer's domain for lane 0, then the lowest domains from 2 to 232 that are neither the trainer's nor taken."""
    free = [d for d in range(2, 233) if d != base_domain and d not in taken][: n_lanes - 1]
    if len(free) < n_lanes - 1:
        raise RuntimeError(f"lanes need {n_lanes - 1} free ROS domains besides the trainer's {base_domain}, only {len(free)} of 2-232 are neither bound nor claimed")
    return [base_domain, *free]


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
    """Per-env `arena launch` arguments of a training run, one list per env."""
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
