import os
from collections.abc import Callable, Mapping

from launch import Action
from launch.actions import GroupAction, RegisterEventHandler, SetEnvironmentVariable
from launch.event_handlers import OnShutdown

from .launch_args import LANE_DOMAINS_ENV, book_domains, bound_domains, claimed_domains, domain_claims_dir, free_lane_domains


def lane_actions(n_lanes: int, environment: Mapping[str, str], log_dir: str, runtime: Callable[[], Action]) -> list[Action]:
    """Claims for the picked lane domains until shutdown, ARENA_LANE_DOMAINS for train_agent, then one scoped runtime per lane on its domain with its own ROS_LOG_DIR."""
    claims_dir = domain_claims_dir(environment)
    owner = environment.get("ARENA_DOMAIN_CLAIM_OWNER") or f"arena-lanes-{os.getpid()}"
    taken = bound_domains() | claimed_domains(claims_dir, owner)
    domains = free_lane_domains(n_lanes, int(environment.get("ROS_DOMAIN_ID", "0")), taken)
    claims = book_domains(claims_dir, owner, domains[1:])

    def release(*_: object) -> None:
        while claims:
            path, fd = claims.pop()
            path.unlink(missing_ok=True)
            os.close(fd)

    return [
        RegisterEventHandler(OnShutdown(on_shutdown=release)),
        SetEnvironmentVariable(LANE_DOMAINS_ENV, ",".join(map(str, domains))),
        *(
            GroupAction(
                [
                    SetEnvironmentVariable("ROS_DOMAIN_ID", str(domain)),
                    SetEnvironmentVariable("ROS_LOG_DIR", os.path.join(log_dir, f"lane_{lane}")),
                    runtime(),
                ],
                scoped=True,
                forwarding=True,
            )
            for lane, domain in enumerate(domains)
        ),
    ]
