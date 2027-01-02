#!/usr/bin/env python3
"""Train an agent of a training config on flatsim's batched core, without ROS, into the same agent directory as train_agent.py."""

import argparse
import logging
import sys

from arena_training.arena_rosnav_rl.trainer.batched_trainer import BatchedSB3Trainer
from arena_training.arena_rosnav_rl.utils.config import get_config_path, load_training_config
from rosnav_rl.utils.interrupts import handle_interrupts


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='sb_training_config.yaml', help='training config: absolute path, path from the cwd, or a name in arena_training/configs (default: %(default)s)')
    parser.add_argument('--world', help='arena_simulation_setup world whose ground map the envs run on (default: map_empty)')
    parser.add_argument('--device', default=None, help='Warp device of the batched core: cpu or cuda:N (default: the first CUDA device when one is visible, else cpu)')
    parser.add_argument('--seed', type=int, default=0, help='episode seed of the batched core (default: %(default)s)')
    parser.add_argument('--physics-dt', type=float, default=0.0333, help='physics step in seconds, flatsim\'s default (default: %(default)s)')
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
    config = load_training_config(str(get_config_path(args.config)))
    world = args.world or 'map_empty'
    if args.world is None and any(arg.startswith('world:=') for entry in config.arena_cfg.general.env_launch_args for arg in entry):
        logging.warning('training in world %s, the worlds in general.env_launch_args have no effect here, --world picks another', world)
    config.arena_cfg.general.env_worlds = [world] * config.arena_cfg.general.n_envs
    trainer = BatchedSB3Trainer(config, world=world, device=args.device, seed=args.seed, physics_dt=args.physics_dt)
    try:
        trainer.train()
    finally:
        trainer.close()
    return 0


if __name__ == '__main__':
    with handle_interrupts():
        try:
            exit_code = main()
        except KeyboardInterrupt:
            exit_code = 130
    sys.exit(exit_code)
