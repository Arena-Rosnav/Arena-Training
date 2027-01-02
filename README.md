# Arena Training

ROS 2 package implementing the Deep Reinforcement Learning training pipeline for Arena-Rosnav. It wraps the [rosnav_rl](deps/rosnav_rl) framework and provides the gym environments, trainer classes, configuration schemas, and scripts needed to train and evaluate navigation agents.

## Package Structure

```
arena_training/
├── agents/                        # Trained agent storage (training_config.yaml + best_model.zip)
├── arena_training/
│   ├── arena_rosnav_rl/           # Arena-specific wiring (cfg, trainer, node, tools)
│   └── environments/              # Gym environments (Gazebo, Flatland, …)
├── deps/
│   └── rosnav_rl/                 # Git submodule — rosnav_rl framework
├── scripts/
│   ├── train_agent.py             # Main training entry point
│   └── test_agent.py              # Pipeline smoke-test (no full training)
├── pyproject.toml                 # Python deps managed by uv
├── package.xml
└── CMakeLists.txt
```

## Installation

The canonical way is through the Arena workspace tooling, which handles submodule init, Python deps, and colcon build in one step:

```bash
cd ~/arena5_ws     # replace with your actual workspace path
source arena
arena feature training install
```

### Manual installation

```bash
# 1. Initialize the rosnav_rl submodule (shallow clone to avoid fetching large history)
cd /path/to/arena5_ws/src/Arena/arena_training
git submodule update --init --depth 1 deps/rosnav_rl

# 2. Install Python dependencies into the Arena venv
cd /path/to/arena5_ws/src/Arena
uv pip install -e arena_training -e arena_training/deps/rosnav_rl/rosnav_rl

# 3. Build ROS 2 packages
cd /path/to/arena5_ws
arena build
source arena
```

## Usage

### Launching the full stack (recommended)

`arena train` brings up arena and training in one step. It runs [`launch/training.launch.py`](launch/training.launch.py), which includes `arena_bringup/launch/arena_runtime.launch.py` (runtime-only, no auto-spawn) and starts `train_agent.py`. The training script reads `n_envs` from the config YAML and spawns envs via `/arena/spawn_env`, each with `task.episode.spawn.robot_clearance` set to `arena_cfg.general.safety_distance`, so a robot standing at its spawn is clear of the safe-distance penalty.

```bash
# Config name resolved from arena_training/configs/
arena train sim:=gazebo robot.mobile:=rosnav_rl train_config:=dreamer_training_config.yaml

# Or absolute path
arena train sim:=gazebo robot.mobile:=rosnav_rl train_config:=/path/to/dreamer_training_config.yaml
```

All launch args flow through to `arena_runtime.launch.py` via [`IncludeLaunchDescriptionForward`](../arena_bringup/arena_bringup/actions.py), and every arg an env takes (`world`, `robot`, `robot.mobile`, `human`, `task.*`, ...) reaches every env. The command line wins over the training config, and a log line names what it replaced:

| Argument | Replaces |
| --- | --- |
| `env.n` | `general.n_envs` |
| `robot` | `arena_cfg.robot` with its parts, frames and caps |
| `robot.<cap>.<field>` | that field of the robot's caps file, `robot.mobile.radius:=0.4` equals `robot:=<robot>[mobile.radius=0.4]` |
| `task.robots`, `task.obstacles`, `task.modules` | `task.modes`, the trainer's own `staged` module stays |
| `task.random.*`, `task.episode.goto_pose.tolerance.radius` | the value in every curriculum stage |
| `task.episode.spawn.robot_clearance` | `general.safety_distance` as the spawn clearance |
| `run_seed` | `general.env_seed` |
| `log_level` (one plain level) | `logging.ros_level` |
| any | the same argument in every entry of `general.env_launch_args` |

The agent's `training_config.yaml` holds the result, so a training resumed from it keeps the arguments. An argument without effect never ends the start. A warning names it once the config is read and again when the training starts: a name nothing takes (with the closest names), a setting none of the robot's adapters reads, `robot.train:=false` and `task.episode.auto_reset:=true`, which a training sets itself, and a `robot` a training env cannot run. Names below `optim.` and `debug.` are not checked. `train_agent.py --config <config> [key:=value ...]` takes the same arguments for a runtime that is already up, and `tune_agent.py` checks `general.env_launch_args` the same way.

`arena train` brings the runtime up with `lockstep:=false`, so no paced lockstep run competes with the envs for the sim. Gym steps are paced on the sim clock at `arena_cfg.general.control_hz`. With `arena_cfg.general.lockstep: true` the envs start the runtime's lockstep scheduler as a driven run (`/arena/sim_lifecycle/lockstep/start` with `driven`) and a gym step advances it by `arena_cfg.general.lockstep_step_seconds` through `/arena/sim_lifecycle/lockstep/advance`, which returns once every hard lockstep channel due at the new sim time has published for it. Each env measures the periods of its stamped observation streams marked `up_to_date_required` over its first 20 steps and registers them as hard channels, so from then on a step returns with those observations current. With several envs every env's action is applied, the sim is stepped once and then every env observes, in the SB3 vec env and in the DreamerV3 `simulate` loop alike. The SB3 vec env sends every worker its action before it reads any reply, so the workers apply their actions at once, and a worker whose pipe is broken or whose apply failed is restarted in that phase before the sim steps.

Each training worker reads the `tf_namespace` parameter of its env node and remaps `/tf` and `/tf_static` under it, so its node follows the env's own tf, and an empty namespace keeps the global topics. With `arena_cfg.general.debug_mode` the envs launch with `env.tf:=global`.

`agent_config.action_chunk: H` (SB3 only) makes the policy emit H commands per decision, run one per control tick by `VecActionChunk`. `total_timesteps`, `eval_freq` and `max_num_moves_per_eps` stay in control ticks, PPO discounts with gamma^H and gae_lambda^H per decision, and an env whose episode ends inside a chunk idles for the rest of it. The inference node plays a chunk out the same way. `compile_features_extractor: true` in the PPO parameters runs the features extractor through `torch.compile` while training, the inference node runs it eagerly. `agent_config.mirror: canonical | random` reflects observations and commands across the robot's forward axis (nearest pedestrian on the left, or whole episodes with probability one half). `arena_cfg.general.env_seed` gives env i the episode seed stream `run_seed:=<env_seed>-<i>`, and `arena_cfg.general.env_launch_args` gives env i entry i (cycled) of a list of extra launch args, such as its world or pedestrian driver.

`arena_cfg.general.lanes: true` gives every env its own runtime. The launch starts `n_envs` runtimes, lane 0 on the trainer's `ROS_DOMAIN_ID` and every other lane on the lowest domain from 2 up whose RTPS ports all lie below the ephemeral port range (2 to 100 on the default range) that is not the trainer's, is no fork's domain (`<fork>/domain` under `ARENA_FORKS_DIR` or `build/.forks`), has no bound RTPS port on this host and has no claim file `<owner>__<lane>__d<domain>.claim` in `ARENA_DOMAIN_CLAIMS_DIR`, default `tmp/box-lanes` beside `HOST_ARENA_WS_DIR` as `arena fork` reads it (claims named `<ARENA_DOMAIN_CLAIM_OWNER>__d<domain>.claim` are the run's own and do not count, unless they are lanes claims of a running launch). It books every picked lane domain with such a claim, owner `arena-lanes-<pid>` when `ARENA_DOMAIN_CLAIM_OWNER` is unset, holds an exclusive `flock` on each claim while it runs and removes the claims on shutdown. A lanes claim nobody holds the lock on belongs to a launch that died: the next lanes launch that reads it, from any container on the same kernel, ignores and removes it. The Arena dev and fork containers mount that host dir at the same path and set `ARENA_DOMAIN_CLAIMS_DIR` to it, so lanes in every container, `arena fork` and the host share one set of claims. It hands the picked domains to `train_agent.py` in `ARENA_LANE_DOMAINS` and gives each runtime its own `ROS_LOG_DIR` under the launch log dir. `train_agent.py` spawns env i as `arena/env_<i>` into runtime i, after that runtime's first `/clock`, and a lane without one within 120 s aborts the spawn. Each vec env worker joins the domain of its env and steps its own sim, so the gathered step is off and the vec env step stays one synchronous batch. The trainer creates the clients of each env node's services on a node in that env's domain, so the curriculum and eval callbacks reach every lane. The lane runtimes are not pinned to CPUs, they run on the cores the launch has. `lanes` runs on the SB3 vec env only: it is refused together with `debug_mode`, and the launch refuses it for DreamerV3.

`arena train` is sugar for `arena feature training launch ...`. You can visualize the running simulation via `arena viz --all`.

See [`arena_bringup`](../arena_bringup) for all available launch arguments. For agent, observation space, reward and curriculum configuration refer to the [rosnav_rl README](deps/rosnav_rl/README.md).

### Standalone launch file

If you want to bypass the `arena` CLI (e.g. when running inside an already-set-up environment, or driving from another launch file), invoke the launch file directly:

```bash
ros2 launch arena_training training.launch.py sim:=gazebo robot.mobile:=rosnav_rl train_config:=dreamer_training_config.yaml
```

Same arg surface as `arena train` — the CLI verb is just a thin wrapper.

### Training script (standalone)

For development without a simulator (no env spawning, no service calls), invoke the script directly. This runs the trainer logic against whatever envs already exist; `train_agent.py` will fail at `/arena/spawn_env` if arena_runtime_node is not running.

```bash
# Default config (sb_training_config.yaml)
ros2 run arena_training train_agent.py

# Specific config by name — resolved from arena_training/configs/
ros2 run arena_training train_agent.py --config dreamer_training_config.yaml

# Absolute path
ros2 run arena_training train_agent.py --config /path/to/my_config.yaml

# Launch args for every env, as with arena train
ros2 run arena_training train_agent.py world:=hospital_1
```

Config resolution order:
1. Absolute path — used directly
2. Relative path from current working directory
3. Name only — looked up in `arena_training/configs/`

Training metrics are logged to **Weights & Biases** automatically. Trained agents are saved to `agents/<agent_name>/` (`training_config.yaml` + `best_model.zip`). `arena_cfg.general.env_worlds` in that `training_config.yaml` lists the world each env started in, as its env node gave it.

### Stopping a training

Ctrl-C ends a training and saves its model first: `last_model.zip` with Stable
Baselines3, `latest.pt` with DreamerV3, both read again with `resume: true`. A
second Ctrl-C at least 2 s after the first quits without the save. Model files
are written as `<file>.partial` and renamed when complete, and a Ctrl-C during a
checkpoint takes effect once that checkpoint is written.

### Batched training (no ROS)

`train_batched.py` trains on flatsim's batched core (`flatsim.batch.BatchSim`):
thousands of envs step and scan in one Warp launch, with no simulator, runtime
or ROS in the loop. It needs the flatsim feature (`arena feature flatsim
install`) and the `batched` extra of arena_training (`warp-lang`, `pillow`).
`arena train` does not reach it, run the script directly:

```bash
ros2 run arena_training train_batched.py --config sb_training_config.yaml --world map_empty --device cuda:0 --seed 0
```

| Flag | Default | Meaning |
|---|---|---|
| `--config` | `sb_training_config.yaml` | training config, resolved like `train_agent.py` |
| `--world` | `map_empty` | arena_simulation_setup world whose level-0 map and zones the envs run on |
| `--device` | first CUDA device, else `cpu` | Warp device of the batched core, `cpu` or `cuda:N` |
| `--seed` | `0` | episode placement and map draw seed |
| `--physics-dt` | `0.0333` | physics step in seconds, the control step is `1 / control_hz` |

It writes the same agent directory as `train_agent.py` (`training_config.yaml`,
`last_model.zip`, `tick_<n>.zip` at `callbacks.checkpoint_ticks`) plus
`episodes.csv`, one row per finished episode: `timesteps`, `wall_s`, `length`,
`success`, `reason`, `return`. Limits:

- Observation spaces: `ReducedLaserScanSpace`, `DistAngleToSubgoalSpace`,
  `DistAngleToGoalSpace` and `LastActionSpace`, others raise.
- Reward units: `RewardGoalReached`, `RewardSafeDistance`,
  `RewardFactoredSafeDistance`, `RewardApproachGoal` and `RewardCollision`,
  others raise.
- `action_chunk` 1 only.
- Only `task.staged.starting_stage` of the curriculum runs, static obstacles as
  discs and dynamic ones as pedestrians. Interactive obstacles are dropped with
  a warning and the `task.random.*.models` lists are not read. `stage_ticks`
  raises, and `periodic_evaluation` is skipped with a warning.
- `task.modes`, `general.env_seed` (`--seed` seeds the envs),
  `general.env_launch_args`, `general.lockstep` and `general.lanes` are not
  read.

### Available training configs (`arena_training/configs/`)

| File | Description |
|---|---|
| `sb_training_config.yaml` | Stable Baselines3 — PPO / SAC / TD3 (default) |
| `dreamer_training_config.yaml` | DreamerV3 model-based RL |
| `observations/observations.yaml` | Observation space definitions |

### Agent output directory

Trained agents (` training_config.yaml` + `best_model.zip`) are saved under `arena_training/agents/<agent_name>/`. Resolution order:

1. `agents_dir` field in the training config YAML (highest priority)
2. `ROSNAV_AGENTS_DIR` environment variable
3. Default: `arena_training/agents/`

### Deployment

Trained agents are loaded by the `rosnav_rl` action server at inference time, from `best_model.zip` when the agent has one and from `last_model.zip` otherwise. A launch whose agent has neither stops at once with an error naming the agents that do. See the [rosnav_rl README](deps/rosnav_rl/README.md) for deployment instructions.

Quick test without a simulator:
```bash
ros2 run arena_training test_agent
```

## MCP domain

`arena_training/mcp.py` contributes the `training` domain to the Arena MCP server (`python3 -m arena_mcp ls training` lists its tools). Configs are named as in `arena train` (a file in the share `configs/` dir, or an absolute path) and every config goes through `load_training_config`, so the listing, the parsed `TrainingCfg` JSON with its schema (also the resource `arena://training/schema`) and validation of a file or of YAML text report what training would see. A relative `observations_config` in YAML text resolves against the share configs dir unless `base_dir` is given. Starting training runs `arena train train_config:=<config> [key:=value ...]` as a job and is refused while `/arena/register_env` answers, because training brings up its own runtime. `jobs_cancel` stops it gracefully. Agents are read from `ROSNAV_AGENTS_DIR`, else the arena_training default, with their checkpoints, the latest tensorboard scalars and the log tail of the training job that wrote them.

## Supported RL Frameworks

| Framework | Algorithms |
|---|---|
| **Stable Baselines3** | PPO, SAC, TD3, A2C, DDPG |
| **DreamerV3** | Model-based RL with world models |

## Configuration Structure

Configs are Pydantic-validated YAML. Top-level keys:

```yaml
arena_cfg:       # simulation / task / robot / monitoring settings
agent_cfg:       # rosnav_rl agent: framework, observation spaces, action space
```

`arena_cfg.task.modes` maps a task axis to comma-separated mode names (`robots`, `obstacles`, `modules`). The curriculum queues the listed axes through `QueueEpisode.modes`, an axis left out keeps the env's selection, and the config validates each name against the task runtime's mode vocabulary. Curriculum stage keys named `task.<mode>.<leaf>` go through `QueueEpisode.params` under the param namespace the env's `QueryTaskModes.namespaces` reports for `<mode>`. The legacy keys `tm_robots`, `tm_obstacles` and `tm_modules` are still read and mapped onto `modes`.

`arena_cfg.robot` selects the robot: `robot_model`, assembly `parts`, mount `frames` and `caps`, the per-instance cap overrides. A `caps` key is `<cap>.<path>` mapping to a value or an operation (`{scale: a, offset: b}`, `{append: [...]}`, `{delete: true}`), the grammar of the [setup README](../arena_robots/arena_robots/config/setup/README.md#cap-overrides), and a part's own overrides go in its `caps` entry (paths within its cap instance). The action space, laser geometry and radius follow the overridden `mobile` cap (`mobile.limits` bounds the action space through the clamped `velocity_limits`), and the envs launch with the same instance through `robot:=<model>[...]`.

A base with `mobile.drive: false` is parked: the policy commands only the arms and grippers, and the robot needs no laser unless an observation or reward reads one.

```yaml
arena_cfg:
  robot:
    robot_model: jackal
    parts:
      arm: [{variant: fr3, mount: top, caps: {stall_time: 2.0}}]
    caps:
      mobile.velocity_limits.linear: [-0.5, 1.0]
      mobile.radius: {scale: 1.2}
```

## Troubleshooting

**`rosnav_rl` not found**
```bash
cd /path/to/arena5_ws/src/Arena/arena_training
git submodule update --init --depth 1 deps/rosnav_rl
cd /path/to/arena5_ws/src/Arena
uv pip install -e arena_training -e arena_training/deps/rosnav_rl/rosnav_rl
```

**Config file not found**
```bash
# Configs ship with arena_training — list available ones:
ls /path/to/arena5_ws/src/Arena/arena_training/configs/
```
Pass the file name only (e.g. `dreamer_training_config.yaml`) and it will be found automatically, or supply an absolute path.

## Related Packages

- [`arena_bringup`](../arena_bringup) — launch files and training configs
- [`arena_simulation_setup`](../arena_simulation_setup) — simulation environment setup
- [`task_generator`](../task_generator) — dynamic task generation
- [`arena_evaluation`](../arena_evaluation) — evaluation utilities
- [`rosnav_rl`](deps/rosnav_rl) — core RL framework (submodule)
