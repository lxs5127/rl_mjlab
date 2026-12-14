# Go2 RL Mjlab


## ✳️ Overview
Go2 RL Mjlab is a reinforcement learning project for the Unitree Go2. It uses
[mjlab](https://github.com/mujocolab/mjlab.git) for training and MuJoCo for
physics simulation. It is based on [Unitree RL Mjlab](https://github.com/unitreerobotics/unitree_rl_mjlab).

Mjlab combines [Isaac Lab](https://github.com/isaac-sim/IsaacLab)'s proven API
with best-in-class [MuJoCo](https://github.com/google-deepmind/mujoco_warp)
physics to provide lightweight, modular abstractions for RL robotics research
and sim-to-real deployment.

<div align="center">

| <div align="center">  MuJoCo </div>                                                                                                                                           | <div align="center"> Physical </div>                                                                                                                                               |
|-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| <div style="width:250px; height:150px; overflow:hidden;"><img src="doc/gif/go2-velocity.gif" style="width:100%; height:100%; object-fit:cover; object-position:center;"></div> | <div style="width:250px; height:150px; overflow:hidden;"><img src="doc/gif/go2-velocity-real.gif" style="width:100%; height:100%; object-fit:cover; object-position:center;"></div> |

</div>


## 📦 Installation and Configuration

Please refer to [setup.md](doc/setup_en.md) for installation and configuration steps.

This version targets **mjlab v1.6.0**, MuJoCo / MuJoCo-Warp 3.11, and RSL-RL 5.4.2.
Upgrade an existing environment with `python -m pip install --upgrade -e .` from the repository root.
Python 3.10–3.13 is supported; Python 3.11 is recommended.


## 🔁 Process Overview

The basic workflow for using reinforcement learning to achieve motion control is:

`Train` → `Play` → `Sim2Real`

- **Train**: The agent interacts with the MuJoCo simulation and optimizes policies through reward maximization.
- **Play**: Replay trained policies to verify expected behavior.
- Deploy trained policies on a physical Go2.


## 🛠️ Usage Guide

### 1. Velocity Tracking Training

Run the following command to train a velocity tracking policy:

```bash
python scripts/train.py Unitree-GO2-Flat --env.scene.num-envs=4096
```

Multi-GPU Training: Scale to multiple GPUs using --gpu-ids:

```bash
python scripts/train.py Unitree-GO2-Flat \
  --gpu-ids '[0, 1]' \
  --env.scene.num-envs=4096
```

Run `python scripts/list_envs.py` to list the Go2 tasks. Use `Unitree-GO2-Flat` for flat terrain or `Unitree-GO2-Rough` for rough terrain.

### Go2 Rough training

```bash
python scripts/train.py Unitree-GO2-Rough
```

The Rough task defaults to 4096 environments, 18000 iterations, TensorBoard and a checkpoint every 100 iterations. It uses the R18 rewards, including a stair gait weight of 0.5 and an extra touchdown penalty above 300 N on the next lower tread. Terrain allocation is 40% ascending stairs, 40% descending stairs, 10% flat and 10% waves.

The command above starts with random weights. To continue from a compatible checkpoint, supply the run directory name under `logs/rsl_rl/go2_velocity` and the checkpoint filename. For Rough, `--agent.max-iterations` counts additional iterations starting after the saved iteration.

```bash
python scripts/train.py Unitree-GO2-Rough --agent.resume True \
  --agent.load-run RUN_NAME --agent.load-checkpoint model_1999.pt
```

Use `Unitree-GO2-Rough-Flat-Pretrain` for compatible flat pretraining. View logs with `tensorboard --logdir logs/rsl_rl`. Stair evaluation runs separately.

```bash
PYTHONPATH=.:scripts python scripts/go2_server/compare.py BASE.pt CANDIDATE.pt --output logs/stairs_comparison
```

Choose a new output directory for each comparison.

> [!NOTE]
> For more details, refer to the mjlab documentation:
> [mjlab documentation](https://mujocolab.github.io/mjlab/index.html).

> The v1.6 CLI uses Python collection syntax: lists such as `'[0, 1]'` and tuples such as
> `'(512, 256, 128)'`. Scalar arguments keep their existing syntax.

#### ⚙️  Parameter Description
- `--env.scene`: simulation scene configuration (e.g., num_envs, dt, ground type, gravity, disturbances)
- `--env.observations`: observation space configuration (e.g., joint state, IMU, commands, etc.)
- `--env.rewards`: reward terms used for policy optimization
- `--env.commands`: task commands (e.g., linear and angular velocity targets)
- `--env.terminations`: termination conditions for each episode
- `--agent.seed`: random seed for reproducibility
- `--agent.resume`: resume from the last saved checkpoint when enabled
- `--agent.logger`: logging backend (TensorBoard for Rough, W&B for flat tasks)
- `--agent.algorithm`: reinforcement learning algorithm configuration (PPO, hyperparameters, etc.)

**Training results are stored at**：`logs/rsl_rl/go2_velocity/<date_time>/model_<iteration>.pt`

### 2. Simulation Validation

To visualize policy behavior in MuJoCo:

Velocity tracking:
```bash
python scripts/play.py Unitree-GO2-Flat --checkpoint-file=logs/rsl_rl/go2_velocity/2026-xx-xx_xx-xx-xx/model_xx.pt
```

**Note**：

- During training, `policy.onnx` is also exported for deployment onto physical robots.


### 3. Real Deployment

Before deployment, install the required communication tools:
- [cyclonedds](https://github.com/eclipse-cyclonedds/cyclonedds.git)
- [unitree_sdk2](https://github.com/unitreerobotics/unitree_sdk2.git)

The simulator and controller use the C++ SDK2 installation. If you installed it under a custom prefix, pass that prefix to both CMake configure commands. For example, use `-DCMAKE_PREFIX_PATH="$HOME/.local/opt/unitree_sdk2"` for an SDK installed in that directory. The Python training environment can use a separate Conda environment.

<div style="margin-left: 20px;">

#### 3.1 Power On the Robot
Start the robot in suspended state and wait until it enters `zero-torque` mode.

#### 3.2 Enable Debug Mode
While in `zero-torque` mode, press `L2 + R2` on the controller. The robot will enter `debug mode` with joint damping enabled.

#### 3.3 Connect to the Robot
Connect your PC to the robot via Ethernet. Configure the network as:
- Address：`192.168.123.222`
- Netmask：`255.255.255.0`

Use `ifconfig` to determine the Ethernet device name for deployment.

#### 3.4 Compilation

Place `policy.onnx` in `deploy/robots/go2/config/policy/velocity/v0/exported/` and build the Go2 controller from the repository root.

```bash
cmake -S deploy/robots/go2 -B deploy/robots/go2/build
cmake --build deploy/robots/go2/build -j
```

#### 3.5 Deployment

##### 3.5.1 Simulation Deployment

Before deploying on the real robot, it is recommended to perform simulation deployment using [unitree_mujoco](https://github.com/unitreerobotics/unitree_mujoco)
to prevent abnormal behaviors on the physical robot. This framework has already integrated it.

Build unitree_mujoco：

```bash
cmake -S simulate -B simulate/build
cmake --build simulate/build -j8
```

Launch the simulator (note that a gamepad must be connected):

```bash
./simulate/build/unitree_mujoco
```

The Go2 scene is configured in `simulate/config.yaml`.

Launch the simulation control program:

```bash
./deploy/robots/go2/build/go2_ctrl --network=lo
```

##### 3.5.2 Real-Robot Deployment

Launch the control program on the real robot:

```bash
./deploy/robots/go2/build/go2_ctrl --network=enp5s0
```

**Arguments**：
- `network`: The network interface used to connect to the robot. Use `lo` for simulation deployment, and `enp5s0` for the real robot(You can check it using the `ifconfig` command) 

</div>


## 🎉  Acknowledgements

This project would not be possible without the contributions of the following repositories:

- [mjlab](https://github.com/mujocolab/mjlab.git): training and execution framework
- [rsl_rl](https://github.com/leggedrobotics/rsl_rl.git): reinforcement learning algorithm implementation
- [mujoco_warp](https://github.com/google-deepmind/mujoco_warp.git): GPU-accelerated rendering and simulation interface
- [mujoco](https://github.com/google-deepmind/mujoco.git): high-fidelity rigid-body physics engine

## 📄  License

This project is released under the [Apache License 2.0](LICENSE). Third-party
components keep their original licenses, see [doc/license](doc/license).
