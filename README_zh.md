# Go2 RL Mjlab


## ✳️ 概述

Go2 RL Mjlab 是面向 Unitree Go2 机器狗的强化学习项目，使用
[mjlab](https://github.com/mujocolab/mjlab.git) 训练，并以 MuJoCo 作为物理仿真后端。
本项目基于 [Unitree RL Mjlab](https://github.com/unitreerobotics/unitree_rl_mjlab)。

Mjlab 结合了 [Isaac Lab](https://github.com/isaac-sim/IsaacLab) 的成熟高层 API 与 
[MuJoCo](https://github.com/google-deepmind/mujoco_warp) 的高精度物理引擎，
为强化学习机器人研究与 Sim-to-Real（仿真到实机） 部署提供了一个轻量化、模块化的框架。

<div align="center">

| <div align="center">  MuJoCo </div>                                                                                                                                           | <div align="center"> Physical </div>                                                                                                                                               |
|-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| <div style="width:250px; height:150px; overflow:hidden;"><img src="doc/gif/go2-velocity.gif" style="width:100%; height:100%; object-fit:cover; object-position:center;"></div> | <div style="width:250px; height:150px; overflow:hidden;"><img src="doc/gif/go2-velocity-real.gif" style="width:100%; height:100%; object-fit:cover; object-position:center;"></div> |

</div>


## 📦 安装配置

安装和配置步骤请参考 [setup.md](doc/setup_zh.md)

当前版本使用 **mjlab v1.6.0**，对应 MuJoCo / MuJoCo-Warp 3.11 和 RSL-RL 5.4.2。
从旧环境升级时，在项目根目录执行 `python -m pip install --upgrade -e .`。
Python 支持 3.10–3.13，推荐使用 3.11。


## 🔁 流程概览

使用强化学习实现机器人运动控制的基本流程如下：

`训练` → `仿真验证` → `仿真到实机`

- **训练**: 在 MuJoCo 模拟环境中让机器人与环境交互，并通过奖励函数最大化学习策略。
- **仿真验证**: 加载训练好的策略进行回放，验证策略行为是否符合预期。
- 仿真到实机阶段将策略部署到 Go2 实机上。


## 🛠️ 使用指南

### 1. 速度跟踪训练

运行以下命令进行速度跟踪训练：

```bash
python scripts/train.py Unitree-GO2-Flat --env.scene.num-envs=4096
```

多 GPU 训练：使用 --gpu-ids 扩展到多块 GPU：

```bash
python scripts/train.py Unitree-GO2-Flat \
  --gpu-ids '[0, 1]' \
  --env.scene.num-envs=4096
```

可运行 `python scripts/list_envs.py` 查看 Go2 任务。平地使用 `Unitree-GO2-Flat`，粗糙地形使用 `Unitree-GO2-Rough`。

`Unitree-GO2-Rough` 的上楼梯和下楼梯权重各为 35%，平地、波浪地形和随机凹凸地形各占 10%。训练继续按地形难度课程分配等级。

- 训练默认使用 Weights & Biases（W&B）记录日志，首次训练前运行 `wandb login` 登录。若需使用 TensorBoard，可传入 `--agent.logger=tensorboard`，再通过 `tensorboard --logdir logs/rsl_rl` 查看曲线。

> [!NOTE]
> 更多有关详细说明，请参阅 mjlab 文档
> [mjlab documentation](https://mujocolab.github.io/mjlab/index.html).

> mjlab v1.6 的 CLI 使用 Python 集合语法：列表写作 `'[0, 1]'`，元组写作 `'(512, 256, 128)'`。
> 训练和回放命令中的其他标量参数保持原用法。

#### ⚙️  参数说明
- `--env.scene`: 仿真场景配置，包括环境数量（num_envs）、物理仿真步长、地面类型、重力、随机扰动等参数。
- `--env.observations`: 观测空间配置，控制训练时输入到策略网络的状态信息，如关节位置、速度、IMU等内容。
- `--env.rewards`: 奖励函数配置，定义每步训练时的优化目标。
- `--env.commands`: 控制命令配置，用于生成训练时随机或指定的线速度和角速度指令。
- `--env.terminations`: 终止条件配置，定义训练 episode 的结束条件。
- `--agent.seed`: 训练随机种子，用于结果复现，不同 seed 会导致策略略有差异。
- `--agent.resume`: 是否从上次中断的 checkpoint 继续训练。 设置为 True 时，会自动加载最近一次保存的 .pt 模型文件。
- `--agent.logger`: 日志记录工具配置，默认使用 `wandb`。
- `--agent.algorithm`: 强化学习算法配置。可设置优化超参数，如学习率、批量大小、GAE λ 等。

**默认保存训练结果**：`logs/rsl_rl/go2_velocity/<date_time>/model_<iteration>.pt`

### 2. 仿真验证

如果想要在 MuJoCo 中查看训练效果，可以运行以下命令：

查看速度跟踪训练效果：
```bash
python scripts/play.py Unitree-GO2-Flat --checkpoint-file=logs/rsl_rl/go2_velocity/2026-xx-xx_xx-xx-xx/model_xx.pt
```

**说明**：

- 训练时在每次保存模型时会同步导出 policy.onnx 文件在同层目录下，可用于实物部署。


### 3. 实物部署

实物部署前先确保主机安装了下列通信工具：
- [cyclonedds](https://github.com/eclipse-cyclonedds/cyclonedds.git)
- [unitree_sdk2](https://github.com/unitreerobotics/unitree_sdk2.git)

仿真器和控制程序通过 CMake 使用 C++ 版 SDK2，可以复用 Conda 环境之外的安装。如果 SDK2 安装在自定义目录，给下面两条 CMake 配置命令都加上安装路径参数，例如 `-DCMAKE_PREFIX_PATH="$HOME/.local/opt/unitree_sdk2"`。

<div style="margin-left: 20px;">

#### 3.1 启动机器人
将机器人在吊装状态下启动，并等待机器人进入 `零力矩模式`

#### 3.2 进入调试模式
确保机器人处于 `零力矩模式` 的情况下，按下遥控器的 `L2+R2`组合键；此时机器人会进入`调试模式`, `调试模式`下机器人关节处于阻尼状态。

#### 3.3 连接机器人
使用网线连接电脑与机器人网口，并修改网络配置如下：
- 地址：`192.168.123.222`
- 子网掩码：`255.255.255.0`

然后使用 `ifconfig` 命令查看与机器人连接的网卡名称，记录后用于启动参数。

#### 3.4 编译
将 `policy.onnx` 放入 `deploy/robots/go2/config/policy/velocity/v0/exported/`，然后从仓库根目录编译 Go2 控制程序。

```bash
cmake -S deploy/robots/go2 -B deploy/robots/go2/build
cmake --build deploy/robots/go2/build -j
```

#### 3.5 部署

##### 3.5.1 仿真部署

在实物部署前，建议使用[unitree_mujoco](https://github.com/unitreerobotics/unitree_mujoco)进行仿真部署，防止实物机器人出现异常动作。本框架已将其集成。

编译unitree_mujoco：

```bash
cmake -S simulate -B simulate/build
cmake --build simulate/build -j8
```

启动仿真器(注意此处需连接上手柄才能启动)：

```bash
./simulate/build/unitree_mujoco
```

Go2 仿真场景在 `simulate/config.yaml` 中配置。

启动仿真控制程序：

```bash
./deploy/robots/go2/build/go2_ctrl --network=lo
```

##### 3.5.2 实物部署

启动实物控制程序：

```bash
./deploy/robots/go2/build/go2_ctrl --network=enp5s0
```

**参数说明**：
- `network`: 连接机器人网卡名称，仿真部署使用 `lo`，实物机器人如 `enp5s0`(可使用 `ifconfig` 指令查看)

</div>


## 🎉  致谢

本仓库开发离不开以下开源项目的支持与贡献，特此感谢：

- [mjlab](https://github.com/mujocolab/mjlab.git): 构建训练与运行代码的基础。
- [rsl_rl](https://github.com/leggedrobotics/rsl_rl.git): 强化学习算法实现。
- [mujoco_warp](https://github.com/google-deepmind/mujoco_warp.git): 提供 GPU 加速渲染与仿真接口。
- [mujoco](https://github.com/google-deepmind/mujoco.git): 提供强大仿真功能。

## 📄  许可证

本项目基于 [Apache License 2.0](LICENSE) 发布。第三方组件沿用其原有许可证，详见 [doc/license](doc/license)。
