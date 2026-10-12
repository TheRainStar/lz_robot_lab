# robot_lab

[![IsaacSim](https://img.shields.io/badge/IsaacSim-5.1.0-silver.svg)](https://docs.omniverse.nvidia.com/isaacsim/latest/overview.html)
[![Isaac Lab](https://img.shields.io/badge/IsaacLab-2.3.0-silver)](https://isaac-sim.github.io/IsaacLab)
[![Python](https://img.shields.io/badge/python-3.11-blue.svg)](https://docs.python.org/3/whatsnew/3.11.html)
[![Linux platform](https://img.shields.io/badge/platform-linux--64-orange.svg)](https://releases.ubuntu.com/22.04/)
[![Windows platform](https://img.shields.io/badge/platform-windows--64-orange.svg)](https://www.microsoft.com/en-us/)
[![pre-commit](https://img.shields.io/badge/pre--commit-enabled-brightgreen?logo=pre-commit&logoColor=white)](https://pre-commit.com/)
[![License](https://img.shields.io/badge/license-Apache2.0-yellow.svg)](https://opensource.org/license/apache-2-0)

## 概述

**robot_lab** 是基于 Isaac Lab 的机器人强化学习扩展库。可以在 Isaac Lab 核心仓库之外的独立环境中开发。

下表列出当前可用的运动控制环境：

| 类别 | 机器人 | 环境名称（ID） | 截图 |
|------|--------|----------------|------|
| **四足** | [Anymal D](https://www.anybotics.com/robotics/anymal) | RobotLab-Isaac-Velocity-Rough-Anymal-D-v0 | <img src="./docs/imgs/anymal_d.png" alt="anymal_d" width="75"> |
|            | [Unitree Go2](https://www.unitree.com/go2) | RobotLab-Isaac-Velocity-Rough-Unitree-Go2-v0 | <img src="./docs/imgs/unitree_go2.png" alt="unitree_go2" width="75"> |
|            | [Unitree B2](https://www.unitree.com/b2) | RobotLab-Isaac-Velocity-Rough-Unitree-B2-v0 | <img src="./docs/imgs/unitree_b2.png" alt="unitree_b2" width="75"> |
|            | [Unitree A1](https://www.unitree.com/a1) | RobotLab-Isaac-Velocity-Rough-Unitree-A1-v0 | <img src="./docs/imgs/unitree_a1.png" alt="unitree_a1" width="75"> |
|            | [Deeprobotics Lite3](https://www.deeprobotics.cn/robot/index/product1.html) | RobotLab-Isaac-Velocity-Rough-Deeprobotics-Lite3-v0 | <img src="./docs/imgs/deeprobotics_lite3.png" alt="Lite3" width="75"> |
|            | [Zsibot ZSL1](https://www.zsibot.com/zsl1) | RobotLab-Isaac-Velocity-Rough-Zsibot-ZSL1-v0 | <img src="./docs/imgs/zsibot_zsl1.png" alt="zsibot_zsl1" width="75"> |
|            | [Magiclab MagicDog](https://www.magiclab.top/dog) | RobotLab-Isaac-Velocity-Rough-MagicLab-Dog-v0 | <img src="./docs/imgs/magiclab_magicdog.png" alt="magiclab_magicdog" width="75"> |
| **轮足** | [Unitree Go2W](https://www.unitree.com/go2-w) | RobotLab-Isaac-Velocity-Rough-Unitree-Go2W-v0 | <img src="./docs/imgs/unitree_go2w.png" alt="unitree_go2w" width="75"> |
|            | [Unitree B2W](https://www.unitree.com/b2-w) | RobotLab-Isaac-Velocity-Rough-Unitree-B2W-v0 | <img src="./docs/imgs/unitree_b2w.png" alt="unitree_b2w" width="75"> |
|            | [Deeprobotics M20](https://www.deeprobotics.cn/robot/index/lynx.html) | RobotLab-Isaac-Velocity-Rough-Deeprobotics-M20-v0 | <img src="./docs/imgs/deeprobotics_m20.png" alt="deeprobotics_m20" width="75"> |
|            | [DDTRobot Tita](https://directdrive.com/product_TITA) | RobotLab-Isaac-Velocity-Rough-DDTRobot-Tita-v0 | <img src="./docs/imgs/ddtrobot_tita.png" alt="ddtrobot_tita" width="75"> |
|            | [Zsibot ZSL1W](https://www.zsibot.com/zsl1) | RobotLab-Isaac-Velocity-Rough-Zsibot-ZSL1W-v0 | <img src="./docs/imgs/zsibot_zsl1w.png" alt="zsibot_zsl1w" width="75"> |
|            | [Magiclab MagicDog-W](https://www.magiclab.top/dog-w) | RobotLab-Isaac-Velocity-Rough-MagicLab-Dog-W-v0 | <img src="./docs/imgs/magiclab_magicdog_w.png" alt="magiclab_magicdog_w" width="75"> |
| **人形** | [Unitree G1](https://www.unitree.com/g1) | RobotLab-Isaac-Velocity-Rough-Unitree-G1-v0 | <img src="./docs/imgs/unitree_g1.png" alt="unitree_g1" width="75"> |
|             | [Unitree H1](https://www.unitree.com/h1) | RobotLab-Isaac-Velocity-Rough-Unitree-H1-v0 | <img src="./docs/imgs/unitree_h1.png" alt="unitree_h1" width="75"> |
|             | [FFTAI GR1T1](https://www.fftai.com/products-gr1) | RobotLab-Isaac-Velocity-Rough-FFTAI-GR1T1-v0 | <img src="./docs/imgs/fftai_gr1t1.png" alt="fftai_gr1t1" width="75"> |
|             | [FFTAI GR1T2](https://www.fftai.com/products-gr1) | RobotLab-Isaac-Velocity-Rough-FFTAI-GR1T2-v0 | <img src="./docs/imgs/fftai_gr1t2.png" alt="fftai_gr1t2" width="75"> |
|             | [Booster T1](https://www.boosterobotics.com/) | RobotLab-Isaac-Velocity-Rough-Booster-T1-v0 | <img src="./docs/imgs/booster_t1.png" alt="booster_t1" width="75"> |
|             | [RobotEra Xbot](https://www.robotera.com/) | RobotLab-Isaac-Velocity-Rough-RobotEra-Xbot-v0 | <img src="./docs/imgs/robotera_xbot.png" alt="robotera_xbot" width="75"> |
|             | [Openloong Loong](https://www.openloong.net/) | RobotLab-Isaac-Velocity-Rough-Openloong-Loong-v0 | <img src="./docs/imgs/openloong_loong.png" alt="openloong_loong" width="75"> |
|             | [RoboParty ATOM01](https://roboparty.cn/) | RobotLab-Isaac-Velocity-Rough-RoboParty-ATOM01-v0 | <img src="./docs/imgs/roboparty_atom01.png" alt="roboparty_atom01" width="75"> |
|             | [Magiclab MagicBot-Gen1](https://www.magiclab.top/human) | RobotLab-Isaac-Velocity-Rough-MagicLab-Bot-Gen1-v0 | <img src="./docs/imgs/magiclab_magicbot_gen1.png" alt="magiclab_magicbot_gen1" width="75"> |
|             | [Magiclab MagicBot-Z1](https://www.magiclab.top/z1) | RobotLab-Isaac-Velocity-Rough-MagicLab-Bot-Z1-v0 | <img src="./docs/imgs/magiclab_magicbot_z1.png" alt="magiclab_magicbot_z1" width="75"> |

### Q25 射击稳定性（本仓库扩展）

国标半身靶 **500×1000×10 mm**，靶心距地 **1.4 m**，靶距 **100 m**，100 m 处横向脱靶 **< 0.25 m** 视为命中。后座力每 **80 ms** 一次，方向固定枪口 **-X**。

| 形态 | Gym 任务 ID | 课程 | 说明 |
|------|-------------|:----:|------|
| **hold** | `RobotLab-Isaac-ShootingHold-Deeprobotics-Q25-v0` | 1–13 | 靶正对 / 共转，无需扭身，后座 0→22 N |
| **twist** | `RobotLab-Isaac-ShootingTwist-Deeprobotics-Q25-v0` | 14–30 | 足端锚定扭身瞄准，后座 0→40 N |
| **aim** | `RobotLab-Isaac-ShootingAim-Deeprobotics-Q25-v0` | 1–7 | 无后座：站稳 → 正前方 → ±2.5° 严瞄准 |
| **shoot** | `RobotLab-Isaac-ShootingShoot-Deeprobotics-Q25-v0` | 1–16 | 瞄准姿态起步：easy 后座 2→22 N，再 hard 后座 2→22 N |
| **full** | `RobotLab-Isaac-ShootingStability-Deeprobotics-Q25-v0` | 1–30 | 一条龙；另有 Q20A 同名任务 |

文档：[Hold](source/robot_lab/robot_lab/tasks/manager_based/locomotion/shooting_hold/README.md) · [Twist](source/robot_lab/robot_lab/tasks/manager_based/locomotion/shooting_twist/README.md) · [瞄准](source/robot_lab/robot_lab/tasks/manager_based/locomotion/shooting_aim/README.md) · [射击](source/robot_lab/robot_lab/tasks/manager_based/locomotion/shooting_shoot/README.md) · [课程与奖励](source/robot_lab/robot_lab/tasks/manager_based/locomotion/shooting_stability/README.md) · [每周总结](docs/weekly_summaries/README.md)

> [!NOTE]
> 若要在 Gazebo 或真机上跑策略，请使用 [rl_sar](https://github.com/fan-ziqi/rl_sar)。
>
> 讨论见 [Github Discussion](https://github.com/fan-ziqi/robot_lab/discussions) 或 [Discord](http://www.robotsfan.com/dc_robot_lab)。

## 版本依赖

| robot_lab 版本 | Isaac Lab 版本 | Isaac Sim 版本 |
|---------------- | ----------------------------- | ------------------------- |
| `main` 分支     | `main` 分支                   | Isaac Sim 4.5 / 5.0 / 5.1 |
| `v2.3.0`          | `v2.3.0`                      | Isaac Sim 4.5 / 5.0 / 5.1 |
| `v2.2.2`          | `v2.2.1`                      | Isaac Sim 4.5 / 5.0       |
| `v2.1.1`          | `v2.1.1`                      | Isaac Sim 4.5             |
| `v1.1`            | `v1.4.1`                      | Isaac Sim 4.2             |

## 安装

- 按 [安装指南](https://isaac-sim.github.io/IsaacLab/main/source/setup/installation/index.html) 安装 Isaac Lab。建议用 conda，便于在终端直接调用 Python 脚本。

- 将本仓库克隆到 Isaac Lab 目录**之外**（不要放进 `IsaacLab` 里）：

  ```bash
  git clone https://github.com/fan-ziqi/robot_lab.git
  ```

- 使用已安装 Isaac Lab 的 Python 解释器安装本库：

  ```bash
  python -m pip install -e source/robot_lab
  ```

- 运行下面命令列出扩展中的全部环境，确认安装成功：

  ```bash
  python scripts/tools/list_envs.py
  ```

<details>

<summary>配置 IDE（可选，点击展开）</summary>

按以下步骤配置 IDE：

- 按 `Ctrl+Shift+P`，选择 `Tasks: Run Task`，在下拉菜单中运行 `setup_python_env`。运行时会提示填写 Isaac Sim 安装目录的绝对路径。

成功后会在 `.vscode` 目录生成 `.python.env`，其中包含 Isaac Sim 与 Omniverse 各扩展的 Python 路径，便于代码补全与跳转。

</details>

<details>

<summary>作为 Omniverse 扩展加载（可选，点击展开）</summary>

`source/robot_lab/robot_lab/ui_extension_example.py` 提供了一个示例 UI 扩展，启用后会自动加载。

启用步骤：

1. **把本仓库加入扩展搜索路径**：
    - 菜单 `Window` → `Extensions` 打开扩展管理器
    - 点击汉堡菜单（☰）→ `Settings`
    - 在 `Extension Search Paths` 中填入 `robot_lab/source` 的绝对路径
    - 若尚未添加，再填入 Isaac Lab 扩展目录（`IsaacLab/source`）
    - 汉堡菜单（☰）→ `Refresh`

2. **搜索并启用扩展**：
    - 在 `Third Party` 分类中找到本扩展并打开开关

</details>

## Docker 配置

<details>

<summary>点击展开</summary>

### 构建 Isaac Lab 基础镜像

目前没有公开的 Isaac Lab Docker 镜像，需要按 [这里](https://isaac-sim.github.io/IsaacLab/main/source/deployment/index.html) 的步骤在本地构建。

构建完成后可用下面命令确认：

```bash
docker images

# 输出类似：
#
# REPOSITORY                       TAG       IMAGE ID       CREATED          SIZE
# isaac-lab-base                   latest    28be62af627e   32 minutes ago   18.9GB
```

### 构建 robot_lab 镜像

接着为本项目构建容器，镜像名默认为 `robot-lab`，可在 [`docker/docker-compose.yaml`](docker/docker-compose.yaml) 中修改。

```bash
cd docker
docker compose --env-file .env.base --file docker-compose.yaml build robot-lab
```

用同样的命令确认镜像构建成功：

```bash
docker images

# 输出类似：
#
# REPOSITORY                       TAG       IMAGE ID       CREATED             SIZE
# robot-lab                        latest    00b00b647e1b   2 minutes ago       18.9GB
# isaac-lab-base                   latest    892938acb55c   About an hour ago   18.9GB
```

### 启动容器

构建完成后启动 compose 中定义的服务（含 robot-lab）：

```bash
docker compose --env-file .env.base --file docker-compose.yaml up
```

后台运行：

```bash
docker compose --env-file .env.base --file docker-compose.yaml up -d
```

### 进入正在运行的容器

```bash
docker exec --interactive --tty -e DISPLAY=${DISPLAY} robot-lab /bin/bash
```

### 关闭容器

```bash
docker compose --env-file .env.base --file docker-compose.yaml down
```

这会停止并删除容器，但保留镜像。

</details>

## 运行示例

所有环境都可以用下面的命令训练 / 演示。

RSL-RL：

```bash
# 训练
python scripts/reinforcement_learning/rsl_rl/train.py --task=<ENV_NAME> --headless

# 演示
python scripts/reinforcement_learning/rsl_rl/play.py --task=<ENV_NAME>
```

Q25 射击 hold 演示（默认 16 台、阶段 13、无限平面、100 m 绿射线；不要用网格平地）：

```bash
python scripts/reinforcement_learning/rsl_rl/play.py \
  --task RobotLab-Isaac-ShootingHold-Deeprobotics-Q25-v0 \
  --checkpoint logs/rsl_rl/deeprobotics_q25_shooting_hold/<run>/model_<N>.pt \
  --play_curriculum_stage 13 --play_straight_ahead --play_log_aim_stats
```

CusRL（**实验性**）：

```bash
# 训练
python scripts/reinforcement_learning/cusrl/train.py --task=<ENV_NAME> --headless

# 演示
python scripts/reinforcement_learning/cusrl/play.py --task=<ENV_NAME>
```

Unitree G1 的 BeyondMimic：

- 收集参考动作数据（请遵守原数据集许可），CSV 约定与 Unitree 数据集一致

  - Unitree 重定向的 LAFAN1：[HuggingFace](https://huggingface.co/datasets/lvhaidong/LAFAN1_Retargeting_Dataset)
  - 侧踢来自 [KungfuBot](https://kungfu-bot.github.io/)
  - C 罗庆祝动作来自 [ASAP](https://github.com/LeCAR-Lab/ASAP)
  - 平衡动作来自 [HuB](https://hub-robot.github.io/)

- 用正运动学把重定向动作转成包含最大坐标信息（肢体位姿、速度、加速度）的 npz：

  ```bash
  python scripts/tools/beyondmimic/csv_to_npz.py -f path_to_input.csv --input_fps 60 --headless
  ```

- 在 Isaac Sim 中回放动作：

  ```bash
  python scripts/tools/beyondmimic/replay_npz.py -f path_to_motion.npz
  ```

- 训练与评估：

  ```bash
  # 训练
  python scripts/reinforcement_learning/rsl_rl/train.py --task=RobotLab-Isaac-BeyondMimic-Flat-Unitree-G1-v0 --headless

  # 演示
  python scripts/reinforcement_learning/rsl_rl/play.py --task=RobotLab-Isaac-BeyondMimic-Flat-Unitree-G1-v0 --num_envs 2
  ```

其他（**实验性**）

- Unitree G1 的 AMP 舞蹈：

  ```bash
  # 训练
  python scripts/reinforcement_learning/skrl/train.py --task=RobotLab-Isaac-G1-AMP-Dance-Direct-v0 --algorithm AMP --headless

  # 演示
  python scripts/reinforcement_learning/skrl/play.py --task=RobotLab-Isaac-G1-AMP-Dance-Direct-v0 --algorithm AMP --num_envs=32
  ```

- Unitree A1 倒立：

  ```bash
  # 训练
  python scripts/reinforcement_learning/rsl_rl/train.py --task=RobotLab-Isaac-Velocity-Flat-HandStand-Unitree-A1-v0 --headless

  # 演示
  python scripts/reinforcement_learning/rsl_rl/play.py --task=RobotLab-Isaac-Velocity-Flat-HandStand-Unitree-A1-v0
  ```

- 带对称增强的 Anymal D：

  ```bash
  # 训练
  python scripts/reinforcement_learning/rsl_rl/train.py --task=RobotLab-Isaac-Velocity-Rough-Anymal-D-v0 --headless --agent=rsl_rl_with_symmetry_cfg_entry_point --run_name=ppo_with_symmetry_data_augmentation agent.algorithm.symmetry_cfg.use_data_augmentation=true

  # 演示
  python scripts/reinforcement_learning/rsl_rl/play.py --task=RobotLab-Isaac-Velocity-Rough-Anymal-D-v0 --agent=rsl_rl_with_symmetry_cfg_entry_point --run_name=ppo_with_symmetry_data_augmentation agent.algorithm.symmetry_cfg.use_data_augmentation=true
  ```

- Anymal D 教师策略蒸馏：

  ```bash
  # 训练教师
  python scripts/reinforcement_learning/rsl_rl/train.py --task=RobotLab-Isaac-Velocity-Flat-Anymal-D-v0 --headless

  # 蒸馏为学生
  python scripts/reinforcement_learning/rsl_rl/train.py --task=RobotLab-Isaac-Velocity-Flat-Anymal-D-v0 --headless --agent=rsl_rl_distillation_cfg_entry_point --load_run teacher_run_folder_name

  # 演示学生策略
  python scripts/reinforcement_learning/rsl_rl/play.py --task=RobotLab-Isaac-Velocity-Flat-Anymal-D-v0 --num_envs 64 --agent rsl_rl_distillation_cfg_entry_point
  ```

> [!NOTE]
> 演示时若要用键盘控制**单台**机器人，在 play 命令末尾加上 `--keyboard`。
>
> ```
> 按键绑定：
> ====================== ========================= ========================
> 指令                    正方向按键                 负方向按键
> ====================== ========================= ========================
> 沿 x 轴移动             小键盘 8 / 方向上          小键盘 2 / 方向下
> 沿 y 轴移动             小键盘 4 / 方向右          小键盘 6 / 方向左
> 绕 z 轴旋转             小键盘 7 / Z               小键盘 9 / X
> ====================== ========================= ========================
> ```

* 上面配置里的 `Rough` 可改成 `Flat`。
* 录制训练好的策略视频（需安装 `ffmpeg`）：加 `--video --video_length 200`
* 用 32 个并行环境训练/演示：加 `--num_envs 32`
* 指定 run 目录或 checkpoint 演示：加 `--load_run run_folder_name --checkpoint /PATH/TO/model.pt`
* 从目录或 checkpoint 续训：加 `--resume --load_run run_folder_name --checkpoint /PATH/TO/model.pt`
* 多 GPU 训练，`--nproc_per_node` 为可用 GPU 数量：
    ```bash
    python -m torch.distributed.run --nnodes=1 --nproc_per_node=2 scripts/reinforcement_learning/rsl_rl/train.py --task=<ENV_NAME> --headless --distributed
    ```
* 跨多机训练时，需要在每台机器上各启动一个进程。

    主节点（`--nproc_per_node` 为 GPU 数，`--nnodes` 为机器数）：
    ```bash
    python -m torch.distributed.run --nproc_per_node=2 --nnodes=2 --node_rank=0 --rdzv_id=123 --rdzv_backend=c10d --rdzv_endpoint=localhost:5555 scripts/reinforcement_learning/rsl_rl/train.py --task=<ENV_NAME> --headless --distributed
    ```
    端口 `5555` 可换成其他空闲端口。
    非主节点把 `--node_rank` 换成该机器编号，并把 `ip_of_master_machine` 换成主节点 IP：
    ```bash
    python -m torch.distributed.run --nproc_per_node=2 --nnodes=2 --node_rank=1 --rdzv_id=123 --rdzv_backend=c10d --rdzv_endpoint=ip_of_master_machine:5555 scripts/reinforcement_learning/rsl_rl/train.py --task=<ENV_NAME> --headless --distributed
    ```

## 添加自己的机器人

环境基于 Isaac Lab 的核心框架，遵循 OpenAI Gym `0.21.0` 的 `gym.Env` API，并通过 Gym 注册表注册。

环境名格式为 `Isaac-<Task>-<Robot>-v<X>`：`<Task>` 是要学的技能，`<Robot>` 是执行主体，`<X>` 是环境版本（可用于区分不同观测或动作空间）。本仓库实际注册名带 `RobotLab-` 前缀。

环境用 Python 类（`configclass`）或 YAML 配置。任务模板与环境文件同级，具体实例放在环境目录的子文件夹中，结构如下：

```tree
source/robot_lab/assets/
├── __init__.py
└── unitree.py  # <- 在这里定义机器人资产

source/robot_lab/tasks/manager_based/locomotion/
├── __init__.py
└── velocity
    ├── config
    │   └── unitree_a1
    │       ├── agent  # <- 学习算法配置
    │       ├── __init__.py  # <- 向 gym 注册环境与配置
    │       ├── flat_env_cfg.py
    │       └── rough_env_cfg.py
    ├── __init__.py
    └── velocity_env_cfg.py  # <- 任务基类配置
```

然后在 `source/robot_lab/tasks/manager_based/locomotion/velocity/config/unitree_a1/__init__.py` 中注册：

```python
gym.register(
    id="RobotLab-Isaac-Velocity-Flat-Unitree-A1-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.flat_env_cfg:UnitreeA1FlatEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:UnitreeA1FlatPPORunnerCfg",
        "cusrl_cfg_entry_point": f"{agents.__name__}.cusrl_ppo_cfg:UnitreeA1FlatTrainerCfg",
    },
)

gym.register(
    id="RobotLab-Isaac-Velocity-Rough-Unitree-A1-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.rough_env_cfg:UnitreeA1RoughEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:UnitreeA1RoughPPORunnerCfg",
        "cusrl_cfg_entry_point": f"{agents.__name__}.cusrl_ppo_cfg:UnitreeA1RoughTrainerCfg",
    },
)
```

## TensorBoard

查看训练曲线：

```bash
tensorboard --logdir=logs
```

## 代码格式

仓库提供 pre-commit 模板，用于自动格式化代码。

安装：

```bash
pip install pre-commit
```

对全部文件运行：

```bash
pre-commit run --all-files
```

## 故障排查

### Pylance 无法索引扩展

部分 VS Code 版本会漏掉扩展索引。此时在 `.vscode/settings.json` 的 `"python.analysis.extraPaths"` 中加入扩展路径。

**注意：把 `<path-to-isaac-lab>` 换成你本机的 Isaac Lab 路径。**

```json
{
    "python.languageServer": "Pylance",
    "python.analysis.extraPaths": [
        "${workspaceFolder}/source/robot_lab",
        "/<path-to-isaac-lab>/source/isaaclab",
        "/<path-to-isaac-lab>/source/isaaclab_assets",
        "/<path-to-isaac-lab>/source/isaaclab_mimic",
        "/<path-to-isaac-lab>/source/isaaclab_rl",
        "/<path-to-isaac-lab>/source/isaaclab_tasks",
    ]
}
```

### 清理 USD 缓存

仿真运行时会在 `/tmp/IsaacLab/usd_{date}_{time}_{random}` 生成临时 USD 文件，占用磁盘较多，可定期删除：

```bash
rm -rf /tmp/IsaacLab/usd_*
```

## 引用

若使用本仓库或其部分代码，请引用：

```
@software{fan-ziqi2024robot_lab,
  author = {Ziqi Fan},
  title = {robot_lab: RL Extension Library for Robots, Based on IsaacLab.},
  url = {https://github.com/fan-ziqi/robot_lab},
  year = {2024}
}
```

## 致谢

本项目使用了以下开源仓库的部分代码：

- [linden713/humanoid_amp](https://github.com/linden713/humanoid_amp)
- [HybridRobotics/whole_body_tracking](https://github.com/HybridRobotics/whole_body_tracking)
