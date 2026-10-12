# 射击（Shooting Shoot）

Gym 任务：`RobotLab-Isaac-ShootingShoot-Deeprobotics-Q25-v0`

初始姿态从瞄准成功的样本里抽，不使用默认站姿。难度有两档：

- **easy**：左右髋更对称、上一拍动作更小的姿态
- **hard**：关节更不对称的姿态

后座和姿态难度分开加。前 11 个阶段只用 easy，后座 2→22 N。第 12 阶段起只用 hard，后座从 2 N 重新加到 22 N（2、6、12、18、22）。难姿态失败时不会退回 easy 的 22 N。射击不再另加水平扰动，干扰只有后座。

| 阶段 | 姿态 | 后座 |
|:----:|------|:----:|
| 1–11 | easy | 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22 N |
| 12–16 | hard | 2, 6, 12, 18, 22 N |

复位仍把机身转到对着靶（相对方位角为 0）。随机的是关节角、机身高度和上一拍动作。

枪口射线打在靶板上时 `ballistic_board_hit` 权重为 **48**，高于贴地的约 36。射线靠近靶板但还没打中时，`ballistic_aim_exp` 仍给分，避免一偏离瞄准奖励就变成 0。晋级看射线上靶的时间比例，而不是只看站稳。

## 1. 从瞄准 Play 收集姿态

用摔倒恢复之后的瞄准权重，并关掉后座：

```bash
python scripts/reinforcement_learning/rsl_rl/play.py \
  --task RobotLab-Isaac-ShootingAim-Deeprobotics-Q25-v0 \
  --checkpoint logs/rsl_rl/deeprobotics_q25_shooting_aim/<run>/model_<N>.pt \
  --play_curriculum_stage 7 --play_co_rotate --play_no_recoil \
  --play_straight_ahead --num_envs 16 \
  --play_record_aim_poses logs/rsl_rl/deeprobotics_q25_shooting_aim/aim_poses.pt
```

横向脱靶小于 0.25 m、机身速度小于 0.2 m/s、高度大于 0.40 m，连续 0.3 秒记一条。结束时写出姿态库，并按难度中位数分成 easy / hard。

## 2. 训练

```bash
python scripts/reinforcement_learning/rsl_rl/train_shooting_stability.py \
  --headless --robot q25 --num_envs 4096 --project shoot \
  --aim_pose_bank logs/rsl_rl/deeprobotics_q25_shooting_aim/aim_poses.pt \
  --init_checkpoint logs/rsl_rl/deeprobotics_q25_shooting_aim/<run>/model_<N>.pt
```

`--aim_pose_bank` 必填。`--init_checkpoint` 只加载瞄准策略的网络权重，不加载优化器。

## Play

默认阶段 **16**（hard，22 N）。只看容易姿态的满后座用 `--play_curriculum_stage 11`。
