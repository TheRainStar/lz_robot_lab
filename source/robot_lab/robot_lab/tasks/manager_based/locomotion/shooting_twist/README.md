# 靶不正对（Shooting Twist）

Gym 任务：`RobotLab-Isaac-ShootingTwist-Deeprobotics-Q25-v0`

靶有方位偏置，**足端贴地、靠关节扭身瞄准**。课程走 **阶段 14–30**（扭身入门 → 主动瞄准 → 后座力 **0→40 N**）。与 Hold **独立**，默认从 velocity 直训（不继承 Hold「冻住」先验）。

靶场几何与 Hold 相同：国标半身靶 **500×1000×10 mm**，靶心 **1.4 m**，靶距 **100 m**，横向命中半径 **0.25 m**。

阶段 14/15 靶方位先 **±0.3°**，16 为 **±1°**，17+ 为 **±2.5°**。Reset **不共转**机身 yaw。

## 训练

```bash
python scripts/reinforcement_learning/rsl_rl/train_shooting_stability.py \
  --headless --robot q25 --num_envs 4096 --project twist \
  --pretrain_from_velocity \
  --velocity_load_run <velocity_run> --velocity_checkpoint model_9999.pt

python scripts/reinforcement_learning/rsl_rl/train.py \
  --task=RobotLab-Isaac-ShootingTwist-Deeprobotics-Q25-v0 --headless

bash scripts/reinforcement_learning/rsl_rl/train_shooting_twist.sh
```

续训：`--resume --load_run <目录> --checkpoint model_<N>.pt --project twist`。

从已有 shooting checkpoint 只练阶段 15+：`--finetune_active_aim`。

## Play

默认阶段为课程最高阶（**30**）。演示建议显式指定阶段，并与训练一样用 PhysX 无限平面。

```bash
python scripts/reinforcement_learning/rsl_rl/play.py \
  --task RobotLab-Isaac-ShootingTwist-Deeprobotics-Q25-v0 \
  --checkpoint logs/rsl_rl/deeprobotics_q25_shooting_twist/<run>/model_<N>.pt \
  --play_curriculum_stage 14 --play_straight_ahead --play_no_co_rotate --play_log_aim_stats
```

射击 play 默认 **16** 台；`--num_envs 1` 近看。`clip_actions` 未在 agent 里写时 play 会裁到 **±1.0**。

课程表、奖励与晋级规则见 [shooting_stability README](../shooting_stability/README.md)。周报见仓库 `docs/weekly_summaries/`。
