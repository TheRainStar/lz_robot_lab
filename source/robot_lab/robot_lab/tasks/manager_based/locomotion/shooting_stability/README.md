# 射击稳定性训练（Shooting Stability）

## 任务目标

四足**足端贴地**，周期性**后座力**下，枪口在 **100 m** 处横向脱靶 **< 0.25 m**（穿过 **0.5 m×0.5 m** 靶板）。

- 靶距：约 **100 m**（训练时可 95–105 m 随机）
- 靶方位：**±2.5°**（相对机体 +X，比 ±5° 更易命中）
- 命中判定：`lateral_miss_m < 0.25 m` 或 `on_target_hit = 1`
- 后座力触发：**固定每 80 ms** 一次（`RECOIL_INTERVAL_S = (0.08, 0.08)`，各课程阶段相同）
- 后座力幅值：课程中只写**正数 N**，实际方向在代码中固定为枪口 **-X** 方向
- 连发保持窗：**160 ms**（`RECOIL_AIM_RETENTION_S = 2× 射速`），`recoil_aim_retention` / `recoil_posture_stability` 在连射期几乎全程有效，训练「机枪式一直扛」

---

## 8 阶段课程：每阶段要练成什么

晋级条件（通用）：在阶段内待满 `min_steps` 后，**平均 episode 长度**达标，且 **晋级指标** 的 `mean(奖励和/episode时长)` 连续 3 次超过门槛。  
若 **mean_episode_length < 900** 连续 2 次 → 自动**退一级**；若低于 **200**，视为严重塌陷，退回阶段 1。

| 阶段 | 名称 | 后座力 | 靶方位 | Reset 时机身转向 | 本阶段要达成的效果 |
|:----:|------|--------|--------|------------------|-------------------|
| **1** | 站稳 | 无 | **0°**（正前方） | — | **只学站稳**：四足贴地、少滑移、少抖腿；不要求瞄准。`base_fall < 5%`，`mean_ep_len > 800`。 |
| **2** | 瞄准（无后座） | 无 | **±2.5°** | **共转 yaw**（reset 时机身对准靶） | **学会保持指向**：在站稳前提下，枪口 100 m 处脱靶量小；`aim_alignment_exp` 持续升高。不要求自己转 yaw。 |
| **3** | 微后座 | 2～4 N | ±2.5° | 共转 yaw | **先适应 80 ms 连发扰动**：后座很轻，重点是不因射击节奏破坏站稳。 |
| **4** | 轻后座 | 4～8 N | ±2.5° | 共转 yaw | **轻后座力下仍能瞄准**：射击瞬间姿态不垮，短窗口内对准不丢。 |
| **5** | 中后座 | 8～14 N | ±2.5° | 共转 yaw | **中等冲击下命中**：后座力明显但仍能站住，瞄准奖励不低于阶段 4 八成。 |
| **6** | 强后座 | 14～22 N | ±2.5° | 共转 yaw | **强后座下恢复瞄准**：冲击后保持窗口内尽量拉回指向（`recoil_aim_retention`）。 |
| **7** | 主动瞄准过渡 | 无 | ±2.5° | **不共转**（须 root yaw 对准） | **先学真实偏靶瞄准**：reset 时机身朝前，靶在 ±2.5°；不加后座，重点是靠**机身 yaw / 扭身**对准且不摔。 |
| **8** | 主动瞄准微后座精训 | 2～4 N | ±2.5° | 不共转 | **主动瞄准 + 微后座**：在不依赖 reset 共转的情况下维持命中和站稳。更强后座需要后续单独课程继续爬坡。 |

### 各阶段晋级指标（TensorBoard 可参考）

| 阶段 | 晋级看哪项 | 大致门槛（相对该项权重） |
|:----:|------------|-------------------------|
| 1 | `feet_planted_static` | > 45% × 权重 |
| 2–7 | `aim_alignment_exp` | **内核均值** `Episode_Reward/aim ÷ weight` > 28%～48%（非直接比 9.24 这种加权率） |
| 8 | — | 不再晋级 |

### 阶段 2 起建议看到的数值（±2.5° 时）

在 **100 m、0.5 m 靶** 下，±2.5° 横向偏差约 **±4.4 m**；共转 reset 后应能较快做到：

| 指标 | 阶段 2 中期 | 阶段 8 末期（目标） |
|------|-------------|---------------------|
| `mean_episode_length` | > 700 | 接近 1500 |
| `Episode_Termination/base_fall` | < 10% | < 2% |
| `Episode_Reward/aim_alignment_exp` | > 0.15 | > 0.35 |
| `Episode_Reward/on_target_hit` | > 0.05 | > 0.15 |
| Play `lateral_miss_m` | < 0.5 m 居多 | **< 0.25 m** 居多 |

> 注意：当前 8 阶段重点是先把“不共转主动瞄准”练稳；满后座（>30 N）不要和主动瞄准同时第一次引入，否则容易出现末段塌陷。

---

## 奖励与机制摘要

| 项目 | 说明 |
|------|------|
| `aim_alignment_exp` | exp(-横向脱靶米数/std)，**主瞄准奖励** |
| `on_target_hit` | 脱靶 < 0.25 m 为 1，**辅助**，不作晋级门槛 |
| `aim_lateral_miss_l2` | 已关闭（权重 0），避免摔倒时回报爆炸 |
| 健康回退 | `mean_ep_len < 200` → 退回阶段 1 |

---

## 训练命令

```bash
cd ~/robot_lab

python scripts/reinforcement_learning/rsl_rl/train_shooting_stability.py \
  --robot q25 --headless --device cuda:0 \
  --num_envs 4096 --max_iterations 30000 \
  --run_name hit_v3_az2p5

# 或
python scripts/reinforcement_learning/rsl_rl/train.py \
  --task RobotLab-Isaac-ShootingStability-Deeprobotics-Q25-v0 \
  --headless --device cuda:0
```

```bash
tensorboard --logdir=/home/liuzhen/robot_lab/logs/rsl_rl
```

---

## Play 验证

```bash
python scripts/reinforcement_learning/rsl_rl/play.py \
  --task RobotLab-Isaac-ShootingStability-Deeprobotics-Q25-v0 \
  --load_run <run目录> \
  --play_curriculum_stage 8 \
  --play_log_aim_stats
```

阶段 7–8 测试真实瞄准时加 `--play_no_co_rotate`（与训练一致，不 reset 共转）。
