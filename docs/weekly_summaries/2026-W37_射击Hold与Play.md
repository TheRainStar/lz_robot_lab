# 每周总结：2026-W37（9/7–9/13）

## 本周目标

把 Q25 **靶正对（Hold）** 的 play 做成可看的演示：国标半身靶、100 m 绿射线、多机同时演示，并确认乱晃来自场景还是策略。

## 完成事项

- Hold play 靶板改回国标：**500×1000×10 mm**，靶心距地 **1.4 m**，靶距 **100 m**。
- 绿色弹道可视化改回 **100 m**，能打到靶板。
- 关闭 play 的 30 s timeout，避免靶子周期性闪跳。
- 射击 play 默认 **16** 台机器人（GUI 稳定区间 16/32；64 台易在创建场景时失败）。
- 动作裁剪 play 与训练对齐：`clip_actions=1.0`。
- 枪口射线在 play 恢复更新（训练时为省算力关掉）；视口 far clip 拉到 500 m。

## 训练 / Play

| 项目 | Run / Checkpoint | 阶段 | 结论 |
|------|------------------|------|------|
| hold | `deeprobotics_q25_shooting_hold/2026-09-01_23-18-36/model_70500.pt` | play 固定 13（22 N 后座） | 复位时瞄准正常（横向偏差约 0.42 m，yaw ≈ 0.04°） |

## 问题与结论

1. **`GetPrimAtPath(None)`（64 机创建失败）**  
   Isaac Lab `terrain_type="plane"` 从 Nucleus 拉 `default_environment.usd`。USD 不完整时找不到 `Plane` 子 prim，绑定物理材质崩溃。与课程/checkpoint 无关。64 台 GUI + 100 m 射线也很重。默认改为 16 台。

2. **机器人乱晃（横向偏差跳到 10–22 m，yaw 5–12°）**  
   **主要是 play 地面和训练不一致，不是策略一上来就不会站。**  
   为躲 Nucleus 失败曾把 play 地面改成三角网格平地。训练用的是 PhysX **无限平面**；大三角面片配小足端会脚底打颤，看起来整机在扭。已改回无限平面。  
   阶段 13 的 22 N / 80 ms 后座会有轻微点头，但持续 5–12° 偏航不是正常后座。

3. **对照标准（改回平面后）**  
   `lateral_miss` 应停在大约 0.3–0.6 m，`muzzle_yaw_err` 远小于 1°。若仍是 10 m 级偏差，再查策略。

## 配置或代码变更

- `constants.py`：`TARGET_HEIGHT_M=1.4`，`TARGET_BOARD_SIZE_M=(0.01, 0.5, 1.0)`。
- `mdp.reset_shooting_ready_state`：靶 Z 用固定 1.4 m，不再相对机身高度。
- 靶板 `collision_enabled=False`（10 mm 薄板不参与 PhysX 接触）；绿射线 `collision_props=None`。
- `play.py`：射击默认 16 env、静态相机、无限平面、无 timeout、`clip_actions=1.0`。

## 下周计划

- 用无限平面重跑 Hold play（建议不带 `--num_envs 64`），确认 AimStats。
- 需要多机时先 `--num_envs 16` 或 `32`。
- Twist（阶段 14–30）play/训练文档与 hold 对齐后，再单独开周报跟踪。
