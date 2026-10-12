# 靶场场景可视化指南

## 概述

为了验证靶场场景的合理性，我为你创建了一个可视化脚本 `visualize_target_range.py`。该脚本会：

1. 加载靶场环境配置
2. 创建一个包含机器人、平坦地面和目标物体的Isaac Sim场景
3. 运行模拟并在Isaac Sim中可视化
4. 保持窗口打开以便观察场景

## 快速开始

### 使用 Isaac Lab Python 环境运行

确保已正确安装 Isaac Lab，然后在项目目录运行：

```bash
cd /home/liuzhen/robot_lab

# 方法一：使用 Isaac Lab 的 Python
python scripts/tools/visualize_target_range.py
```

这会启动 Isaac Sim 并显示场景（默认有 GUI 窗口）。

### 参数选项

```bash
# 自定义机器人和模拟步数
python scripts/tools/visualize_target_range.py --robot=deeprobotics_q20a --num_steps=1000

# 其他可用的机器人（如已配置）
python scripts/tools/visualize_target_range.py --robot=unitree_go2 --num_steps=500
```

## 脚本参数说明

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--robot` | deeprobotics_q20a | 选择机器人模型 |
| `--num_steps` | 500 | 模拟步数（每步约2ms） |
| `--video` | False | 是否录制视频 |
| `--headless` | False | 是否以无头模式运行（不显示GUI） |

## 场景要素验证清单

运行可视化后，检查以下内容：

- [ ] **Isaac Sim 窗口打开** - 应该看到一个 3D 场景视窗
- [ ] **平坦地面** - 环境应该显示一个平坦的训练场地，没有任何地形变化
- [ ] **机器人位置** - Deeprobotics Q20A 应该位于场景中心（0, 0）
- [ ] **目标物体** - 应该在机器人前方看到一个**红色**的竖直目标板
- [ ] **目标规格** - 国标半身靶：**500 mm 宽 × 1000 mm 高 × 10 mm 厚**（Isaac Cuboid `(0.01, 0.5, 1.0)` m）
- [ ] **目标高度** - 靶心距地 **1.4 m**
- [ ] **目标距离** - 训练/play 正式场景为 **100 m**（本可视化脚本若仍用 50 m / 旧尺寸，以 `shooting_stability/constants.py` 为准）
- [ ] **模拟运行** - 终端应该显示模拟步数的进度（0/500, 100/500 等）
- [ ] **脚本完成** - 显示 "[INFO] Visualization completed!" 后，窗口保持打开

## 故障排查

### 问题 1：无法导入 isaaclab 模块

**症状**：
```
ModuleNotFoundError: No module named 'isaaclab'
```

**解决方案**：
- 确保 Isaac Lab 已正确安装
- 使用 Isaac Lab Python 环境运行脚本
- 查看 Isaac Lab 安装指南：https://isaac-sim.github.io/IsaacLab/

### 问题 2：Isaac Sim 窗口立即关闭

**症状**：看到启动日志但窗口瞬间关闭

**解决方案**（已在脚本中修复）：
- 脚本应在模拟完成后保持窗口打开
- 如果仍然关闭，检查终端是否有错误消息

### 问题 3：环境创建失败

**症状**：
```
ManagerBasedRLEnv creation failed...
```

**解决方案**：
- 检查 `target_range_env_cfg.py` 语法
  ```bash
  python -m py_compile source/robot_lab/robot_lab/tasks/manager_based/locomotion/velocity/config/quadruped/deeprobotics_q20a/target_range_env_cfg.py
  ```
- 检查 `velocity_env_cfg.py` 中的 `TargetRangeSceneCfg` 定义

### 问题 4：看不到目标物体

**原因可能**：
- 目标距离太远（100m），摄像机视角需要调整
- 目标可能在场景范围外

**解决方案**：
- 在 Isaac Sim 窗口中使用鼠标调整视图
  - **鼠标滚轮** - 缩放视图（向前看）
  - **鼠标右键拖拽** - 旋转视图
  - **鼠标中键拖拽** - 平移视图
- 或者按图形 UI 中的"Frame All"按钮

## 脚本改进说明

最新版本包括以下改进：

1. ✅ 修复了 `sim_utils.BoxCfg` 不存在的问题 → 使用 `sim_utils.CuboidCfg`
2. ✅ 添加了红色视觉材质便于观察目标
3. ✅ 改进了参数处理（`--headless=false` 支持）
4. ✅ 添加了正确的错误捕获和窗口管理
5. ✅ 模拟循环后窗口保持打开

## 下一步

正式训练与演示请用射击任务，而不是本可视化脚本里的旧靶尺寸：

1. **Hold（靶正对）**: [shooting_hold/README.md](source/robot_lab/robot_lab/tasks/manager_based/locomotion/shooting_hold/README.md)
2. **Twist（靶不正对）**: [shooting_twist/README.md](source/robot_lab/robot_lab/tasks/manager_based/locomotion/shooting_twist/README.md)
3. **课程 / 奖励 / Play 注意**: [shooting_stability/README.md](source/robot_lab/robot_lab/tasks/manager_based/locomotion/shooting_stability/README.md)
4. **周报**: [docs/weekly_summaries](docs/weekly_summaries/README.md)

## 相关文件

- **靶场常量（国标尺寸）**: [source/robot_lab/robot_lab/tasks/manager_based/locomotion/shooting_stability/constants.py](source/robot_lab/robot_lab/tasks/manager_based/locomotion/shooting_stability/constants.py)
- **射击场景配置**: [source/robot_lab/robot_lab/tasks/manager_based/locomotion/shooting_stability/shooting_stability_env_cfg.py](source/robot_lab/robot_lab/tasks/manager_based/locomotion/shooting_stability/shooting_stability_env_cfg.py)
- **可视化脚本（独立预览，尺寸可能仍落后于训练）**: [scripts/tools/visualize_target_range.py](scripts/tools/visualize_target_range.py)
- **旧 velocity 靶场草稿**: [source/robot_lab/robot_lab/tasks/manager_based/locomotion/velocity/velocity_env_cfg.py](source/robot_lab/robot_lab/tasks/manager_based/locomotion/velocity/velocity_env_cfg.py)

