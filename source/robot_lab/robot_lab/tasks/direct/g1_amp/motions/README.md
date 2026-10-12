# 动作文件

G1 AMP 参考动作的 `.npz` 格式说明。四足运动控制 / 射击任务请看仓库根目录 [README](../../../../../../../README.md) 与 [射击文档](../../../../../../../source/robot_lab/robot_lab/tasks/manager_based/locomotion/shooting_stability/README.md)。

动作文件为 NumPy `.npz`，保存骨骼自由度与各刚体在该动作中的数据。

下表按 key 访问，其中：

* `N`：录制的动作帧数
* `D`：骨骼自由度数量
* `B`：骨骼刚体数量

| Key | 类型 | 形状 | 说明 |
| --- | ---- | ----- | ----------- |
| `fps` | int64 | () | 采样帧率 |
| `dof_names` | unicode string | (D,) | 自由度名称 |
| `body_names` | unicode string | (B,) | 刚体名称 |
| `dof_positions` | float32 | (N, D) | 关节位置 |
| `dof_velocities` | float32 | (N, D) | 关节速度 |
| `body_positions` | float32 | (N, B, 3) | 刚体位置 |
| `body_rotations` | float32 | (N, B, 4) | 刚体姿态（`wxyz` 四元数） |
| `body_linear_velocities` | float32 | (N, B, 3) | 刚体线速度 |
| `body_angular_velocities` | float32 | (N, B, 3) | 刚体角速度 |

## 动作可视化

`motion_viewer.py` 用于查看 `.npz` 中记录的骨骼动作。

在 `motions` 目录打开终端后运行：

```bash
python motion_viewer.py --file MOTION_FILE_NAME.npz
```

可用参数见 `python motion_viewer.py --help`。
