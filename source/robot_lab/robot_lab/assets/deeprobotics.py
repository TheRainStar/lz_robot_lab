# Copyright (c) 2024-2025 Ziqi Fan
# SPDX-License-Identifier: Apache-2.0


# 头部导入与路径定义
import isaaclab.sim as sim_utils
from isaaclab.actuators import DCMotorCfg
from isaaclab.assets.articulation import ArticulationCfg

from robot_lab.assets import ISAACLAB_ASSETS_DATA_DIR


# 核心配置对象 DEEPROBOTICS_LITE3_CFG
# 这是文件的主体，定义了 Lite3 机器人的所有仿真参数，我们拆分为 4 个关键模块：
# （1）spawn：URDF 加载与物理引擎配置
DEEPROBOTICS_LITE3_CFG = ArticulationCfg(
    spawn=sim_utils.UrdfFileCfg(
        fix_base=False,                            # 不固定机器人基座（让它可以自由移动）
        merge_fixed_joints=True,                    # 合并 URDF 中的固定关节（优化仿真性能）
        replace_cylinders_with_capsules=False,      # 不将圆柱碰撞体替换为胶囊体（保持原始碰撞形状）
        asset_path=f"{ISAACLAB_ASSETS_DATA_DIR}/Robots/deeprobotics/lite3_description/urdf/lite3.urdf",     # URDF 文件绝对路径
        activate_contact_sensors=True,                  # 启用接触传感器（用于检测脚面与地面接触）
        # 刚体物理属性（作用于机器人所有连杆）
        rigid_props=sim_utils.RigidBodyPropertiesCfg(
            disable_gravity=False,         # 不禁用重力
            retain_accelerations=False,     # 不保留加速度缓存
            linear_damping=0.0,             # 线性阻尼（0=无阻尼）
            angular_damping=0.0,            # 角阻尼（0=无阻尼）
            max_linear_velocity=1000.0,     # 最大线速度（限制仿真稳定性）
            max_angular_velocity=1000.0,      # 最大角速度
            max_depenetration_velocity=1.0,   # 最大穿透修正速度（防止物体卡在一起）
        ),
        # 关节根节点物理属性
        articulation_props=sim_utils.ArticulationRootPropertiesCfg(
            enabled_self_collisions=False,         # 禁用自碰撞（避免机器人自己“打自己”，提升性能）
            solver_position_iteration_count=4,     # 物理引擎位置求解迭代次数（4=默认，越大越精确但越慢）
            solver_velocity_iteration_count=0      # 物理引擎速度求解迭代次数（0=默认）
        ),
        # URDF 关节驱动增益（初始设为0，后续通过 actuators 覆盖）
        joint_drive=sim_utils.UrdfConverterCfg.JointDriveCfg(
            gains=sim_utils.UrdfConverterCfg.JointDriveCfg.PDGainsCfg(stiffness=0, damping=0)
        ),
    ),

    # （2）init_state：机器人初始状态
    init_state=ArticulationCfg.InitialStateCfg(
        pos=(0.0, 0.0, 0.35),               # 机器人基座初始位置 [x, y, z]（单位：米，让机器人“悬浮”在地面上方）
        joint_pos={                 # 各关节初始角度（单位：弧度）
            ".*HipX_joint": 0.0,    # 正则匹配：所有以 HipX_joint 结尾的关节，角度设为 0
            ".*HipY_joint": -0.8,   # 所有 HipY_joint 设为 -0.8 弧度（约 -45 度）
            ".*Knee_joint": 1.6,    # 所有 Knee_joint 设为 1.6 弧度（约 92 度）
        },
        joint_vel={".*": 0.0},      # 所有关节初始速度设为 0
    ),

    # （3）soft_joint_pos_limit_factor：关节软限位系数
    soft_joint_pos_limit_factor=0.9,

    # （4）actuators：电机驱动器配置
    actuators={
        "Hip": DCMotorCfg(           # 第一组驱动器：命名为 "Hip"
            joint_names_expr=[".*_Hip[X,Y]_joint"],     # 正则匹配：所有包含 _HipX_joint 或 _HipY_joint 的关节
            effort_limit=24.0,           # 电机最大力矩（单位：牛·米，需根据机器人手册设置）
            saturation_effort=24.0,      # 力矩饱和值（通常与 effort_limit 一致）
            velocity_limit=26.2,         # 电机最大角速度（单位：弧度/秒）
            stiffness=30.0,              # PD 控制器刚度（位置环增益）
            damping=0.5,                 # PD 控制器阻尼（速度环增益）
            friction=0.0,                # 关节摩擦力（0=无摩擦）
        ),
        "Knee": DCMotorCfg(               # 第二组驱动器：命名为 "Knee"
            joint_names_expr=[".*_Knee_joint"],      # 匹配所有膝关节
            effort_limit=36.0,            # 膝关节力矩通常比髋关节大
            saturation_effort=36.0,
            velocity_limit=17.3,
            stiffness=30.0,
            damping=0.5,
            friction=0.0,
        ),
    },
)

#  第二个机器人配置 DEEPROBOTICS_M20_CFG
DEEPROBOTICS_M20_CFG = ArticulationCfg(
    spawn=sim_utils.UrdfFileCfg(
        fix_base=False,
        merge_fixed_joints=True,
        replace_cylinders_with_capsules=False,
        asset_path=f"{ISAACLAB_ASSETS_DATA_DIR}/Robots/deeprobotics/m20_description/urdf/m20.urdf",
        activate_contact_sensors=True,
        rigid_props=sim_utils.RigidBodyPropertiesCfg(
            disable_gravity=False,
            retain_accelerations=False,
            linear_damping=0.0,
            angular_damping=0.0,
            max_linear_velocity=1000.0,
            max_angular_velocity=1000.0,
            max_depenetration_velocity=1.0,
        ),
        articulation_props=sim_utils.ArticulationRootPropertiesCfg(
            enabled_self_collisions=False, solver_position_iteration_count=4, solver_velocity_iteration_count=0
        ),
        joint_drive=sim_utils.UrdfConverterCfg.JointDriveCfg(
            gains=sim_utils.UrdfConverterCfg.JointDriveCfg.PDGainsCfg(stiffness=0, damping=0)
        ),
    ),
    init_state=ArticulationCfg.InitialStateCfg(
        pos=(0.0, 0.0, 0.52),
        joint_pos={
            ".*hipx_joint": 0.0,
            "f[l,r]_hipy_joint": -0.6,
            "h[l,r]_hipy_joint": 0.6,
            "f[l,r]_knee_joint": 1.0,
            "h[l,r]_knee_joint": -1.0,
            ".*wheel_joint": 0.0,
        },
        joint_vel={".*": 0.0},
    ),
    soft_joint_pos_limit_factor=0.9,
    actuators={
        "joint": DCMotorCfg(
            joint_names_expr=[".*hipx_joint", ".*hipy_joint", ".*knee_joint"],
            effort_limit=76.4,
            saturation_effort=76.4,
            velocity_limit=22.4,
            stiffness=80.0,
            damping=2.0,
            friction=0.0,
        ),
        "wheel": DCMotorCfg(
            joint_names_expr=[".*_wheel_joint"],
            effort_limit=21.6,
            saturation_effort=21.6,
            velocity_limit=79.3,
            stiffness=0.0,
            damping=0.6,
            friction=0.0,
        ),
    },
)

# 第三个机器人配置 Q20A
DEEPROBOTICS_Q20A_CFG = ArticulationCfg(
    spawn=sim_utils.UrdfFileCfg(
        fix_base=False,                            # 不固定机器人基座（让它可以自由移动）
        merge_fixed_joints=True,                    # 合并 URDF 中的固定关节（优化仿真性能）
        replace_cylinders_with_capsules=False,      # 不将圆柱碰撞体替换为胶囊体（保持原始碰撞形状）
        asset_path=f"{ISAACLAB_ASSETS_DATA_DIR}/Robots/deeprobotics/q20a_description/urdf/q20a.urdf",     # URDF 文件绝对路径
        activate_contact_sensors=True,                  # 启用接触传感器（用于检测脚面与地面接触）
        # 刚体物理属性（作用于机器人所有连杆）
        rigid_props=sim_utils.RigidBodyPropertiesCfg(
            disable_gravity=False,         # 不禁用重力
            retain_accelerations=False,     # 不保留加速度缓存
            linear_damping=0.0,             # 线性阻尼（0=无阻尼）
            angular_damping=0.0,            # 角阻尼（0=无阻尼）
            max_linear_velocity=1000.0,     # 最大线速度（限制仿真稳定性）
            max_angular_velocity=1000.0,      # 最大角速度
            max_depenetration_velocity=1.0,   # 最大穿透修正速度（防止物体卡在一起）
        ),
        # 关节根节点物理属性
        articulation_props=sim_utils.ArticulationRootPropertiesCfg(
            enabled_self_collisions=False,         # 禁用自碰撞（避免机器人自己“打自己”，提升性能）
            solver_position_iteration_count=4,     # 物理引擎位置求解迭代次数（4=默认，越大越精确但越慢）
            solver_velocity_iteration_count=0      # 物理引擎速度求解迭代次数（0=默认）
        ),
        # URDF 关节驱动增益（初始设为0，后续通过 actuators 覆盖）
        joint_drive=sim_utils.UrdfConverterCfg.JointDriveCfg(
            gains=sim_utils.UrdfConverterCfg.JointDriveCfg.PDGainsCfg(stiffness=0, damping=0)
        ),
    ),

    # 【修改】修正Q20A初始状态，匹配实机标准站立姿态
    init_state=ArticulationCfg.InitialStateCfg(
        pos=(0.0, 0.0, 0.5),  # 初始高度从0.35m改为0.5m（Q20A机身更高）
        joint_pos={
            # 【修改】关节命名改为小写+下划线，匹配Deep Robotics官方URDF格式（暂未）
            ".*_HipX_joint": 0.0,
            ".*_HipY_joint": -0.6,  # 髋关节初始角度从-0.8改为-0.6
            ".*_Knee_joint": 1.2,    # 膝关节初始角度从1.6改为1.2
        },
        joint_vel={".*": 0.0},
    ),

 
    # （3）soft_joint_pos_limit_factor：关节软限位系数
    soft_joint_pos_limit_factor=0.9,

    # （4）actuators：电机驱动器配置
    actuators={
        "Hip": DCMotorCfg(           # 第一组驱动器：命名为 "Hip"
            joint_names_expr=[".*_Hip[X,Y]_joint"],     # 正则匹配：所有包含 _HipX_joint 或 _HipY_joint 的关节
            effort_limit=76.4,           # 电机最大力矩（单位：牛·米，需根据机器人手册设置）
            saturation_effort=76.4,      # 力矩饱和值（通常与 effort_limit 一致）
            velocity_limit=22.4,         # 电机最大角速度（单位：弧度/秒）
            stiffness=80.0,              # PD 控制器刚度（位置环增益）
            damping=2.0,                 # PD 控制器阻尼（速度环增益）
            friction=0.0,                # 关节摩擦力（0=无摩擦）
        ),
        "Knee": DCMotorCfg(               # 第二组驱动器：命名为 "Knee"
            joint_names_expr=[".*_Knee_joint"],      # 匹配所有膝关节
            effort_limit=76.4,            # 膝关节力矩通常比髋关节大
            saturation_effort=76.4,
            velocity_limit=22.4,
            stiffness=80.0,
            damping=2.0,
            friction=0.0,
        ),
    },
)


# ===== 虚拟射击连杆配置 =====
# 为 Q20A 机器人定义虚拟射击系统参数
# 不需要修改 URDF，只在此配置中定义枪口位置、后坐力等信息
class GunMuzzleCfg:
    """Q20A 机器人虚拟射击连杆配置（URDF 内 GUN_MUZZLE 连杆）"""

    recoil_body_name = "GUN_MUZZLE"
    ray_attach_link = "GUN_MUZZLE"
    # 枪口相对于机器人 TORSO 的位置（机器人本地坐标系）
    muzzle_pos_local = (0.35, 0.0, 0.2)
    recoil_point_local = (0.35, 0.0, 0.2)
    muzzle_direction_local = (1.0, 0.0, 0.0)
    recoil_force_local = (-0.5, 0.0, 0.0)


class Q25LoadShGunCfg:
    """Q20B-yuan-v2_load URDF：后坐力与瞄准射线附着在 Load_sh_Link"""

    recoil_body_name = "Load_sh_Link"
    ray_attach_link = "Load_sh_Link"
    # Load_sh 固定关节相对 base_link 为 (0, 0, 0.072)，负载质心偏前上方
    muzzle_pos_local = (0.4, 0.0, 0.15)
    recoil_point_local = (0.4, 0.0, 0.15)
    muzzle_direction_local = (1.0, 0.0, 0.0)
    recoil_force_local = (-0.5, 0.0, 0.0)


# 兼容旧代码引用
Q20AGunMuzzleCfg = GunMuzzleCfg
Q25GunLoadShCfg = Q25LoadShGunCfg


# 第四个机器人配置 Q25（URDF 位于 q25_description，关节命名与 Go2 系列一致：hip/thigh/calf）
DEEPROBOTICS_Q25_CFG = ArticulationCfg(
    spawn=sim_utils.UrdfFileCfg(
        fix_base=False,
        merge_fixed_joints=True,
        replace_cylinders_with_capsules=False,
        asset_path=f"{ISAACLAB_ASSETS_DATA_DIR}/Robots/deeprobotics/q25_description/urdf/q20b-yuan-v2_load.urdf",
        activate_contact_sensors=True,
        rigid_props=sim_utils.RigidBodyPropertiesCfg(
            disable_gravity=False,
            retain_accelerations=False,
            linear_damping=0.0,
            angular_damping=0.0,
            max_linear_velocity=1000.0,
            max_angular_velocity=1000.0,
            max_depenetration_velocity=1.0,
        ),
        articulation_props=sim_utils.ArticulationRootPropertiesCfg(
            enabled_self_collisions=False,
            solver_position_iteration_count=4,
            solver_velocity_iteration_count=0,
        ),
        joint_drive=sim_utils.UrdfConverterCfg.JointDriveCfg(
            gains=sim_utils.UrdfConverterCfg.JointDriveCfg.PDGainsCfg(stiffness=0, damping=0)
        ),
    ),
    init_state=ArticulationCfg.InitialStateCfg(
        pos=(0.0, 0.0, 0.45),
        joint_pos={
            ".*_hip_joint": 0.0,
            ".*_thigh_joint": -0.67,
            ".*_calf_joint": 1.3,
        },
        joint_vel={".*": 0.0},
    ),
    soft_joint_pos_limit_factor=0.9,
    actuators={
        "HipThigh": DCMotorCfg(
            joint_names_expr=[".*_hip_joint", ".*_thigh_joint"],
            effort_limit=85.0,            # 电机最大力矩（单位：牛·米，需根据机器人手册设置）
            saturation_effort=85.0,       # 力矩饱和值（通常与 effort_limit 一致）
            velocity_limit=20.0,         # 电机最大角速度（单位：弧度/秒）
            stiffness=80.0,              # PD 控制器刚度（位置环增益）
            damping=2.0,                 # PD 控制器阻尼（速度环增益）
            friction=0.0,                # 关节摩擦力（0=无摩擦）
        ),
        "Calf": DCMotorCfg(
            joint_names_expr=[".*_calf_joint"],
            effort_limit=180.0,              # 电机最大力矩（单位：牛·米，需根据机器人手册设置）
            saturation_effort=180.0,      # 力矩饱和值（通常与 effort_limit 一致）
            velocity_limit=15.0,         # 电机最大角速度（单位：弧度/秒）
            stiffness=80.0,              # PD 控制器刚度（位置环增益）
            damping=2.0,                 # PD 控制器阻尼（速度环增益）
            friction=0.0,                # 关节摩擦力（0=无摩擦）   
        ),
    },
)

