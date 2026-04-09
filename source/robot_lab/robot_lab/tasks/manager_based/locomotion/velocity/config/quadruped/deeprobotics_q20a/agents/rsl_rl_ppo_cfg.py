# Copyright (c) 2024-2025 Ziqi Fan
# SPDX-License-Identifier: Apache-2.0


# 导入依赖
# configclass：Isaac Lab 专用配置类装饰器
# RslRlOnPolicyRunnerCfg：训练总控配置
# RslRlPpoActorCriticCfg：神经网络结构配置
# RslRlPpoAlgorithmCfg：PPO 算法核心超参数
from isaaclab.utils import configclass
from isaaclab_rl.rsl_rl import RslRlOnPolicyRunnerCfg, RslRlPpoActorCriticCfg, RslRlPpoAlgorithmCfg


# 继承自 RSL-RL 官方训练器
# 专门给 Q20A + 崎岖地形 使用
@configclass
class DeeproboticsQ20ARoughPPORunnerCfg(RslRlOnPolicyRunnerCfg):
    num_steps_per_env = 24                               # 每个环境收集24步数据
    max_iterations = 20000                               # 最大训练迭代次数（每迭代一次，都会进行一次评估和模型保存）
    save_interval = 100                                  # 每100次迭代保存一次模型（包括权重和训练日志）
    experiment_name = "deeprobotics_q20a_rough"          # 实验名称，用于区分不同实验的日志和模型保存路径
    # 神经网络结构（最重要！）
    policy = RslRlPpoActorCriticCfg(
        init_noise_std=1.0,                  # 初始动作噪声标准差（探索程度），训练过程中会逐渐衰减
        actor_obs_normalization=False,       # 是否对输入给 actor 的观测进行归一化（标准化），通常在训练初期关闭，后期根据需要开启
        critic_obs_normalization=False,      # 是否对输入给 critic 的观测进行归一化（标准化），通常在训练初期关闭，后期根据需要开启
        actor_hidden_dims=[512, 256, 128],   # 演员网络3层隐层
        critic_hidden_dims=[512, 256, 128],  # 评论家网络3层隐层
        activation="elu",                    # 激活函数，常用的有 relu、tanh、elu 等，elu 在某些连续控制任务中表现更好
    )
    # PPO 算法核心超参数配置
    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0,             # critic loss 的权重，通常设置为1.0，表示 actor 和 critic 的损失同等重要
        use_clipped_value_loss=True,     # 是否使用 PPO 的剪切机制来限制 critic 的更新幅度，通常设置为 True，可以提高训练稳定性
        clip_param=0.2,                  # PPO 的剪切参数 ε，控制新旧策略之间的最大允许变化，通常设置为0.2，表示新旧策略的概率比不能超过1±0.2
        entropy_coef=0.01,               # 熵奖励的权重，鼓励策略保持一定的随机性以促进探索，通常设置为0.01，但具体值需要根据任务复杂度调整
        num_learning_epochs=5,           # 每次数据收集后进行的学习迭代次数，通常设置为3-10，过多可能导致过拟合，过少可能导致学习不足
        num_mini_batches=4,              # 每次学习迭代中将数据分成多少个小批次进行更新，通常设置为4-32，过多可能导致训练不稳定，过少可能导致训练效率低下
        learning_rate=1.0e-3,            # 学习率，控制模型权重更新的步长，通常设置为1e-3，但具体值需要根据任务复杂度和网络结构调整
        schedule="adaptive",             # 学习率调度策略，adaptive 表示根据训练进展自动调整学习率，常见的还有 linear（线性衰减）和 constant（恒定不变）
        gamma=0.99,                      # 折扣因子，控制未来奖励的权重，通常设置为0.99，表示未来奖励的重要性略低于当前奖励
        lam=0.95,                        # GAE（广义优势估计）的 λ 参数，控制 bias-variance 权衡，通常设置为0.95，较高的值会增加偏差但减少方差，较低的值会减少偏差但增加方差
        desired_kl=0.01,                 # PPO 的目标 KL 散度，用于自适应调整学习率，通常设置为0.01，表示新旧策略之间的 KL 散度不超过0.01
        max_grad_norm=1.0,               # 梯度裁剪的最大范数，防止梯度爆炸，通常设置为1.0，但具体值需要根据任务复杂度和网络结构调整
    )


# 继承自崎岖环境的训练器配置，针对平坦环境进行调整
@configclass
class DeeproboticsQ20AFlatPPORunnerCfg(DeeproboticsQ20ARoughPPORunnerCfg):
    def __post_init__(self):
        super().__post_init__()

        self.max_iterations = 5000                         # 平坦环境通常更容易学习，因此减少最大迭代次数
        self.experiment_name = "deeprobotics_q20a_flat"    # 修改实验名称以区分平坦环境和崎岖环境的训练结果
