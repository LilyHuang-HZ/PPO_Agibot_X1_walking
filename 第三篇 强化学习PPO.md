## 【第三篇】机器人的行走：PPO强化学习-AgiBot X1

在让机器人实现稳定、灵巧的行走控制这件事上，工程师们已经奋斗了几十年。早期的机器人控制思路，几乎全部建立在**还原论物理建模**的基础上。

**一、传统控制方法：还原论的极限**

传统方法试图将机器人的每一个动作都还原为力学模型，通过数学公式精确推导出控制指令。这类方法的基本流程可以简化为：

- **感知建模**：从视觉、激光雷达或IMU等传感器中感知环境地形；
- **路径规划**：基于地形数据计算出一系列理想的落脚点（Footstep Planning）；
- **运动学逆解**：使用逆向运动学（IK）与正向动力学（FK），求解机器人每个关节的角度；
- **控制指令执行**：将这些角度或速度命令通过PID等控制器下发给电机执行。

这类方法实际中却有不少难点和缺陷：

- **模型误差难以避免**：机器人与真实世界的交互极其复杂，一点点建模误差或地形扰动都可能导致失稳；
- **计算复杂度高**：每一步都需精细解算，导致系统响应滞后，无法实现动态灵活调整；
- **无法泛化**：一套控制策略常常只能适应一种地形或特定场景，面对复杂的自然环境时往往“举步维艰”。

**二、突破瓶颈：引入强化学习**

随着深度学习与大规模仿真技术的迅速发展，强化学习（Reinforcement Learning, RL）逐渐成为机器人运动控制中的一条全新路径。

不同于传统“推导每个动作”的方式，强化学习更像是“训练一个会走路的孩子”：

- 它不需要提前知道复杂的动力学方程；
- 不要求完美的建模；
- 只需要定义“奖励函数”（Reward Function），告诉机器人什么行为是“好的”，什么是不好的；
- 然后通过不断“试错”，机器人自己就能在仿真中学会稳定的行走策略。

这类方法具备三个显著优势：

- **具备自适应能力**：能自动适应不同地形、摩擦力、身体损伤等非理想状态；
- **可实现端到端训练**：从感知到动作输出可以一体化学习，不再需要复杂的中间解算环节；
- **通过仿真训练再迁移**：在仿真平台中数千倍加速训练，成功后再部署到实体机器人上（Sim2Real迁移）。

在强化学习方法中，**PPO（Proximal Policy Optimization）**是目前被广泛使用的策略优化算法，因其收敛稳定、样本利用率高，非常适合用于训练机器人类连续控制问题。

本篇主要是根据智元机器人agibot_x1_train：https://github.com/AgibotTech/agibot_x1_train源代码，它基于 NVIDIA Isaac Gym 强化学习框架，采用 PPO 算法对人形机器人进行脚步训练。

AgiBot X1训练代码的主要特点

- **专注于下肢控制**：
  - 代码中定义的 12 个控制关节全部是下肢关节（左右腿各 6 个）
  - 没有任何与手臂或上肢相关的控制参数
- **行走/站立任务**：
  - 从环境名称`X1DHStandEnv`和配置`X1DHStandCfg`可以看出，训练任务专注于站立
  - 奖励函数主要关注平衡、步态和下肢协调
- **无外部感知**：
  - 观测数据完全基于机器人自身的状态（本体感受）
  - 包括关节位置、速度、机器人姿态等
  - 没有视觉、激光雷达或其他外部环境感知传感器的输入
- **模拟环境**：
  - 训练在 Isaac Gym 模拟环境中进行
  - 模拟器提供关节状态、接触力等信息
  - 不需要处理实际传感器数据的噪声和延迟（虽然代码中模拟了这些因素以提高鲁棒性）

### 1 PPO整体架构核心组件

PPO的整体架构可以分为以下几个关键部分：

1. Actor-Critic 网络 (ActorCriticDH)：

- Actor (行动者 / 策略网络)：负责学习一个策略 π(a∣s)，给定当前状态 s*s，输出采取某个动作 a 的概率或确定性动作。在agibot_x1_train代码中，这对应于 ActorCriticDH 类中的 actor 部分。它接收处理后的观测（302维特征），然后输出 12 维的目标关节位置。

- Critic (评论家 / 价值网络)：负责学习一个价值函数 V(s)，评估给定状态 s的“好坏”程度（即从该状态开始能获得多少预期回报）。在agibot_x1_train代码中，这对应于 ActorCriticDH 类中的 critic 部分。它接收特权观测（privileged observations），然后输出当前状态的价值。

- 共享特征提取器：在 ActorCriticDH 中，long_history CNN 和 state_estimator MLP 充当了共享的特征提取器，它们处理原始观测，为 Actor 和 Critic 提供更高级别的、融合了长期和短期信息的特征表示。

2. 经验存储 (RolloutStorage)：

- 这是一个缓冲区，用于存储机器人与环境交互过程中收集到的“经验数据”，包括：状态（观测 obs）、动作 (actions)、奖励 (rewards)、动作对数概率 (old_actions_log_prob)、状态价值估计 (values) 和回合结束标志 (dones) 等。

- PPO 算法会周期性地从 RolloutStorage 中取出一批数据进行策略更新。

3. PPO 更新器 (DHPPO)：

- 这是 PPO 算法的核心，负责计算损失函数并更新 Actor-Critic 网络的参数。

在agibot_x1_train源代码中的整体框架如下：

![结构图](第三篇 强化学习PPO.assets/结构图.svg)

### 2 Agibot_x1_train PPO算法流程

#### PPO网络架构如下：

```
Actor MLP: Sequential(
  (0): Linear(in_features=302, out_features=512, bias=True)
  (1): ELU(alpha=1.0)
  (2): Linear(in_features=512, out_features=256, bias=True)
  (3): ELU(alpha=1.0)
  (4): Linear(in_features=256, out_features=128, bias=True)
  (5): ELU(alpha=1.0)
  (6): Linear(in_features=128, out_features=12, bias=True)
)
Critic MLP: Sequential(
  (0): Linear(in_features=219, out_features=768, bias=True)
  (1): ELU(alpha=1.0)
  (2): Linear(in_features=768, out_features=256, bias=True)
  (3): ELU(alpha=1.0)
  (4): Linear(in_features=256, out_features=128, bias=True)
  (5): ELU(alpha=1.0)
  (6): Linear(in_features=128, out_features=1, bias=True)
)
long_history CNN: Sequential(
  (0): Conv1d(66, 32, kernel_size=(6,), stride=(3,))
  (1): ReLU()
  (2): Conv1d(32, 16, kernel_size=(4,), stride=(2,))
  (3): ReLU()
  (4): Flatten(start_dim=1, end_dim=-1)
  (5): Linear(in_features=96, out_features=128, bias=True)
  (6): ELU(alpha=1.0)
  (7): Linear(in_features=128, out_features=64, bias=True)
)
state_estimator MLP: Sequential(
  (0): Linear(in_features=235, out_features=256, bias=True)
  (1): ELU(alpha=1.0)
  (2): Linear(in_features=256, out_features=128, bias=True)
  (3): ELU(alpha=1.0)
  (4): Linear(in_features=128, out_features=64, bias=True)
  (5): ELU(alpha=1.0)
  (6): Linear(in_features=64, out_features=3, bias=True)
)
```

#### 2.1 仿真环境的建立

- 通过`URDF`或`MJCF`等机器人描述文件来定义一个在`Isaac Gym`中和现实中关节数量、类型、驱动方式完全一致的机器人模型。

  - `URDF/MJCF`模型：精确描述机器人每个关节、连杆、质量、惯性、驱动方式等物理属性。

  - 在`URDF/MJCF`中要指定每个关节的驱动类型（如effort、position、velocity）。

  - 在`Isaac Gym`环境初始化时，还要设置每个关节的控制模式（如PD控制、力矩控制等），以便和现实机器人控制方式一致。

- 地形/环境配置：定义仿真中的地面类型、障碍物、摩擦系数等环境参数，需在仿真环境代码中配置。
- `X1DHStandEnv`类本质上是你自定义的仿真环境，它基于Isaac Gym的API进行开发。

- 在`__init__`和`create_sim()`等方法中，会调用`Isaac Gym`的接口，创建物理仿真世界、机器人模型、地形等。
- 仿真引擎每步自动计算所有物理量（关节角度、速度、IMU、足端力等），环境代码从仿真引擎中读取这些数据，有需要的观测量（如47维观测）拼接成一个向量，作为RL算法的输入。

#### 2.2 读取关节数据形成47维向量

- 环境`X1DHStandEnv`通过`compute_observations()`方法，将机器人当前状态打包成观测向量，作为神经网络的输入。

```python
  def compute_observations(self):
      # 读取关节角度、速度、IMU、动作等
      obs_buf = torch.cat((
          self.command_input,  # 5维
          q,    # 12维
          dq,   # 12维
          self.actions,   # 12维
          self.lagged_base_ang_vel * self.obs_scales.ang_vel,  # 3维
          self.lagged_base_euler_xyz * self.obs_scales.quat,   # 3维
      ), dim=-1)
      # obs_buf.shape = [num_envs, 47] num_envs = 4096
      # “4096”在这里代表的是num_envs，即并行仿真环境的数量，而不是仿真步数。
```

- `self.command_input` (5维)

  - `self.command_input` ，由环境内部生成或外部给定的，作为策略需要遵循的目标指令，而不是直接从物理仿真中读取的机器人自身状态。例如，期望机器人向前走多少速度、转弯多少角度。

  - 步态相位： 机器人的步态是周期性的运动，例如行走、跑步等。gait_phase 0到1（或0到2π）的循环表示了一个完整的步态周期。通过 `sin(gait_phase) `和 `cos(gait_phase)`，神经网络可以感知机器人当前在步态周期中的“位置”和“进度”。

  - `command_x_vel, command_y_vel, command_yaw_vel`是机器人本体的期望运行速度指令（即你希望机器人达到的速度），期望速度通常指的是机器人基座（Base）或质心（Center of Mass, CoM）的速度

    第1维：步态相位`（gait_phase）`的 `sin` 值。

    第2维：步态相位`（gait_phase）`的 `cos` 值。

    第3维：期望的X轴（前进/后退）线速度指令（`command_x_vel`）。

    第4维：期望的Y轴（侧移）线速度指令（`command_y_vel`）。

    第5维：期望的Z轴（转向）角速度指令（`command_yaw_vel`）。

- q (12维)：双腿的6个关节，X1机器人只包含腿部的运动计算

  - 当前时刻机器人的12个关节位置（Joint Positions）。这12维对应X1机器人每个关节的**当前角度值**。

- dq (12维)：

  - 当前时刻机器人的12个关节速度（Joint Velocities）。这12维对应X1机器人每个关节的**当前角速度值**。

- `self.actions` (12维)：

  - 上一时刻强化学习策略输出并由机器人执行的12个动作（Actions）。这12维对应每个关节的上一时刻目标位置。

- `self.lagged_base_ang_vel * self.obs_scales.ang_vel `(3维)：

  - 机器人本体（base）在机体坐标系下的角速度。这3维分别代表绕X、Y、Z轴的角速度，并经过归一化处理。

- `self.lagged_base_euler_xyz * self.obs_scales.quat` (3维)：

  - 机器人本体（base）在世界坐标系下的欧拉角。这3维分别代表机器人的roll（翻滚）、pitch（俯仰）、yaw（偏航）角度，并经过归一化处理。

- `obs_buf.shape = [num_envs, 47]=[4096, 47]`

  - 在强化学习的训练过程中，为了提高数据采集效率和训练速度，通常会同时运行多个独立的仿真环境。这4096代表的就是：

    4096个独立的机器人实例。

    每个机器人实例都在自己的独立环境中进行仿真。

    它们在同一个物理引擎（如Isaac Gym）中并行运行。

  - 4096个环境中的机器人都在“共同”训练一个，它们的经验被汇集起来，共同用于更新一个共享的神经网络策略。

- `self.obs_buf.shape = [4096, 66*47]`，` humanoid/envs/x1/x1_dh_stand_env.py` 文件中的 `compute_observations` 方法的末尾:

```python
# ... existing code for computing obs_buf (current 47-dim observation) ...

  if self.add_noise:  
      # add obs noise
      obs_now = obs_buf.clone() + (2 * torch.rand_like(obs_buf) -1) * self.noise_scale_vec * self.cfg.noise.noise_level
  else:
      obs_now = obs_buf.clone()

  # self.obs_history 是一个 collections.deque 对象，
  # 1. 它的最大长度 maxlen 被设置为 self.cfg.env.frame_stack，也就是 66
  # 2. 在每个仿真时间步，obs_now (当前 [num_envs, 47] 的观测) 被追加到 self.obs_history 这个队列的末尾
  # 3. 如果队列已满 (长度达到66)，最旧的那个 [num_envs, 47] 的观测就会被自动移除
  # 4. 因此，self.obs_history 始终保持着最近 66 个时间步的 [num_envs, 47] 形状的张量。
  self.obs_history.append(obs_now) # <-- 步骤1：将当前47维观测追加到历史deque

  # <-- 步骤2：从历史deque中堆叠并重塑
  # 堆叠 66 个这样的张量, reshape为[4096, 3102]，最终，self.obs_buf 的形状就是 [num_envs, 3102]
  obs_buf_all = torch.stack([self.obs_history[i]
                             for i in range(self.obs_history.maxlen)], dim=1)  # N,T,K
  self.obs_buf = obs_buf_all.reshape(self.num_envs, -1)  # N, T*K

  self.privileged_obs_buf = torch.cat([self.critic_history[i] for i in range(self.cfg.env.c_frame_stack)], dim=1)
```

#### 2.3 由`self.obs_buf.shape = [4096, 66*47]`转换为`actor_obs.shape = [num_envs, 302]`的过程

```mermaid
---
config:
  layout: dagre
  theme: default
  themeVariables:
    fontSize: 12px
---
graph TD
    A["原始观测数据 (observations)"] --> B["ActorCriticDH.act(observations)"];
    B -- "Shape: [num_envs, 3102]" --> subgraph_act; 

    subgraph subgraph_act ["Feature Processing in ActorCriticDH.act"]
        C["分成三条路径进行特征处理"]; 
        C -- "1.截取短期历史" --> D["short_history (Shape: [N, 235])"];
        D -- "2.状态估计 (state_estimator MLP)" --> E["es_vel (Shape: [N, 3])"];

        C -- "3.重塑并处理长期历史 (long_history 1D CNN)" --> F["compressed_long_history (Shape: [N, 64])"];
    end

    G["拼接 (short_history, es_vel, compressed_long_history)"];
    D --> G;
    E --> G;
    F --> G;

    G --> H["actor_obs (策略网络最终输入, Shape: [N, 302])"];
    H -- "输入到 self.actor (MLP)" --> I["动作均值 (mean, Shape: [N, 12])"];
    I -- "通过高斯分布采样" --> J["最终动作 (actions, Shape: [N, 12])"];
    J --> K["输出给环境执行 (12维关节目标位置)"];

    style A fill:#f9f,stroke:#333,stroke-width:2px
    style H fill:#f9f,stroke:#333,stroke-width:2px
    style K fill:#9cf,stroke:#333,stroke-width:2px
```



- `self.obs_buf` 就是在PPO训练循环中，从环境 (`X1DHStandEnv`) 返回给强化学习算法，并最终作为参数传递给 `ActorCriticDH` 策略网络的 `act` 或 `act_inference` 方法的 `observations` 变量。

- 短期历史 (`short_history`) 的提取：

```python
# self.num_short_obs = short_frame_stack (5) * num_single_obs (47) = 235。
# 这一步是从 observations (3102维) 中截取最近的5帧47维观测数据，形成一个 [num_envs, 235] 的向量。
# 目的：提供机器人最近的状态，捕捉瞬时动态。
short_history = observations[...,-self.num_short_obs:]
```

- 状态估计器 (`state_estimator`) 的处理:

```python
# self.state_estimator 是一个MLP（多层感知机），输入是235维的 short_history,它的输出维度是 3
# es_vel 的形状：[num_envs, 3]，即[4096, 3]
# state_estimator 的作用是在神经网络内部推断出某种有用的抽象特征，这3维是它学习到的中间表示，供策略网络使用。
es_vel = self.state_estimator(short_history)
```

- 长期历史 (long_history) CNN 的处理：

```python
# observations.view(-1, self.in_channels, self.num_proprio_obs)：将3102维的原始观测数据重塑为 [num_envs, 66, 47]。这里的 self.in_channels 是 frame_stack (66)，self.num_proprio_obs 是 num_single_obs (47)。
# self.long_history 是一个1D CNN（卷积神经网络）。它对66帧的47维历史数据进行卷积操作。
# 第一层Conv1d后：[num_envs, 32, 14]，第二层Conv1d后：[num_envs, 16, 6],展平层 (nn.Flatten())=[num_envs, 16*6]
# 两层全连接层 (Fully Connected Layers)=[num_envs, 64]
compressed_long_history = self.long_history(observations.view(-1, self.in_channels, self.num_proprio_obs))
```

- 最终拼接形成 `actor_obs `(302维特征)：

```python
# actor_obs 的形状：[num_envs, 302], 302 = 235 + 3 + 64
actor_obs = torch.cat((short_history, es_vel, compressed_long_history),dim=-1)
```

#### 2.4 `ActorCriticDH` 网络处理过程

- `ActorCriticDH `实际上是一个策略-价值网络（`Actor-Critic Network`），它包含两个独立的但相互协作的部分：策略网络（`Actor`）和价值网络（`Critic`）。

- `self.actor` (策略网络)：

  这是一个多层感知机（MLP）

  输入维度 `mlp_input_dim_a = num_short_obs + lh_output_dim + 3`，即 `235 + 64 + 3 = 302`

  隐藏层维度由 `actor_hidden_dims` 控制（默认` [256, 256, 256]`）

  输出维度为 `num_actions = 12`

- `self.critic` (价值网络)：

  这也是一个多层感知机（MLP）

  输入维度 `mlp_input_dim_c = num_critic_obs`（即 `num_privileged_obs`，为219）。

  隐藏层维度由 `critic_hidden_dims` 控制（默认 [`256, 256, 256`]）。

  输出维度为 1（状态价值）。

- 特权观测（Privileged Observations）的概念

  - 仿真环境的优势：在仿真环境中，我们可以轻易地获取到非常丰富、精确且通常是“地面真值”的数据，包括那些在真实世界中难以直接测量或传感器噪音很大的信息（例如：精确的摩擦系数、实时的外部推力、机器人关节的真实加速度，甚至是关节的扭矩等）。

  - 训练指导：在训练阶段，这些“特权”信息会提供给价值网络（Critic）。Critic利用这些全面的信息，能够更准确地评估当前状态的价值，从而生成更高质量的训练信号（例如更准确的优势函数估计）来指导策略网络（Actor）的学习。

  - 部署时机：当模型训练完成后，进入实际机器人部署阶段时，策略网络（Actor）会独立运行。此时，它只能依赖于在实际机器人上可获取的标准观测（例如，关节编码器读数、IMU数据、命令输入等47维数据），而不再需要特权观测。

  - “教师-学生”的比喻：

    可以将Critic比作一个“老师”，在训练时，这个老师被允许看“答案手册”（特权观测），这样它就能更准确地给“学生”（策略网络Actor）的作业（状态）打分。而学生（Actor）在学习过程中只能看“教材”（标准观测），它并不知道“答案手册”的存在。但因为老师的评分更准确，学生也能学习得更好。在实际部署时，学生（Actor）独立运作，不再需要老师的答案手册。

- 特权观测（Privileged Observations）数据形成过程

  - 是在 x1_dh_stand_env.py 的 compute_observations 方法中构建的：

  ```python
  privileged_obs_buf = torch.cat((
      # 5维：步态相位 (sin/cos)、期望线速度 (vx, vy)、期望角速度 (yaw_rate)。 (与标准观测相同，但这里强调其作为已知的目标信息)
      self.command_input,  
      # 12维：关节位置与默认PD目标位置的偏差。 (可能与标准观测中的q重叠，但更强调相对偏差)
      (self.dof_pos - self.default_joint_pd_target) * self.obs_scales.dof_pos,  
      # 12维：实际关节速度。 (与标准观测中的dq相同)
      self.dof_vel * self.obs_scales.dof_vel, 
      # 12维：上一时刻的动作。 (与标准观测相同)
      self.actions,  
      # 12维：`self.dof_pos - self.ref_dof_pos`，即关节位置与参考DOF位置的偏差。(对于策略可能更难直接推断)
      diff,  
      # 3维：**真实的**机体线速度 (X, Y, Z)。(这通常是特权信息，因为原始观测中的可能经过滞后或滤波)
      self.base_lin_vel * self.obs_scales.lin_vel,  
      # 3维：**真实的**机体角速度 (X, Y, Z)。(同上)
      self.base_ang_vel * self.obs_scales.ang_vel, 
      # 3维：**真实的**机体欧拉角 (roll, pitch, yaw)。(同上)
      self.base_euler_xyz * self.obs_scales.quat,  
      # 2维：**随机施加在机器人基座上的X/Y方向推力**。 (典型的无法观测到的外部扰动)
      self.rand_push_force[:, :2],
      # 3维：**随机施加在机器人基座上的X/Y/Z方向扭矩**。 (典型的无法观测到的外部扰动)
      self.rand_push_torque,  
      # 1维：**环境的摩擦系数**。 (典型的无法观测到的环境参数)
      self.env_frictions,  
      # 1维：**机器人的本体质量**（经过缩放）， (典型的无法观测到的机器人参数)
      self.body_mass / 10.,  
      # 2维：步态相位的站立掩码（指示哪条腿处于站立状态）。
      stance_mask, 
      # 2维：脚部接触状态（例如，脚是否与地面接触，通常通过接触力阈值判断）。
      contact_mask, 
  ), dim=-1)
  ```

#### 2.5 `ActorCriticDH` 策略网络输出的12位动作给到仿真环境执行

- 策略网络输出 (12维目标关节位置)：
  - 策略网络 `ActorCriticDH` 输出的是12维的目标关节位置（角度）。

- 环境内部的PD控制计算（位置到力矩的转换）：

  - 当这些12维的目标关节位置被传递给仿真环境的 `LeggedRobot.step() `方法时，环境并不会直接将这些位置指令喂给`Isaac Gym`物理引擎。

  - 相反，环境内部会执行一个PD控制器（通过调用 `_compute_torques` 方法）。

  - 这个PD控制器会根据以下信息，为每个关节计算出所需的力矩：

    - 策略给出的目标关节位置 (即12维输入)。

    - 当前物理引擎中实际的关节位置 (`self.dof_pos`)。

    - 当前物理引擎中实际的关节速度 (`self.dof_vel`)。

    - 预先配置好的 stiffness (P增益) 和 damping (D增益)。

  - 这个计算的结果是12维的期望关节力矩。

- 仿真引擎应用力矩并推进仿真：
  - 最终，是这些计算出的12维期望关节力矩，通过 `self.gym.set_dof_actuation_force_tensor() `这个`Isaac Gym API`，被传递并施加到物理引擎中的各个关节上。
  - 然后，`self.gym.simulate() `方法根据这些施加的力矩，以及机器人模型、重力、接触等物理定律，在时间上推进仿真，更新所有机器人的状态（包括新的关节位置、速度、基座姿态等）。

#### 2.6 奖励计算/done判断

```python
 # 这个过程的核心逻辑在 `humanoid/envs/base/legged_robot.py` 文件的 `LeggedRobot.step` 方法中（`X1DHStandEnv.step` 继承并调用了它）
  obs, rewards, dones, infos = self.env.step(actions)
```

- `self.env.step(actions)`这个过程的核心逻辑在 `humanoid/envs/base/legged_robot.py` 文件的 `LeggedRobot.step` 方法中（`X1DHStandEnv.step` 继承并调用了它）。

- `LeggedRobot.step(actions)` 函数执行过程：**输入：** `actions`，一个形状为 `[num_envs, 12]` 的PyTorch张量，代表 `num_envs` 个并行环境中每个机器人的12个关节的**目标位置（角度）**。

- 1. **动作预处理 (`actions` 到 `self.actions`)**

  - `clip_actions = self.cfg.normalization.clip_actions`

  - `self.actions = torch.clip(actions, -clip_actions, clip_actions).to(self.device)`

  - 策略网络输出的 `actions` 会首先被裁剪（`clip`）到预设的范围内，以确保动作合理性，然后存储在 `self.actions` 变量中。

- 2.**物理仿真步进循环 (`for _ in range(self.cfg.control.decimation):`)**

  - `self.cfg.control.decimation` 是一个整数（例如10）。这表示在策略的每个控制周期内，物理仿真引擎会执行 `decimation` 次小的物理仿真步。这允许策略以较低的频率输出动作，而物理仿真以较高的频率运行，从而提高仿真的稳定性。

  - **在每个物理子步中：**

    a.  **计算力矩**：

    - `self.torques = self._compute_torques(self.actions).view(self.torques.shape)`
    - `_compute_torques` 方法接收步骤1中处理过的 `self.actions` (目标关节位置)。
    - 它根据配置中的PD参数（`stiffness` 和 `damping`）以及当前Isaac Gym中读取的**实际关节位置** (`self.dof_pos`) 和**实际关节速度** (`self.dof_vel`)，**计算出每个关节应该施加的期望力矩**。
    - 计算结果存储在 `self.torques` 中。

    b.  **施加力矩到物理引擎**：

    - `self.gym.set_dof_actuation_force_tensor(self.sim, gymtorch.unwrap_tensor(self.torques))`
    - 这行代码将上一步计算出的12维期望力矩，传递给Isaac Gym物理引擎。这是**动作真正“作用”于仿真**的物理层。

    c.  **物理仿真一步**：

    - `self.gym.simulate(self.sim)`
    - Isaac Gym引擎根据施加的力矩、机器人模型、环境配置等，执行一个物理仿真时间步，更新所有机器人的关节状态、基座状态、接触力等。

    d.  **刷新状态数据**：

    - `self.gym.refresh_dof_state_tensor(self.sim)`：刷新关节的位置和速度数据。
    - `self.gym.refresh_actor_root_state_tensor(self.sim)`：刷新机器人基座的位置、姿态、线速度、角速度等数据。
    - `self.gym.refresh_rigid_body_state_tensor(self.sim)`：刷新所有刚体的状态数据。
    - `self.gym.refresh_net_contact_force_tensor(self.sim)`：刷新接触力数据。
    - 这些刷新操作确保了Python端能够访问到Isaac Gym中最新的物理状态。

    e.  **更新滞后缓冲区（如果启用）**：

    - `self.dof_lag_buffer`, `self.imu_lag_buffer` 等会在这里更新，存储最新的关节位置、速度、IMU等历史数据。

- 3.**物理仿真后处理 (`self.post_physics_step()`)**

  - 在 `decimation` 循环结束后（即一个策略控制周期内所有物理子步都已完成），`LeggedRobot.step` 会调用 `self.post_physics_step()`。

  * **在 `post_physics_step()` 内部：**
    a.  **再次刷新状态**：确保所有最新的物理状态数据都已刷新到Python端。
    b.  **检查终止条件**：`self.check_termination()` 会根据机器人的状态（如基座倾斜角度是否过大、是否发生碰撞等）来判断当前回合是否应该结束 (`self.reset_buf`)。

    - 在强化学习环境中，Done (或 terminated, reset) 信号表示当前回合（Episode）已经结束，无论是因为任务成功、失败，还是达到了最大步数限制。当 Done 为 True 时，环境通常会被重置到初始状态，开始一个新的回合。
    - 将终止条件（碰撞、超时、滚转角过大、俯仰角过大）通过逻辑或（|=）操作合并到最终的 self.reset_buf 中。只要其中任何一个条件满足，对应的环境在 self.reset_buf 中的值就会被设置为 True (或1)。

    c.  **计算奖励**：`self.compute_reward()` 方法被调用。

    - **这里是奖励实际计算发生的地方。**
    - 它会访问**当前时刻 Isaac Gym 中更新的机器人所有物理状态数据**（如关节位置、速度、机体速度、接触力、力矩等），以及环境内部维护的指令、历史动作等信息。
    - 根据配置的奖励函数（例如，跟踪期望速度的奖励、惩罚力矩的奖励、惩罚碰撞的奖励等），计算出每个并行环境的即时奖励，并存储在 `self.rew_buf` 中。
    - `self.compute_reward()` 方法会遍历在 `x1_dh_stand_config.py `中配置并激活的所有奖励项（例如 `_reward_tracking_lin_vel, _reward_torques, _reward_base_height `等）

    d.  **重置环境（如果需要）**：`self.reset_idx(env_ids)` 会根据 `self.reset_buf` 标志重置那些需要重新开始的回合。
    e.  **计算观测**：`self.compute_observations()` 方法被调用。
    
    - 它会根据当前 Isaac Gym 中更新的机器人状态数据，**生成并更新 `self.obs_buf` （标准观测，形状 `[num_envs, 3102]`）和 `self.privileged_obs_buf` （特权观测，形状 `[num_envs, 219]`）**。这些观测包含了最新的状态和历史信息。
  
- **返回值**最后，`LeggedRobot.step` 函数将所有计算和更新后的结果返回：

  *   `self.obs_buf` (标准观测)

  *   `self.privileged_obs_buf` (特权观测)

  *   `self.rew_buf` (计算后的奖励)

  *   `self.reset_buf` (回合终止标志)

  *   `self.extras` (额外信息，如日志统计)

#### 2.7  `RolloutStorage`

`RolloutStorage` 的目的是收集训练所需的完整经验数据。它通常存储以下关键信息，这些信息来自于 `step` 函数的输入和输出：`obs, rewards, dones, infos = self.env.step(actions)`

- **`observations` (当前的观测)**:
  *   这就是 `step` 函数返回的 `obs`（或者在代码中对应 `self.obs_buf`）。

  *   它的形状是 `[num_envs, 3102]`。

  *   用于训练Actor和Critic，是策略在执行动作前看到的状态。

- **`actions` (执行的动作)**:

  *   这是传递给 `step` 函数的 `actions` 参数。

  *   它的形状是 `[num_envs, 12]`。

  *   用于记录策略在当前状态下做了什么。

- **`rewards` (获得的奖励)**:

  *   这就是 `step` 函数返回的 `rewards`（对应 `self.rew_buf`）。

  *   它的形状是 `[num_envs]`。

  *   用于评估动作的好坏，是计算优势函数和价值目标的直接依据。

- **`dones` (终止标志)**:

  *   这就是 `step` 函数返回的 `dones`（对应 `self.reset_buf`）。

  *   它的形状是 `[num_envs]`。

  *   用于判断一个回合是否结束，从而在计算累积奖励时正确截断。

- **`value_preds` (价值网络的预测)**:

  *   这不是 `step` 函数的直接返回值。它是在 `step` 函数**之前**，PPO算法调用 `ActorCriticDH` 策略网络的 `evaluate` 方法 (`self.critic(privileged_observations)`)，根据当前观测 (`obs` 或 `privileged_obs`) 得到的**状态价值估计**。

  *   它的形状是 `[num_envs, 1]`。

  *   用于计算优势函数（GAE）和价值损失。

- **`action_log_probs` (动作的对数概率)**:

  *   也不是 `step` 函数的直接返回值。它是在 `step` 函数**之前**，PPO算法调用 `ActorCriticDH` 策略网络的 `get_actions_log_prob` 方法，计算当前策略对所执行 `actions` 的**对数概率**。

  *   它的形状是 `[num_envs]`。

  *   用于计算PPO的策略损失（重要性采样比率）。

- **`infos` (额外信息)**:

  *   这就是 `step` 函数返回的 `infos`（对应 `self.extras`）。

  *   它通常是一个字典，包含回合统计信息（如总奖励、回合长度等），以及其他辅助调试或日志记录的信息。这些信息可能不直接用于策略更新，但对于训练过程的监控和分析非常有用。

#### 2.8 PPO算法更新DHPPO

- `PPO` 算法在 `DHPPO` 中更新策略的主要过程确实是围绕 `RolloutStorage`中收集的经验数据进行的。`RolloutStorage` 负责收集环境交互的轨迹片段，并为 `PPO` 更新准备数据，而 `DHPPO` 类的 `update` 方法则利用这些数据来优化 `ActorCriticDH` 网络。

- `ActorCriticDH` 是 `PPO` 算法的工具或实现载体。`PPO` 算法使用 `ActorCriticDH` 来：

  - 生成动作（通过 `Actor`）：`PPO` 需要一个策略来与环境互动以收集经验。`ActorCriticDH` 中的 `Actor` 部分就是这个策略。

  - 评估状态价值（通过 `Critic`）：`PPO` 需要状态的价值估计来计算优势函数和目标回报，从而评估动作的好坏。`ActorCriticDH `中的 `Critic` 部分提供了这个价值估计。

  - 计算损失和更新参数：`PPO` 算法（具体在 `DHPPO` 类中实现）会根据 `ActorCriticDH` 的输出（动作对数概率、价值估计）和 `RolloutStorage` 中的经验数据来计算策略损失、价值损失和熵损失，然后使用这些损失来更新 `ActorCriticDH` 模型的神经网络参数。

- `DHPPO` 类是将 `PPO` 算法与 `ActorCriticDH` 模型结合起来进行训练的包装器。

- `PPO`怎么指导`ActorCriticDH`更新参数

  - `ActorCriticDH` 输出预测：

    - `PPO` 算法（在 update 方法内部）会使用从 `RolloutStorage` 获取的 `obs_batch` 和 `critic_obs_batch` 作为输入，让当前的 `ActorCriticDH`` 模型进行前向传播。

    - `ActorCriticDH` 会输出：

      `actions_log_prob_batch` (新策略对动作的对数概率)

      `value_batch` (新 Critic 对状态的价值估计)

      `entropy_batch` (策略的熵)

      `est_lin_vel` (状态估计器预测的线性速度)

  - `PPO` 计算损失：

    - `PPO` 算法会利用这些`ActorCriticDH` 的输出，结合 `RolloutStorage` 中提供的旧策略信息 `(old_actions_log_prob_batch, old_mu_batch, old_sigma_batch)` 和目标值` (advantages_batch, returns_batch, target_values_batch, ref_lin_vel) `来计算各种损失：

      替代损失 (`Surrogate Loss`)：衡量新策略和旧策略的差异，并鼓励高优势动作。

      价值损失 (`Value Loss`)：衡量 Critic 估计的价值与实际回报的差距。

      熵损失 (`Entropy Loss`)：鼓励策略探索（可选）。

      状态估计器损失 (State Estimator Loss)：衡量估计速度与真实速度的差距。

    - 所有这些损失项会加权求和，得到一个总损失 (loss)。

  - 梯度反向传播和参数更新：

    - 这个 `total_loss` 就是 PPO 算法的核心“结果”之一。它是一个标量值，代表了当前 ActorCriticDH 模型表现的“好坏”。

    - PPO 算法接下来会执行 `loss.backward()`，这会计算 total_loss 相对于 ActorCriticDH 模型中所有可训练参数的梯度。这些梯度告诉我们每个参数应该如何调整，才能使 total_loss 减小（即让模型表现更好）。

    - 最后，PPO 算法会调用优化器 (`self.optimizer.step()`)，利用这些梯度来更新 ActorCriticDH 模型的所有权重和偏置。

#### 2.9 闭环

1.PPO 参数更新完成 (对应图中的 M -> I 箭头)：

- 在 `DHPPO.update() `方法中，`PPO` 算法已经通过计算损失并反向传播梯度，成功地调整了 `ActorCriticDH` 网络的所有内部参数（包括 `Actor、Critic、state_estimator` 和 `long_history CNN` 部分的权重和偏置）。

- 此时，`ActorCriticDH` 模型就从“旧策略”变成了“新策略”，它包含了通过学习得到的、更优化的行为模式和价值评估能力。

2.新的策略推理与环境交互周期开始 (对应图中的 I -> J 箭头，以及 RL 到 D 的连接)：

- 在强化学习主控循环的下一个迭代中，机器人将准备与仿真环境进行新的交互。

- `DHPPO.act()`方法会被调用，此时它会使用刚刚更新过的 `ActorCriticDH` 模型来进行策略推理。

- 观测输入：仿真器（`Isaac Gym`）会输出机器人当前的原始 47 维观测。环境会处理这些观测（例如，将其与其他历史帧堆叠成 3102 维），然后传递给 `ActorCriticDH`。

- 特征提取与动作生成：`ActorCriticDH` 内部的 `state_estimator` 和 `long_history CNN` 会根据这些 3102 维的输入，提取并拼接出 302 维的 Actor 网络输入。Actor 网络（现在是更新后的更优策略）会接收这 302 维输入，并生成 12 维的目标关节位置作为动作。

- 价值评估与概率记录：同时，Critic 网络会根据特权观测评估当前状态的价值，并记录下新策略生成这些动作的对数概率 (`actions_log_prob`)。

3.仿真推进与动作作用 (对应图中的 J 节点)：

- 生成的 12 维动作（目标关节位置）被发送给仿真环境的 `step(actions) `方法。

- `Isaac Gym` 物理引擎会根据这些动作，结合机器人的物理模型和环境动力学，推进仿真。这意味着机器人关节会移动，基座会产生新的速度和姿态，环境状态也会相应更新。

4.读取新状态、计算奖励和判断终止 (对应图中的 E 和 K 节点)：

- 仿真器在执行动作后，会输出机器人新的状态。环境会从这些状态中读取新的关节/传感器数据，并再次生成 47 维的原始观测 (`obs_buf`)。
- 同时，环境会根据新的机器人状态和行为，计算即时奖励，并判断当前回合是否终止 (done)。

5.经验存储 (对应图中的 K -> L 箭头)：

- 新生成的观测、动作、奖励、终止信号，以及由当前新策略产生的价值估计和动作对数概率等信息，会被收集起来并存储到 `RolloutStorage` 中。这些数据构成了一个新的经验轨迹片段。


- 积累经验与准备下一次更新：

  - 上述步骤（2到5）会重复进行，直到 RolloutStorage 中积累了足够数量的经验数据（达到 num_transitions_per_env * num_envs 的长度）。
  - 策略 (Policy)：根据当前环境的观测（例如 47 维 obs_buf），通过 ActorCriticDH 模型推理，输出一个动作（12 维目标关节位置）。
  - 仿真步 (`Simulation Step`)：仿真环境（`Isaac Gym`）接收这个动作，将其应用到机器人模型上，推进物理仿真一个时间步。
    - 每个仿真步中都会执行多个物理仿真小步 (`Physics Sub-steps`) ,它们使用的动作输入是固定不变的，就是当前策略在这一轮 RL 步中计算出来的那个动作。
    - 目的： 这是为了让物理引擎以高频率运行，确保物理仿真的精度和稳定性，同时又不需要策略以同样的超高频率进行决策。
  - 输出 (Output)：仿真器完成这一步后，会输出机器人新的状态，环境从这个新状态中提取并生成新的 47 维观测，同时计算出奖励和判断是否回合结束。
  - 再进行策略 (Then Policy again)：这个新生成的 47 维观测，会作为下一次策略推理的输入，策略再次根据这个新的观测来计算下一个动作。
  - 之后再仿真步 (Then Simulation Step again)：新的动作再次被应用到仿真环境，推进下一个仿真步。
  - 这个循环会一直持续，直到达到预设的 num_transitions_per_env 步数，或者回合结束（done 为 True）。收集到的这些经验数据最终会用于 PPO 算法的策略更新。


  - 在收集到足够经验后，RolloutStorage 会计算这些经验的优势函数 (advantages) 和回报 (returns)。


- 回到 PPO 参数更新 (对应图中的 L -> M 箭头)：

  - 一旦 RolloutStorage 准备好一个完整的数据批次，强化学习主控循环就会再次调用 DHPPO.update() 方法。


  - 此时，PPO 算法会利用 RolloutStorage 中最新收集的这些经验数据（这些数据是由“新策略”探索得到的），来再次计算损失，并执行反向传播，进一步优化 ActorCriticDH 模型的参数。

#### 2.10 Agibot_X1_train 训练结果

在RTX 3090训练机上进行20000 Iterations训练，结果如下：

![image-20250804172323824](第三篇 强化学习PPO.assets/image-20250804172323824.png)

![agibot-x1-1-ezgif.com-video-to-gif-converter](第三篇 强化学习PPO.assets/agibot-x1-1-ezgif.com-video-to-gif-converter.gif)

### 3 Agibot_x1_Infer数据流

Agibot_x1并没有上层的感知规划等，是基于手柄进行操作，其数据流如下：

- **手柄输入 → RL控制 → 关节命令 → DCU驱动 → 电机动作**

- **DCU驱动 → 关节状态/IMU数据 → RL控制/手柄显示/仿真可视化**

基于智元自研中间价AimRT，其整体运行流程（下图来自智元官网）：

![data_pipe](第三篇 强化学习PPO.assets/data_pipe.png)

- **aimrt_main启动后流程**

  - **读取配置文件**，确定要加载哪些模块、每个模块的参数、线程分配、通信通道等。

  - **动态加载插件/模块**，如libpkg1.so，里面注册了`JoyStickModule、ControlModule、DcuDriverModule`等。


- **模块实例化与线程分配**

  - **JoyStickModule**（手柄输入模块）：负责采集手柄数据，分配到`joy_stick_pub_thread`线程。

  - **ControlModule**（RL控制模块）：负责状态估计、强化学习推理、动作计算，分配到`rl_control_pub_thread`线程。

  - **DcuDriverModule**（底层驱动模块）：负责关节/电机/IMU等底层硬件的驱动和数据采集，分配到`dcu_driver_thread`线程（线程名可在配置中自定义）。


- **通信通道初始化**

  - 根据配置，初始化local（高效线程/进程间）和ros2（分布式/仿真）通道。

  - 每个模块通过统一的`Publisher/Subscriber`接口发布和订阅消息。


- **模块间通信关系**

  - **JoyStickModule**发布手柄命令（如`/joy_vel、/cmd`），**ControlModule**订阅这些消息，作为控制输入。

  - **ControlModule**推理后发布关节命令（`/joint_cmd`），**DcuDriverModule**订阅并下发到硬件。

  - **DcuDriverModule**采集到的关节状态、IMU数据（`/joint_states、/imu/data`）会发布出来，**ControlModule**和**JoyStickModule**都可以订阅，用于状态估计和显示。

  - **ControlModule**也可能发布关节状态（如仿真时），供其他模块使用。


-  **主循环与协作**

   - 每个模块在自己的线程中运行主循环，处理消息、执行逻辑、与其他模块协作。

   - 所有模块通过消息通道解耦协作，互不干扰，保证高效并发和实时性。

**AimRT和ROS2的中间件选择**

- 灵犀的“科研/工程分离”理念：

  - 底层工程部分（如DCU驱动、电机控制、腿部RL推理等）用AimRT实现，追求极致实时性和硬件适配。
  - 上层科研/算法部分（如感知、规划、决策、仿真、可视化等）可以用ROS2等通用生态，追求灵活性、易用性和快速迭代。

- 如果要开发感知、规划、控制、双臂模仿学习等模块，有两种典型做法：

  方案一：只用AimRT（不推荐，基本上也不会这样做，除非你有极端的定制需求和强大的开发团队）

  - 你可以全部用AimRT开发，把感知、规划、控制、双臂等都写成AimRT模块，注册到系统里。

  - 这样做的缺点是：开发效率低、生态支持弱、调试和仿真不方便，每个新功能都要写C++模块、编译、注册、配置。

  方案二：AimRT + ROS2混合架构（推荐）

  - 底层驱动和高实时性控制用AimRT，保证性能和硬件适配。

  - 上层感知、规划、决策、仿真、可视化、AI算法等用ROS2开发，利用ROS2丰富的工具链和社区资源。

  - AimRT通过ROS2插件/通道与ROS2生态对接（如topic、service），实现数据互通。

  - 你可以在ROS2下开发和调试感知、规划、双臂模仿学习等模块，无需关心底层硬件细节。

- 实际开发流程是

  - 底层：AimRT负责腿部控制、关节驱动、底层数据采集，暴露ROS2接口（如/joint_states、/imu/data、/joint_cmd等）。

  - 上层：你在ROS2下开发感知（如视觉、激光）、规划（如路径、动作）、控制（如双臂模仿学习）等节点，直接订阅/发布相关topic。

  - 仿真/可视化：用Gazebo、Rviz等ROS2工具进行仿真和可视化，和AimRT底层数据实时交互。

很多高端机器人（如灵犀X1、Unitree、Agility等）都采用“底层自研+上层ROS2”混合架构，在同一硬件平台上并行运行，实际效果良好。