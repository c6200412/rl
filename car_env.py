"""
MuJoCo 小车导航强化学习环境（基于 rsl_rl 6.1.0 接口）。

这个小车任务的目标是：从起点出发，绕过障碍物，开到目标点。
传统做法是用人工势场法（APF）做路径规划，这里改成用 PPO 强化学习直接学出一个控制策略。

观测空间（6 维）：
    [目标相对 x, 目标相对 y, cos(yaw), sin(yaw), 障碍物相对 x, 障碍物相对 y]
动作空间（2 维）：
    [前进控制, 转向控制]

注意：本环境不是标准 Gym 环境，而是直接实现了 rsl_rl 6.1.0 需要的接口，
即 get_observations() 必须返回 TensorDict，step() 返回 (obs, reward, done, info)。
"""

import math
import numpy as np
import torch
import mujoco
from tensordict import TensorDict


class CarMuJoCoEnv:
    """一个并行（向量化）的小车导航环境，每个 env 对应一份独立的 MuJoCo 物理数据。

    rsl_rl 会以“向量化”方式与它交互：一次 step 传入 num_envs 个动作，
    环境并行仿真 num_envs 个小车，返回 num_envs 个观测/奖励/结束标志。
    """

    def __init__(self, xml_path="car.xml", num_envs=8, device="cpu"):
        # ===== 1. rsl_rl 6.1.0 必须的属性 =====
        self.num_envs = num_envs
        self.device = device
        self.cfg = {}                  # 必须有，用于日志记录
        self.num_obs = 6               # [目标相对x, 目标相对y, cos(yaw), sin(yaw), 障碍相对x, 障碍相对y]
        self.num_actions = 2           # [前进控制, 转向控制]
        self.max_episode_length = 150  # 最多走 150 步就超时重置

        # ===== 2. 加载 MuJoCo 模型（每个并行环境一份独立的 data） =====
        self.model = mujoco.MjModel.from_xml_path(xml_path)
        self.datas = [mujoco.MjData(self.model) for _ in range(num_envs)]

        # ===== 3. 任务坐标（请改成你 car.xml 里的真实位置） =====
        self.goal_pos = np.array([2.0, 0.0])
        self.obs_pos = np.array([1.0, 0.0])

        # ===== 4. 缓冲区 =====
        self.episode_length_buf = torch.zeros(num_envs, dtype=torch.long, device=device)
        self.obs_buf = torch.zeros((num_envs, self.num_obs), device=device)
        self.reset()

    def _get_yaw(self, q):
        """四元数 [w, x, y, z] 转偏航角 yaw"""
        w, x, y, z = q
        return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))

    def _compute_obs_for_env(self, i):
        """读取第 i 个小车当前“看到什么”"""
        d = self.datas[i]
        pos = d.qpos[:2]                   # 小车当前 (x, y)
        yaw = self._get_yaw(d.qpos[3:7])   # 小车当前朝向角
        rel_goal = self.goal_pos - pos     # 目标相对小车的 (dx, dy)
        rel_obs = self.obs_pos - pos       # 障碍物相对小车的 (dx, dy)
        return [rel_goal[0], rel_goal[1], math.cos(yaw), math.sin(yaw), rel_obs[0], rel_obs[1]]

    def get_observations(self):
        """rsl_rl 6.1.0 固定格式：必须返回 TensorDict"""
        return TensorDict({"policy": self.obs_buf}, batch_size=[self.num_envs])

    def _reset_idx(self, i):
        """把第 i 个小车瞬移回起点"""
        d = self.datas[i]
        mujoco.mj_resetData(self.model, d)
        d.qpos[0] = np.random.uniform(-0.2, 0.2)  # x 轻微随机化
        d.qpos[1] = np.random.uniform(-0.4, 0.4)  # y 轻微随机化
        d.qpos[2] = 0.08                          # z 高度（按你 car.xml 里的高度改）
        mujoco.mj_forward(self.model, d)
        self.episode_length_buf[i] = 0

    def reset(self):
        for i in range(self.num_envs):
            self._reset_idx(i)
            self.obs_buf[i] = torch.tensor(self._compute_obs_for_env(i), dtype=torch.float32, device=self.device)
        return self.get_observations(), {}

    def step(self, actions):
        acts = actions.detach().cpu().numpy()
        rew_list, done_list, timeout_list = [], [], []

        for i in range(self.num_envs):
            d = self.datas[i]

            # 1. 把神经网络输出的动作写入执行器（d.ctrl）
            fwd = float(np.clip(acts[i, 0], -0.2, 0.8))
            turn = float(np.clip(acts[i, 1], -1.0, 1.0))
            d.ctrl[0] = fwd
            d.ctrl[1] = turn

            # 2. 步进物理引擎（每做一次决策，物理仿真走 3 小步）
            for _ in range(3):
                mujoco.mj_step(self.model, d)

            self.episode_length_buf[i] += 1
            pos = d.qpos[:2]
            dist_goal = np.linalg.norm(self.goal_pos - pos)
            dist_obs = np.linalg.norm(self.obs_pos - pos)

            # 3. 奖励函数（代替原来的 APF 规划公式）
            #    - 距离目标越近越好：每米给 -1 分，鼓励小车尽快靠近目标
            #    - 动作越小越好：惩罚过大的控制量，让动作更平滑（正则项）
            rew = -1.0 * dist_goal - 0.02 * np.sum(np.square(acts[i]))
            crashed = dist_obs < 0.35    # 距障碍物 < 0.35m 视为撞上
            reached = dist_goal < 0.25   # 距目标 < 0.25m 视为到达
            timeout = int(self.episode_length_buf[i].item()) >= self.max_episode_length

            if crashed:
                rew -= 10.0   # 撞柱子重罚（比走 10 米的损失还大）
            if reached:
                rew += 20.0   # 到达目标大奖（稀疏奖励，引导学会到达）

            # 4. 撞了/到了/超时就重置
            done = crashed or reached or timeout
            if done:
                self._reset_idx(i)

            self.obs_buf[i] = torch.tensor(self._compute_obs_for_env(i), dtype=torch.float32, device=self.device)
            rew_list.append(rew)
            done_list.append(done)
            timeout_list.append(timeout and not (crashed or reached))

        rew_t = torch.tensor(rew_list, dtype=torch.float32, device=self.device)
        done_t = torch.tensor(done_list, dtype=torch.bool, device=self.device)
        timeout_t = torch.tensor(timeout_list, dtype=torch.bool, device=self.device)
        return self.get_observations(), rew_t, done_t, {"time_outs": timeout_t}