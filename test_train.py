"""
冒烟测试脚本：用一个极简的“假环境”验证 rsl_rl 6.1.0 的安装和训练流程是否跑通。

先跑这个再跑真正的 train_car.py，可以快速定位是“环境接口写错了”还是“环境本身有问题”。
直接运行：  python test_train.py
"""

import torch
from tensordict import TensorDict
from rsl_rl.runners import OnPolicyRunner

# 1. 一个极简的 CPU 假环境（模拟 16 个并行小车）
class DummyEnv:
    def __init__(self, num_envs=16, device="cpu"):
        self.num_envs = num_envs
        self.num_obs = 4
        self.num_actions = 2
        self.device = device
        self.cfg = {}  # rsl_rl 6.1.0 初始化日志必须的字段
        self.max_episode_length = 50
        self.episode_length_buf = torch.zeros(num_envs, dtype=torch.long, device=device)
        self.obs_buf = torch.zeros((num_envs, self.num_obs), device=device)

    def get_observations(self):
        return TensorDict({"policy": self.obs_buf}, batch_size=[self.num_envs])

    def reset(self):
        self.obs_buf.zero_()
        self.episode_length_buf.zero_()
        return self.get_observations(), {}

    def step(self, actions):
        self.episode_length_buf += 1
        # 假奖励：动作越接近 0 分越高
        rew = -torch.sum(torch.square(actions), dim=-1)
        dones = self.episode_length_buf >= self.max_episode_length
        self.episode_length_buf[dones] = 0
        self.obs_buf = torch.randn((self.num_envs, self.num_obs), device=self.device)
        return self.get_observations(), rew, dones, {"time_outs": dones}

# 2. rsl_rl 6.1.0 新版训练配置
train_cfg = {
    "seed": 1,
    "obs_groups": {"policy": ["policy"], "critic": ["policy"]},
    "num_steps_per_env": 16,
    "save_interval": 5,
    "experiment_name": "dummy_test",
    "actor": {
        "class_name": "MLPModel",
        "hidden_dims": [32, 32],
        "activation": "elu",
        "distribution_cfg": {
            "class_name": "GaussianDistribution",
            "init_std": 1.0,
        },
    },
    "critic": {
        "class_name": "MLPModel",
        "hidden_dims": [32, 32],
        "activation": "elu",
    },
    "algorithm": {
        "class_name": "PPO",
        "value_loss_coef": 1.0,
        "use_clipped_value_loss": True,
        "clip_param": 0.2,
        "entropy_coef": 0.01,
        "num_learning_epochs": 2,
        "num_mini_batches": 2,
        "learning_rate": 1e-3,
        "schedule": "adaptive",
        "gamma": 0.99,
        "lam": 0.95,
        "desired_kl": 0.01,
        "max_grad_norm": 1.0,
    },
}

if __name__ == "__main__":
    env = DummyEnv(num_envs=16, device="cpu")
    runner = OnPolicyRunner(env, train_cfg, log_dir="logs/dummy_test", device="cpu")
    runner.learn(num_learning_iterations=10)
    print("\n训练完成！权重文件已保存到 logs/dummy_test/ 目录下。")
