"""
训练脚本：用 PPO 训练小车导航策略。

直接运行：  python train_car.py
训练产物会保存到 logs/mujoco_car/ 目录（模型权重 + TensorBoard 日志）。

train_cfg 是 rsl_rl 6.1.0 的“字典式”配置（不再是旧版的类实例），
其中 obs_groups 指定了策略网络/价值网络各读取观测里的哪些字段。
"""

from rsl_rl.runners import OnPolicyRunner
from car_env import CarMuJoCoEnv

train_cfg = {
    "seed": 1,
    "obs_groups": {"policy": ["policy"], "critic": ["policy"]},
    "num_steps_per_env": 32,
    "save_interval": 25,
    "experiment_name": "mujoco_car",
    "actor": {
        "class_name": "MLPModel",
        "hidden_dims": [64, 64],
        "activation": "elu",
        "distribution_cfg": {
            "class_name": "GaussianDistribution",
            "init_std": 0.8,
        },
    },
    "critic": {
        "class_name": "MLPModel",
        "hidden_dims": [64, 64],
        "activation": "elu",
    },
    "algorithm": {
        "class_name": "PPO",
        "value_loss_coef": 1.0,
        "use_clipped_value_loss": True,
        "clip_param": 0.2,
        "entropy_coef": 0.01,
        "num_learning_epochs": 4,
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
    env = CarMuJoCoEnv(xml_path="car.xml", num_envs=8, device="cpu")
    runner = OnPolicyRunner(env, train_cfg, log_dir="logs/mujoco_car", device="cpu")
    runner.learn(num_learning_iterations=50)
    print("\n训练完成！权重文件已保存到 logs/mujoco_car/")
