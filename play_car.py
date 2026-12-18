"""
演示脚本：加载训练好的策略，在 MuJoCo 可视化窗口里看小车跑。

直接运行：  python play_car.py
前提：先跑过 train_car.py 生成模型，并把下面的 model_49.pt 改成实际存在的最大编号。
"""

import time
import torch
import mujoco.viewer
from rsl_rl.runners import OnPolicyRunner
from car_env import CarMuJoCoEnv
from train_car import train_cfg

if __name__ == "__main__":
    env = CarMuJoCoEnv(xml_path="car.xml", num_envs=1, device="cpu")
    runner = OnPolicyRunner(env, train_cfg, log_dir="logs/mujoco_car", device="cpu")
    runner.load("logs/mujoco_car/model_49.pt")  # 如果文件名不同，改成实际的最大编号
    policy = runner.get_inference_policy(device="cpu")

    obs = env.get_observations()
    with mujoco.viewer.launch_passive(env.model, env.datas[0]) as viewer:
        while viewer.is_running():
            with torch.no_grad():
                actions = policy(obs)
            obs, _, _, _ = env.step(actions)
            viewer.sync()
            time.sleep(0.02)
