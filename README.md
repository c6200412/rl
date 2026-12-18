# MuJoCo 小车导航（强化学习 / PPO）

用强化学习（PPO）训练一个 MuJoCo 小车，让它从起点绕开障碍物、开到目标点。

传统做法是用人工势场法（APF）做路径规划，这里改成让神经网络（MLP + PPO）直接学出一个控制策略，输入 6 维观测、输出 2 维控制量（前进 / 转向）。

## 文件说明

| 文件 | 作用 |
|------|------|
| `car.xml` | MuJoCo 模型：小车（底盘 + 左右轮差速驱动）+ 2 个圆柱障碍物 |
| `car_env.py` | 自定义环境 `CarMuJoCoEnv`，实现 rsl_rl 6.1.0 所需接口 |
| `train_car.py` | PPO 训练脚本（含训练配置），产物保存到 `logs/mujoco_car/` |
| `play_car.py` | 加载训练好的权重，在 MuJoCo 可视化窗口里看小车跑 |
| `test_train.py` | 冒烟测试：用假环境验证 rsl_rl 安装/接口是否正常 |

## 环境

- 观测（6 维）：`[目标相对 x, 目标相对 y, cos(yaw), sin(yaw), 障碍物相对 x, 障碍物相对 y]`
- 动作（2 维）：`[前进, 转向]`
- 奖励：`-距离目标 - 0.02·‖动作‖²`，撞障碍 `-10`，到达目标 `+20`

## 依赖

| 包 | 版本（开发环境） |
|----|------------------|
| Python | 3.9+ |
| [rsl-rl-lib](https://github.com/leggedrobotics/rsl_rl) | 6.1.0 |
| mujoco | 4.2.0 |
| torch | 2.16.0 |
| tensordict | 0.15.7 |
| numpy | 2.5.5 |

安装 rsl_rl：

```bash
git clone https://github.com/leggedrobotics/rsl_rl.git
cd rsl_rl && pip install -e .
```

## 使用

```bash
# 1.（可选）先跑冒烟测试，确认 rsl_rl 环境正常
python test_train.py

# 2. 训练小车导航策略（训练 50 轮，产物在 logs/mujoco_car/）
python train_car.py

# 3. 看训练结果（需先训练出模型；如文件名不同请改 play_car.py 里的编号）
python play_car.py
```

## 注意事项

- 训练权重（`logs/` 下的 `*.pt`）和 TensorBoard 日志已加入 `.gitignore`，不会提交到仓库；clone 后需先运行 `train_car.py` 生成。
- 环境里的 `goal_pos` / `obs_pos` 是写死在 `car_env.py` 中的（默认 `[2, 0]` 和 `[1, 0]`），与 `car.xml` 里的障碍物位置对应，改动时要保持同步。
- `car_env.py` 里每次决策会步进 3 小步物理仿真（`for _ in range(3)`），可据此调整控制频率。
