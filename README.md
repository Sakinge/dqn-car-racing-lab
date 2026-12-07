# DQN 赛车（CarRacing-v2）实验记录

> 在**汪子健老师**指导下，复现并跑通 DQN / DDQN 玩 CarRacing-v2 的实验过程记录。
>
> 本仓库**只放我自己产出的部分**：环境搭建与排错记录、两处兼容性修复、我训练出的权重与训练日志、我自己写的播放脚本。
> 算法主体（`DQN_model.py` / `train.py` / `evaluation.py`）与说明文档来自上游，**未收录在此**。

![训练奖励曲线](docs/screenshots/reward-curve.png)

---

## 实验背景

| 项 | 内容 |
|---|---|
| 任务 | OpenAI Gymnasium `CarRacing-v2`，离散动作空间，用 DQN / DDQN 学会开车 |
| 输入 | 4 帧灰度图（84×84）堆叠，跳帧 4 |
| 指导老师 | **汪子健**（Gitee [@wzjahucm](https://gitee.com/wzjahucm)） |
| 上游仓库 | [gitee.com/wzjahucm/dqn_car_racing](https://gitee.com/wzjahucm/dqn_car_racing) |
| 更上游 | [github.com/wiitt/DQN-Car-Racing](https://github.com/wiitt/DQN-Car-Racing)（DQN / DDQN / Gymnasium） |

## 我做了什么 / 没做什么

| | 内容 |
|---|---|
| ✅ **环境搭建** | conda + Python 3.9 + PyTorch 2.1（CPU）+ `gymnasium[Box2D]`，独立跑通训练与播放 |
| ✅ **兼容性修复** | 修了两处会导致训练起不来的问题（见下节，附 patch） |
| ✅ **模型训练** | 自己训练出 100k / 200k 步两个检查点（2026-05-06） |
| ✅ **训练记录** | 20 个 episode 的完整日志（奖励、loss、epsilon） |
| ✅ **播放脚本** | `run.py`：加载训练好的权重，用纯贪心策略实时跑赛车 |
| ❌ 算法实现 | `DQN_model.py` / `train.py` / `train_proceed.py` / `evaluation.py` 由上游作者实现 |
| ❌ 说明文档与配图 | 上游 README 与 `readme_images/`（run.gif、net.jpg 等）未收录 |

## 我修的两个问题

补丁文件：[`patches/dqn-model-compat.patch`](patches/dqn-model-compat.patch)

**1. `torch.tensor(state)` 无法正确转换 FrameStack 的输出**

```diff
-   "state": torch.tensor(state),
+   "state": torch.tensor(np.array(state)),
```

`FrameStack` 返回的是带**负步长**的 numpy 视图，PyTorch 直接转换会报错或拷出错误的内存布局；先用 `np.array()` 物化成连续数组再转张量即可。

**2. 非 IPython 环境下的绘图后端判断**

```diff
+ import matplotlib.pyplot as plt
+ is_ipython = 'inline' in plt.get_backend()
```

在普通终端里跑训练时缺少这个判断，绘图窗口的行为不正常，补上后恢复正常。

应用方式：

```bash
git clone https://gitee.com/wzjahucm/dqn_car_racing.git
cd dqn_car_racing
git apply /path/to/patches/dqn-model-compat.patch
```

## 训练与评估

| 项 | 值 |
|---|---|
| 权重 | `weights/DQN_200000.pt`（10.4 MB，`run.py` 默认加载） |
| 训练记录 | 20 个 episode，每轮 250 步（2026-05-16 21:33–21:37） |
| 平均奖励 | **-50.59**（最低 -81.01 / 最高 -14.81） |
| epsilon | 从 1.0 衰减到 0.965 |

原始日志：[`logs/DQN_log_test.csv`](logs/DQN_log_test.csv)

> 这 20 个 episode 是 epsilon 接近 1、以随机探索为主的短程记录，**不代表模型的最终水平**，仅作为训练流程跑通的证据。

| 环境搭建（conda 建环境） | 播放时的游戏画面 |
|---|---|
| ![](docs/screenshots/env-setup.png) | ![](docs/screenshots/game-run-1.png) |

![](docs/screenshots/game-run-2.png)

## 运行

`run.py` 依赖上游仓库的 `DQN_model.py`，需要先准备好上游代码：

```bash
# 1. 取上游代码并打上我的修复补丁
git clone https://gitee.com/wzjahucm/dqn_car_racing.git
cd dqn_car_racing
git apply /path/to/patches/dqn-model-compat.patch

# 2. 把我的权重放到上游约定的位置
mkdir -p training/saved_models
cp /path/to/weights/DQN_200000.pt training/saved_models/

# 3. 把 run.py 放进来，直接跑
cp /path/to/run.py .
python run.py
```

`run.py` 里 `load_state='eval'` 表示以评估模式加载、`epsilon` 归零，即完全按模型输出的贪心动作驾驶：

```python
driver = DQN.Agent(
    state.shape,
    action_n,
    load_state='eval',
    load_model='DQN_200000.pt'
)
```

终端里的运行效果：

![播放终端](docs/screenshots/play-terminal.png)

## 来源与版权声明

| 内容 | 来源 | 本仓库是否包含 |
|---|---|---|
| DQN / DDQN 算法实现、训练与评估脚本 | [wzjahucm/dqn_car_racing](https://gitee.com/wzjahucm/dqn_car_racing)（汪子健） | ❌ |
| 更上游实现与论文参考 | [wiitt/DQN-Car-Racing](https://github.com/wiitt/DQN-Car-Racing) | ❌ |
| 说明文档、架构图与演示 GIF | 同上（`readme_images/`） | ❌ |
| CarRacing-v2 游戏环境 | Gymnasium / Box2D | ❌（截图仅为自己运行时的画面） |
| `run.py`、兼容性补丁、训练权重、训练日志、过程截图 | **本人产出** | ✅ |

- 上游仓库未附明确的开源许可证，因此本仓库**不分发其任何源码或图片**，只以链接与致谢的形式引用；
- 本仓库内容为课程实验的学习记录，感谢汪子健老师提供的代码框架与指导。

## 局限

- 训练在 CPU 上完成，训练时长与探索步数都有限；
- 权重只在 `CarRacing-v2` 的随机赛道上验证，未做跨赛道泛化测试；
- 日志里的 20 个 episode 只是短程记录，不能用来评估最终策略水平。

## 许可

[MIT License](LICENSE) —— 仓库中由我编写的代码与文档可自由使用，保留版权声明即可。

> 第三方内容（如 STM32 标准外设库、iTransformer 模型实现、上游数据集等）仍遵循其各自的许可证，详见上方的「来源与版权」说明。
