# DQN CarRacing-v2 Experiment Log

> Experiment log for reproducing and running DQN / DDQN on `CarRacing-v2`, conducted under the guidance of **Prof. Zijian Wang**.
>
> This repository **only contains my own contributions**: environment setup and troubleshooting notes, two compatibility fixes, my trained weights and training logs, and my playback script.
> The core algorithm (`DQN_model.py` / `train.py` / `evaluation.py`) and upstream documentation come from the upstream repository and are **not included here**.

![Training Reward Curve](docs/screenshots/reward-curve.png)

---

## Experiment Background

| Item | Details |
|---|---|
| Task | OpenAI Gymnasium `CarRacing-v2`, discrete action space, learning to drive with DQN / DDQN |
| Input | 4 stacked grayscale frames (84×84), frame skip = 4 |
| Advisor | **Zijian Wang** (Gitee [@wzjahucm](https://gitee.com/wzjahucm)) |
| Upstream Repo | [gitee.com/wzjahucm/dqn_car_racing](https://gitee.com/wzjahucm/dqn_car_racing) |
| Original Upstream | [github.com/wiitt/DQN-Car-Racing](https://github.com/wiitt/DQN-Car-Racing) (DQN / DDQN / Gymnasium) |

## What I Did / Did Not Do

| | Details |
|---|---|
| ✅ **Environment Setup** | conda + Python 3.9 + PyTorch 2.1 (CPU) + `gymnasium[Box2D]`, independently verified training and playback |
| ✅ **Compatibility Fixes** | Fixed two issues that prevented training from starting (see below, patch included) |
| ✅ **Model Training** | Trained two checkpoints at 100k / 200k steps (2026-05-06) |
| ✅ **Training Logs** | Complete logs for 20 episodes (reward, loss, epsilon) |
| ✅ **Playback Script** | `run.py`: loads trained weights and runs the car in real time using a pure greedy policy |
| ❌ Algorithm Implementation | `DQN_model.py` / `train.py` / `train_proceed.py` / `evaluation.py` are implemented by the upstream authors |
| ❌ Documentation & Assets | Upstream README and `readme_images/` (`run.gif`, `net.jpg`, etc.) are not included |

## Two Compatibility Issues Fixed

Patch file: [`patches/dqn-model-compat.patch`](patches/dqn-model-compat.patch)

**1. `torch.tensor(state)` fails to properly convert `FrameStack` output**

```diff
-   "state": torch.tensor(state),
+   "state": torch.tensor(np.array(state)),
```

`FrameStack` returns a numpy view with **negative strides**, which causes PyTorch to raise an error or copy an incorrect memory layout when converted directly. Materializing it into a contiguous array via `np.array()` before converting to a tensor resolves the issue.

**2. Missing plotting backend check in non-IPython environments**

```diff
+ import matplotlib.pyplot as plt
+ is_ipython = 'inline' in plt.get_backend()
```

When running training in a standard terminal, this missing check caused abnormal plotting window behavior. Adding it restores normal behavior.

How to apply:

```bash
git clone https://gitee.com/wzjahucm/dqn_car_racing.git
cd dqn_car_racing
git apply /path/to/patches/dqn-model-compat.patch
```

## Training & Evaluation

| Item | Value |
|---|---|
| Weights | `weights/DQN_200000.pt` (10.4 MB, loaded by default in `run.py`) |
| Training Log | 20 episodes, 250 steps per episode (2026-05-16 21:33–21:37) |
| Average Reward | **-50.59** (min -81.01 / max -14.81) |
| Epsilon | Decayed from 1.0 to 0.965 |

Raw log: [`logs/DQN_log_test.csv`](logs/DQN_log_test.csv)

> These 20 episodes are a short run with epsilon close to 1 (mostly random exploration). They **do not represent the final performance of the model**, and serve only as evidence that the training pipeline runs end-to-end.

| Environment Setup (conda) | Gameplay During Playback |
|---|---|
| ![](docs/screenshots/env-setup.png) | ![](docs/screenshots/game-run-1.png) |

![](docs/screenshots/game-run-2.png)

## Running

`run.py` depends on `DQN_model.py` from the upstream repository, so prepare the upstream code first:

```bash
# 1. Clone upstream code and apply my compatibility patch
git clone https://gitee.com/wzjahucm/dqn_car_racing.git
cd dqn_car_racing
git apply /path/to/patches/dqn-model-compat.patch

# 2. Place my weights in the expected upstream directory
mkdir -p training/saved_models
cp /path/to/weights/DQN_200000.pt training/saved_models/

# 3. Copy run.py and run it
cp /path/to/run.py .
python run.py
```

In `run.py`, `load_state='eval'` loads the model in evaluation mode with `epsilon` set to zero, driving purely with greedy actions from the model:

```python
driver = DQN.Agent(
    state.shape,
    action_n,
    load_state='eval',
    load_model='DQN_200000.pt'
)
```

Terminal output during playback:

![Playback Terminal](docs/screenshots/play-terminal.png)

## Sources & Copyright Notice

| Content | Source | Included in This Repo |
|---|---|---|
| DQN / DDQN algorithm, training & evaluation scripts | [wzjahucm/dqn_car_racing](https://gitee.com/wzjahucm/dqn_car_racing) (Zijian Wang) | ❌ |
| Original upstream implementation & paper references | [wiitt/DQN-Car-Racing](https://github.com/wiitt/DQN-Car-Racing) | ❌ |
| Documentation, architecture diagrams & demo GIFs | Same as above (`readme_images/`) | ❌ |
| CarRacing-v2 environment | Gymnasium / Box2D | ❌ (screenshots are from my own runs) |
| `run.py`, compatibility patch, trained weights, training logs, screenshots | **My own work** | ✅ |

- The upstream repository does not include an explicit open-source license, so this repository **does not distribute any of its source code or images**, referencing it only via links and acknowledgments.
- This repository serves as a study log for a course experiment. Thanks to Prof. Zijian Wang for providing the code framework and guidance.

## Limitations

- Training was performed on CPU, so both training duration and exploration steps are limited.
- Weights were only tested on random tracks in `CarRacing-v2`; no cross-track generalization testing was conducted.
- The 20 logged episodes are only a short run and cannot be used to evaluate final policy performance.

## License

[MIT License](LICENSE) — Code and documentation written by me in this repository may be used freely, provided the copyright notice is retained.

> Third-party content (such as STM32 standard peripheral libraries, iTransformer model implementations, upstream datasets, etc.) remains subject to its respective licenses; see the "Sources & Copyright Notice" section above for details.
