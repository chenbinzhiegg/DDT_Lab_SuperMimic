# DDT_Lab 中文说明

> 本文件是 [DDT_Lab](https://github.com/DDTRobot/DDT_Lab) 的中文使用说明，英文原版见 [README.md](./README.md)。
>
> 本机已按 Ubuntu 22.04 + RTX 5070 Laptop 8 GB + Isaac Sim 5.1 + Isaac Lab 2.3.2 配置并验证通过。

---

## 1. 项目是什么

`DDT_Lab` 是 DDTRobot 官方的 **Isaac Lab 版 NP3O 训练仓库**，用于训练轮足机器人行走策略：

- 机器人：**D1**（四轮足）、**D1H**（双足轮腿，8 DoF）、**Tita**（双足轮腿）
- 地形：平地 `Flat`、崎岖 `Rough`
- 算法：**NP3O**（BarlowTwins 自监督 + 约束 PPO + 特权 critic）
- 输出：PyTorch checkpoint、TorchScript、ONNX
- 下游：ONNX 可直接对接 `DDT_ros2_control_EGG` 的 `rl_controller`，在 MuJoCo / Gazebo / Webots 或真机上运行

与旧仓库 `DDT_RL_egg`（Isaac Gym Preview 4）相比，本仓库使用新一代 Isaac Lab（Isaac Sim / USD / PhysX 5），环境接口为 Gymnasium Manager-based。

---

## 2. 本机已验证环境

| 组件 | 版本 / 路径 |
|------|-------------|
| 操作系统 | Ubuntu 22.04.5 LTS |
| GPU | NVIDIA GeForce RTX 5070 Laptop GPU，8 GB |
| 显卡驱动 | 580.196.07（CUDA 13.0） |
| Isaac Sim | 5.1.0 |
| Isaac Lab | 2.3.2（`isaaclab` 扩展 0.54.4） |
| Isaac Lab 路径 | `/home/egg/Tools/IsaacLab` |
| Conda 环境 | `env_isaaclab`，Python 3.11.17 |
| PyTorch | 2.7.0+cu128 |
| ONNX / ONNX Runtime | onnx 1.23.2 / onnxruntime 1.32.0 |
| TensorBoard | 2.21.0 |
| 本仓库 | `/home/egg/DDT_ALL/DDT_Lab_EGG`（main，提交 `701a49c`） |
| 机器人资产 | `ddt_ros2_control/urdfs`（本地复制 D1 / D1H / Tita 描述包，24 MB） |

### 本机已完成的配置

本机为了让上游仓库跑通做了 7 处适配（Isaac Lab editable 路径、ddt_lab 安装、URDF 复制、D1H 任务、D1 补丁、conda 激活脚本、onnxruntime），完整清单见 [docs/troubleshooting_zh.md](docs/troubleshooting_zh.md) 第 1 节。重装 `env_isaaclab` 或 `IsaacLab` 后需要重做。

---

## 3. 目录结构

```
DDT_Lab/
├── scripts/
│   ├── np3o/train.py          # 训练入口
│   ├── np3o/play.py           # 推演 + 自动导出 ONNX
│   ├── list_envs.py           # 列出已注册任务
│   ├── zero_agent.py          # 零动作冒烟测试
│   └── random_agent.py        # 随机动作冒烟测试
├── source/ddt_lab/
│   ├── ddt_lab/algorithms/np3o/       # NP3O、Actor-Critic、Runner
│   ├── ddt_lab/assets/ddt_robot.py    # D1 / D1H / Tita 的 ArticulationCfg
│   ├── ddt_lab/managers/cost_manager.py
│   └── ddt_lab/tasks/manager_based/locomotion/
│       ├── mdp/                       # 观测、奖励、成本、事件、课程
│       └── robots/{d1,d1h,tita}/      # 环境配置与训练超参
├── ddt_ros2_control/urdfs/    # 本地复制的 D1 / D1H / Tita URDF 与 mesh
├── logs/                      # 训练输出（gitignored）
└── README.md / README_zh.md
```

---

## 4. 任务列表

| 任务 ID | 机器人 | 地形 |
|---------|--------|------|
| `DDT-Velocity-Flat-D1-v0` | D1 | 平地 |
| `DDT-Velocity-Rough-D1-v0` | D1 | 崎岖 |
| `DDT-Velocity-Flat-D1H-v0` | D1H | 平地 |
| `DDT-Velocity-Rough-D1H-v0` | D1H | 崎岖 |
| `DDT-Velocity-Flat-Tita-v0` | Tita | 平地 |
| `DDT-Velocity-Rough-Tita-v0` | Tita | 崎岖 |
| `DDT-Jump-Spin-Flat-D1H-v0` | D1H | 平地（起跳 + 空中旋转 + 落地技能） |
| `DDT-Jump-Flat-D1H-v0` | D1H | 平地（原地起跳 + 软着陆技能） |

每个任务都有对应的 `*-Play-v0` 版本，默认 50 个环境、关闭域随机化，用于可视化。

> D1H 是双足轮腿构型（FL/FR 各 3 个腿关节 + 1 个轮关节），奖励在 D1 基础上增加了基座高度、姿态和站距约束，并按双足重新调整了权重。
>
> `DDT-Jump-Spin-Flat-D1H-v0` 是固定技能任务：0~0.55 s 站立，0.55 s 后下蹲蓄力，0.8~1.15 s 起跳，空中按目标角速度旋转，落点后 0.25 s 内给软着陆奖励，2.10 s 后恢复站立。目标旋转角、滞空时间与各时间窗都定义在 [jump_env_cfg.py](source/ddt_lab/ddt_lab/tasks/manager_based/locomotion/robots/d1h/jump_env_cfg.py) 顶部，默认 180°。注意 D1H 腿部没有偏航关节，空中旋转只能靠轮子反作用力矩；URDF 正运动学显示完全伸腿时基座高度仅约 0.46 m，因此 360° 处于物理极限之外，可先用 90° 验证训练链路再升到 180°。
>
> `DDT-Jump-Flat-D1H-v0` 是上面任务的**原地起跳（不带旋转）版本**，2.5 s 固定技能：0~0.5 s 站立，0.5~1.1 s 蹬伸，0.55~1.55 s 滞空，0.7~1.9 s 软着陆，1.75~2.5 s 恢复站立。奖励沿用已在起跳任务上验证过的稠密项（非对称蹬伸速度、滞空、最高点、软着陆、全程直立存活），并额外惩罚水平漂移、偏航角速度与落地后的航向偏差，因此策略学到的是"原地垂直起跳 + 稳定落地"。时间窗与奖励定义在 [jump_flat_env_cfg.py](source/ddt_lab/ddt_lab/tasks/manager_based/locomotion/robots/d1h/jump_flat_env_cfg.py) 顶部；该任务的观测/动作布局与旋转版完全一致，可直接用 `--resume` 从旋转版 checkpoint 热启动。

---

## 5. 快速开始

### 5.1 激活环境

```bash
conda activate env_isaaclab
cd /home/egg/DDT_ALL/DDT_Lab_EGG
```

### 5.2 检查任务注册

```bash
python -u scripts/list_envs.py
```

应输出 16 个 `DDT-*` 任务（D1 / Tita 各 4 个，D1H 8 个，后者包含平地/崎岖与起跳旋转、原地起跳两组技能任务）。加 `-u` 是因为 Isaac Sim 关闭时会丢弃未刷新的 stdout。

### 5.3 环境冒烟测试

`zero_agent.py` 会一直运行，按 `Ctrl+C` 结束；看到 observation/action space 即说明环境创建成功。

```bash
timeout 120 python -u scripts/zero_agent.py --task=DDT-Velocity-Flat-D1-v0 --num_envs 4 --headless
```

D1 平地的观测/动作空间（已实测）：

```
policy: (num_envs, 10, 57)   # 10 步历史 × 57 维本体感知
critic: (num_envs, 60)
priv:   (num_envs, 36)
action: (num_envs, 16)
```

D1H 平地（已实测）：

```
policy: (num_envs, 10, 33)   # 10 步历史 × 33 维本体感知
critic: (num_envs, 36)
priv:   (num_envs, 18)
action: (num_envs, 8)
```

### 5.4 开始训练

```bash
# D1 平地
python -u scripts/np3o/train.py --task=DDT-Velocity-Flat-D1-v0 --num_envs 4096 --headless

# D1 崎岖
python -u scripts/np3o/train.py --task=DDT-Velocity-Rough-D1-v0 --num_envs 4096 --headless

# Tita 平地
python -u scripts/np3o/train.py --task=DDT-Velocity-Flat-Tita-v0 --num_envs 4096 --headless

# D1H 平地
python -u scripts/np3o/train.py --task=DDT-Velocity-Flat-D1H-v0 --num_envs 4096 --headless

# D1H 崎岖
python -u scripts/np3o/train.py --task=DDT-Velocity-Rough-D1H-v0 --num_envs 4096 --headless

# D1H 平地起跳旋转（技能任务，默认 180°）
python -u scripts/np3o/train.py --task=DDT-Jump-Spin-Flat-D1H-v0 --num_envs 4096 --headless

# D1H 平地原地起跳（技能任务，不带旋转）
python -u scripts/np3o/train.py --task=DDT-Jump-Flat-D1H-v0 --num_envs 4096 --headless
```

常用参数：

| 参数 | 说明 |
|------|------|
| `--num_envs` | 并行环境数，默认配置为 4096 |
| `--max_iterations` | 覆盖配置中的总迭代数 |
| `--headless` | 不渲染，训练时必须加 |
| `--device` | 默认 `cuda:0` |
| `--experiment_name` | 覆盖日志目录名 |
| `--seed` | 随机种子 |

### 5.5 8 GB 显存配置建议

本机实测：

- **4096 环境**：D1 单轮 2.31 s，D1H 单轮 2.18 s（均为 98,304 步）
- 1024 环境：单轮 1.76 s（24,576 步）
- 256 环境：单轮约 1.7–2.1 s（6,144 步）

因此默认 4096 可以直接用。若同时开着浏览器、Isaac Sim GUI 或其他占用显存的程序出现 OOM，按 `4096 → 2048 → 1024` 逐级降低即可。

### 5.6 恢复训练

```bash
python -u scripts/np3o/train.py --task=DDT-Velocity-Flat-D1-v0 --num_envs 4096 --headless --resume --load_run ".*" --load_checkpoint "model_.*\.pt"
```

---

## 6. 监控训练

另开一个终端（训练进程不用停）：

```bash
conda activate env_isaaclab
cd /home/egg/DDT_ALL/DDT_Lab_EGG
tensorboard --logdir /home/egg/DDT_ALL/DDT_Lab_EGG/logs/np3o
```

浏览器打开 `http://localhost:6006`。`tensorboard` 只装在 `env_isaaclab` 环境里，必须先激活；启动时的 `TensorFlow installation not found` 提示可忽略，本仓库用的是 PyTorch 的 `SummaryWriter`，不需要 TensorFlow。

重点指标：

| 指标 | 健康表现 |
|------|----------|
| `Train/mean_reward` | 持续上升后趋于平稳 |
| `Policy/mean_noise_std` | 从约 1.0 缓慢下降，不塌到 0 |
| `Loss/surrogate` | 小幅负值 |
| `Loss/mean_imitation_loss` | 下降，说明 BarlowTwins 在收敛 |
| `Mean episode cost_*` | 逐步下降 |

日志目录结构：

```
logs/np3o/<experiment_name>/<日期_时间>/
├── model_<iter>.pt
├── params/env.yaml
├── params/agent.yaml
├── git/*.diff
└── events.out.tfevents...
```

---

## 7. 推演与导出 ONNX

### 7.1 推演

```bash
python -u scripts/np3o/play.py --task=DDT-Velocity-Flat-D1-Play-v0
```

默认自动加载 `logs/np3o/d1_flat/` 下最新 checkpoint；也可显式指定：

```bash
python -u scripts/np3o/play.py --task=DDT-Velocity-Flat-D1-Play-v0 --checkpoint /绝对路径/model_5000.pt
```

> 本机是混合显卡（AMD 核显负责显示 + RTX 5070 负责计算）。**开 GUI 推演时请加 `--rendering_mode performance`**，否则容易卡在着色器编译阶段或进程直接消失；原因与排查见 [`docs/troubleshooting_zh.md`](docs/troubleshooting_zh.md) 第 3 节。

### 7.2 导出视频

依次执行三行：

```bash
conda activate env_isaaclab
cd /home/egg/DDT_ALL/DDT_Lab_EGG
python -u scripts/np3o/play.py --task=DDT-Velocity-Flat-D1H-Play-v0 --num_envs 1 --headless --video --video_length 1000
```

不写 `--checkpoint` 时会自动加载 `logs/np3o/<experiment_name>/` 下最新一次训练的最新模型。

视频输出在 checkpoint 同级的 `videos/play/`，例如：

```
logs/np3o/d1h_flat/2026-12-11_16-36-08/videos/play/rl-video-step-0.mp4
```

参数说明：

| 参数 | 说明 |
|------|------|
| `--video` | 开启录像，同时自动打开 `enable_cameras` |
| `--video_length` | 录制步数，50 Hz 下 1000 步 = 20 秒 |
| `--video_dir` | 覆盖输出目录 |
| `--num_envs` | 建议 1~4，画面干净且省显存 |
| `--cam_eye` | 相机位置，默认 `1.3 1.3 0.85` |
| `--cam_lookat` | 相机注视点，默认 `0 0 0.38` |

录像模式下镜头会自动拉近到 `env_0` 的机器人身上（默认视角 `7.5 7.5 7.5` 会让机器人显得很小），同时关闭速度命令的箭头显示。想调整构图时用最后两个参数，例如更远一点：

```bash
python -u scripts/np3o/play.py --task=DDT-Velocity-Flat-D1H-Play-v0 --num_envs 1 --headless --video --video_length 1000 --cam_eye 2.0 2.0 1.2 --cam_lookat 0 0 0.35
```

视频为 1280×720、50 fps、h264，`video_length ÷ 50` 即时长。录制方式是 Isaac Sim 离屏渲染逐帧取图后用 ffmpeg 编码，不是屏幕录制，所以 `--headless` 也能用；录完进程自动退出。

> 8 GB 显存下同一时间只能跑一个 Isaac Sim 实例。录像前先 `nvidia-smi` 确认没有残留进程，否则会出现 `Failed to create any GPU devices` 或 `CUDA error: out of memory`。

### 7.3 只导出、不推演

```bash
python -u scripts/np3o/play.py --task=DDT-Velocity-Flat-D1H-Play-v0 --export_policy --export_dir /tmp/d1h_export --headless
```

导出内容：

```
/tmp/d1h_export/
├── policy.pt     # TorchScript
└── policy.onnx   # ONNX（opset 13）
```

### 7.4 ONNX 接口（已实测）

| 机器人 | 输入 `nn_input0` | 输入 `nn_input1` | 输出 `nn_output` |
|--------|------------------|------------------|------------------|
| D1 | `(1, 57)` | `(1, 10, 57)` | `(1, 16)` |
| D1H | `(1, 33)` | `(1, 10, 33)` | `(1, 8)` |

`nn_input0` 是当前时刻本体感知，`nn_input1` 是 10 步历史缓冲，输出是关节动作均值。

> 注意：输入 batch 固定为 1。若部署端需要其他 batch，需重新导出。

本地验证推理（以 D1H 为例）：

```python
import onnxruntime as ort
import numpy as np

s = ort.InferenceSession("policy.onnx", providers=["CPUExecutionProvider"])
y = s.run(None, {
    "nn_input0": np.zeros((1, 33), dtype=np.float32),
    "nn_input1": np.zeros((1, 10, 33), dtype=np.float32),
})[0]
print(y.shape)  # (1, 8)
```

---

## 8. 与 ROS 2 部署仓库对接

训练侧的 ONNX 与 `DDT_ros2_control_EGG` 的 `FSMState_RL` 双输入推理完全对应。D1 部署配置为：

```yaml
num_obs: 57
num_actions: 16
history_len: 10
```

对接步骤：

1. 备份原模型：
   ```bash
   cd /home/egg/DDT_ALL/DDT_ros2_control_EGG
   cp controller/rl_controller/config/d1/flat.onnx controller/rl_controller/config/d1/flat.onnx.bak
   ```
2. 替换模型：
   ```bash
   cp /tmp/d1_export/policy.onnx controller/rl_controller/config/d1/flat.onnx
   ```
3. 确认 `controller/rl_controller/config/d1/controllers.yaml` 中的 `policy_path`、`num_obs`、`num_actions`、`history_len` 与训练配置一致。
4. 运行 MuJoCo sim2sim：
   ```bash
   ros2 launch rl_controller sim_mujoco.launch.py robot:=d1
   ```

> 部署仓库里原有的 `flat_lab.onnx` 就是该 Isaac Lab 链路导出的模型，可作为接口对照。

### 8.1 D1H 对接

D1H 训练侧接口：

```yaml
num_obs: 33
num_actions: 8
history_len: 10
default_joint_angles: [0.0, 0.8, -1.5, 0.0, 0.0, 0.8, -1.5, 0.0]
```

对接步骤：

1. 把导出的 `policy.onnx` 复制到部署仓库：
   ```bash
   cp /tmp/d1h_export/policy.onnx /home/egg/DDT_ALL/DDT_ros2_control_EGG/controller/rl_controller/config/d1h/flat_lab.onnx
   ```
2. 在 `config/d1h/controllers.yaml` 的 `rl_policy_names` 中加入 `rl_flat_lab`，并新增对应条目：
   ```yaml
   rl_flat_lab:
     policy_path: config/d1h/flat_lab.onnx
     output_name: "nn_output"
     num_obs: 33
     num_actions: 8
     history_len: 10
     default_joint_angles: [0.0, 0.8, -1.5, 0.0, 0.0, 0.8, -1.5, 0.0]
     joint_kp: [40.0, 40.0, 40.0, 10.0, 40.0, 40.0, 40.0, 10.0]
     joint_kd: [1.2, 1.2, 1.2, 0.6, 1.2, 1.2, 1.2, 0.6]
     action_scales: [0.25, 0.5, 0.5, 5.0, 0.25, 0.5, 0.5, 5.0]
   ```
   > 训练侧腿部动作尺度为 hip 0.25、thigh/calf 0.5，轮速 5.0。部署仓库原有的 `rl_flat` 轮速尺度是 0.5，对应旧 Isaac Gym 模型，不能直接复用给本仓库的新策略。
3. 运行：
   ```bash
   ros2 launch rl_controller sim_mujoco.launch.py robot:=d1h
   ```

---

## 9. 排查与常见问题

本机专属的适配细节、验证记录和问题排查都放在 [docs/troubleshooting_zh.md](docs/troubleshooting_zh.md)，README 只留高频几条：

| 问题 | 处理 |
|------|------|
| GUI 推演卡死、无响应、进程消失 | 加 `--rendering_mode performance`（混合显卡跨卡呈现，详见文档第 3 节） |
| `ModuleNotFoundError: No module named 'isaaclab'` | 在 `env_isaaclab` 中把 editable 安装指回 `/home/egg/Tools/IsaacLab` |
| 显存不足 / `Failed to create any GPU devices` | 降 `--num_envs`，`nvidia-smi` 确认无残留 Isaac 进程 |
| 推演找不到 checkpoint | 用 `--checkpoint` 显式指定路径 |
| D1 补丁、D1H 新增任务、资产路径、验证记录 | 见文档第 1、2、4 节 |

---

## 10. 参考

- 官方仓库：<https://github.com/DDTRobot/DDT_Lab>
- Isaac Lab 文档：<https://isaac-sim.github.io/IsaacLab/>
- 部署仓库：`/home/egg/DDT_ALL/DDT_ros2_control_EGG`
- Isaac Gym 旧训练仓库：`/home/egg/DDT_ALL/DDT_RL_egg`
- 项目解析文档：`/home/egg/DDT_ALL/DDT_ALL_项目解析.md`
