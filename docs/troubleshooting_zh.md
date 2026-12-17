# 本机适配、排查与常见问题

> 适用范围：`/home/egg/DDT_ALL/DDT_Lab_EGG`，Ubuntu 22.04 + RTX 5070 Laptop 8 GB + Isaac Sim 5.1 / Isaac Lab 2.3.2。
> README 只保留上手流程，所有本机专属的适配细节、验证记录、排查过程都放在这份文档里。

---

## 1. 本机配置适配记录

初始环境是从上游仓库直接装的，为了让本机能跑通，做了以下改动：

1. **修复 Isaac Lab editable 安装路径**
   原环境指向 `/home/egg/IsaacLab`，但仓库已移动到 `/home/egg/Tools/IsaacLab`，导致 `import isaaclab` 失败。已对 `isaaclab`、`isaaclab_assets`、`isaaclab_contrib`、`isaaclab_mimic`、`isaaclab_rl`、`isaaclab_tasks` 重新执行 `pip install --no-deps -e`。
2. **安装 ddt_lab**
   `python -m pip install --no-deps -e source/ddt_lab`
3. **本地复制机器人 URDF**
   `cp -r` 了 `d1_description`、`d1h_description`、`tita_description` 到 `ddt_ros2_control/urdfs/`，与 `DDT_ros2_control_EGG` 完全解耦，不再依赖软链。
4. **新增 D1H 任务**
   新增 `robots/d1h/`（flat/rough/Play 共 4 个任务）与 `DDT_D1H_CFG` 资产配置，动作维度 8、观测维度 33。
5. **修复 D1 事件配置**
   `d1/rough_env_cfg.py` 中 3 处 `body_names=".*_base_link"` 与 URDF 的 `base_link` 不匹配，已改为 `base_link`（本地未提交）。
6. **修复 conda 激活脚本**
   `env_isaaclab/etc/conda/activate.d/setenv.sh` 原来引用不存在的 `/home/egg/unitree_rl_lab/unitree_rl_lab.sh`，并留空 `ISAACLAB_PATH`；已改为指向 `/home/egg/Tools/IsaacLab`。
7. **安装 onnxruntime**
   用于本地检查导出的 ONNX 输入输出与推理是否正常。

以上改动都在 conda 环境和 Isaac Lab 源码目录里，没有改动本仓库的训练代码；重装 `env_isaaclab` 或 `Tools/IsaacLab` 之后需要重新做一遍。

---

## 2. 本机验证记录（2026-12-11）

| 项目 | 命令 | 结果 |
|------|------|------|
| 任务注册 | `python -u scripts/list_envs.py` | 12 个任务正常列出 |
| D1 平地环境 | `zero_agent.py --num_envs 4` | 观测/动作空间正确 |
| D1 平地训练 | `train.py --num_envs 4096 --max_iterations 1` | 通过，单轮 2.31 s |
| D1 崎岖训练 | `train.py --num_envs 256 --max_iterations 1` | 通过 |
| D1H 平地训练 | `train.py --num_envs 4096 --max_iterations 1` | 通过，单轮 2.18 s |
| D1H 崎岖训练 | `train.py --num_envs 256 --max_iterations 1` | 通过，单轮 2.03 s |
| Tita 平地训练 | `train.py --num_envs 256 --max_iterations 1` | 通过 |
| Tita 崎岖训练 | `train.py --num_envs 256 --max_iterations 1` | 通过 |
| ONNX 导出（D1） | `play.py --export_policy` | 输入 `(1,57)` + `(1,10,57)`，输出 `(1,16)` |
| ONNX 导出（D1H） | `play.py --export_policy` | 输入 `(1,33)` + `(1,10,33)`，输出 `(1,8)` |
| ONNX 推理 | onnxruntime 零输入 | 通过，输出 `(1,16)` |
| GUI 推演 | `play.py ... --rendering_mode performance` | 通过（见第 3 节） |

---

## 3. GUI 卡死 / 加载失败（混合显卡）——2026-12-11 排查

### 3.1 现象

不加 `--headless` 启动 GUI 推演时，经常出现以下情况之一：

- 加载界面停住、窗口白屏、鼠标可以动但 Isaac 无响应；
- 有时等 1~2 分钟后能正常出画面；
- 有时进程直接消失（终端没有任何正常退出信息）。

同时 `--headless` 的训练和录像**一直正常**，从未出过问题。

### 3.2 关键证据

**硬件与驱动形态**：本机是混合显卡，显示器接在 AMD 核显上，独显只做计算。

```
lspci | grep -i vga
01:00.0  NVIDIA Corporation Device 2d58     # RTX 5070 Laptop，计算
06:00.0  AMD/ATI Device 164e                # Radeon 780M 核显，负责显示

prime-select query      -> on-demand
xrandr --listproviders  -> Provider 0: AMD ... Source Output（显示）
                           Provider 1: NVIDIA-G0 ... Sink Output（渲染）
glxinfo -B              -> Vendor: AMD (RAPHAEL_MENDOCINO)   # 当前 GL 由核显提供
```

**Isaac 侧的日志**（`<site-packages>/isaacsim/kit/logs/Kit/Isaac-Sim/5.1/kit_*.log`，另有一份在 `~/.nvidia-omniverse/logs/Kit/Isaac-Sim Full/5.1/`）：

```
| 0 | NVIDIA GeForce RTX 5070 Laptop.. | Active: Yes: 0 | ... |
| 1 | AMD Unknown (RADV RAPHAEL_MEND.. |                | ... |

Skipping unsupported non-NVIDIA GPU: AMD Unknown (RADV RAPHAEL_MENDOCINO)
Skipping software adapter 2: llvmpipe (LLVM 15.0.7, 256 bits)
```

说明 Isaac 确实选了独显渲染，跳过了核显和 CPU 软件渲染；崩溃发生在“独显画面交给核显驱动的窗口”这一步。

**一次崩溃会话的完整时间线**（`kit_20261211_162555.log`，`--task=DDT-Velocity-Flat-D1H-Play-v0 --num_envs 8`）：

| 时间 | 事件 |
|------|------|
| 16:25:55 | 启动，使用 `apps/isaaclab.python.kit`（GUI 档） |
| 16:26:15 | 8 个机器人材质、视口创建完成 |
| 16:26:20 → 16:27:00 | `*** Waiting for RtPso async group async compilation: 5 → 45 seconds so far` |
| 16:27:02 | `View 0 ... assigned to device 0`、`switching to 1x1 layout`，日志在此中断 |

日志中断后**没有任何关闭信息**（没有 `SimulationApp.close`），进程是硬性消失的。

**进程生命周期**（`~/.nvidia-omniverse/logs/omni.processlifetime.log`）：

```
2026-12-11T08:25:55Z {"event": "startup", "context": "python3.11"}
（没有对应的 exit 记录）
2026-12-11T08:28:54Z {"event": "startup", "context": "python3.11"}
```

**内核与 X 侧**：

```
journalctl -k --since "16:20"
16:29:07  nvidia 0000:01:00.0: Using 52-bit DMA addresses   # 独显被重新初始化

journalctl --since "16:25:57"
Xorg 连续多次探测 AMDGPU(0) 的 BOE 面板 EDID 与 NVIDIA(GPU-0) 输出
```

也就是说：窗口一创建，X 服务就开始跨显卡探测，紧接着 Isaac 进程消失、独显被重新初始化。

### 3.3 结论

这不是 Isaac Lab 训练链路的问题，而是**混合显卡的跨卡呈现问题**：

- X 屏幕由核显驱动，Isaac Sim 的 GUI 必须用独显渲染，然后再把画面交给核显驱动的窗口；
- 该交接在 8 GB 笔记本 + X11 + 远程桌面（RustDesk）的组合下容易在视口初始化阶段崩掉；
- NVIDIA 对 Isaac Sim 的要求是“显示器由 NVIDIA 直连”，混合显卡（Optimus / on-demand）不属于支持配置；
- `--headless` 不经过屏幕（渲染结果直接写内存或 mp4），所以训练、录像、导模型全程稳定。

### 3.4 解决方案

**首选：GUI 推演降低渲染档位**（已实测通过）

```bash
python -u scripts/np3o/play.py --task=DDT-Velocity-Flat-D1H-Play-v0 --num_envs 1 \
  --checkpoint /绝对路径/model_1000.pt --rendering_mode performance
```

`performance` 档关掉了反射、环境光遮蔽、间接漫反射、采样光照等特性，需要编译的着色器（PSO）数量大幅减少、显存占用更低，能让视口在这一步之前就完成初始化。代价是画质略降，推演够用；出展示视频仍走 `--headless --video`（使用 `headless.rendering` 档，画质不受影响）。

**备选：WebRTC 直播，用浏览器看**

```bash
ACCEPT_EULA=Y python -u scripts/np3o/play.py --task=... --num_envs 1 \
  --checkpoint ... --livestream 2
```

- 服务端实测能起：`Streaming server started`，监听 **8011**（客户端网页）与 **49100**（信令）；
- 网页地址：`http://localhost:8011/streaming/webrtc-client/`，从另一台机器用 `http://<tailscale-ip>:8011/streaming/webrtc-client/`；
- 该模式下 Isaac 以 `--no-window` 运行，不经过 X 窗口，因此不受本问题影响；
- 本机浏览器端当时未连通，暂不作为首选，需要时可以再排查客户端资源加载。

**兜底：让独显直连显示**

```bash
sudo prime-select nvidia   # 之后重启
```

- 这是 NVIDIA 官方支持 Isaac Sim GUI 的配置，最可能根治；
- 代价：桌面由独显绘制，会占用 0.5~1.5 GB 显存，`--num_envs 4096` 训练更易 OOM（可能需降到 2048），功耗与发热上升；
- 回滚：`sudo prime-select on-demand` 后重启（图形界面进不去时可用 SSH 执行）；
- 因为会影响训练可用显存，本机暂未采用。

**不推荐**：把桌面整体切到独显只为看一次推演；用 `--headless --video` 更省事。

### 3.5 自查清单

遇到 GUI 打不开时，按顺序看三处即可判断是不是同一问题：

```bash
# 1) 最近一次会话日志里有没有 PSO 编译等待后中断
ls -t <site-packages>/isaacsim/kit/logs/Kit/Isaac-Sim/5.1/kit_*.log | head -1

# 2) 进程是否有 startup 但没有 exit
tail -20 ~/.nvidia-omniverse/logs/omni.processlifetime.log

# 3) 是否残留进程占着显存（Isaac 退出时可能挂死，SIGTERM 无效，需要 kill -9）
nvidia-smi
ps -eo pid,cmd | grep -E "isaacsim|kit"
```

---

## 4. 已知问题与注意事项

1. **D1 的 `.*_base_link` 补丁**
   官方 `d1/rough_env_cfg.py` 中 3 处 `body_names=".*_base_link"` 无法匹配当前 URDF 的 `base_link`，会导致环境创建报错。本机已改为 `base_link`，改动未提交；同步上游时注意保留。
2. **运行时加 `python -u`**
   Isaac Sim 关闭时可能直接退出，未刷新的 stdout 会丢失。`list_envs.py` 不加 `-u` 可能看不到任务表格。
3. **D1H 是新加的任务**
   资产、flat/rough 配置和 12 个任务的注册均已在本地完成并通过训练验证；奖励权重参考 D1/Tita 与 D1H 原始配置做了双足适配，实际步态效果仍需按训练曲线调参。部署时注意 README 8.1 节的轮速动作尺度。
4. **上游 README 的克隆命令已过时**
   原文写的是 `git clone https://github.com/DDTRobot/DDT_Lab/tree/np3o`，但远程没有 `np3o` 分支；直接克隆 `main` 即可。
5. **机器人资产路径**
   `source/ddt_lab/ddt_lab/assets/ddt_robot.py` 中 `DDT_MODEL_DIR` 解析为 `<仓库根>/ddt_ros2_control/urdfs`。本机已把 D1 / D1H / Tita 的描述包复制到该目录，与 `DDT_ros2_control_EGG` 无依赖；换机器时同样复制这三个目录即可。
6. **首次启动较慢**
   Isaac Sim 启动和 URDF→USD 转换需要几十秒，属正常现象。
7. **训练日志会占用空间**
   `logs/` 会持续增长；不需要的历史实验可手动删除。该目录已被 `.gitignore` 忽略。
8. **同一时间只能跑一个 Isaac Sim 实例**
   8 GB 显存下，训练、GUI 推演、录像不要并行；启动前先 `nvidia-smi` 确认没有残留进程。

---

## 5. 常见问题

**Q: `ModuleNotFoundError: No module named 'isaaclab'`**

检查 `env_isaaclab` 中 editable 安装是否指向 `/home/egg/Tools/IsaacLab`：

```bash
python -c "import isaaclab; print(isaaclab.__file__)"
```

若仍指向 `/home/egg/IsaacLab`，在 `env_isaaclab` 中重新安装：

```bash
cd /home/egg/Tools/IsaacLab
for p in isaaclab isaaclab_assets isaaclab_contrib isaaclab_mimic isaaclab_rl isaaclab_tasks; do
  python -m pip install --no-deps -e source/$p
done
```

**Q: `FileNotFoundError` / 找不到 URDF**

确认资产目录存在：

```bash
ls ddt_ros2_control/urdfs
ls ddt_ros2_control/urdfs/d1_description/urdf/robot.urdf
ls ddt_ros2_control/urdfs/d1h_description/urdf/robot.urdf
ls ddt_ros2_control/urdfs/tita_description/urdf/robot.urdf
```

**Q: 显存不足（`CUDA error: out of memory` / `Failed to create any GPU devices`）**

降低 `--num_envs`（4096 → 2048 → 1024），关闭 GUI、浏览器和其他 GPU 程序，并确认使用 `--headless`。Isaac Sim 退出时可能挂死残留进程，先 `nvidia-smi` 确认，必要时 `kill -9`。

**Q: 训练很慢 / GPU 没跑满**

检查 `nvidia-smi` 是否使用 RTX 5070；确认没有误用 CPU。训练启动日志中会打印 `cuda:0` 与 GPU 信息。

**Q: 推演时找不到 checkpoint**

`play.py` 默认查找 `logs/np3o/<experiment_name>/`。若日志目录被删除，需要用 `--checkpoint` 指定模型路径。

**Q: 不加 `--headless` 打开 GUI 时卡住、无响应，或进程直接消失**

见第 3 节。结论：用 `--rendering_mode performance` 启动 GUI 推演；仍偶发崩溃再考虑 `sudo prime-select nvidia`。

**Q: `--livestream` 打开网页没有画面**

服务端只需确认 8011（网页）与 49100（信令）在监听：

```bash
ss -ltn | grep -E "8011|49100"
```

端口不在说明服务没起来（看 `kit_*.log` 里有没有 `Streaming server started`）；端口在但画面出不来，多半是浏览器端 WebRTC 资源或网络问题，可先用同机 `http://localhost:8011/streaming/webrtc-client/` 验证。
