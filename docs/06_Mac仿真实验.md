# 第六课 · 在 Mac 上操控 D1H

从 [四场景同步回放](media/archive/mac/d1h-worlds.mp4) 开始。先观察 2.6 秒前后的膝关节，再看落地后车轮是否倒退。模型由本机 D1H 的 URDF 导入，使用文件里的质量、惯量和碰撞几何。视频将求解后的关节和浮动机身位姿放回带 STL 外观的模型中渲染。所有动作均为模拟实验。

## 一、先复现，不需要 Linux 或旧权重

在项目根目录打开终端。以下两条命令可分别运行。

```bash
bash run_mujoco.sh
bash scripts/mj_learning.sh
```

第一条依次跑四种障碍和三种平地轨迹，第二条训练世界模型和一个修正车轮速度的小网络，最后比较双移线结果。每次新建 experiments 子目录。可用 PYTHON 环境变量指定 Python 解释器。Mac 实测 Python 3.10、MuJoCo 3.17.0、PyTorch 2.14.1、NumPy 2.2.6。环境变量 DDT_MODEL_DIR 优先，其次搜索同级 DDT_Lab_EGG/ddt_ros2_control/urdfs 和 ~/Documents/GitHub/ddt_ros2_control/urdfs。仓库没有复制 URDF 或 STL。

需要重新渲染时运行 bash run_mujoco.sh --video。需要可用的图形上下文、Pillow 和支持 rawvideo、libx264 的 FFmpeg。没有系统 FFmpeg 时可在相应 Python 环境安装 imageio-ffmpeg，或用 FFMPEG 指定可执行文件。非 Mac 系统用 CJK_FONT 指向中文字体。

## 二、用同一个控制器试不同地形

| 物理世界 | 做什么 | 通过条件中的关键检查 |
|---|---|---|
| [连续台阶](media/archive/mac/d1h-stairs.mp4) | 依次滚上五级，每级 2 cm，前四级踏面 50 cm | 依次经过各级，接触记录包含全部台阶 |
| [跳上平台](media/archive/mac/d1h-platform.mp4) | 跳到高 12 cm 的平台 | 接触平台，越过前沿并停稳 |
| [跨栏](media/archive/mac/d1h-hurdle.mp4) | 越过高 12 cm、厚 2.4 cm 的栏杆 | 全程没有接触杆或立柱 |
| [浅沟](media/archive/mac/d1h-gap.mp4) | 跨过宽 18 cm、深 6 cm 的沟 | 接触对岸且没有接触沟底 |

每个实验 6.5 秒。0.5 秒开始加速，目标上限 0.85 m/s。跳跃动作从 2.2 秒开始下蹲，2.6 秒蹬伸，随后收腿并落地。4.5 秒开始减速。控制周期 20 ms，物理步长 2 ms，每个物理步检查碰撞。脚本规定机身朝上的分量低于 0.7 或高度低于 24 cm 即判失败，结束时还要求越过障碍、水平速度绝对值低于 0.1 m/s 且最后 0.1 秒有足够支撑。轮底高度是轮心 z 减 0.087 m，地面为零，具体接触以求解器为准。airborne_s 是排除最初 0.2 秒后的累计无地形接触时间，包含落地弹跳。

**练习**　让台阶从 2 cm 增至 3 cm。对照 [失败回放](media/archive/mac/d1h-stairs-3cm.mp4)。观察第一阶处轮子和机身谁先减速。同一套指令在这个场景摔倒，只能说明这组参数不适用。

```bash
python -m supermimic.course stairs --height .03 --out experiments/stairs3
python -m supermimic.course_movie experiments/stairs3 experiments/stairs3.mp4
```

高度参数单位为米。场景名可换成 platform、hurdle、gap，gap 的高度参数表示沟深。输出 result.json 记录接触对象、判定和场景盒子的位置与半尺寸，physics.csv 记录 500 Hz 诊断。第一次跨栏试验曾在落地回滚时碰杆。最终用更小的蹬伸幅度和较短的动作，在相同场景未碰杆，腿部峰值角速度约 14.6 rad/s。

## 三、把动作当作数据来读

[示范文件目录](references) 里每个场景保存一组 NPZ 与 JSON。文件小，已随项目放置。每个示范只包含一次固定初态试验。

```python
import numpy as np
with np.load("docs/references/hurdle.npz", allow_pickle=False) as d:
    k = 130  # 2.6 秒开始蹬伸
    print(d["joints"], d["control"][k])
    print(d["state"][k, 9], d["state"][k+1, 9])
    print(d["contact"][10*k:10*k+10])
```

- state 为 [326,24]，顺序见第二课。qpos 为 [326,15]，依次是位置、wxyz 四元数和八个关节。
- control 为 [325,8]，前三个腿关节用目标角度 rad，轮子用目标角速度 rad/s，先左再右。action 是根据默认姿态与比例反算的原始动作，可能超过平地网络输出范围。
- contact 为 [3250]，记录是否接触任何固定地形。需要区分栏杆和地面时查看 JSON 的 touched。
- 平地训练器只有前速和转速两个目标，无法描述跳跃相位或障碍位置。不要把 NPZ 直接混入 flat 的 data.pt。后续做动作模仿可增加相位、离障碍距离与目标高度，再用多条不同落点的示范训练。

## 四、看懂控制实验

[双移线](media/archive/mac/d1h-guided-feedback.mp4) · [原地转一圈](media/archive/mac/d1h-mj-spin.mp4) · [8 字绕行](media/archive/mac/d1h-mj-eight.mp4)

橙色是目标，绿色是仿真结果。只给前速和偏航角速度时，偏离路线不会自动纠正。--guidance 使用仿真的机身位置和航向修正指令。它需要额外的位姿信息。--residual 则让网络在手写平衡反馈上为每个轮子增加最多 1 rad/s 的修正。两个开关分别影响指令和电机动作。

| 双移线控制方式 | 平均位置误差 | 终点误差 |
|---|---:|---:|
| [反馈控制，无位姿修正](media/archive/mac/d1h-mj-ref.mp4) | 20.27 cm | 33.10 cm |
| 反馈加学习修正，无位姿修正 | 33.22 cm | 38.95 cm |
| [反馈控制，带位姿修正](media/archive/mac/d1h-guided-feedback.mp4) | 3.74 cm | 2.04 cm |
| [反馈加学习修正，带位姿修正](media/archive/mac/d1h-guided-actor.mp4) | 4.32 cm | 3.21 cm |

本机种子 42，12 个环境各采 400 步，使用反馈与小幅探索。训练 900 次世界模型、200 次策略。留出环境中固定一批窗口的第八步前速 MAE 从 0.0394 降至 0.0070 m/s。四组都跑完 600 步。学习修正在这组测试中未超过基线。下一项实验建议随机改变初始倾角和摩擦，再用独立种子测试。

## 五、数据兼容与限制

新生成的 PT 文件需和同名 .meta.json 一起移动。启动时检查散列和来源，阻止教学数据、不同仿真器、旧腿部执行器和当前配置意外混用。旧文件没有元数据时仅在确认来源后使用 --trust-old。没有来源标记的旧文件无法自动确认配置。旧 NP3O 的 --teacher 单独走 Isaac Lab 接口，不覆盖其历史观测中的指令。新增的 Isaac Lab 参考评估分支尚未在 Linux 验证。

本次 MuJoCo 实验是理想 PD 近似，未完整模拟电机速度限制、驱动延时、传感器噪声与真实接触。跳跃时间针对固定障碍位置手工调整，没有地形感知或自动选点。不能视为自主越障、真机性能或论文复现结果。不要向实体机器人下发这些动作。
