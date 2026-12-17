# 第三课 · 第一次在 Linux 上训练 D1H

按小实验逐步检查。命令默认从新项目根目录运行。所有 --out 指向新目录，重跑请改名，避免覆盖结果。默认无界面。初始规模为了排查问题而设，训练量不足以断言是否收敛。

## 1　确认仿真器能找到机器人

沿用原来能运行 NP3O 的 Linux 环境。假定两个项目在同一父目录。

```bash
conda activate env_isaaclab
cd DDT_Lab_SuperMimic
export DDT_MODEL_DIR="$(cd ../DDT_Lab_EGG && pwd)/ddt_ros2_control/urdfs"
export PYTHONPATH="$PWD/source/ddt_lab:${PYTHONPATH:-}"
ls "$DDT_MODEL_DIR/d1h_description/urdf/robot.urdf"
python -c 'import torch; print(torch.__version__, torch.cuda.is_available())'
nvidia-smi
```

如果原项目用的是别的资产目录，将 DDT_MODEL_DIR 改到包含 d1h_description 的目录，保留相邻 mesh 和其他机器人描述包。变量只对当前终端生效。原始安装依赖见 [安装记录](../README_zh.md)。不需要重新安装另一套 CUDA。只读取自己信任的模型和数据。

## 2　零权重冒烟测试

```bash
python -m supermimic collect --envs 8 --steps 64 --out experiments/raw
```

用接近零的随机初始策略加小幅探索，收集 512 次交互。第一次看到机器人倒下很正常。检查 data.pt 是否存在。此时的 vx_mae 是机器人速度与指令的差距。带步数的 vx_mae_8 才是网络预测与记录的差距。

有旧平地权重时可另做一次采集。把下面路径替换为实际文件。先确认是同一版本的 D1H 平地 NP3O。

```bash
find ../DDT_Lab_EGG/logs -name '*.pt'
TEACHER=/实际路径/model_3000.pt
python -m supermimic collect --teacher "$TEACHER" --envs 32 --steps 256 --noise 0.04 --out experiments/expert
```

## 3　拆开训练，先学物理，再学控制

以下命令不启动 Isaac Lab。Mac 也能做，先激活 mujoco_env，并将 DATA 设为第一课打印的实验目录下的 demo.pt。离线默认用 CPU，Linux 可加 --device cuda:0。

```bash
DATA=experiments/raw/data.pt
python -m supermimic world --data "$DATA" --rounds 3 --out experiments/wm
python -m supermimic eval --data "$DATA" --resume experiments/wm/last.pt
python -m supermimic.plot experiments/wm
python -m supermimic policy --data "$DATA" --resume experiments/wm/last.pt --rounds 2 --out experiments/pi
```

先看 wm 的 prediction.png，若八步预测严重偏离、数值发散，先增加数据覆盖、缩短 horizon。policy 只在模型里练习，可能利用模型的预测漏洞。不要用教学数据训练的权重控制机器人。

## 4　让策略回到仿真器收集新数据

以下两条任选一种。train 默认每轮采数据、更新世界模型、更新策略和价值网络。第一条不需要旧策略。第二条只在首轮让老师采集，之后使用新策略，保留最近若干轮的数据。老师不会直接覆盖新策略权重。

```bash
python -m supermimic train --envs 32 --steps 128 --rounds 5 --out experiments/scratch
python -m supermimic train --teacher "$TEACHER" --envs 32 --steps 128 --rounds 5 --out experiments/warm
```

继续训练时指定 --resume，恢复网络和 Adam 状态。仿真、随机数和 CPU 回放会重新开始，属于分段续训。也可以加载上一步 pi 的 last.pt。

```bash
python -m supermimic train --resume experiments/scratch/last.pt --rounds 10 --out experiments/continued
```

| 参数 | 先怎么理解 | 调参建议 |
|---|---|---|
| --envs | 同时跑几台机器人 | 8 GB 先从 8 或 32 开始，查看 nvidia-smi |
| --steps | 每台连续采多少步 | 128 步约 2.56 秒，至少覆盖 horizon |
| --batch | 一次抽多少段 | 默认 128，显存紧张试 32 |
| --horizon | 每次连续预测多少步 | 默认 8，先试 4 再试 8 |
| --updates | 每轮各做多少次参数更新 | 默认 50，查错试 2 |
| --replay | CPU 最多保留几轮采集块 | 默认 8，内存紧张可调低 |
| --noise | 采集时的探索强度 | 默认 0.12，play 自动关闭 |
| --width | 网络隐藏层宽度 | 默认 128，加载时沿用权重的宽度 |

## 5　评价真实仿真表现

```bash
python -m supermimic play --resume experiments/scratch/last.pt --steps 1000 --seed 71 --out experiments/play_s
python -m supermimic play --teacher "$TEACHER" --steps 1000 --seed 71 --out experiments/play_t
python -m supermimic.compare experiments/play_s experiments/play_t
```

需要观察画面可在有图形桌面的 Linux 机器上额外加 --gui。没有老师就只跑第一行。play 使用训练环境的随机指令和扰动，关闭额外动作噪声。选择相同 seed 有助于复查，但不同策略重置时刻可能不同。

## 6　卡住时

- No module named torch 或 isaaclab。检查 which python 和当前 conda 环境。Mac 只用离线命令。
- 找不到 robot.urdf。检查环境变量，确认是 urdfs 目录，确认网格存在。
- 权重 shape mismatch。检查是不是 D1H 平地的 NP3O 文件。--teacher 读原权重，--resume 读本项目 last.pt。
- 没有连续有效片段。检查摔倒频率和初始状态，再将 horizon 降到 2 排查。
- CUDA out of memory。关闭图形界面，先减 envs，再减 batch 和 horizon。若仿真器自身已占满显存，改用 collect 后离线 world 和 policy。
- FileExistsError。更换 --out 或省略它让程序自动生成新目录。
