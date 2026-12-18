# Mac 设计实验，Linux 复核

只看结果请打开[训练日志](../TRAINING_LOG.md)。设计时先做下面的检查。旧 Mac 的 URDF 与 EGG 质量、惯量和碰撞体不同，不能混用。

## 首次准备

1. 在 Mac 新仓库根目录运行 git pull。使用独立 Python 3.11 环境，安装 torch、numpy、matplotlib、Pillow 和 `mujoco==3.16.0`。旧 Mac 环境是 3.17.0，建议保留它做历史回归。Linux 直接复用 env_isaaclab。
2. 资源不随 Git 分发。若没有完整同级 EGG 资源，从 Linux 私下复制 experiments/egg-d1h.zip 到 Mac 下载目录。可用 `python3 scripts/check_env.py --export-assets experiments/egg-d1h.zip` 生成新包，不覆盖已有文件。
3. 在 Mac 当前 Python 环境执行以下命令。已具备同级资源可跳过导入。

```bash
unset DDT_MODEL_DIR
python3 scripts/check_env.py --import-assets "$HOME/Downloads/egg-d1h.zip"
python3 scripts/check_env.py
bash scripts/train_all.sh --dry-run
```

查找顺序为 DDT_MODEL_DIR、同级 DDT_Lab_EGG/ddt_ros2_control/urdfs、导入的 experiments/assets/urdfs。若同级资源错误，显式指定 `export DDT_MODEL_DIR="$PWD/experiments/assets/urdfs"`。核对 12 个文件、引擎版本、模型和指令轨迹。检查失败先修正路径，勿改散列迁就本机。

## 每次设计

- 写明想验证的能力、控制器、单位、成功与失败判据。一次只改一个变量，先用固定种子 42。共享基准见 [d1h.json](../configs/d1h.json)，物理步 2 ms、控制步 20 ms，左右各髋、大腿、小腿位置和轮速。不要为某台机器修改基准。
- 例如探索 16 cm 栏杆，运行 `python3 -m supermimic.challenge high --height .16 --out experiments/mac-high16`，用新目录。它只跑手写示范。记录碰杆、侧偏、速度超限，保留失败。跨机比较指标和容差，勿要求长轨迹逐位一致。
- 把参数、命令和结论写入 AI_TODO.md，提交代码后由 Linux 复核。权重、资产和原始数据留本地。Mac 尚待实际验证。

## Linux 正式运行时

在 Bash 中先执行 `source scripts/setup_env.sh` 和 `python scripts/check_env.py --isaac`。后者额外检查包、GPU 和 ddt_lab 来源。以下一键流程用于 EGG MuJoCo 四项，Isaac 平地仍按交接卡单独运行。

- 训练获准后用 `bash scripts/train_all.sh --seed 42`。先验收三份示范，再训练六关节和崎岖路策略。默认另建 experiments 子目录。
- `bash scripts/evaluate_all.sh` 只评估最近一键训练生成的模型。跨设备须自行复制两份可信权重，显式指定 `bash scripts/evaluate_all.sh --legs experiments/six005/round1.pt --rough experiments/rough004/round1.pt`。
- 两个入口均支持 --dry-run 和 --out 新目录。run.json 记录环境与配置，summary.json 汇总四项，失败返回非零。单种子标准场景不能代表泛化。
