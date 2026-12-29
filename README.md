# DDT_Lab_SuperMimic · 从鱼书到 D1H

[当前任务](STATUS.md) · [历史任务](docs/task-history.md) · [交接卡](AI_TODO.md)

切换任务时，先将旧任务追加到历史任务文档，再更新当前任务。

[J94 实验设计与执行交接](docs/13_J94实验设计.md) · [预注册参数](configs/j94-design.json) · 仅设计，尚未运行

[J93 起跳与转体实验](docs/12_J93起跳与转体.md) · [D 组回放](docs/media/j93d-turn.mp4) · [配对测试数据](docs/j93-results.csv)

[J92 实验与独立评测](docs/11_J92落地与转体.md) · [原地落地对照](docs/media/j92-landing.mp4) · [90° 转体对照](docs/media/j92-turn.mp4)

[2026-12-29 · 前进跳跃转体 90° 实验](docs/10_跳跃转体90.md) · [无噪声回放](docs/media/j91-seed43-clean100.mp4)

[Mac 实验指南](docs/Mac实验指南.md) · [统一配置](configs/d1h.json)

[训练日志 · 四项成果与视频](TRAINING_LOG.md) · [视频索引](docs/media/README.md) · [AI 持续待办与 Linux 交接](AI_TODO.md) · [协作入口](AGENTS.md)

先做一个实验。机器人只跳了 4 cm，目标是 10 cm。程序怎么知道该加多大力度？弄懂这一步，再看它怎么学会预测未来八步。

## Linux · 四项学习回放

[![六关节目标跟踪与崎岖路差动控制](docs/media/images/egg-learned-worlds.png)](docs/media/egg-learned-worlds.mp4)

[同步原速与慢放](docs/media/egg-learned-worlds.mp4) · [第九课：六关节学习、扰动对照和复现](docs/09_六关节学习与四项回放.md)

前三项由同一个策略根据参考状态和当前偏差输出六个关节目标，第四项沿用第八课差动策略。轮速平衡保留手写反馈。标准任务通过，跨栏对障碍位置仍敏感。

## Linux · 可微世界模型训练

[四项示范同步视频](docs/media/egg-worlds.mp4) · [三组控制器同步对比](docs/media/egg-learning.mp4) · [第八课：训练与复现](docs/08_崎岖路学习实验.md)

[![崎岖路三组实测横滚](docs/media/images/egg-learning.png)](docs/media/egg-learning.mp4)

在六条新路面上，三个训练种子的差动屈膝策略均通过 6/6。学习部分控制左右腿屈膝差，轮速平衡和基础站姿仍为手工控制。以下四项视频是手工示范。

## Linux · D1H 六关节协调实验

[第七课：实测与失败案例](docs/07_Linux四项挑战.md) · [15 cm 跨栏](docs/media/demos/egg-high.mp4) · [两级 14 cm 台阶](docs/media/demos/egg-double.mp4) · [净高 41 cm 穿杆](docs/media/demos/egg-duck.mp4) · [崎岖地形](docs/media/demos/egg-rough.mp4)

[![D1H 跨栏与六关节实测角度](docs/media/images/egg-high.png)](docs/media/demos/egg-high.mp4)

使用同级 EGG 资产，在 Bash 中执行 `source scripts/setup_env.sh && bash scripts/challenges.sh --video`。四项使用定时动作与反馈控制，固定初态下在 MuJoCo 通过。Isaac Lab 学习策略的平地双移线完成率仍为 0/8。

## Mac 上的 MuJoCo 实验（历史版本，URDF 与 EGG 不同）

[四场景同步视频](docs/media/archive/mac/d1h-worlds.mp4) · [操作与实验报告](docs/06_Mac仿真实验.md) · [动作记录](docs/references)

[![D1H 跳越横栏](docs/media/archive/mac/d1h-hurdle.png)](docs/media/archive/mac/d1h-hurdle.mp4)

| [连续台阶](docs/media/archive/mac/d1h-stairs.mp4) | [跳上平台](docs/media/archive/mac/d1h-platform.mp4) | [跨栏](docs/media/archive/mac/d1h-hurdle.mp4) | [浅沟](docs/media/archive/mac/d1h-gap.mp4) |
|---|---|---|---|
| 每级 2 cm，共五级 | 平台高 12 cm | 栏高 12 cm | 沟宽 18 cm |

在 Mac 运行 `bash run_mujoco.sh` 可重跑七项仿真。运行 `bash scripts/mj_learning.sh` 可训练一个轮速修正网络并对照手写基线。障碍演示使用定时动作和平衡反馈，不代表学习策略已自主完成越障。

[双移线](docs/media/archive/mac/d1h-guided-feedback.mp4) · [原地转向](docs/media/archive/mac/d1h-mj-spin.mp4) · [8 字绕行](docs/media/archive/mac/d1h-mj-eight.mp4) · [3 cm 台阶失败案例](docs/media/archive/mac/d1h-stairs-3cm.mp4)

## D1H 参考动作 · 双移线

[打开 12 秒参考视频（MP4）](docs/media/trajectory/d1h_s_reference.mp4) · [下载 50 Hz 指令（CSV）](docs/references/d1h_s_reference.csv) · [生成脚本](scripts/reference_s.py)

[![D1H 双移线俯视目标轨迹和两条指令曲线](docs/media/trajectory/d1h_s_reference.png)](docs/media/trajectory/d1h_s_reference.mp4)

先看橙线。第 2～4 秒左转，第 4～8 秒向右转，第 8～10 秒向左回正。第 6 秒航向角经过零，机器人此时仍在右转。绿线表示前进速度，最后一秒保持静止。图标只表示位置和朝向。

这是按理想平面运动积分得到的目标。视频为 25 fps。CSV 每 20 ms 一行，第 0～599 行可依次作为 600 个控制步，最后一行记录 12 秒终点。前进速度 vx_m_s 和转向角速度 yaw_rate_rad_s 对应策略的两维目标，侧向速度为零。x_m、y_m、yaw_rad 是以起点为原点的参考位姿。训练仍使用随机指令。play 已通过 --reference 接入 CSV，MuJoCo 评估见第六课。

重建时执行 `python scripts/reference_s.py`，需要 Pillow 和支持 rawvideo、libx264 的 FFmpeg。可用 FFMPEG 指定可执行文件，用 CJK_FONT 指定中文字体路径。

## 在这台 Mac 上开始

```bash
cd "/Users/chenzhibin/文件/资料/科研/project/DDT_Lab_SuperMimic"
bash start_mac.sh
```

脚本使用本机已有的 mujoco_env Python，依次打印梯度表、训练小模型并生成 experiments/lesson-*/prediction.png。每次运行都写新目录。其他电脑可用 PYTHON 指定安装了 PyTorch 和 Matplotlib 的解释器。无需联网或下载权重。

| 顺序 | 读什么 | 做完能回答的问题 |
|---|---|---|
| 1 | [从一个参数到连续八步](docs/01_第一堂训练课.md) | 为什么梯度是负数？怎么看预测图？ |
| 2 | [跟着代码读一轮训练](docs/02_读懂训练.md) | 谁在更新？数据从哪里来？ |
| 3 | [Linux 上的 D1H 实验](docs/03_Linux实操.md) | 怎么采集、训练、验证和续训？ |
| 4 | [研究记录与对比](docs/04_研究设计.md) | 哪些结果能用来比较算法？ |

## 范围

这是以 [DDT_Lab_EGG](https://github.com/chenbinzhiegg/DDT_Lab_EGG) 的 732281f1ec607b3d08b48fa4512d6b4b6f8e1706 为基础独立开发的平地速度跟踪研究原型。保留 source、scripts 和原始文档，新增 supermimic 包。原项目的 [中文安装记录](README_zh.md) 和 [英文说明](BASELINE.md) 描述 NP3O。原 Isaac Lab 跳跃任务仍属于 NP3O。

借鉴 [SuperMimic 论文](https://arxiv.org/abs/2610.28480) 的短时可微推演与交替训练思想。这里使用简化的状态残差网络、速度命令、短时回报和目标价值网络。没有复现官方 G1 动捕跟踪、完整的动力学表示或论文算力结果。没有实体机部署接口。

Linux 已完成 8 环境小规模验证，策略仍频繁终止。请先读 [Linux 适配与验证报告](docs/05_Linux验证报告.md)，尤其是旧平地权重与执行器的差异。
