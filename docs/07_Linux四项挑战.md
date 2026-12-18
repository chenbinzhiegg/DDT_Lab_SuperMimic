# 第七课 · 让六个腿关节一起工作

2026-12-18，Linux，代码起点 e33e495。四个固定初态的 MuJoCo 场景都通过了。最明显的改进出现在崎岖路上，峰值横滚从 7.17° 降到 2.85°。跨栏时髋部张得太大会增加侧摆。另做的 Isaac Lab 平地学习实验完成率仍为 0/8。

## 看哪几个动作

|实测视频|动作与场景|实测左腿活动范围，髋 / 大腿 / 小腿|再加难的失败样例|
|---|---|---|---|
|[跳越横栏](media/demos/egg-high.mp4)|12 cm 提至 15 cm，2.52 s 起跳，空中外展和收腿，再屈膝缓冲|7.7° / 17.1° / 27.6°|16 cm 碰杆，轮速超限|
|[两级高台阶](media/demos/egg-double.mp4)|每级 14 cm，累计 28 cm，第一级长 1.40 m，2.60 和 4.02 s 两次蹬伸|11.4° / 18.3° / 39.3°|每级 15 cm 摔倒|
|[降身穿杆](media/demos/egg-duck.mp4)|净高 41 cm，基座降到 27.7 cm 后恢复，杆和立柱均无接触|10.6° / 21.7° / 44.0°|净高 38 cm 碰杆|
|[崎岖行驶](media/demos/egg-rough.mp4)|左右各 12 段，段长 18 cm，峰高 6.5 cm，连续 2.16 m|7.3° / 9.9° / 20.0°|峰高 7.5 cm 横向偏离 39 cm|

活动范围取 50 Hz 实际角度最大值减最小值。视频右上角显示相对初始站姿的有符号角度。轮底高度按轮心减半径估算，触杆以物理碰撞为准。峰高是最高地块离地面的高度，单个接缝的高度差更小。初版 10 cm 两级、净高 46 cm、峰高 3.5 cm 通过后才上调难度。这里测的是选定参数下的样例，尚未测得极限或随机初态成功率。

## 为什么原来显得僵硬

[控制器](../supermimic/challenge.py) 保留固定髋角对照组。原指令把两侧腿绑定，大腿只跟着小腿转一半。新版跳跃把外展、蹬伸、空中收腿和着地缓冲的时间分开，穿杆用平滑曲线下蹲。崎岖地面上，控制器读取重力投影和横滚角速度。左轮升高时左腿多弯一点，右腿少弯一点，抵消部分高度差。轮子继续负责前后平衡和差速转向。反馈用到仿真位姿，障碍位置和起跳时刻提前给定。

![崎岖地形目标角与实测角](media/images/egg-rough-joints.png)

|同场景对照|固定髋角|主动协调|
|---|---:|---:|
|跨栏最大横向偏移|5.1 cm|8.0 cm|
|两级台阶峰值轮速|26.18 rad/s|23.21 rad/s|
|穿过 41 cm 杆|碰杆|无接触|
|崎岖路峰值横滚|7.17°|2.85°|
|崎岖路峰值偏航|18.66°|16.16°|
|崎岖路最大横向偏移|11.9 cm|10.7 cm|
|崎岖路全程平均前进速度，含起停|0.574 m/s|0.562 m/s|

主动组同时改变多个关节，不能把提升全部归因于髋部。崎岖路轮速峰值 27.98 rad/s，已接近 30。跨栏外展目标从 0.14 减至 0.08 rad，并调整大腿偏置后，横向偏移从 12.7 降到 8.0 cm，仍高于固定组。手工试参用过这些场景，结果不能作为独立测试集成绩。

## 与 EGG 对齐到了哪里

原 Mac 示范的 URDF 散列以 ce7a6894 开头。EGG 为 2f97379a。以主体 F_base_link 为例，质量 8.446 和 9.158 kg，质心、惯量、碰撞盒不同。直接用 EGG 重放旧控制时四项均失败。新版固定使用同级 EGG 的 URDF、碰撞体、8 关节顺序和初始高度 0.50 m，轮半径 0.087 m。保留旧课程和旧模型构建路径。当前实验直接对齐 EGG 的隐式执行器配置，髋、大腿、小腿 Kp 为 600、400、400，Kd 为 8，轮速度增益 0.6。腿和轮力矩上限 80 和 20 N·m。EGG 原始 URDF 轮限值为 12，模拟时按其 Isaac 任务覆盖到 20。关闭自碰撞，清除额外被动关节摩擦与阻尼，避免和驱动项重复。该映射仍需通过双模拟器力矩、关节响应对照确认。

MuJoCo 3.16.0 每 2 ms 积分，Isaac 每 5 ms 积分，控制均为 20 ms。速度上限在 MuJoCo 中按观测峰值验收，未复制 PhysX 求解器的速度限制。固定初态下，325 次控制对应 3250 个物理步，输出 state [326,24]、qpos [326,15]、control 和 action [325,8]。control 按左右各三腿位置 rad 和一轮速度 rad/s 排列，action 按默认角和尺度逆变换，仅用于记录。不能直接送到真机或当作平地学习数据。

验收要求机身向上分量至少 0.7、高度至少 24 cm、横向不越 ±30 cm、无机身着地或腿轮速度超限。末尾 0.2 s 内双轮目标地面支撑比例至少 80%，前速绝对值不高于 0.1 m/s，向上分量至少 0.97。两轮最终超过 1.9 m（栏或杆）或 3 m（台阶或崎岖路）。第一级双轮有效支撑累计至少 0.1 s，终点停在第二级。每次加难都要检查 result.json 中的 failures。

## 复现

从仓库根目录运行。脚本把各次结果放进新的 experiments 目录。渲染用 EGL、中文字体和 FFmpeg，省略 --video 可只生成数据和关节图。

```bash
source scripts/setup_env.sh
python -m unittest discover -s tests -v
bash scripts/challenges.sh --video
RUN="experiments/check-$(date +%s)-$$"
for t in high double duck rough; do
    python -m supermimic.challenge "$t" --baseline --out "$RUN/$t"
done
python -m supermimic.challenge high --height .16 --out "$RUN/high16"
python -m supermimic.challenge double --height .15 --out "$RUN/double15"
python -m supermimic.challenge duck --height .38 --out "$RUN/duck38"
python -m supermimic.challenge rough --height .075 --out "$RUN/rough75"
```

旧示范复核需显式选同散列模型。两次测试各运行 17 个用例，分别跳过另一种资产对应的测试类。合计覆盖 21 个不同用例。原 Mac 的 325 步开环末帧误差超过 1e-4，在隔离目录使用 3.17.0 仍能复现。第 50 步附近误差约 5e-14，第 300 步附近约 0.009。微小数值差异在不纠偏的平衡系统中逐渐放大。改为每步从记录的姿态与速度恢复，检查全部 325 个单步转移，最大绝对误差约 7.1e-15。另保留同机连续开环重放测试。跨机长开环逐点一致性仍未达到。

```bash
DDT_MODEL_DIR=../archive/ddt_ros2_ws2/src/ddt_ros2_control/urdfs python -m unittest discover -s tests -v
python scripts/plot_joints.py docs/references/hurdle.npz experiments/hurdle-old.png
```

## Linux 交接 L01 和 L02

RTX 5070 Laptop 8151 MiB、Python 3.11、Torch 2.7.0+cu128、Isaac Sim 5.1、Isaac Lab 2.3.2。按 [交接卡](../AI_TODO.md) L02 顺序执行，输出 experiments/linux-003。采集使用新仓库源码、当前执行器、种子 42，8×128 步，30 次终止。数据和三份模型散列均匹配 isaac-current。对 joint/last.pt 加 --legacy-flat 被拒绝。离线绘图首次遇到 Torch ApproximateClock 非单调断言，使用 taskset -c 2 python -m supermimic.plot experiments/linux-003/eval 重试通过，生成两张图。未修改系统时钟或驱动。

|预测步|前速 MAE m/s|角速 z MAE rad/s|高度 MAE cm|左轮 MAE rad/s|
|---|---:|---:|---:|---:|
|1|0.117|0.766|0.53|2.30|
|5|0.192|0.673|2.55|3.68|
|8|0.211|0.686|3.48|3.72|
|10|0.226|0.669|3.92|3.75|

两轮联合训练 run 内 6.076 s，末轮模型损失 0.03744，Actor 梯度范数 5.825，整卡每 250 ms 采样最高 2782 MiB。双移线 play 种子 71，600 步 × 8 环境，整个运行 160 次终止，首回合有效步各为 42、32、33、29、38、24、34、21，共 253。核对 track.csv 每条时间对应下一状态和当步指令，首次重置写无效行后截断。完成率 0%，11.28 cm 路径误差只覆盖最初不足一秒，不能用于评价完整双移线。四项障碍尚未移植到 Isaac，当前手工控制结果不能当作 SuperMimic 学习策略的成绩。
