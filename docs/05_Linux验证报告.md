# 第五课 · D1H Linux 环境适配与验证

2026-12-17（上海时间启动）｜EGG 732281f｜任务 DDT-Velocity-Flat-D1H-v0

**链路已跑通，新策略还不能稳定行走。** 在默认执行器下，新策略 2048 次交互终止 66 次。旧 NP3O 在训练时的执行器下表现明显好于直接移植。主实验只使用当前执行器的从零数据，旧权重单独评估。这里只验证计算和仿真链路，不用于真机。

## 1　环境和排错

Ubuntu 22.04.5 LTS，RTX 5070 Laptop 8151 MiB，驱动 580.196.07，env_isaaclab Python 3.11.17，Torch 2.7.0+cu128，Isaac Sim 5.1.0.0，Isaac Lab VERSION 2.3.2（扩展 0.54.4）。未安装依赖或改动系统。EGG 的 source 与新项目分开，原仓库前后 git status 均干净。两边中文说明和原排错、跳跃文档相同，原英文 README 对应新项目 BASELINE.md。

- 沙箱 nvidia-smi 无法通信，宿主 nvidia-smi 和 CUDA 张量成功。检查 GPU 存档时，CPU 沙箱默认反序列化报错，加 map_location="cpu" 后通过，训练入口已有该参数。无界面 GLFW 警告未阻止 PhysX 步进。
- 只激活 Conda 时 find_spec 指向 EGG。用 Bash 在新项目根目录 source scripts/setup_env.sh，脚本复用 env_isaaclab，将新源码放在搜索路径首位，按脚本所在位置解析同级资产，允许显式覆盖 DDT_MODEL_DIR。lab.py 还会核对实际导入文件，检查 d1h_description/urdf/robot.urdf 的网格路径，11 个 mesh 引用均存在。启动日志应显示 DDT_Lab_SuperMimic/source 下的包。
- 既有 7 项 CPU 测试通过。增加冻结模型下末步奖励到首步动作的梯度、不同预测长度测试，并加强复用终止缓存的测试，最终 9/9。原采集保存 term 引用，若仿真器原地复用会改写过去记录，现逐步 clone。

## 2　先看数据，再选 Teacher

用 `find ../DDT_Lab_EGG/logs -name '*.pt' | cut -d/ -f5 | sort | uniq -c` 统计，平地 114、崎岖 0、跳跃 177、跳跃旋转 312，共 603 个文件，含导出件。按任务和迭代数选下方 model_10000.pt，未逐个评测排名。原文件只读。该文件包含 model_state_dict、optimizer_state_dict、iter、infos。原 OnConstraintPolicyRunner.load 关闭优化器恢复，get_inference_policy 实测通过。

每个环境输入 [10,33]，每帧为角速度3、重力3、指令3、位置8、速度8、上次动作8。取最新帧和此前5帧，165→128→64 后得到16维隐变量和3维速度，拼成52→512→256→128→8，价值和成本网络输入54。新模型的 last.pt 有 model、opts、width、round，不能互换。

|种子42，8×256，无额外噪声|前速 MAE m/s|偏航角速 MAE rad/s|终止次数|
|---|---:|---:|---:|
|Teacher 当前执行器|0.7312|3.0751|70|
|同一 Teacher，--legacy-flat|0.1702|0.1752|0|

检查同一训练目录 params/env.yaml 发现原腿部 DCMotor 为 Kp 40、Kd 1，力矩上限和饱和值80，速度上限20。当前隐式腿部为髋600、大腿及小腿400、Kd 8，限幅80和20。轮子均为隐式速度控制，Kp 0、Kd 0.6，限幅20和30。新增开关仅替换当前环境实例的腿部配置。compare 拒绝跨配置比较。旧配置在跳跃文档 E0 有腿部响应不足的历史风险，零终止不能证明每个关节正确出力。Teacher 两种配置的原始动作绝对峰值分别达121和97，远超新策略范围，不能直接作为同分布示范。优先用旧配置复查基线，勿混用两个执行器的数据或检查点。

## 3　从传感器到梯度

- 每 4 个 0.005 s 物理步执行一次动作。状态 [N,24] 依次是机体系线速度 m/s、角速度 rad/s、重力单位向量各3维，相对环境原点的世界系高度1维 m，左右腿绝对角度6维 rad、角速度6维、两轮角速度2维 rad/s。目标 [N,2] 是前速和转速，横向指令置零。评分用机身角速度 z 分量，倾斜时与世界航向角导数有差别。
- 环境实测动作 [N,8] 按 FL、FR 各 hip/thigh/calf/foot 排列。每侧前三项乘 0.25/0.5/0.5 rad 加默认角度，第四项乘5 rad/s。新策略 tanh 后每侧限幅 [1,1,1,4]，探索噪声在其后加入。记录的是传给环境的原始动作，非最终力矩。
- s、next 为 [N,T,24]，a 为 [N,T,8]，goal 为 [N,T,2]，done、term 为 [N,T]。三个采集文件均有限，next[:, :-1] 与 s[:, 1:] 完全相等。自动重置的 next 已属于新回合，done 合并超时和终止，含该步的窗口整段排除。term 单独用于计数。每块采完转 CPU，按环境拼接，最近最多8块，短块组装时仍占 GPU。8台中7台训练、1台留出，raw 的10步有效窗口分别579和85。
- 世界模型输入归一化状态和动作共32维，预测24维残差，重力重新归一化。只用首帧真值，之后递归预测。损失为按尺度归一化的多步均方误差。原评估只给首尾，现按长度额外报告5、8、10步，plot 可读 eval 的 resume，用相同种子和批量画平均绝对误差和单条轨迹。
- Actor 和 Critic 输入26维，输出8和1。固定短期指令，奖励用指数跟踪项及姿态、高度和动作平方惩罚，均可微。冻结 world 权重仍保留预测对动作的导数。末端目标价值参与反传，折扣0.98，倒推回报。Critic 用分离的输入与回报做平滑 L1 回归，目标网络每次向 Critic 移动2%。没有显式接触、跌倒终止或动力学历史，模型可能高估危险动作。策略直接看仿真速度和高度，与 NP3O 的信息条件不同。

## 4　执行记录

以下从新仓库根目录运行。输出目录已保留，复跑须换新目录并同步调整输入路径。默认 headless，训练种子42。宿主另用 `nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -lms 250` 逐阶段采样，用 time 计进程时间。

```bash
nvidia-smi
cat ~/Tools/IsaacLab/VERSION
source scripts/setup_env.sh
python -c 'import torch; print(torch.ones(1,device="cuda"))'
python -m unittest discover -s tests -v
TEACHER=../DDT_Lab_EGG/logs/np3o/d1h_flat/2026-12-11_16-36-08/model_10000.pt
python -m supermimic collect --steps 128 --envs 8 --out experiments/raw
python -m supermimic collect --steps 256 --noise 0 --teacher "$TEACHER" --envs 8 --out experiments/teacher
python -m supermimic collect --steps 256 --noise 0 --legacy-flat --teacher "$TEACHER" --envs 8 --out experiments/legacy
export MPLCONFIGDIR="$PWD/experiments/mpl"
python -m supermimic world --data experiments/raw/data.pt --horizon 10 --rounds 2 --updates 100 --batch 64 --out experiments/wm
python -m supermimic eval --data experiments/raw/data.pt --resume experiments/wm/last.pt --horizon 10 --batch 256 --out experiments/eval
python -m supermimic.plot experiments/eval
python -m supermimic policy --data experiments/raw/data.pt --resume experiments/wm/last.pt --rounds 1 --updates 20 --batch 64 --out experiments/pi
python -m supermimic train --resume experiments/pi/last.pt --steps 128 --rounds 2 --batch 64 --updates 20 --envs 8 --out experiments/joint
python -m supermimic play --resume experiments/joint/last.pt --steps 256 --seed 71 --envs 8 --out experiments/play
python -m supermimic play --teacher "$TEACHER" --steps 256 --seed 71 --envs 8 --out experiments/base
python -m supermimic.compare experiments/play experiments/base
```

|阶段|进程秒|run 内秒|整卡采样峰值 MiB|Torch 分配峰值 MiB|
|---|---:|---:|---:|---:|
|raw|16.57|3.709|2598|10|
|teacher|17.98|4.478|2610|20|
|legacy|16.35|3.643|2608|20|
|joint|17.48|6.416|2610|20|
|play|15.00|5.524|2600|11|
|base|16.39|4.493|2610|20|

整卡含桌面、Kit 和 PhysX，采样可能漏掉瞬时峰值。离线 world、policy 用 CPU，run 分别1.116、0.681秒。raw 为1024次交互，30次终止。world 的固定64窗口 batch 上十步前速 MAE 从0.350降到0.214。以下独立抽样仍使用同一留出环境，有放回抽256次，不代表256条独立轨迹。

|预测步|前速 m/s|机身角速 z rad/s|高度 m|左轮 rad/s|
|---:|---:|---:|---:|---:|
|1|0.1169|0.7659|0.0053|2.3042|
|5|0.1922|0.6726|0.0255|3.6762|
|8|0.2108|0.6865|0.0348|3.7198|
|10|0.2256|0.6685|0.0392|3.7536|

本机图见 [平均误差](../experiments/eval/mae.png) 和 [单条轨迹](../experiments/eval/prediction.png)。十步仅0.2秒，高度误差已近4厘米，转速误差偏大。policy 用8步，末次裁剪前梯度范数5.149，Critic 损失3.497。与 wm 比，世界模型最大参数变化0，Actor 0.00634，Critic 0.0210。联合训练两轮共2048次新交互，末次模型损失0.03744，梯度范数5.825。Adam 步数按世界模型、Actor、Critic 从 [200,0,0] 到 [200,20,20] 再到 [240,60,60]，验证了恢复。续训可把 train 的 --resume 换成 experiments/joint/last.pt 并指定新输出。随机数、仿真和回放重启，轮次日志局部计数。配置和输入散列见各目录 config.json，指标见 metrics.jsonl，实验目录被 Git 忽略。

|种子71，当前执行器|前速 MAE|转速 MAE|每千步终止|
|---|---:|---:|---:|
|新策略|0.7475|1.0713|32.23|
|NP3O|0.8097|3.1174|38.57|

两者都频繁终止，误差仅统计有效步。重置改变之后的指令序列，单种子不能证明优势。后续建议先测固定指令下关节目标与实际角度、接触和存活时长，再比较多种子。无老师直接 train；可选的辅助组在 train 加 --teacher 和 --legacy-flat，首轮才用老师，后续续训和 play 保持 --legacy-flat，对照组也用同样执行器。此次只测了老师采集，未跑该辅助组联合训练。

## 5　方法来源与差距

[论文摘要](https://arxiv.org/abs/2610.28480) 描述跨动作共享可微动力学模型、刚体仿真转移、联合训练和短时 BPTT。[官方项目](https://github.com/HybridRobotics/supermimic) 基于 mjlab 做人形全身运动跟踪。本项目仅借鉴训练思路，以二元速度指令替代动捕目标。24维残差网络、手工奖励和目标价值更新都是本地设计，未验证论文级复现或算力收益。

- [RadiantForever](https://github.com/RadiantForever/supermimic_wheelbipe) 为6动作轮腿任务，有早期老师混采。[akane020915 网络](https://github.com/akane020915/supermimic_d1/blob/main/supermimic_wheelbipe/networks.py) 和 [RadiantForever 网络](https://github.com/RadiantForever/supermimic_wheelbipe/blob/main/supermimic_wheelbipe/networks.py) 的策略默认历史10、目标编码32维，使用 RunningNorm。本地直接拼接指令，固定尺度，默认隐藏宽128。
- [sammyjan](https://github.com/sammyjan/supermimic_d1) 说明支持离线 PPO 数据和接触监督，本地只用在线 NP3O 采集或自采，未保存接触标签。[wzzhhh123](https://github.com/wzzhhh123/supermimic-d1h) 展示跳跃、台阶等技能，任务和评测目标不同。未运行外部仓库或核验其成绩。
