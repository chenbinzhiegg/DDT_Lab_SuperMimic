# D1H SuperMimic · 持续研究待办

## 交接卡

| 字段 | 当前内容 |
|---|---|
| 更新 | 2026-12-29 · Linux · 第 015 次交接（按用户指令再次暂停并更新仓库） |
| 当前目标 | J94 按 SuperMimic 可微世界模型实现自主起跳时序、屈膝缓冲与落地制动；当前按用户指令暂停实验并交接 |
| 正在做 | 无。训练已全部停止并经进程表与 nvidia-smi 核实无残留（GPU 计算进程为 0）。代码在 `methods/j94/`，单测 34/34 通过；无后台任务 |
| 下一项 | 未经用户恢复指令不得启动训练。恢复后先排查在线训练 NaN 根因（探索噪声下回合过短、`r_wait` 历史最大偏航平方惩罚在想象中滚雪球），按设计 §3.3 如需改奖励必须换设计版本并保留本次失败版本对照，不得直接原样重跑 3000 轮。详见 [训练日志 J94 节](TRAINING_LOG.md)。保留 O07、L03 |
| 当前限制 | 正式训练未完成且首次尝试失败：J94-full 种子 42 在 u=163 因 NaN 报错退出（无候选），种子 43/44 在 u=413/435 人工暂停（仅有第 250 轮候选 `cand_0250.pt`，末轮严格通过率均 0，回合平均仅活 4–9 控制步）；R4 正式训练未启动（仅 105 轮冒烟）。无开发选模、独立终测、T1–T3 因果结果、EGG 平行验证、视频或报告。预热的 R3 基线本身闭环也未达标 |
| 版本依据 | 015 基于基点 5153725（本轮修复与新评测模块合为一次提交推送）；[预注册参数](configs/j94-design.json) 与 EGG 均未改 |
| 接续提示 | 读取 AGENTS.md 和 AI_TODO.md，按交接卡继续 SuperMimic。先检查环境，完成可验证的任务，更新待办和实验记录。 |

最终目标是让 D1H 用学到的动力学模型优化策略，逐步跟踪平地指令和障碍动作。用户希望边做边学。每次解释一个现象，指出对应代码和可复现实验。

## 已知事实与边界

- [x] M01　保留同级 DDT_Lab_EGG 的 NP3O 基线。Linux 旧版以 8 个环境完成采集、世界模型、BPTT、联合训练和回放。[原始报告](docs/05_Linux验证报告.md)
- [x] M02　定位执行器差异。旧平地 Teacher 在相同 2048 步中，当前执行器终止 70 次，旧配置终止 0 次。旧腿部 DCMotor 可能出力不足，需实测，不能据此宣称算法提升。
- [x] M03　Mac MuJoCo 完成双移线、原地转向、8 字和四种障碍。双移线加位姿反馈后，手写控制平均误差 3.74 cm，神经网络残差组 4.32 cm，学习修正尚未超过基线。[复现实验](docs/06_Mac仿真实验.md)
- [x] M04　[四组 NPZ 示范与场景参数](docs/references/) 已记录。五级 2 cm 台阶、12 cm 平台、12 cm 栏杆、18 cm 宽浅沟在固定初态下通过。3 cm 台阶失败。障碍演示用定时动作和平衡反馈，没有学习自主选点。
- [x] M05　Mac 已通过 16 项测试，包含示范控制重放以及重置窗口隔离。Linux 测试记录要单列跳过项。

## Linux 首次接手

### L01　核对环境

在新仓库根目录用 Bash 执行。逐段检查输出。如果缺少新版文件，先确认分支和 Mac 端同步情况，保留两端未提交改动。

```bash
git status -sb
git log -3 --oneline
ls AGENTS.md AI_TODO.md supermimic/{mj,protocol,track}.py docs/references/hurdle.npz
source scripts/setup_env.sh
nvidia-smi
python -c 'import sys, torch; print(sys.executable, torch.__version__); print(torch.ones(1, device="cuda"))'
python -m unittest discover -s tests -v
python -m supermimic --help
```

历史环境为 Ubuntu 22.04、RTX 5070 Laptop 8 GB、Isaac Sim 5.1、Isaac Lab 2.3.2、env_isaaclab。实际以检测为准。启动脚本优先使用同级 DDT_Lab_EGG/ddt_ros2_control/urdfs。若仅缺 MuJoCo，记录跳过项目，继续 Isaac 验证。

### L02　新版最小闭环

以下是待执行命令，不是实验结果。同一终端执行，每一步成功后再继续。输出目录不复用。随机初始策略可能很快摔倒，先排查数据质量。

```bash
RUN="experiments/linux-$(date +%Y%m%d-%H%M%S)-$$"
echo "$RUN"
python -m supermimic collect --backend isaac --envs 8 --steps 128 --out "$RUN/raw"
python -m supermimic world --data "$RUN/raw/data.pt" --rounds 2 --updates 100 --batch 64 --horizon 10 --out "$RUN/wm"
python -m supermimic eval --data "$RUN/raw/data.pt" --resume "$RUN/wm/last.pt" --batch 256 --horizon 10 --out "$RUN/eval"
python -m supermimic.plot "$RUN/eval"
python -m supermimic policy --data "$RUN/raw/data.pt" --resume "$RUN/wm/last.pt" --rounds 1 --updates 20 --batch 64 --out "$RUN/pi"
python -m supermimic train --backend isaac --resume "$RUN/pi/last.pt" --envs 8 --steps 128 --rounds 2 --updates 20 --batch 64 --out "$RUN/joint"
python -m supermimic play --backend isaac --resume "$RUN/joint/last.pt" --envs 8 --seed 71 --reference docs/references/d1h_s_reference.csv --out "$RUN/play"
```

检查导入位置是新仓库的 source/ddt_lab。查看 config.json、metrics.jsonl、track.csv、误差图以及权重旁的 .meta.json。确认数据和模型属于同一执行器，记录第 1/5/8/10 步误差、终止次数、连续有效步数和完成率。摔倒后不可将重置位置拼入同一条轨迹。即使跑完命令，完成率为零也要明确报告。若没有有效窗口，先检查终止原因，短窗口仅用于诊断。

## 新实验优先级（Linux 003 开跑前制定）

先 O04 再 L02。使用 EGG 当前隐式执行器作为对齐目标。Mac 旧示范只作回归。固定初态验收后再变高度，记录失败。四项依次是跨 15 cm 横栏、连续登两级 10 cm 台阶、主动下蹲穿净高 46 cm 横杆、通过左右异高的 2.16 m 崎岖路。要求不摔倒、横向偏离不超过 30 cm、越过终点且双轮稳定停车。跨栏与穿杆不得接触，两级均需接触。检查腿轮速度越限，单列物理可行性。

## 任务队列

状态用 待办 / 进行中 / 受阻 / 完成 / 暂缓。ID 永久保留。以下验收条件是可调整的实验建议。

| ID | 状态 | 任务及验收证据 |
|---|---|---|
| L01 | 完成 | 完成上述环境检查。记录版本、显存、资源路径、测试通过与跳过数 |
| L02 | 完成 | 新版闭环跑通并记录指标。用错误执行器加载新权重应被拒绝。验证 play 的参考时间轴和首次重置截断 |
| L03 | 待办 | 确认旧 Teacher 来源，分别在两种执行器上记录固定控制指令、六关节目标与实际角度、力矩、轮速、接触和存活时长。选定主实验配置并说明理由 |
| L04 | 待办 | 在主配置采集多种速度、转向、扰动及失败数据。按独立运行或种子划分测试集，防止重复窗口泄漏。记录数据规模和指令分布 |
| L05 | 待办 | 比较当前残差 MLP、历史输入和接触监督。每次只改一项，同批测试轨迹上报告 1/5/10/20 步误差，并与保持初始状态不变的简单预测对照 |
| L06 | 待办 | 先检验静止和直行，再验证转向和双移线。依次测试 8、32、64 个环境的显存与吞吐。遇到频繁终止先定位原因，再扩大训练 |
| L07 | 待办 | 比较从零、Teacher 首轮采集和 NP3O。至少三个种子，独立测试，列出速度误差、每千步终止、完成率、仿真交互、训练时间和峰值显存。单列 Teacher 成本 |
| J94 | 暂缓 | 按用户 2026-12-29 第二次指令暂停并更新仓库。已完成：34 项单测、J93 99300 复现、示范库与逆 PD 报告、BC 预热（R3 闭环未达标）、修正事件标签后的 WM 重训与真实留出门禁（passed=true，四阶段分桶非空，统一去毛刺触地判据 MAE 7.17ms）；在线训练器修复后冒烟通过（梯度隔离审计干净）。未完成且首次正式训练失败/中断：J94-full 种子 42 于 u=163 NaN 报错退出（无候选），种子 43/44 于 u=413/435 人工暂停（仅 cand_0250.pt，严格通过率 0），R4 正式训练未启动；无选模、终测、T1–T3、EGG 平行验证与报告。恢复前必须先解决在线 NaN 与极短回合问题，详见 [训练日志](TRAINING_LOG.md) |
| O07 | 待办 | 引入障碍相对距离和小腿间隙，保留独立路面复核 |
| O06 | 完成 | 三项六关节学习、独立扰动评估与四项同步视频 |
| O05 | 完成 | 四项同步回放、低维差动训练、三种子新地形验证与控制器对比视频 |
| O04 | 完成 | 重新设计并在 EGG 模型验证四项挑战，保留旧版示范 |
| O01 | 进行中 | 已画旧四项关节和接触图，旧 NPZ 的轮底和相位仍待补。读取四份 NPZ，画关节目标、实际角度、轮底高度、接触和相位图。增加高度或初速变化，保留失败样本 |
| O02 | 待办 | 在 Isaac Lab 复建固定障碍并对齐坐标与接触判据。按 15 cm 跨栏、两级 14 cm、净高 41 cm、峰高 6.5 cm 左右崎岖路分级复测。记录与 MuJoCo 的差异 |
| O03 | 进行中 | 增加相位、障碍距离和高度目标，建立示范跟踪任务。用未见过的障碍位置和高度评估，通过率、触杆、落地恢复和越界分别统计 |
| R01 | 进行中 | 每个阶段将结论、失败原因和复现方式写入 docs，更新 README 索引，明确论文方法和本项目改动 |

## 容易踩坑的地方

1. 旧 NP3O 用 --teacher，新项目用 --resume。Teacher 路径见第五课，先确认实际文件和 params/env.yaml。旧 DCMotor 用 --legacy-flat，全程保持同一配置。
2. 复制 PT 时带上同名 .meta.json。缺元数据先核实来源，不能为了跑通盲加 --trust-old。续训恢复网络和优化器，回放、随机数及仿真状态会重新开始。
3. --controller feedback 与 --residual 只用于 MuJoCo。--guidance 使用额外位姿信息，单独分组。目前 --teacher 与 --reference 互斥，比较前先实现和验证一致的历史指令注入，或改用匹配的随机指令任务。
4. 示范 NPZ 不是平地 data.pt。不要把定时动作、模型内回报、仿真通过与真机结果混写。现阶段限仿真研究。

## 每次交接如何更新

切换任务时，先按 [AGENTS.md](AGENTS.md) 将旧任务追加到[历史任务](docs/task-history.md)，再更新 [STATUS.md](STATUS.md) 和顶部交接卡。

1. 开始时核对交接卡和实际文件，选最靠前的可执行项，标为进行中。没有 Linux 可先做 O01 或离线测试。
2. 完成一项后补证据。失败写明触发命令、错误、已尝试办法和下一步。遇阻继续处理独立项。新任务另分配 ID，不重排旧编号。
3. 在下方追加一条记录，更新顶部日期、设备、版本、下一项和正在运行的进程。若有训练在跑，写主机、PID、输出目录、最后轮次和如何确认进程存活，避免重复启动。
4. 原始日志和模型可留在各自主机的 experiments 下。摘要、配置、关键指标及复现命令写入版本化文档。结束前检查 git status 与 git diff --check。按 AGENTS.md 每轮修改结束后自动提交并推送一次，核对远端提交。

### 迭代记录（追加，保留历史）

**001 · 2026-12-18 · Mac**　整理已有实验和复现步骤。Mac 仿真、学习对照和 16 项测试已通过，历史 Linux 结果见第五课。下一项 L01。无后台任务。

**002 · 2026-12-18 · Mac**　加入每轮自动提交推送约定，整理 Mac 仿真、示范数据、视频与交接文件。Linux 接续仍从 L01 开始。无后台训练。

```text
编号 / 日期 / 主机 / 分支与提交 / 工作区改动
任务 ID / 状态 / 做了什么
复现命令或文档 / 随机种子 / 执行器 / 产物位置
实测结果 / 失败或跳过 / 与基线差异
未完成项 / 下次第一条命令 / 后台进程
```

**003 · 2026-12-18 · Linux main · 起点 e33e495**　L01/L02/O04 完成，R01 本轮已更新。详见[第七课](docs/07_Linux四项挑战.md)。执行 `source scripts/setup_env.sh && bash scripts/challenges.sh --video`，MuJoCo 3.16.0 固定初态 EGG 主配置四项均通过，实测记录 experiments/challenges-20261218-101653-44825，固定髋角对照 experiments/fixed003。保留加难失败样例。Mac 旧资产分开验证，跨机开环长重放漂移仍存在。Isaac 当前执行器种子 42/71，experiments/linux-003，首回合有效 253 步，双移线无完成，尚未移植四项。L03 第一条命令为 `grep -A36 actuators: ../DDT_Lab_EGG/logs/np3o/d1h_flat/2026-12-11_16-36-08/params/env.yaml`。无后台进程。

**004 · 2026-12-18 · Linux main · 起点 3fe98e8**　O05 完成，[复现命令和边界](docs/08_崎岖路学习实验.md)。EGG MuJoCo 3.16.0，训练种子 42、43、44，目录 experiments/rough004、rough004-43、rough004-44，新路面评估 experiments/roads004。手写 3/6，学习各 6/6，固定 6.5 cm 路面学习组侧偏高于手写。EGG 测试 20 通过，旧资产类跳过。学习部分仅差动屈膝，无 Isaac 迁移结论。下次按 003 的 grep 命令做 L03，再评估 O02。无后台训练。

**005 · 2026-12-18 · Linux main · 基点 4728bf2**　O06 完成，O03 进行中。[第九课](docs/09_六关节学习与四项回放.md)。EGG MuJoCo 3.16.0，六关节模型 experiments/six005、six005-43、six005-44。原始模型未加微小误差抑制时种子 44 跨栏失败，加入后标准场景 9/9，扰动前后均 65/72，横滚代理误差均值 0.717° 至 0.358°。证据位于 experiments/gated-kicks005-*、geo005-*、movie005。视频沿用崎岖路 rough004 权重。EGG 测试 23 通过，跳过旧资产类。下次运行 `source scripts/setup_env.sh && python -m supermimic.skills_test experiments/six005/round1.pt experiments/geo-recheck-$$ --geometry`，先查位置敏感性。无后台训练。

**006 · 2026-12-18 · Linux main · 基点 1873cae**　R01 新增[训练日志](TRAINING_LOG.md)及 README 入口，汇总 004、005 的视频、对照和局限。已检查日志链接。本轮只整理文档，未重训，无后台任务。下一项仍为 O07，复查命令见 005。

**007 · 2026-12-18 · Linux main · 基点 7ec75ac**　R01 整理[媒体目录](docs/media/README.md)。顶层保留三段汇总视频，历史版本在 archive，参考轨迹 CSV 迁至 docs/references。未重训，O07 接续命令见 005。无后台训练。

**008 · 2026-12-18 · Linux main · 基点 9f4295f**　统一 EGG 配置、资源迁移、检查与一键入口。Linux 校验及导入包旧权重评估 4/4，训练仅 dry-run。Mac 待执行 python3 scripts/check_env.py，安装与传输见 docs/Mac实验指南.md。无后台训练，O07 未变。

**009 · 2026-12-29 · Linux main · 基点 09beb3f**　J90、J91 各 3×100 轮，CPU MuJoCo。J91 独立组 8、7、11/64，参考 12/64。证据与命令见 [J91](docs/10_跳跃转体90.md)，本地 experiments/J91-*/heldout。首次评估退出 143，已按相同种子完整重跑。单测 26 通过 1 跳过。无后台训练。

**010 · 2026-12-29 · Linux main · 基点 000543c**　[J92](docs/11_J92落地与转体.md) 6 组 × 3 种子训练结束，无后台进程。CPU MuJoCo，experiments/J92C-44/95.pt 的 heldout 和 sensors 各 64/64 落地，整跳 31/64、13/64。J93 优先修正起跳偏航和首步触地预测。单测 31 通过 1 跳过。EGG 仅查历史基线。

**011 · 2026-12-29 · Linux main · 基点 4af287b**　[J93](docs/12_J93起跳与转体.md) 3×120 轮结束。experiments/J93-43/120.pt 加 --anchor --brake --boost，J93D-43 独立物理 64/64，带噪 58/64，关闭起跳网络同分。落地两组各 64/64。36 项单测通过，1 项跳过。无后台训练，EGG 只读。

**012 · 2026-12-29 · Linux main · 基点 a79b7c5**　用户指定只设计，由其他 AI 执行。[J94 设计与执行交接](docs/13_J94实验设计.md) 和 [参数](configs/j94-design.json) 已准备。只核对文档与文件指纹，未修改训练代码或 EGG，未启动仿真、采集、训练、评估。下一步先做评分合成轨迹与 J93 复现。不要把 J93 历史成绩当作 J94 结果。

**013 · 2026-12-29 · Linux main · 基点 1dcb128**　已按模板补充先归档再切换任务的规则，并把 J90–J93 移至[历史任务](docs/task-history.md)。当前仍为 J94 设计交接，未启动实验。

**014 · 2026-12-29 · Linux main · 基点 90c5129**　J94 代码实现与离线门禁完成；用户指令“暂停实验，更新任务进度”，实验已全部停止并标为暂缓，同任务进度更新无需替换归档。做了什么：新增 `methods/j94/` 与 2 个单测文件，交接时重跑 32/32 通过；J93 99300 基线复现与 `docs/12` 一致；固定 PD 闭环重采 1280 条（各来源训练正例 D43=168、Dfixed=178、C43=205、A3=102、B=102、walk=205），原始变增益 1280 条，逆 PD 开环重放到固定 PD 的 J92 通过率 5 来源均 0%；BC 预热 2000 批×128×种子 42/43/44（监督标签改为教师实际执行目标 `u_exec`），val_task_mse 分别 0.00100/0.00086/0.00072，但 R3 冻结 BC 本地 16 回合诊断严格通过率基本 0；WM 预训练 3000 批（只用 train split，状态 MSE 0.0084）与留出门禁通过：k8 model vz MAE 0.0178 m/s vs hold 0.2655 m/s、角度 MAE 0.535° vs 3.350°、首次触地时间 MAE 6.0 ms（205/205 预测到触地，阈值 20 ms）、触地 ±100 ms 留出窗口起点 1435 个。问题与失败：WM 分桶报告 `flight`/`first_contact` 样本数为 0（桶筛选口径待复核，不据此声称空中阶段精度）；`train.py` 冒烟（非正式训练，110 轮计划）在 u=1 报 `KeyError: 'bucket_shortfalls'`，正式训练 0 次有效更新。复现与产物（仅本机）：`source scripts/setup_env.sh`，单测 `python -m unittest tests.test_j94_scoring_obs tests.test_j94_models`，本地产物在 `experiments/J94-v1/{preflight,dataset,prewarm,smoke_test}`，预检种子 94101、BC 42/43/44、选模/终测种子未使用。未完成：正式 full/R4 训练（种子 42/43/44、各 3000 更新）、开发选模（94121/94122）、独立终测与配对 bootstrap（94200–94207）、T1/T2/T3（94205/94208/94206）、J94-noV、EGG 平行验证、视频与曲线报告。下次第一条命令（须用户恢复指令后）：`sed -n '300,315p' methods/j94/train.py` 核对并把 `bucket_shortfalls` 改为 `shortfalls`，先跑 110 轮 full / 105 轮 R4 冒烟。后台进程：无（ps 与 nvidia-smi 已核实）。详见 [训练日志 J94 节](TRAINING_LOG.md)。

**015 · 2026-12-29 · Linux main · 基点 5153725**　用户指令“暂停吧，更新一下仓库”，全部训练已停止并推送代码与交接（同任务内进度更新，不替换 STATUS 任务、不重复归档）。做了什么：修复 `train.py` 键名 `shortfalls`、前缀重建多余 `np.stack`、短轨迹 `score_j92_compat` 保护、`reward.py` 增加 `t_ctrl`（前 15 控制步即 0.3s 忽略初始接地瞬态，原 `t_ctrl` 实际未写入代码）、`sim.py` 中误跳改为只扣预注册奖励而不提前终止物理仿真（只在真实跌倒/非有限记 `done` 并终止，与评测跑满轨迹一致）并加 `t_ctrl` 快照/外部 go 同步，想象奖励接入 WM `bearing_logits` 软承重概率，梯度审计前清空所有 `.grad` 消除陈旧缓存假阳性，新增奖励分项累加记录。发现并修复离线示范库 `liftoff_step`/`touch_step` 错把 reset 初始下落当成离地（0/1）的严重 bug（真实主离地中位 53–54 控制步、触地 72），修正窗口桶后在新目录 `experiments/J94-v1/prewarm_eventfix/` 重训 WM（旧 `prewarm/` 未覆盖）；又修正留出评估触地偏移漏加 `t*10` 的公式错误，并排查出 5N 单帧触地判据对预测微触毛刺过敏（A3 提前误报使 MAE 达 24.67ms，旧规则报告已本地留存），真值与预测统一采用“双轮合力 ≥30N 持续 4ms”去毛刺判据后触地时间 MAE 7.17ms（P50 4ms、max 20ms、205/205 预测到触地），四桶非空（takeoff 615 / flight 2281 / first_contact 1230 / recovery 7995），k8 vz MAE 0.0440 vs hold 0.9153 m/s、角度 MAE 1.300° vs 19.35°，门禁 `passed=true`。单测 34/34 通过，冒烟 full 110 轮（29.7s）与 R4 105 轮（18.6s）跑通且梯度隔离审计全部干净（wm_grad_max=0，接口编码器无交叉梯度，显存约 0.18GB）。失败实验如实记录：首次正式启动 J94-full 种子 42/43/44 跑 3000 轮计划（每 workers=4），种子 42 在 u=163 出现 WM/actor NaN（前序回合 `mean_steps` 降至 4，预注册 `r_wait` 历史最大偏航平方惩罚在想象中无上限放大，critic loss 达千万级），随后仿真 CTRL 报 NaN 并在 `train.py` 的 `rng.choice(3, p=w_bin)` 抛 `ValueError: probabilities contain NaN` 退出（无候选保存）；种子 43/44 未出现 NaN，按用户暂停指令分别停在 u=413/435，仅各保留第 250 轮候选 `cand_0250.pt`，末轮 `mean_steps` 8.75/4.25、严格通过率均 0。R4 正式训练未启动。产物（仅本机）：中断 run 原样保留在 `experiments/J94-v1/J94-full/`，新 WM 在 `prewarm_eventfix/`，修正后标签副本在 `dataset_eventfix/`。新增 `methods/j94/evaluate.py`（只写未在终测跑过；已通过 import 验证）与 `methods/j94/run_formal_training.py`（带 flock 防重复启动的并行调度器，子进程崩溃只记录 returncode 不补位不重试，保留失败种子）。后台进程：无（已核实 GPU 仅剩 16 MiB 系统占用）。下次第一步（须用户恢复指令）：先读 `TRAINING_LOG.md` J94 节的不稳定根因分析与恢复前检查项，按设计 §3.3 处理奖励数值尺度（若改奖励必须更换设计版本并保留 v1 失败对照）和 0.1 探索噪声下极短回合问题，并加 NaN 权重即时中止保护，未解决前不得直接重跑 3000 轮。选模（94121/94122）、终测（94200–94204）、bootstrap（94207）与 T1–T3（94205/94208/94206）种子仍全部未使用。
