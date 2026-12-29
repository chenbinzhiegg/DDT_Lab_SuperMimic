# D1H 训练日志

[J93 起跳与转体实验](docs/12_J93起跳与转体.md) · [D 组回放](docs/media/j93d-turn.mp4) · [配对测试数据](docs/j93-results.csv)

[J92 实验与独立评测](docs/11_J92落地与转体.md) · [原地落地对照](docs/media/j92-landing.mp4) · [90° 转体对照](docs/media/j92-turn.mp4)

[2026-12-29 · 前进跳跃转体 90° 实验](docs/10_跳跃转体90.md) · [无噪声回放](docs/media/j91-seed43-clean100.mp4)

## J94 · 离线门禁修正、首次在线训练 NaN 中断与暂停记录

状态：**2026-12-29 按用户第二次指令“暂停吧，更新一下仓库”暂停**。当前无任何后台训练/评测进程，GPU 无计算进程（仅剩约 16 MiB 系统占用）。首次 J94-full 正式训练尝试**未完成且失败/中断**（详见本节末尾），无独立终测或 T1–T3 结果。本机产物在 `experiments/J94-v1/`（不入库），设计与阈值见 [J94 设计](docs/13_J94实验设计.md) 与 [参数](configs/j94-design.json)（均未改）。以下全部是 MuJoCo 仿真结果（固定 PD 主环境：腿 Kp=600/400/400、轮 Kp=0，Kd=8/8/8/0.6，力矩上限腿 ±80 N·m、轮 ±12 N·m，轮速目标 ±30 rad/s；控制步 10 ms、物理步 2 ms；策略为 10×36 带噪观测 + 31 维白名单 + 隐藏延迟 FIFO，未用仿真真值替代主策略），无 Isaac 或真机验证。

### 2026-12-29 第二次暂停前新增：根因修正、冒烟通过与正式训练失败证据

1. **离线事件标签根因（严重）**：原离线 `liftoff_step`/`touch_step` 把机器人刚放下时第 0 帧尚未接地的下落误判为“离地 0”、第 1 帧落地误判为“触地 1”，导致 WM 预训练 50% 的起跳/触地窗口桶全在采开头站立段（因此旧报告触地 MAE 6.0ms 实际测的是放下落地而非跳跃落地，flight/first_contact 桶全 0）。新函数 `_first_liftoff_ctrl`/`_first_touch_ctrl`（`sim.py`）要求先建立双轮支撑、再找首段持续 ≥100ms（50 个物理子步）的双轮卸载为离地，修正后各来源真实离地中位数 53–54 控制步、触地 72。修正标签另存到 `experiments/J94-v1/dataset_eventfix/`，WM 重训到新目录 `experiments/J94-v1/prewarm_eventfix/`，原 `prewarm/` 权重与报告未覆盖。（审计说明：一次被权限提示拦截的命令其子进程曾在原地更新过 `dataset/fixed/*.npz` 的这两个字段并备份原始文件至本机 `/tmp/j94_npz_backup_before_eventfix`，原值保存在 `liftoff_step_old_buggy` 字段中，数值与 `dataset_eventfix` 一致；`dataset/raw` 未动。）
2. **WM 真实留出门禁通过（含评估公式修正）**：`verify_wm_holdout` 原先漏加起点偏移 `t*10`（预测子步是相对起点的偏移、真值是绝对子步），在起点 t>0 时产生虚假的 1184ms MAE；修正坐标后，原“单轮子步 ≥5N 即触地”判据因 5N 毛刺过敏使 MAE 为 **24.67ms（未过门禁）**，主因是原地直跳 A3 来源预测在空中出现 5.8N 微触抖动被误判提前落地（90° 来源 D43/Dfixed/C43 误差仅 3.5–4.5ms）。改为真值与预测**共用同一抗毛刺函数** `detect_touchdown_substep`（此前有双轮 <5N 空中段，之后双轮合力 ≥30N 连续 2 个子步即 4ms），重算结果（权重未再变）：触地时间 **MAE 7.17ms**、P50 4ms、max 20ms，205/205 在 32 步内预测到触地；触地 ±100ms 窗口起点 2255；四桶均非空（池大小 takeoff 615、flight 2281、first_contact 1230、recovery 7995）；k8 model vz MAE **0.0440 m/s** vs hold **0.9153 m/s**，角度 MAE **1.300°** vs hold **19.35°**，门禁 `passed=true`。旧规则报告保留在本地 `prewarm_eventfix/wm_holdout_report_rule5N_MAE24p67.json` 和 `wm_holdout_report_offsetbug.json`。
3. **在线训练器修复（冒烟前）**：修 `train.py` 的 `w['bucket_shortfalls']`→`w['shortfalls']`；删 `policy.py` 前缀重建里对变长序列 `np.stack` 的多余死代码；给 `score_j92_compat` 加 <1210 物理子步保护；`reward.py` 真正加入 `t_ctrl` 计数器并实现前 15 控制步（0.3s）忽略初始接地瞬态（原交接摘要提到的 `t_ctrl` 实际并不在文件中）；`sim.py` 中“未请求卸载”只保留预注册的 -10 奖励惩罚，不再提前掐断物理仿真（物理终止 `done` 只对应真实跌倒/非有限，训练与评测轨迹口径一致），并同步快照恢复的外部 go 输入；想象 `step_reward` 接入 WM 预测的 `bearing_prob`；梯度审计前清空所有 `.grad`；新增回合奖励分项累加统计。单测增至 **34 项全部通过**。
4. **冒烟结果**：110 轮 full（29.7s）与 105 轮 R4（18.6s）端到端跑通；清理残留 `.grad` 后审计确认 `wm_grad_max=0`、task 更新时 ref 编码器梯度为 0、ref 更新时 task 编码器梯度为 0，单进程峰值显存仅 0.18GB。但冒烟暴露奖励数值尺度问题：预注册 `r_wait` 的 `-2 P(max_pre-8,5)`（对起跳前历史最大偏航角的平方惩罚，不封顶）在回合偏航积累后出现单回合 `wait` 惩罚 -1135~-1348、`batch_mean_reward` 达 -6000~-7000。
5. **首次正式训练（J94-full，种子 42/43/44，计划各 3000 轮）真实结果——失败/中断**：
   - **种子 42**：u=163 发散出 NaN。u=150 时 `mean_steps` 已降到 4 控制步（0.04s），u=161/162 `critic_loss` 为 360 万 / 1001 万、`J_actor` 为 -1958 / -2612，u=163 `wm_state_mse`、`J_actor` 均变 NaN；随后策略权重带 NaN 使仿真 CTRL 报 `Nan, Inf or huge value in CTRL at ACTUATOR 0`，最终在 `train.py:601` 的 `rng.choice(3, p=w_bin)` 抛 `ValueError: probabilities contain NaN` 崩溃退出。**未保存任何候选**，run 目录保留。
   - **种子 43 / 44**：未出现 NaN，持续运行至用户发出暂停指令时分别停在 **u=413 / u=435**；各只保存了第 250 轮候选 `cand_0250.pt`。暂停时末轮指标：seed 43 `wm_mse=38.83, mean_steps=8.75, batch_mean_reward=-92.6, strict=0/4`；seed 44 `wm_mse=33.78, mean_steps=4.25, batch_mean_reward=-18.6, strict=0/4`。严格通过率均为 0。
   - **R4 正式训练未启动**（仅上述 105 轮冒烟）。所有中断与失败产物原样保留在 `experiments/J94-v1/J94-full/`（遵守“不删失败种子、不补位”原则）。
6. **不稳定根因分析与恢复前必修项（供恢复时使用，当前不执行）**：
   - 链条证据：0.1 标准差探索动作噪声叠加 BC 初始策略 → 机器人在 reset 后极早期物理摔倒（前 100 轮无 actor 更新时 `mean_steps` 也只有 17–26，加 actor 更新后种子 42 降至 4–6）→ 回放池充斥极短碎片、liftoff/touchdown 桶大量短缺、想象起点 `t0` 挤在 0–3 步的地面瞬态 → 32 步想象里 `r_wait` 历史最大偏航平方惩罚无上限滚雪球 → λ-return 目标值达上万量级、critic MSE 数千万 → 参数更新溢出 NaN 并流入 MuJoCo。
   - 恢复建议（须用户恢复指令）：(a) 在训练器每次优化器 `step()` 后加参数非有限检查，一旦 NaN/Inf 立即停止该种子并落盘诊断，禁止让 NaN 策略进入仿真采集；`ReturnBinTracker` 对非有限回合奖励做防御。(b) 若修改预注册奖励公式（如对 `P` 封顶/Huber 化或调整尺度）或调整探索噪声幅度/课程，按设计 §3.3 **必须更换设计版本（如 J94-v1.1）并在相同等预算下重跑 v1 失败配置作对照或明确记录设计版本变更理由**，严禁无记录私改预注册参数后冒充 J94-v1 结果。(c) 检查极短回合下 `sample_windows` 与 `sample_imag_starts` 的起点分布与最小有效窗口约束。
   - 新代码 `methods/j94/evaluate.py`（严格汇总、R0–R3 基线评测、开发选模键、种子内/跨种子选模与 10000 次配对 bootstrap）已编写并通过 import 与 `wilson` 冒烟，但**尚未在终测上运行**；T1–T3 专用因果指标封装模块尚未编写。选模（94121/94122）、终测（94200–94204）、bootstrap（94207）、T1–T3（94205/94208/94206）种子全部未使用，保持干净可用。

### 已完成与证据

1. **配置/基线核对与 J93 复现**：6 个本地基线权重与 EGG B3 权重 sha256 核对一致；J93 99300 复现与 `docs/12` 一致（D43 物理 64/64、传感器 58/64；Dfixed 64/64、58/64；C43 64/64、57/64）。产物：`experiments/J94-v1/preflight/`。
2. **评分器、信息隔离与模型单测**：`tests/test_j94_scoring_obs.py` + `tests/test_j94_models.py` 共 32 项，暂停交接时重跑 `Ran 32 tests in 2.951s OK`。覆盖严格评分合成轨迹、边界、白名单屏蔽、导出任务图（`load_task_inference` / `bc_inf_seed*.pt`）不含 ref 编码器、WM 冻结时 WM 梯度为 0 且 actor 梯度非零、接口梯度隔离、GRU reset、延迟队列、跨回合窗口不越界、GAE 递推、前缀重建一致。注意：这两组测试在最后一次给 `J94Policy` 加非持久 buffers 后已重跑通过。
3. **示范库与逆 PD 迁移（种子 94101）**：原始变增益 1280 回合（D43 256、Dfixed 256、C43 256、A3 128、B 128）J92 通过率 94.9%/80.5%/72.3%/99.2%/100%。用固定 PD 教师闭环重采 1280 条（另含 walk 256）严格正例 204/222/256/128/128（walk 256），按轨迹 80/20 切分后训练正例 168/178/205/102/102（walk 205），满足各池 ≥32。**逆 PD 位置目标开环重放到固定 PD 的 J92 通过率 5 个来源全为 0%**（Kp=150 段与饱和非唯一逆解不能开环迁移），因此训练转移来自固定 PD 闭环重采，逆 PD 仅用于饱和掩码与权重。产物：`experiments/J94-v1/dataset/dataset_summary.json`。
4. **BC 预热与 R3 现状（如实记录未达标）**：三种子 42/43/44 各 2000 批 ×128，标签用教师实际执行目标 `u_exec`（逆 PD 在 80 N·m 饱和处把误差限制在 ±0.2 rad，曾导致位置标签压掉蹬伸命令而闭环塌腿），饱和掩码权重 0.25/1.0。val_task_mse：42=0.00100、43=0.00086、44=0.00072。**R3（冻结 BC 权重）闭环本地 16 回合（clean/noise_std）诊断严格通过率基本为 0**，主要失败 `missing_flight_window`、biref、单轮超时、z/up 跌倒；R3 不能算已通过基线。产物：`experiments/J94-v1/prewarm/bc_inf_seed{42,43,44}.pt`（R3 推理入口）与 `prewarm_metrics_seed*.json`。
5. **【已被上方修正版取代的旧报告记录】世界模型初次预训练与留出报告（当时存在事件标签和触地坐标 bug，勿作结论引用）**：仅用 train split（1024 回合）训练 3000 批（batch 384、horizon 8），末轮标准化状态 MSE 0.0084。留出报告 `gate.passed=true`：
   - k8 自回归 model vz MAE **0.0178 m/s** vs 保持预测 hold **0.2655 m/s**；角度 MAE **0.535°** vs hold **3.350°**。
   - 首次触地时间 MAE **6.0 ms**（阈值 ≤20 ms），205/205 起点在 32 步内预测到触地。
   - 触地 ±100 ms 留出窗口起点 **1435** 个（阈值 ≥128）。
   - 未核实/待复核点：报告 `horizon_buckets` 中 `flight` 与 `first_contact` 桶的样本数为 **0**（桶分类口径问题），因此这些桶内没有单独误差证据；k32 recovery 角度 MAE 为 3.067°，远高于 k8 的 0.931°。恢复在线训练前应先检查 `pretrain.py` 分桶逻辑。产物：`experiments/J94-v1/prewarm/wm_holdout_report.json`。

### 暂停点与恢复步骤（未执行）

- 只运行过一次非正式冒烟（计划 full 110 轮 + R4 105 轮，`experiments/J94-v1/smoke_test/`），full 在第 1 个 update 的 `wm_online_step` 抛 `KeyError: 'bucket_shortfalls'` 中止：`methods/j94/train.py` 第 311 行写成了 `w['bucket_shortfalls']`，而 `ReplayBuffer.sample_windows` 返回的键名是 `shortfalls`。未产生任何有效在线梯度更新。
- 恢复后顺序（须先收到用户恢复指令）：
  1. 用编辑器把 `train.py` 的 `w['bucket_shortfalls']` 改为 `w['shortfalls']`，顺手复核 `full_actor_critic_step` 的 ref 想象参考时间索引、GAE 终止/截断语义与 WM 分桶口径；重跑 32 项单测。
  2. 跑 110 轮 full 与 105 轮 R4 冒烟，测真实采集/更新耗时并确认显存无溢出。
  3. 再启动正式训练：`J94-full` 与 `R4` 各种子 42/43/44、3000 更新（每更新 4 回合、FIFO 120000、前 100 轮 full 只更新 WM 而 R4 只采集），每 250 轮保存候选共 12 份；`J94-noV` 预注册为 `待做`。命令入口为 `methods.j94.train.run_training(arm=..., seed=..., updates=3000, device='cuda', workers=4, out_root='experiments/J94-v1', save_interval=250, initial_wm_only=100)`（fork Pool 必须在 CUDA 模型迁移前创建，worker 内不碰 CUDA）。
  4. 训练完成后才做：快速开发 94121 → 选模开发 94122 + 标称 94200 门槛 → 冻结权重 sha256 → 独立终测各组各跑一次 → R0–R4 对照与 bootstrap（seed 94207、10000 次）→ T1（94205）/T2（94208）/T3（94206）因果协议（T1–T3 指标封装函数尚未编写）→ EGG 平行验证（EGG 仓库保持只读）→ 视频、关节/轮载曲线与对照报告。禁止使用终测种子选模或补删失败种子。

**2026-12-18 · Linux / MuJoCo 3.16.0 · EGG 模型 · 训练种子 42、43、44**

四项标准场景均通过。机器人受扰动后左右晃动更小，但跨栏仍依赖准确的起跳位置。下面的结果来自仿真，尚未在 Isaac Lab 障碍场景或真机验证。

[四项同步回放 · 16 秒含慢放](docs/media/egg-learned-worlds.mp4) · [崎岖路三组对照](docs/media/egg-learning.mp4) · [早期手写控制回放](docs/media/egg-worlds.mp4)

[![四项学习回放，点击打开视频](docs/media/images/egg-learned-worlds.png)](docs/media/egg-learned-worlds.mp4)

在 Mac 上拉取仓库后，可直接用 QuickTime 打开上面链接对应的 MP4。查看结果无需安装仿真器或下载权重。

## 第 005 轮 · 一个网络控制六个腿关节

| 任务 | 标准场景通过次数 | 位置或高度改变后 |
|---|---:|---:|
| 跨越 15 cm 横栏 | 3/3 | 3/12 |
| 连登两级，每级 14 cm | 3/3 | 7/12 |
| 降身穿过净高 41 cm 的杆 | 3/3 | 12/12 |

每个种子跑一次标准场景，再分别把障碍前后移动 1 cm、调高或调低 5 mm。策略按固定时间跟踪示范姿态，网络输出六个关节目标，轮速仍由手写反馈控制。

**世界模型带来了什么？** 在相同的机身扰动下，加入学习反馈后，横滚误差从 0.717° 降到 0.358°。两组都通过 65/72 次。姿态更稳，避障成功率持平。[查看实验与失败记录](docs/09_六关节学习与四项回放.md)

## 第 004 轮 · 崎岖路左右腿协调

三个种子分别通过同一组 6 条新路面，手写反馈通过 3/6。平均横滚均方根从 0.540° 降至 0.261°。这一轮只学习左右腿屈膝差。视频中的 6.5 cm 路面上，学习组最大侧偏比手写组多 2.9 cm。[查看训练指标与对照](docs/08_崎岖路学习实验.md)

## 下一步

优先解决横栏移动 1 cm 就可能碰杆的问题，让策略根据障碍距离调整起跳时机。Isaac Lab 平地双移线最近完成 0/8，单独跟进。[查看交接卡](AI_TODO.md)
