# DDT_Lab_SuperMimic 协作入口

- 接手研究或开发时先读 [AI_TODO.md](AI_TODO.md) 的交接卡，核对当前分支、工作区、设备和可用实验。用户本次指示优先。
- 用户说“继续 SuperMimic”时，从交接卡的下一项开始。只做当前环境能验证的工作，保留用户的改动和同级 DDT_Lab_EGG。
- 每次完成、暂停、遇阻或更换设备时，按待办末尾的协议更新同一份文件。记录可核查的证据，区分仿真器、控制器和实际测试范围。仅回答问题时无需改文件。
- 中文解释。先说实验结论，再用简短例子解释原理。权重、原始日志和本机路径留在本地，项目中用相对路径记录复现方式。

## 每轮修改后自动推送

- 用户已授权本项目每轮修改完成后提交并推送一次。除非用户另有指示，完成相关验证和交接记录后，将本轮改动合为一次有意义的提交，推送到 GitHub 的 chenbinzhiegg/DDT_Lab_SuperMimic 当前对应分支。纯问答或无改动时无需空提交。
- 提交前检查 git status、暂存差异和 git diff --cached --check。只提交本轮相关内容，排除无关改动、密钥、训练权重、原始日志和本机配置。
- 推送后核对远端分支提交与本地 HEAD，回复时给出提交链接及验证结果。遇到网络或认证问题先尝试恢复。远端有新提交时先检查差异，保留双方工作，不强推。仍有阻塞时说明本地提交号、未同步内容和原因。

## Mac 设计与 Linux 验收（给 AI）

- 先读 docs/Mac实验指南.md。两端以 configs/d1h.json 和 configs/egg-assets.json 为准。先运行 python3 scripts/check_env.py。禁止悄悄回退旧 Mac 模型、改散列或重装共享环境。
- Mac 默认只设计、静态检查和小规模验证。没有训练指令只用 bash scripts/train_all.sh --dry-run。记录任务、单位、种子、控制器、失败条件和 Linux 复现命令。跨机重放用容差。
- Linux 用 scripts/train_all.sh 和 scripts/evaluate_all.sh 跑四项 MuJoCo。Isaac 独立验收，禁止混写结果。不要提交机器人资源、权重或原始日志。交接时更新 AI_TODO.md，训练后更新 TRAINING_LOG.md。
