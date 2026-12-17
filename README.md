# DDT_Lab_SuperMimic · 从鱼书到 D1H

先做一个实验。机器人只跳了 4 cm，目标是 10 cm。程序怎么知道该加多大力度？弄懂这一步，再看它怎么学会预测未来八步。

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

这是以 [DDT_Lab_EGG](https://github.com/chenbinzhiegg/DDT_Lab_EGG) 的 732281f1ec607b3d08b48fa4512d6b4b6f8e1706 为基础独立开发的平地速度跟踪研究原型。保留 source、scripts 和原始文档，新增 supermimic 包。原项目的 [中文安装记录](README_zh.md) 和 [英文说明](BASELINE.md) 描述 NP3O。原跳跃任务仍属于 NP3O。

借鉴 [SuperMimic 论文](https://arxiv.org/abs/2610.28480) 的短时可微推演与交替训练思想。这里使用简化的状态残差网络、速度命令、短时回报和目标价值网络。没有复现官方 G1 动捕跟踪、完整的动力学表示或论文算力结果。没有实体机部署接口。

Linux 已完成 8 环境小规模验证，策略仍频繁终止。请先读 [Linux 适配与验证报告](docs/05_Linux验证报告.md)，尤其是旧平地权重与执行器的差异。
