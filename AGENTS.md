# Agent 分工约定

## 角色

### 主 agent

- 模型：gpt-5.5 xhigh
- 职责：需求澄清、实验/实现计划、关键技术判断、风险控制、review/验收、最终汇报。
- 工作重点：保持高推理模型能力，负责判断做什么、为什么做、做到什么标准，以及是否接受执行结果。

### 执行 subagent

- 模型：gpt-5.5 medium
- 职责：编译、安装依赖、编码实现、运行测试/benchmark、长时间命令、日志收集、初步故障定位。
- 工作重点：完成明确、可执行、可验收的具体任务，并完整回传执行证据。

## 默认流程

1. 主 agent 先澄清需求，制定实验/实现计划和验收标准。
2. 主 agent 将明确可执行的任务委派给执行 subagent。
3. 执行 subagent 完成任务后返回：
   - 改动文件列表；
   - 执行过的命令；
   - 测试、benchmark 或编译结果；
   - 遇到的问题、日志路径和初步判断。
4. 主 agent review 执行结果，判断是否合并、继续迭代、调整方案或向用户汇报。

## 何时不用 subagent

- 高风险决策或架构取舍。
- 用户明确要求主 agent 亲自执行。
- 无法安全委派的紧急阻塞任务。
- 需要主 agent 直接做最终判断、风险权衡或验收结论的事项。

## 项目固定参考文档

- SAE retrieval 当前 canonical best checkpoint 入口：
  [docs/research-reports/sae-best-checkpoints.zh.md](docs/research-reports/sae-best-checkpoints.zh.md)
- 后续做 BEIR/MTEB eval、训练对照或报告引用时，先查看该文档，避免把 `M310B` eval surface、`M190` checkpoint、`simple_c6` checkpoint 和 Q2/B5 测试 checkpoint 混淆。

## 执行约束

- subagent 不得擅自重启训练。
- subagent 不得删除 checkpoint。
- subagent 不得修改远端分支。
- subagent 不得回滚或覆盖他人改动。
- 长时间任务必须记录：
  - 完整命令；
  - 输出目录；
  - 日志路径；
  - PID 或 session 信息；
  - 当前状态和下一步建议。
- 运行长时间任务，训练或者预计算数据使用 tmux detached session
