> **Current revision 2026-11-29: V9.2 supersedes this file for new dispatch.** [GOAL](SLA_V92_SLA_BASE_FIRST_POLICY_GOAL_20261129.md) · [PLAN](SLA_V92_SLA_BASE_FIRST_POLICY_PLAN_20261129.md) · [REGISTRY](SLA_V92_SLA_BASE_FIRST_POLICY_REGISTRY_20261129.json) · [RUNBOOK](SLA_V92_SLA_BASE_FIRST_POLICY_RUNBOOK_20261129.md) · [CODEX_START](SLA_V92_SLA_BASE_FIRST_POLICY_CODEX_START_20261129.md). SLA-base only, first usable high-level policy prioritized, pi0.5 deferred, no wait for full diagnostic matrix before offline training. Historic original pinned commits remain unchanged; below is preserved historical content, not current execution authorization.

# V9.1 Goal — Task Mastery First & Multisource Generalization
**当前执行入口（2026-11-29）。** 根据用户在 V9 发布后要求调整研究优先级：先分离移动底座/策略错配、控制执行和任务级反馈学习，再推进多源长训。[PLAN](SLA_V91_TASK_MASTERY_FIRST_PLAN_20261129.md) · [RUNBOOK](SLA_V91_TASK_MASTERY_FIRST_RUNBOOK_20261129.md) · [REGISTRY](SLA_V91_TASK_MASTERY_FIRST_REGISTRY_20261129.json) · [CODEX_START](SLA_V91_TASK_MASTERY_FIRST_CODEX_START_20261129.md)。原 V9 固定计划 `9df4a3a999890a02ae43fec7292b7f143c1500ef` 作为历史完整保留；所有新 dispatch 使用本版及实际资源授权。不能改写已发生训练或在途合同。

## 真实起点
执行 PR #531 最新已核实头 `7b121d13ccf6617bd16056743d87b34598de68c0`：[STATUS](https://github.com/Leo-6-maker/go2-arx5-hierarchical-vla/blob/7b121d13ccf6617bd16056743d87b34598de68c0/reports/SLA_V9_BASE_MULTISOURCE/STATUS.md)。用户已批准原 V9 的6000+条件2000、工程64、Hopper80h、固定离线1800、学生/R4原生128、教师评价20；新增训练Recovery0。官方 SLA_base@5bbdf3012ab643554aa2eb83ddeae9ace3dce476 与 OmniVGGT 已完成资产SHA核验，98/8245真实输入已读，窄/常数统计量roundtrip断言失败，数值封存待修复。该快照新GPU/正式/工程/原生0，无资格PBS；最新现场优先。FE5K源42已完成，无源警告但固定37仍7/37非法，不准原生。旧10100正式、26工程、46学生、17Recovery不重置。

## 双主线与唯一优先顺序
- **Track A — Task Mastery (P0/P1)：** 真实可观测控制链 → Teacher与WBC跟踪能力 → 固定/浮动站姿/自由移动对照 → 20/50条单任务目标域SFT（SLA-base、官方pi0.5）→ 依据机制选择控制级残差RL与任务级残差RL，独立验证。目标为无需Teacher接管的抓持、抬升>=20mm、连续保持>=1s；独立移动挑战另外要求底座任务方向>=80mm。先证明可学和可执行，再扩大到PLACE。
- **Track B — Generalization (P2)：** 保留原V9官方空间对齐、修订标签、分域原生时钟和64/32/16/16联合训练设计。P1/P2资产与数据封存、代码/评价准备可以立即并行，**不得在A_GATE_PASS之前新提交B联合GPU资格或M0/C0/M1正式更新**。若A无法通过，B继续准备但明确BLOCKED；不把失败后长训冒充解决原因。
- **最终目标：** 原安全合同下完成可重复移动Pick-and-Place，并评估多源迁移的增量。A阶段成功不是B阶段完整PLACE成功；两者分别结算。

## 边界
R4和旧WBC/L1是不可修改的基准。任何固定底座/arm-only、高精度控制器、补偿器或RL残差均为独立version/实验，不对原运行树热修改。所有实验仅仿真、原物理接触安全和40mm/s硬门不放宽，STOP后0积分。不能直接把未观测到的controller-selected reference作为真值。非特权Actor；特权物体/接触真值仅作teacher、reward、critic或明确标记的oracle诊断。

原V9批准的总上限、旧320GPUh总硬限和2026-12-05 12:41:52 SGT截止保持。重分配建议见REGISTRY；新增RL交互/更新/物理诊断、超出原用途或重新分配条件额度需核对真实授权，不自动扩大。Codex先执行所有合法READY，资源阻塞时集中登记，不在等待中空转。Hopper单训练owner、Corelab并行、Vanda暂停。不得重复已完成读取、重启未知job或销毁必要证据。
