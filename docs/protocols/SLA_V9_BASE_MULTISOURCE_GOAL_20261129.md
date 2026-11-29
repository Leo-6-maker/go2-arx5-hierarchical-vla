> **Current revision 2026-11-29: V9.2 supersedes this file for new dispatch.** [GOAL](SLA_V92_SLA_BASE_FIRST_POLICY_GOAL_20261129.md) · [PLAN](SLA_V92_SLA_BASE_FIRST_POLICY_PLAN_20261129.md) · [REGISTRY](SLA_V92_SLA_BASE_FIRST_POLICY_REGISTRY_20261129.json) · [RUNBOOK](SLA_V92_SLA_BASE_FIRST_POLICY_RUNBOOK_20261129.md) · [CODEX_START](SLA_V92_SLA_BASE_FIRST_POLICY_CODEX_START_20261129.md). SLA-base only, first usable high-level policy prioritized, pi0.5 deferred, no wait for full diagnostic matrix before offline training. Historic original pinned commits remain unchanged; below is preserved historical content, not current execution authorization.

> **2026-11-29 revision notice — superseded for new dispatch.** Current plan: [GOAL](SLA_V91_TASK_MASTERY_FIRST_GOAL_20261129.md), [PLAN](SLA_V91_TASK_MASTERY_FIRST_PLAN_20261129.md), [REGISTRY](SLA_V91_TASK_MASTERY_FIRST_REGISTRY_20261129.json), [RUNBOOK](SLA_V91_TASK_MASTERY_FIRST_RUNBOOK_20261129.md), [CODEX_START](SLA_V91_TASK_MASTERY_FIRST_CODEX_START_20261129.md). Historical original remains pinned at `9df4a3a999890a02ae43fec7292b7f143c1500ef`. Track A mastery gate precedes new Track B GPU qualification/formal training; do not continue reading the historical instructions below as current authorization.

# V9 Goal — Fresh SLA-base multi-source post-training / 无人值守科研推进
版本：2026-11-29 SGT。此文件是目标及授权边界，不是训练实绩。配套 [PLAN](SLA_V9_BASE_MULTISOURCE_PLAN_20261129.md)、[RUNBOOK](SLA_V9_BASE_MULTISOURCE_RUNBOOK_20261129.md)、[REGISTRY](SLA_V9_BASE_MULTISOURCE_REGISTRY_20261129.json)、[CODEX_START](SLA_V9_BASE_MULTISOURCE_CODEX_START_20261129.md)。

## 唯一当前训练主线
从官方 haofuly/SLA_base 原始固定 revision 重新后训练，参考官方 Spatial Forcing / Pi0.5 的 Flow Matching + OmniVGGT spatial alignment，结合已修正的 Go2-ARX5 实际安装命令前像标签、独立来源协议和共享可学习参数，得到能在冻结 WBC/L1 与原安全门下进行可重复移动抓持、抬升、搬运、下放、释放、撤离的自主学生。以完整 PLACE 的真实闭环成功与独立布局确认为核心，而不是 loss、训练步数、模型文件数或源域预测误差。R4-200 是参考、回退和配对评价模型，不是本轮初始化。V8 残差只作为未来独立备选，不得与 V9 训练主线同时擅自启动。

## 事实起点与保留
固定执行快照 0d58b5b3d979b718cf09498287693afda842af4f；[旧路线关闭与实际回执](../../reports/SLA_HOPPER_ARX5_SOURCE_EXPANSION_V6/V8_SWITCH_AND_FE5K_CLOSURE_20261129.md)。FE5K 739423 12:10:54 SGT F/0、完整恢复，固定37条件 7/37 raw非法，R4 5/37；安全抓持63.36、OPEN66.03 mm/s；XYZ/jaw均值0.777463/0.685901 mm，Query84未通过95%门，不准原生；源5K单独待现场回读。旧正式10100/10100、工程26/26、学生46/50、Recovery17/20，旧320GPUh总上限、2026-12-05 12:41:52 SGT截止不重置。新的 V9 配额已确认数为0，不把提案当资源授予。实时 owner/PBS/最新提交及实耗优先，禁止从失败权重、旧Adam或旧EMA续训。保护官方原权重、R4、已合格数据、历史回执和必要归因端点；旧 V8 只读诊断和用户已经授权的精确退役另行审计，不再由其驱动新增优化。

## 可验收目标
- G0：官方和本体数据、真实语义、协议、代码及训练合同有完整证据；实现真实全模型梯度、冷恢复、可部署 ABI，不把 CPU/JIT shape 当训练资格。
- G1：同一修正配方从 SLA-base 完成 M0(align)、C0(no-align) 匹配2000步与 M1 独立seed2000步；有条件再续 M0 至4000。允许注册的负结果或资源受限安全关闭，不要求伪造完成。
- G2：新学生通过注册的固定诊断、安全/源域保持和独立 DEV 原生门。记录阶段转移、原始/接收/消费/实际动作、接触停止、拒绝与技术故障；不把 teacher 接管或 sim pause 称作自主/严格实时。
- G3：锁定候选后，10新布局×4噪声成对比较 R4，完整自主PLACE为主要指标。首次独立成功是研究里程碑；建议最终目标至少20/40完整、至少6/10布局各>=2/4，布局级成对差异为正且无新增配对接触STOP。报告布局簇不确定性；不达目标如实结算，不降低门限。该目标是预登记追求，不是实测承诺。
- G4：根据结果提出且仅在有授权后运行下一项单因素机制对照；关键 P10/接缝、状态混叠、数据曝光和 DAgger 不被旧失败权重继承。不能把未完成的所有任务留给用户；继续所有合法 READY 项，直至目标达成、可执行工作耗尽或硬边界关闭。

## 资源申请而非默认扩权
建议新增正式6000，条件上限8000，工程<=64，Hopper<=80 H200卡小时（20%预留）；固定离线前向<=1800；学生/R4原生<=128，教师评价资格<=20；新增训练Recovery=0，迭代采集另行登记。新额度必须由实际已授予剩余额度和用户明确批准支持；旧额度、既定截止、集群项目费率和站点权限取最严值。不满足时不派发训练/原生或 shadow optimizer，持续进行不受阻的只读/CPU准备并集中登记缺口。无后台重复调度器，Hopper单一真实PBS owner，Corelab并行、Vanda暂停。绝不通过改权限、配额、时钟、硬STOP或他人资源绕过门槛。

本计划不宣称已经启动 Codex/PBS、已执行训练、清理或新增评测。
