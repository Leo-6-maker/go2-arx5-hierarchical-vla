# V9.10 · 给现有执行代理的启动任务

继续 GR00T+WBC 现役 PR #531，完成 [GOAL](SLA_V910_COLLECTION_TO_SCIENCE_GOAL_20261201.md)、[PLAN](SLA_V910_COLLECTION_TO_SCIENCE_PLAN_20261201.md)、[REGISTRY](SLA_V910_COLLECTION_TO_SCIENCE_REGISTRY_20261201.json)、[RUNBOOK](SLA_V910_COLLECTION_TO_SCIENCE_RUNBOOK_20261201.md) 的长程任务。

用户已明确授权工程预算不设累计上限。普通工程修复、必要验证、冷恢复和有缺陷证据的独立工程资格无需逐次询问。既有现场权限/配额、有限 job/World、原安全门、正式实验和数据角色不因此消失。使用原 owner、admission、Journal、WorldLock、PBS；不要创建第二调度器、重复已运行任务或热改 active capsule。

先只读接续真实现场，再执行以下优先级：

1. 以固定证据 `1b856016c6a65db96370ed4a2d165e4ad441eac2` 的 collection-only 后继为第一目标，完成**尚未实现**的终止分支与新冷入口绑定。不能再次运行旧 A2 卡的硬绑定入口。
2. 原 first-sticky takeover 下，完成必要 Teacher P10，实际 capture 下一 RGB/状态，再按原路径关闭；禁止为了 post RGB 增加动作/积分。保留 `collection_completed` 与 `task_success` 的不同含义。
3. 验证受影响路径后，执行新鲜 `V99_D9_F1_COLLECT_ONLY_QUAL_01`。原全安全/数据门通过才继续原 F2-G02 TRAIN、F2-G01 head-heldout；不足10 genuine失败，不填Teacher续段。
4. 三卡及公共mask真实通过后，执行原已批准 F9-J250/M250；用 fresh正式初始化、原匹配数据/采样/优化器、0/100/250与原判据。固定 M250通过原离线门后执行原四卡完整自然任务，条件满足再接 A_FAST/A_GATE。
5. 从启动开始并行做 Teacher尾部/跟踪机制和实际成本分解。主线某卡失败只暂停相关原生依赖，继续其他READY工程/分析；有具体缺陷则修复并做新身份资格，不重启STOP World，不同方法不混账。
6. 在原TRAIN内锁定最多64个离线Teacher候选anchor作加速可行性试验；候选明确未执行，不进入原F9、RECAP真实transition或自主成功。

保留旧A2 23段unsafe隔离、原WBC与全部保护、旧阴性/消耗、critic/G00/78保护集。A2原生触发0次，不能宣传已原生救回；23段均PREGRASP，不能宣传完整阶段覆盖。

不因达到旧工程累计数字停工；每个作业仍有有限终点和实际lease。新的正式科学用途不能伪装工程。工程无上限不延长已冻结正式截止2026-12-05 12:41:52 SGT。

启动后4/12/24h发布真实检查点；达到可复查科学结论可提前结束。最后提交PLAN列出的实际采集/准入/F9/完整任务/机制/成本/结算报告。未发生的效果写NOT_STARTED；没有新测量写UNKNOWN；不生成虚假ACTUAL。只有所有仍有价值的工作线都缺少外部条件才整体blocked，并写明具体条件。

**当前文件是交接指令；这次GitHub发布未启动Core/Hopper、未创建新的后台任务，也没有实际JobID。**
