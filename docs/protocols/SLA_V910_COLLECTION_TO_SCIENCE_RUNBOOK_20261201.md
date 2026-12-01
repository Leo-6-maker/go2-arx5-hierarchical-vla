# V9.10 · 实施 Runbook

先读 [GOAL](SLA_V910_COLLECTION_TO_SCIENCE_GOAL_20261201.md)、[PLAN](SLA_V910_COLLECTION_TO_SCIENCE_PLAN_20261201.md)、[REGISTRY](SLA_V910_COLLECTION_TO_SCIENCE_REGISTRY_20261201.json)。沿用 PR #531 单 owner/Journal/WorldLock/PBS；本文件尚不是可运行程序。

## A. 真实开始前

1. 获取当前远端 head；核对实际 owner、健康/UNKNOWN 作业、旧进程与租约。保留并接续并发进展，不 reset/force，不重复启动。
2. 基于冷工作区读取真实 Python、source/control/model/data/cache 路径；验证依赖必须经过最终使用的解释器及 import 路径，避免过去 SciPy 只在现场 lazy import 才失败。
3. 将用户本次工程无累计上限指令绑定新任务身份；原报告的历史 `actual_grant=false`、失败与消耗保持。记录实际未来资源与有限 spec 后才产生 runtime binding。
4. 更新既有执行器对角色的预算解释：工程累计限额与正式配额分离，所有实际消耗进入原 Journal；不删安全/data/owner 检查，不建第二调度器。

## B. 实现采集专用终态

需要检查的现有实现：

| 文件 | 当前作用/本次关注 |
|---|---|
| `scripts/sla/v99_a2_native_execute.py` | 旧 A2 的 prepare/proof/proof_native/noise/seal/run；硬绑定已执行卡，不能直接复用其 run 身份 |
| `scripts/sla/v97_d9_episode.py` | S/T 与 consume 主循环；需新增显式 collection-only 终态、终态 capture 和正确索引 |
| `scripts/sla/v97_d9_native_entry.py` | 冷入口及科学/角色绑定；用新身份接入原路径 |
| `scripts/sla/v97_d9_run.py` | 原有限派发器；保持 owner/lease/一次性效果规则 |
| `scripts/sla/v99_genuine_only_selection.py` | 最后标签依赖下一真实 INPUT_META 和 complete_boundary |
| `scripts/sla/v97_f9_dataset_contract.py` | 原安全/实际数据审查；保留其拒绝语义 |
| `scripts/sla/v97_f9_pair_train.py` | 已准备的匹配 J/M worker；不负责 qsub/World |

建议的逻辑顺序（伪代码，不是现成 API）：

```text
读取当前真实暂停边界与原角色状态
执行原 sticky 规则
若该边界需要最后一个 Teacher P10：
    原编译 / 原 guard / 完整实际 consume
若 STOP、部分消费或 UNKNOWN：
    按原失败路径关闭，不生成成功索引
若采集终止条件成立：
    capture 下一真实 RGB/状态，仅观察、不推理、不积分
    complete_boundary 对齐最后实际 P10
    写出 terminal observation 与 collection_completed 事实
    genuine-only 选择和原数据索引
    原取消/关闭/trace/lease 审核
    独立计算 data_admission_pass
否则：
    继续原 S/T 采集逻辑
```

不能在最后 consume 后立即 break；不能为了建立 `q+1` 目录多执行一次动作。terminal observation 不能带伪造的 query action/实际消费。任务成功由原 scorer 给出，采集终态不写 `task_success=true`。

## C. 仅验证本次受影响风险

| 必要用例 | 应观察到 |
|---|---|
| Student 后第一次 sticky | 仅必要 Teacher P10+真实 post RGB，然后关闭 |
| Teacher 后 sticky | 观察完整边界，不增加 continuation |
| Student 拒绝 | 无该 Student 安装/消费，不再次尝试 Student |
| RESET 就 sticky、无上一完整 P10 | 安全关闭并数据失败，不伪造 genuine 或 terminal join |
| 缺下一 RGB / ACK 部分 / clocks 不匹配 | 原准入器拒绝 |
| 终态前 STOP | unsafe 优先，旧前缀仍不能正式准入 |
| 8/9 genuine | 仍不满足 10–24 总选择门 |
| 重复 terminal/START | 不重复模型、积分或写入一次性效果 |
| Q/三卡尚未通过 | F2/F9 依赖按各自 gate 不启动 |

复用 hash 未变的 A2/T1 历史资格。最后用新鲜 Q 实测原生终止和关闭；fixture 不能替代它。

## D. 首批采集顺序

1. 冷绑定 Q `V99_D9_F1_COLLECT_ONLY_QUAL_01`、F1-G03、reset1721046573、seed531987000。新 World，初始有限窗口1000 GPU s，最大35703tick/40Student组合/120组件。
2. 真实消费后在 first-sticky Teacher 边界 capture/close。输出 raw/support/selected/admitted、角色序列、终态/安全及关闭证据。
3. Q 真实门全通过，才执行原 `V97_D9_F2_FIT_01`（reset943530236/seed531981000）；之后 `V97_D9_F2_HEAD_HELD_01`（reset2627487594/seed531982000）。两卡分别初始1800 GPU s，其他同上。
4. 每卡至少10 genuine、每 TRAIN≥8公共支持，0 continuation 填数。完整原 audit_native+额外genuine-only+数组审查全部通过才进入训练。
5. 任何失败先结算相关 run，使用 PLAN 的失败分支继续。物理 STOP 永不恢复原 World，UNKNOWN 永不盲重放。

注意：初始每卡 GPU 窗口可在未启动的冷 spec 中根据实测开销有理由地调整；不能更改固定 tick/Student horizon 来搜更多标签。已开始的科学卡不因“额度不限”热改终点。角色选择直接复用原 `student_complete` 等状态，不另写按请求数触发的替代策略。工程后继资格数据不自动替代本批卡或进入 F9；新身份须前瞻绑定并保留所有失败分母。

## E. 数据和 F9

冻结真实观察/命令/消费 mask/输入 hash；unsafe 23段留诊断。保护旧282/78、F2-G01 head-heldout、critic/G00。仅对新增合格项建立 frozen Control/prefix 缓存；复用不可变旧缓存。

真实三卡 data binding 通过后，沿用既有匹配 worker 完成 J2/M2 工程资格与冷恢复；fresh J250/M250。将采集 A2 与自然评价 runtime 版本表在首次训练前封存。保留0/100/250和原评价，固定 M250 仅在原离线门通过后进入原四卡完整任务。

执行命令由实现后的真实 CLI/环境生成并写入 `V910/IMPLEMENTATION_BINDING_ACTUAL.json`；当前不得猜测新的 `--collection-only` 参数、远端路径、service 或 JobID。该 binding 只在真实完成后创建。

## F. 长程循环与并行任务

```text
核对当前效果/任务状态
若健康 RUNNING：继续原任务 + 可并行不争资源的工作
若 UNKNOWN：只做独立对账和不依赖它的工作
若数据主线 READY：优先采集/匹配学习/固定自然评价
否则：推进尾部机制、实际selected身份、成本profiling、缓存或离线候选试验
每个真实阶段结算并提交来源/结果/消耗
根据已固定 gate 进入下一阶段，普通工程修复不重问预算
全部有价值分支均无外部条件时，才结算整体blocked
```

每4/12/24h检查点回答：新增了什么证据、哪个解释被支持或排除、消耗多少、下一具体动作是什么。没有新信息时改变诊断，不重复相同回放充工时。

共享原生资源串行。只在原 owner 的可用资源范围并行 CPU/离线工作；不干预他人进程/共享基础设施，不删除用户数据、模型或历史 checkpoint。

## G. 关闭与报告

沿用原 trace/guard、START/COMPLETE、物理 tick/模型组件/优化步和 GPU 实际结算。检查 owned native children 与模型退出、服务 MainPID0、空 cgroup、lease CLOSED、STOP/采集结束后零非预期积分。只关闭本 owner 的已识别进程。

报告区分：参考 CPU、真实辅助采集、安全准入、正式学习、完整自主成功、独立泛化。拒绝/技术/unsafe/未执行都保留。发布只含获准标量与 hash，原始 RGB/私有状态/厂商控制资产仍在现场。
