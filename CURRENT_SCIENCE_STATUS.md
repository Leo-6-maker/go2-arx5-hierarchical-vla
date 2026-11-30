# 科学状态与证据边界 · 2026-11-30

本页固定到 **2026-11-30 22:52:28 SGT、执行提交 04ca2633** 的中途回执，不是服务器实时监控。当前主线为 SLA V9.6：有条件自然经验采集、AG0 影子监测、F9 全动作适配准备和条件 RECAP。

[最新纳入的中途报告](https://github.com/Leo-6-maker/go2-arx5-hierarchical-vla/blob/04ca26332828760d484fe406162338fd8267236e/reports/SLA_V92_SLA_BASE_FIRST_POLICY/V96_PROGRESS_AG0_F9_ACTUAL_20261130.md) · [机器进度回执](https://github.com/Leo-6-maker/go2-arx5-hierarchical-vla/blob/04ca26332828760d484fe406162338fd8267236e/reports/SLA_V92_SLA_BASE_FIRST_POLICY/V96_PROGRESS_01_ACTUAL.json) · [后续进度 PR #531](https://github.com/Leo-6-maker/go2-arx5-hierarchical-vla/pull/531)

## 当前范围与进展

| 来源 | 已记录事实 | 结论边界 |
| --- | --- | --- |
| [V9.6 计划 1b8072ae](https://github.com/Leo-6-maker/go2-arx5-hierarchical-vla/blob/1b8072ae8484c16a6801aa449219ae0056f784f8/docs/protocols/SLA_V96_GUARDED_EXPERIENCE_AGENTIC_PLAN_20261130.md) | 定义固定 16 张有条件采集卡、3 张 G00 隔离及原阶段门 | 计划内较早的“未批准／Blocked”不覆盖后继实际 grant |
| [实际用户授权](https://github.com/Leo-6-maker/go2-arx5-hierarchical-vla/blob/04ca26332828760d484fe406162338fd8267236e/reports/SLA_V92_SLA_BASE_FIRST_POLICY/V96_USER_ALLOCATION_ACTUAL.json) | actual_grant=true；原 R4 未启 7 槽和 SE 余 9 槽重绑定；03／14／18 继续隔离 | 没有批准旧 DATA19 已知接触后继续例外，也没有批准 F9 正式或 AG1 实控 |
| [22:52:28 中途快照](https://github.com/Leo-6-maker/go2-arx5-hierarchical-vla/blob/04ca26332828760d484fe406162338fd8267236e/reports/SLA_V92_SLA_BASE_FIRST_POLICY/V96_PROGRESS_01_ACTUAL.json) | 前两张 F1 已成功并清洁关闭；当时后台单元 active，下一阶段为原登记 F2-G02 条件资格 | 未完成16卡；TRAIN 诊断样本不是独立成功率、A_FAST／A_GATE 或硬件验证 |
| [旧入口结算](https://github.com/Leo-6-maker/go2-arx5-hierarchical-vla/blob/04ca26332828760d484fe406162338fd8267236e/reports/SLA_V92_SLA_BASE_FIRST_POLICY/V96_ENTRY01_ZERO_NATIVE_RECONCILED_ACTUAL.json) · [CPU16](https://github.com/Leo-6-maker/go2-arx5-hierarchical-vla/blob/04ca26332828760d484fe406162338fd8267236e/reports/SLA_V92_SLA_BASE_FIRST_POLICY/V96_ENTRY02_EXACT_NATIVE_ENV_CPU16_ACTUAL.json) | ENTRY01 为 0 World／0前向／0积分技术失败，15.446 秒技术与噪声开销保留；修复后的实际子进程入口资格16/16 | CPU 通过不证明新策略未来物理安全 |
| [AG0 与 F9 实际报告](https://github.com/Leo-6-maker/go2-arx5-hierarchical-vla/blob/04ca26332828760d484fe406162338fd8267236e/reports/SLA_V92_SLA_BASE_FIRST_POLICY/V96_PROGRESS_AG0_F9_ACTUAL_20261130.md) | AG0 完成旧5回合回顾；F9 完成 CPU 表示与标签支持分析 | AG0 仍只作影子；F9 未训练、未获原生执行资格 |

该提交没有更新 [累计 STATUS](https://github.com/Leo-6-maker/go2-arx5-hierarchical-vla/blob/04ca26332828760d484fe406162338fd8267236e/reports/SLA_V92_SLA_BASE_FIRST_POLICY/STATUS.md)，它仍封存较早的入口修复状态与历史。查最新进度应优先看上面的新回执及 PR，不能只按文件名 STATUS 判断时效。本次整理只读 GitHub 证据，没有直接检查服务器或接管执行。

## 新 V9.6 两张已结算 TRAIN 卡

| 卡／场景 | 结果 | ticks／组合查询 | 抬升 | 保持 | 任务方向底座移动 |
| --- | --- | ---: | ---: | ---: | ---: |
| DATA01／F1-G03 | 成功、clean、ACK／trace 通过 | 30,703／100 | 22.609 mm | 1.076 s | 91.153 mm |
| DATA02／F1-G02 | 成功、clean、ACK／trace 通过 | 28,203／90 | 24.736 mm | 1.140 s | 93.649 mm |

合计 58,906 ticks、190 次组合查询，190 份已算模型中间结果归档。两卡均为冻结 Control250＋F7-B250 的自然 TRAIN 诊断；原 G00 隔离和后续 STOP／heldout／容量门保持。[原始快照](https://github.com/Leo-6-maker/go2-arx5-hierarchical-vla/blob/04ca26332828760d484fe406162338fd8267236e/reports/SLA_V92_SLA_BASE_FIRST_POLICY/V96_PROGRESS_01_ACTUAL.json) 明确这是中途回执，不能补造后续终态或最终分母。

## AG0 与 F9 的具体边界

AG0 在旧5回合／329查询的回顾中，ABORT_CANDIDATE 没有提前捕获两次已知非法接触 STOP，7 次 abort 候选全部出现在成功回合。这个已知小样本不构成独立验证；当前规则不能当作安全监控或实控资格，仍无控制、新模型调用或物理积分。

F9 CPU 第三版在360个同观测窗口复现原支持命令；候选幅度下有329个 jaw 点不可表示，明确排除、不裁剪标签。前两次旋转约定错误／错误名义意图比较均保留。此处是表示可行性分析，尚无 F9 正式训练、原生资格或 student-visited-state 新 Teacher 纠正。[完整分析与来源](https://github.com/Leo-6-maker/go2-arx5-hierarchical-vla/blob/04ca26332828760d484fe406162338fd8267236e/reports/SLA_V92_SLA_BASE_FIRST_POLICY/V96_PROGRESS_AG0_F9_ACTUAL_20261130.md)

## 原 V9.5 科学基础：单列历史分母

| 项目 | 新 V9.6 前的封存事实 | 证据 |
| --- | --- | --- |
| 旧自然经验 | 5 个回合：3 个 TRAIN 成功、2 次非法接触 STOP、0 个 heldout；324 个完整 P10 转移 | [两卡报告](https://github.com/Leo-6-maker/go2-arx5-hierarchical-vla/blob/04ca26332828760d484fe406162338fd8267236e/reports/SLA_V92_SLA_BASE_FIRST_POLICY/V95_SE_QUALIFICATION_RESULT_AND_RECAP_READINESS_20261130.md) · [R4 结算](https://github.com/Leo-6-maker/go2-arx5-hierarchical-vla/blob/04ca26332828760d484fe406162338fd8267236e/reports/SLA_V92_SLA_BASE_FIRST_POLICY/V95_R4_R1_SETTLEMENT_ACTUAL.json) |
| 原 F7-B 成功 | 已见 F1 TRAIN：移动108.898 mm、抬升25.141 mm、保持1.144 s | [原始结果](https://github.com/Leo-6-maker/go2-arx5-hierarchical-vla/blob/04ca26332828760d484fe406162338fd8267236e/reports/SLA_V92_SLA_BASE_FIRST_POLICY/V95_SE_FIRST_F1_RESULT_ACTUAL.json) |
| 原 F7-B 第二卡 | F2-G00 非法接触 STOP，之后0积分；原两卡资格未通过 | [原始结果](https://github.com/Leo-6-maker/go2-arx5-hierarchical-vla/blob/04ca26332828760d484fe406162338fd8267236e/reports/SLA_V92_SLA_BASE_FIRST_POLICY/V95_SE_SECOND_F2_RESULT_ACTUAL.json) |
| F7-B／D8／F8-S | 各自原科学门未全部通过，阴性结项保留；后继采集为独立获批用途 | [F7-B](https://github.com/Leo-6-maker/go2-arx5-hierarchical-vla/blob/04ca26332828760d484fe406162338fd8267236e/reports/SLA_V92_SLA_BASE_FIRST_POLICY/F7_B_SCOPE_TERMINAL_ACTUAL.json) · [D8](https://github.com/Leo-6-maker/go2-arx5-hierarchical-vla/blob/04ca26332828760d484fe406162338fd8267236e/reports/SLA_V92_SLA_BASE_FIRST_POLICY/D8_SCOPE_TERMINAL_ACTUAL.json) · [F8-S](https://github.com/Leo-6-maker/go2-arx5-hierarchical-vla/blob/04ca26332828760d484fe406162338fd8267236e/reports/SLA_V92_SLA_BASE_FIRST_POLICY/F8_S_SCOPE_TERMINAL_ACTUAL.json) |
| 原 Blocked | 是批准 V9.6 前的历史状态，后继 grant 恢复范围不撤销旧 STOP 或消耗 | [原审计](https://github.com/Leo-6-maker/go2-arx5-hierarchical-vla/blob/04ca26332828760d484fe406162338fd8267236e/reports/SLA_V92_SLA_BASE_FIRST_POLICY/V95_GOAL_BLOCKED_AUDIT_ACTUAL.json) |

## RECAP、预算与发布资格

22:52 中途报告仍记录 value／RECAP 未启动优化，formal 2500/7000、fixed 2364 START／2362 COMPLETE of5700。保留缺完成项和技术失败开销；新旧经验按 [TASK_LEDGER](https://github.com/Leo-6-maker/go2-arx5-hierarchical-vla/blob/04ca26332828760d484fe406162338fd8267236e/reports/SLA_V92_SLA_BASE_FIRST_POLICY/TASK_LEDGER.jsonl)、各终态和后继结算对账，不把运行中查询当完整样本。

原6成功＋6失败 TRAIN、2成功＋2失败整场景 heldout、value 和实际动作支持门保持。新增两次成功不能独自补齐这些条件。A_FAST／A_GATE 不因 TRAIN 诊断或 CPU 表示通过自动晋级。[当前进度与下一合法工作](https://github.com/Leo-6-maker/go2-arx5-hierarchical-vla/blob/04ca26332828760d484fe406162338fd8267236e/reports/SLA_V92_SLA_BASE_FIRST_POLICY/V96_PROGRESS_AG0_F9_ACTUAL_20261130.md)

[实际授权](https://github.com/Leo-6-maker/go2-arx5-hierarchical-vla/blob/04ca26332828760d484fe406162338fd8267236e/reports/SLA_V92_SLA_BASE_FIRST_POLICY/V96_USER_ALLOCATION_ACTUAL.json) 保留原预算与 2026-12-05 12:41:52 SGT 截止。已有角色内无需因为导航变更再逐卡审批，本次整理也不扩大角色或接管运行。

[历史演示](docs/PROJECT_OVERVIEW.md) · [研究索引](docs/RESEARCH_INDEX.md) · [整理前状态全文](https://github.com/Leo-6-maker/go2-arx5-hierarchical-vla/blob/a718abb5a18a299e116326af59ead3ccb1db4e9a/CURRENT_SCIENCE_STATUS.md) · [维护记录](docs/maintenance/2026-11-30/REPOSITORY_NAVIGATION.md)
