# 当前工作入口 · 2026-11-30

先区分三类材料：**计划定义要做什么，实际授权定义允许做什么，执行回执记录已经发生什么。** 当前研究是 SLA V9.6；历史 GR00T／ARX5 首轮路线可从页末追溯。

## 阅读顺序

1. [科学状态与证据边界](CURRENT_SCIENCE_STATUS.md)：固定提交与较新运行观察分别列出。
2. [V9.6 PLAN](https://github.com/Leo-6-maker/go2-arx5-hierarchical-vla/blob/1b8072ae8484c16a6801aa449219ae0056f784f8/docs/protocols/SLA_V96_GUARDED_EXPERIENCE_AGENTIC_PLAN_20261130.md) 与 [REGISTRY](https://github.com/Leo-6-maker/go2-arx5-hierarchical-vla/blob/1b8072ae8484c16a6801aa449219ae0056f784f8/docs/protocols/SLA_V96_GUARDED_EXPERIENCE_AGENTIC_REGISTRY_20261130.json)：研究问题、固定身份、阶段条件和停止条件。
3. [实际用户授权](https://github.com/Leo-6-maker/go2-arx5-hierarchical-vla/blob/04ca26332828760d484fe406162338fd8267236e/reports/SLA_V92_SLA_BASE_FIRST_POLICY/V96_USER_ALLOCATION_ACTUAL.json) 与 [实际 16 卡名册](https://github.com/Leo-6-maker/go2-arx5-hierarchical-vla/blob/04ca26332828760d484fe406162338fd8267236e/reports/SLA_V92_SLA_BASE_FIRST_POLICY/V96_ACTUAL_GRANTED_ROSTER16.json)：已批准范围晚于计划中的待批准状态。
4. [PR #531](https://github.com/Leo-6-maker/go2-arx5-hierarchical-vla/pull/531) 与 [22:52 中途进度](https://github.com/Leo-6-maker/go2-arx5-hierarchical-vla/blob/04ca26332828760d484fe406162338fd8267236e/reports/SLA_V92_SLA_BASE_FIRST_POLICY/V96_PROGRESS_AG0_F9_ACTUAL_20261130.md)：核对后续运行、结算与阻塞；该回执晚于累计 STATUS 的入口修复段。
5. [代码地图](docs/CODE_MAP.md)、[AGENTS.md](AGENTS.md) 和 [仓库工作流](docs/REPOSITORY_WORKFLOW.md)：确认源码来源及维护方式。

## 按工作目的查找

| 目的 | 阅读入口 |
| --- | --- |
| 了解研究路线和下一阶段 | [实验路线图](docs/EXPERIMENT_ROADMAP.md) |
| 找当前推理、采集、解码或 RECAP 代码 | [代码地图](docs/CODE_MAP.md) |
| 找已有成功、失败、阴性对照和缺口 | [研究索引](docs/RESEARCH_INDEX.md) |
| 找模型身份、实际批准和原始流水 | [报告索引](reports/README.md) |
| 了解目录职责、分支和保存方式 | [仓库指南](docs/REPOSITORY_GUIDE.md) |
| 查看可展示的历史结果 | [项目概览与演示](docs/PROJECT_OVERVIEW.md) |

## 版本关系

| 角色 | 审计时固定身份 | 用途 |
| --- | --- | --- |
| 整理前 `main` | [`a718abb5`](https://github.com/Leo-6-maker/go2-arx5-hierarchical-vla/tree/a718abb5a18a299e116326af59ead3ccb1db4e9a) | 已整合源码与历史证据 |
| 计划 PR #530 | [`1b8072ae`](https://github.com/Leo-6-maker/go2-arx5-hierarchical-vla/tree/1b8072ae8484c16a6801aa449219ae0056f784f8) | V9.6 计划定义 |
| 执行 PR #531 | [`04ca2633`](https://github.com/Leo-6-maker/go2-arx5-hierarchical-vla/tree/04ca26332828760d484fe406162338fd8267236e) | 实际授权、运行入口修复和截至该提交的回执 |

分支和 PR 会继续变化；引用实验结论使用固定提交，查进展使用最新 PR。`main`、计划、执行分支不能互当部署版本。当前采集由原 #531 owner 负责；维护 checkout 不接管它的调度、租约或正在使用的文件。

## 历史入口

[2026-11-11 START_HERE](https://github.com/Leo-6-maker/go2-arx5-hierarchical-vla/blob/a718abb5a18a299e116326af59ead3ccb1db4e9a/START_HERE.md) · [2026-11-11 状态页](https://github.com/Leo-6-maker/go2-arx5-hierarchical-vla/blob/a718abb5a18a299e116326af59ead3ccb1db4e9a/CURRENT_SCIENCE_STATUS.md) · [旧 GR00T 代码地图](https://github.com/Leo-6-maker/go2-arx5-hierarchical-vla/blob/a718abb5a18a299e116326af59ead3ccb1db4e9a/docs/CODE_MAP.md) · [Stage19–45A 时间线](docs/RESEARCH_TIMELINE.md)

历史文件里的“当前”“下一步”和资源门描述其原时点，不是今天的机器状态。科学结论和原始限制保留，不通过入口整理重新解释。
