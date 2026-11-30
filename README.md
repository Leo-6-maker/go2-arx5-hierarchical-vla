# Go2 + ARX5 · VLA + frozen WBC

研究视觉语言动作策略（VLA）如何通过可审计的末端轨迹接口，在冻结全身控制器（WBC）的 Go2＋ARX5 上完成操作任务。已有结果来自 MuJoCo 仿真；GR00T 与 SLA 的历史实验各自保留原定义和证据。

[开始阅读](START_HERE.md) · [科学状态与来源](CURRENT_SCIENCE_STATUS.md) · [代码地图](docs/CODE_MAP.md) · [文档目录](docs/README.md) · [历史演示](docs/PROJECT_OVERVIEW.md)

## 当前研究方向：SLA V9.6

主线是上层 VLA 后训练与本体适配：冻结 F7-B 的有条件自然经验采集、AG0 影子监测、F9 全动作适配准备，以及满足数据与价值门之后的 RECAP。WBC、MPC、L1、PD、夹爪驱动和原物理安全条件保持原合同。

| 需要了解什么 | 入口 |
| --- | --- |
| 当前方案与阶段依赖 | [V9.6 固定计划](https://github.com/Leo-6-maker/go2-arx5-hierarchical-vla/blob/1b8072ae8484c16a6801aa449219ae0056f784f8/docs/protocols/SLA_V96_GUARDED_EXPERIENCE_AGENTIC_PLAN_20261130.md) · [计划 PR #530](https://github.com/Leo-6-maker/go2-arx5-hierarchical-vla/pull/530) |
| 已批准的实际范围 | [V9.6 实际授权](https://github.com/Leo-6-maker/go2-arx5-hierarchical-vla/blob/04ca26332828760d484fe406162338fd8267236e/reports/SLA_V92_SLA_BASE_FIRST_POLICY/V96_USER_ALLOCATION_ACTUAL.json) · [固定 16 卡名册](https://github.com/Leo-6-maker/go2-arx5-hierarchical-vla/blob/04ca26332828760d484fe406162338fd8267236e/reports/SLA_V92_SLA_BASE_FIRST_POLICY/V96_ACTUAL_GRANTED_ROSTER16.json) |
| 最新执行进展与结算 | [执行 PR #531](https://github.com/Leo-6-maker/go2-arx5-hierarchical-vla/pull/531) · [最新纳入的中途回执](https://github.com/Leo-6-maker/go2-arx5-hierarchical-vla/blob/04ca26332828760d484fe406162338fd8267236e/reports/SLA_V92_SLA_BASE_FIRST_POLICY/V96_PROGRESS_AG0_F9_ACTUAL_20261130.md) |
| 当前源码、外部依赖与已集成代码 | [代码地图](docs/CODE_MAP.md) |
| 阴性结果、STOP、模型身份和消耗记录 | [研究证据索引](docs/RESEARCH_INDEX.md) · [报告目录](reports/README.md) |

V9.6 的实际授权晚于计划文档中的“待批准／Blocked”快照；判断执行范围须同时阅读实际授权与后续审计。运行观察、已结算终态、任务发布资格分别报告。文档整理不会产生新的实验结果或执行权限。

## 代码和证据在哪里

| 目录 | 用途 |
| --- | --- |
| [src/](src/README.md) | 已整合的公共合同、接口、运行生命周期、评估和 WBC 边界 |
| [scripts/](scripts/README.md) | 历史实验与维护脚本；当前 SLA 脚本的固定分支入口 |
| [docs/](docs/README.md) | 当前路线、代码地图、协议、历史与维护记录 |
| [reports/](reports/README.md) | 实验报告、终态、实际回执与来源索引 |
| [tests/](tests/) | 已有 CPU 合同与回归测试 |
| [hpc/](hpc/README.md) | 历史 PBS／运行包装器 |
| [manifests/](manifests/) · [artifact_manifests/](artifact_manifests/) | 小型身份清单与外部制品引用 |

`main` 是整合和发布入口。当前 SLA 执行栈仍在独立分支，且依赖封存运行环境；更新这些导航不表示实验代码已合入 `main`，也不表示 fresh clone 已具备完整训练或仿真环境。

## 维护与历史

贡献前读 [AGENTS.md](AGENTS.md) 和 [仓库工作流](docs/REPOSITORY_WORKFLOW.md)。原脚本路径、科学协议、失败结果、权重身份和全部消耗保留；运行中的 source bundle 按其固定身份使用。

[历史 GR00T／SHIFT7 演示](docs/PROJECT_OVERVIEW.md) · [旧阶段时间线](docs/RESEARCH_TIMELINE.md) · [本次整理记录](docs/maintenance/2026-11-30/REPOSITORY_NAVIGATION.md) · [整理前首页](https://github.com/Leo-6-maker/go2-arx5-hierarchical-vla/blob/a718abb5a18a299e116326af59ead3ccb1db4e9a/README.md)
