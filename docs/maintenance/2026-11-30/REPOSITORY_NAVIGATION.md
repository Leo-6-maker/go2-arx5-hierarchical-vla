# 仓库导航整理记录 · 2026-11-30

## 为什么整理

main 最后整合到 a718abb5a18a299e116326af59ead3ccb1db4e9a，但根 README、START_HERE、状态、代码地图与路线图仍把 11 月 11 日 GR00T 原生相机／公开 ARX5 首轮称为当前研究。部分 scripts／reports／HPC 入口还停在 Stage19–44R；当前 SLA V9.6 的计划、实际授权与执行记录需要跨分支查找。

本次建立统一入口和准确版本关系，保持所有科学与运行内容的原身份。

## 审计来源

| 对象 | 固定身份／时点 |
| --- | --- |
| 整理前 main | [a718abb5](https://github.com/Leo-6-maker/go2-arx5-hierarchical-vla/tree/a718abb5a18a299e116326af59ead3ccb1db4e9a)；实际 tree 87f47e9b1f6221b6534091a927f2146aa4d81afe |
| 当前计划 | [PR #530](https://github.com/Leo-6-maker/go2-arx5-hierarchical-vla/pull/530)，[1b8072ae](https://github.com/Leo-6-maker/go2-arx5-hierarchical-vla/blob/1b8072ae8484c16a6801aa449219ae0056f784f8/docs/protocols/SLA_V96_GUARDED_EXPERIENCE_AGENTIC_PLAN_20261130.md) |
| 执行审计 | [PR #531](https://github.com/Leo-6-maker/go2-arx5-hierarchical-vla/pull/531)，[04ca2633](https://github.com/Leo-6-maker/go2-arx5-hierarchical-vla/blob/04ca26332828760d484fe406162338fd8267236e/reports/SLA_V92_SLA_BASE_FIRST_POLICY/V96_PROGRESS_AG0_F9_ACTUAL_20261130.md) |
| 较新运行观察 | 固定中途回执 2026-11-30 22:52:28 SGT；两张 F1 TRAIN 成功，采集未终结；PR正文22:55:14 SGT更新 |
| 仓库盘点 | 完整递归 Git tree，truncated=false；分支列表分页读取至空页 |

较新的实际授权已允许 V9.6 16 卡条件采集，不能把计划发布前的 Blocked 当成当前状态。最新纳入的中途报告封存两张F1结果；该提交未更新累计 STATUS，故进度入口优先指向新回执。没有据中途回执补造整批终态。本次维护只读 GitHub 证据，没有直接检查服务器。

## 文件和分支盘点

| 项目 | 整理前数量 |
| --- | ---: |
| 全仓库文件（Git blobs） | 9,485 |
| reports | 5,738 |
| scripts | 2,697 |
| docs | 571 |
| src | 120 |
| tests | 208 |
| hpc | 64 |
| 分支（本次维护分支创建前） | 440 |
| 相同 blob 的组数／涉及路径 | 214／459 |

未发现已跟踪的 Python 缓存文件或 .DS_Store。相同 blob 抽查包含历史回合的配置／回执、归档和包初始化文件，不能据重复内容直接删除。分支多不等于可无条件退役；本次未删分支。

## 实际整理内容

| 层 | 改动 |
| --- | --- |
| 主入口 | 重写 README、START_HERE、CURRENT_SCIENCE_STATUS；区分当前方向、实际授权、运行观察与终态 |
| 当前导航 | 更新 CODE_MAP、EXPERIMENT_ROADMAP、RESEARCH_INDEX、REPOSITORY_GUIDE、REPOSITORY_WORKFLOW；PROJECT_STATUS 保持跳转 |
| 目录索引 | 新增 docs/README、docs/protocols/README、src/README；更新 scripts/reports/hpc README |
| 历史标记 | AGENTS 增加当前导航并完整保留旧正文；PROJECT_OVERVIEW、RESEARCH_TIMELINE、ACCEPTED_BASELINES 只加历史提示 |
| 来源记录 | 本页与 [机器可读审计](REPOSITORY_NAVIGATION_AUDIT.json) 记录固定版本、盘点与验证范围 |

当前 12 个核心 SLA 源码入口及 3 个新 CPU分析／归档入口均使用固定执行分支 URL，因为它们不在 main。两个所查 src 树均没有 sla_adapter/、world_model/；当前运行所需的 M38 源文件也由封存运行环境提供。导航列出这些依赖边界，不制造不存在的相对链接。

原 F7-B、D8、F8 阴性和原 STOP 全部保留。F7-B head 是当前采集的冻结依赖，阴性结项不是删除这组状态文件的依据。

## 变更边界

仅修改导航 Markdown 和本次维护 JSON。源码、科学协议正文、参数、模型、数据、原报告、流水、seed、预算和安全门均不修改；报告目录仅改 README。没有移动原文件、删除分支、重写历史、更新 #531 分支、合并实验栈或变更运行 checkout。

采用从 main 固定头创建的独立文档分支，通过普通 PR 交付。当前计划与执行分支可继续推进，本次引用的固定证据不随之漂移。

## 验证方式

- 新增或重写的导航链接按 main 加本次变更后的路径集合、固定计划树和固定执行树核对。
- 当前 SLA 12 个源码入口确认存在于执行树且不在整理前 main。
- 四份保留原正文的文件验证其原内容逐字保留；仅导航提示在前。
- JSON 可解析；差异范围仅导航 Markdown／维护 JSON，无删除、重命名或运行源码变更。
- 发布时回读远端提交、分支和文件；GitHub CI 状态另在 PR 中核对，不把静态检查当 runtime 或科学 PASS。
- 未导入项目代码，未运行模型、训练、仿真或完整项目测试；本次文档验证覆盖路径、来源和保存边界。

盘点数固定在整理前快照，不维护实时仓库计数。检查统计见 [机器可读审计](REPOSITORY_NAVIGATION_AUDIT.json)。

[返回工作入口](../../../START_HERE.md) · [原首页](https://github.com/Leo-6-maker/go2-arx5-hierarchical-vla/blob/a718abb5a18a299e116326af59ead3ccb1db4e9a/README.md) · [原工作流](https://github.com/Leo-6-maker/go2-arx5-hierarchical-vla/blob/a718abb5a18a299e116326af59ead3ccb1db4e9a/docs/REPOSITORY_WORKFLOW.md)
