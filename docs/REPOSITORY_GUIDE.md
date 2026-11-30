# 仓库指南

仓库保存公共源码、版本化实验实现和证据索引。目录整理以可定位、可追溯为目标；封存报告和运行脚本保持原路径。

## 三种版本

| 版本 | 职责 | 查找 |
| --- | --- | --- |
| `main` | 整合与发布入口、已合入的公共源码和历史证据 | [目录](../README.md) |
| 计划分支 | 研究设计、阶段依赖和提案 | [协议索引](protocols/README.md)，当前 PR #530 |
| 执行分支 | 实际批准、实现、终态和消耗 | [研究索引](RESEARCH_INDEX.md)，当前 PR #531 |

当前 SLA 的 `scripts/sla/` 尚不在本次整理前的 `main`；当前执行快照也有封存运行依赖。参见 [代码地图](CODE_MAP.md)。合并导航页不是合并实验实现或部署运行环境。

## 目录职责

| 目录 | 内容与维护方式 |
| --- | --- |
| [src/](../src/README.md) | 公共合同、适配器、生命周期、评估和原生边界；语义修改单独评审 |
| [scripts/](../scripts/README.md) | 具体实验、审计和维护入口；阶段名与路径用于追溯 |
| [tests/](../tests/) | 现有 CPU 合同、解析、来源及回归测试；验证范围跟随实际改动 |
| [reports/](../reports/README.md) | 原实验结果、终态和实际消耗；新增更正与来源链接，不抹除旧结果 |
| [manifests/](../manifests/) | 小型输入与运行身份清单 |
| [artifact_manifests/](../artifact_manifests/) | 外部权重、数据和运行资产的逻辑引用 |
| [docs/](README.md) | 当前导航、协议、架构、交接、历史和维护记录 |
| [hpc/](../hpc/README.md) | 历史 PBS 与运行包装器；当前 SLA 作业入口另见代码地图 |
| [configs/](../configs/) | 公共示例和 schema；机密或机器本地路径配置按现有忽略规则管理 |
| [experiments/](../experiments/) | 小型实验元数据和入口说明 |
| [infrastructure/](../infrastructure/) | 已有工作区与发布身份记录 |
| [third_party/](../third_party/) | 第三方依赖说明与身份记录 |

## 查找方法

在管理 checkout 内，优先用 `rg --files` 定位文件，再用 `rg` 搜索具体符号或报告名。找当前 SLA 代码时先核对分支；在 main 查不到 `scripts/sla/` 不代表执行端没有该代码。

读源码无需导入模块。`--help`、文件名中的 `cpu` 或“资格脚本”字样都不保证没有导入或运行副作用；导航整理使用 Git tree、源码文本及链接核验即可。

## 制品与历史

权重、数据、视频、模型数组和 WBC bundle 可能位于运行端或既有外部制品位置。仓库里的路径或哈希是证据引用，不保证 fresh clone 能直接访问。使用原身份和原交付方式，不为整理重建、上传或删除大制品。

相同 blob SHA 不等于可删的重复证据：多个回合可合法引用相同配置或回执。分支保留也不等于都可执行；退役须先查实际消费者、PR 依赖、精确头部和历史保存需求。

[维护工作流](REPOSITORY_WORKFLOW.md) · [本次盘点](maintenance/2026-11-30/REPOSITORY_NAVIGATION.md) · [整理前指南](https://github.com/Leo-6-maker/go2-arx5-hierarchical-vla/blob/a718abb5a18a299e116326af59ead3ccb1db4e9a/docs/REPOSITORY_GUIDE.md)
