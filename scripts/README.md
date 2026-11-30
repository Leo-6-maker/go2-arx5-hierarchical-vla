# 脚本索引

先看 [代码地图](../docs/CODE_MAP.md)。脚本通常绑定某个实验阶段、模型和运行环境；其路径是报告和封存 manifest 的来源标识。

## 当前 SLA

当前 SLA 代码位于 [执行快照的 scripts/sla/](https://github.com/Leo-6-maker/go2-arx5-hierarchical-vla/tree/04ca26332828760d484fe406162338fd8267236e/scripts/sla)，尚未集成到本次整理前的 main。重点阅读：

| 目的 | 固定入口 |
| --- | --- |
| 模型定义与训练 | [v91_sla_single_task.py](https://github.com/Leo-6-maker/go2-arx5-hierarchical-vla/blob/04ca26332828760d484fe406162338fd8267236e/scripts/sla/v91_sla_single_task.py) · [v92_fast_worker.py](https://github.com/Leo-6-maker/go2-arx5-hierarchical-vla/blob/04ca26332828760d484fe406162338fd8267236e/scripts/sla/v92_fast_worker.py) |
| 推理和冻结 F7-B | [v92_provider.py](https://github.com/Leo-6-maker/go2-arx5-hierarchical-vla/blob/04ca26332828760d484fe406162338fd8267236e/scripts/sla/v92_provider.py) · [v96_f7b_provider.py](https://github.com/Leo-6-maker/go2-arx5-hierarchical-vla/blob/04ca26332828760d484fe406162338fd8267236e/scripts/sla/v96_f7b_provider.py) |
| 夹爪表示与历史对照 | [f7_bounded_decoder.py](https://github.com/Leo-6-maker/go2-arx5-hierarchical-vla/blob/04ca26332828760d484fe406162338fd8267236e/scripts/sla/f7_bounded_decoder.py) · [f8_smooth_bounded_decoder.py](https://github.com/Leo-6-maker/go2-arx5-hierarchical-vla/blob/04ca26332828760d484fe406162338fd8267236e/scripts/sla/f8_smooth_bounded_decoder.py) |
| 有条件采集和原生绑定 | [v96_run.py](https://github.com/Leo-6-maker/go2-arx5-hierarchical-vla/blob/04ca26332828760d484fe406162338fd8267236e/scripts/sla/v96_run.py) · [v96_native_entry.py](https://github.com/Leo-6-maker/go2-arx5-hierarchical-vla/blob/04ca26332828760d484fe406162338fd8267236e/scripts/sla/v96_native_entry.py) |
| RECAP | [v94_recap_reward.py](https://github.com/Leo-6-maker/go2-arx5-hierarchical-vla/blob/04ca26332828760d484fe406162338fd8267236e/scripts/sla/v94_recap_reward.py) · [v95_action_credit_compatibility.py](https://github.com/Leo-6-maker/go2-arx5-hierarchical-vla/blob/04ca26332828760d484fe406162338fd8267236e/scripts/sla/v95_action_credit_compatibility.py) |

当前执行环境还需要封存的 SLA／M38 运行来源，见 [依赖说明](../docs/CODE_MAP.md#运行端依赖)。这些链接供源码阅读，不能当作新运行命令。

## main 中的历史和维护脚本

| 路径／族 | 用途 |
| --- | --- |
| [maintenance/](maintenance/) · [operations/](operations/) · [workspace_consolidation/](workspace_consolidation/) | 各时期维护与操作工具；先读其精确作用和适用时点 |
| [pi0294/](pi0294/) · [pi0292/](pi0292/) | 历史适配、资格、审计与研究实现 |
| `pi0268_execution/` 至 `pi0291_*` 等目录 | 各阶段的执行和数据路径；使用对应协议和回执定位 |
| `stage19_*` 至 `stage45*` 等脚本 | 早期实验、原生接口及归因研究；从 [历史时间线](../docs/RESEARCH_TIMELINE.md) 查科学角色 |
| [visualization/](visualization/) | 已有可视化工具 |

同名功能或相同文件内容不表示可互换版本。保留原路径，不批量合并、改名或删除已封存 runner。

## 阅读与验证

源码阅读不需要执行脚本。`--help`、`*_cpu`、`qualify` 等命名不保证没有导入或运行副作用；当前采集入口可以创建模型和推进物理，必须按其已有授权及原 owner 执行。

[研究索引](../docs/RESEARCH_INDEX.md) · [仓库工作流](../docs/REPOSITORY_WORKFLOW.md) · [整理前脚本索引](https://github.com/Leo-6-maker/go2-arx5-hierarchical-vla/blob/a718abb5a18a299e116326af59ead3ccb1db4e9a/scripts/README.md)
