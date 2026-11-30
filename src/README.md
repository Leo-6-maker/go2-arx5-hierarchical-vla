# 已集成源码索引

此目录列出 main 已整合的公共 Python 包。当前 SLA 执行代码另见 [代码地图](../docs/CODE_MAP.md)；不要将当前执行环境的 import 名称推断为本目录已存在的文件。

| 包／模块 | 用途 |
| --- | --- |
| [contracts/](go2arx5_vla/contracts/) · [structured_action.py](go2arx5_vla/structured_action.py) | 公共合同与结构化动作 |
| [adapters/](go2arx5_vla/adapters/) · [providers/](go2arx5_vla/providers/) | 适配器和 provider 边界 |
| [runtime/](go2arx5_vla/runtime/) · [safety/](go2arx5_vla/safety/) | 运行生命周期和安全接口 |
| [motion_api/](go2arx5_vla/motion_api/) · [trajectory/](go2arx5_vla/trajectory/) | Motion API 与轨迹 |
| [data/](go2arx5_vla/data/) · [task_data/](go2arx5_vla/task_data/) | 数据和任务数据边界 |
| [evaluation/](go2arx5_vla/evaluation/) · [metrics/](go2arx5_vla/metrics/) · [diagnostics/](go2arx5_vla/diagnostics/) | 评估、指标和诊断 |
| [wbc/](go2arx5_vla/wbc/) · [target_mujoco/](go2arx5_vla/target_mujoco/) · [target_sim/](go2arx5_vla/target_sim/) | 已整合的 WBC／仿真边界 |
| [artifacts/](go2arx5_vla/artifacts/) · [experiments/](go2arx5_vla/experiments/) | 制品身份与实验辅助 |

本次整理前 main 和固定执行快照的 src 各含 120 个文件，均没有 `sla_adapter/` 或 `world_model/` 两个包目录；当前 runtime 对它们的依赖需要按封存环境追溯。`pyproject.toml` 描述本公共包，不代表完整实验环境的依赖已齐备。

源码和测试的现有接口保持原语义。本次增加 README，不移动包、不改变 import 路径或训练／控制代码。

[脚本索引](../scripts/README.md) · [已有测试](../tests/) · [仓库工作流](../docs/REPOSITORY_WORKFLOW.md)
