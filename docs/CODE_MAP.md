# 代码地图 · 2026-11-30

**先选版本，再找模块。** 当前 SLA 实现主要位于 [执行快照 `04ca2633`](https://github.com/Leo-6-maker/go2-arx5-hierarchical-vla/tree/04ca26332828760d484fe406162338fd8267236e/scripts/sla)，本次整理前的 `main` 尚未包含 `scripts/sla/`。下表的当前源码均为固定执行提交链接。

## 当前 SLA 入口

| 能力 | 固定源码 | 职责与适用边界 |
| --- | --- | --- |
| SLA-base 模型／参数定义 | [v91_sla_single_task.py](https://github.com/Leo-6-maker/go2-arx5-hierarchical-vla/blob/04ca26332828760d484fe406162338fd8267236e/scripts/sla/v91_sla_single_task.py) | 官方父权重、H40、训练参数筛选和 flow-matching 实现；其中历史步骤常量不是当前总预算 |
| SLA 训练／完整恢复 | [v92_fast_worker.py](https://github.com/Leo-6-maker/go2-arx5-hierarchical-vla/blob/04ca26332828760d484fe406162338fd8267236e/scripts/sla/v92_fast_worker.py) | 有限训练段、真实数据与 optimizer／EMA／参数保存恢复；当前冻结采集不通过它更新 SLA |
| 冻结 Control 推理 | [v92_provider.py](https://github.com/Leo-6-maker/go2-arx5-hierarchical-vla/blob/04ca26332828760d484fe406162338fd8267236e/scripts/sla/v92_provider.py) | RGB／state／语言部署输入、固定参数／统计量／tokenizer、原始 H40；下游负责物理转换和安全门 |
| F7-B 头部训练 | [f7_b_head_train.py](https://github.com/Leo-6-maker/go2-arx5-hierarchical-vla/blob/04ca26332828760d484fe406162338fd8267236e/scripts/sla/f7_b_head_train.py) | 真实前耗夹爪命令特征、fresh head／Adam、固定批次与完整恢复；已结项的研究实现 |
| F7 夹爪解码 | [f7_bounded_decoder.py](https://github.com/Leo-6-maker/go2-arx5-hierarchical-vla/blob/04ca26332828760d484fe406162338fd8267236e/scripts/sla/f7_bounded_decoder.py) | 前耗命令锚定的递归有界 jaw 解码、逆编码与监督；非 jaw 通道保持 |
| F8-S 对照 | [f8_smooth_bounded_decoder.py](https://github.com/Leo-6-maker/go2-arx5-hierarchical-vla/blob/04ca26332828760d484fe406162338fd8267236e/scripts/sla/f8_smooth_bounded_decoder.py) | 平滑有界映射与严格逆编码；历史阴性对照，非当前采集 provider |
| V9.6 冻结策略 | [v96_f7b_provider.py](https://github.com/Leo-6-maker/go2-arx5-hierarchical-vla/blob/04ca26332828760d484fe406162338fd8267236e/scripts/sla/v96_f7b_provider.py) | Control250＋prefix extractor＋F7-B250；固定 noise、三组件记账及已算特征归档 |
| V9.6 原生绑定 | [v96_native_entry.py](https://github.com/Leo-6-maker/go2-arx5-hierarchical-vla/blob/04ca26332828760d484fe406162338fd8267236e/scripts/sla/v96_native_entry.py) | 核验实际授权／16卡／隔离／场景，再绑定运行端固定 M38 物理执行器 |
| V9.6 采集与结算 | [v96_run.py](https://github.com/Leo-6-maker/go2-arx5-hierarchical-vla/blob/04ca26332828760d484fe406162338fd8267236e/scripts/sla/v96_run.py) | 原 owner／租约内顺序执行、预算、deadline、ACK／终态和阶段条件；具有模型与物理副作用 |
| 中间特征归档 | [v95_neural_intermediate_archive.py](https://github.com/Leo-6-maker/go2-arx5-hierarchical-vla/blob/04ca26332828760d484fe406162338fd8267236e/scripts/sla/v95_neural_intermediate_archive.py) | 保存已计算的 prefix、raw／normalized、logits、previous、noise 和哈希；归档本身不是消费 ACK |
| RECAP 回报／优势 | [v94_recap_reward.py](https://github.com/Leo-6-maker/go2-arx5-hierarchical-vla/blob/04ca26332828760d484fe406162338fd8267236e/scripts/sla/v94_recap_reward.py) | 真实时间与终态的 return、单 P10 advantage；保留 UNKNOWN、缺口和干预边界 |
| RECAP 动作兼容 | [v95_action_credit_compatibility.py](https://github.com/Leo-6-maker/go2-arx5-hierarchical-vla/blob/04ca26332828760d484fe406162338fd8267236e/scripts/sla/v95_action_credit_compatibility.py) | 实际消费 SE(3)、时间、ACK、非 jaw 语义、jaw 逆编码与支持门；表示筛查不代替安全门 |

以上 12 个文件在审计的执行快照存在，在整理前 `main a718abb5` 均不存在。本次只建立索引，不复制实现到 main，也不改变现役模型或解码器。

## 运行端依赖

`v92_provider.py` 等源码实际导入 `go2arx5_vla.sla_adapter`；原生链还使用 `world_model` 相关模块。**这两个目录均不在所查 main 或执行快照的 `src/` 树中。** 运行端使用封存来源及实际环境，不应凭 import 名称生成不存在的仓库路径。

原 `m38_native_link_v1.py`／`m38_a_native_v1.py` 也不在该执行快照。`v96_native_entry.py` 通过已有 runtime 路径和 SHA 校验绑定封存 M38 入口；它是绑定面，不是完整物理执行器源码。代码采用前须沿 [实际子进程环境资格](https://github.com/Leo-6-maker/go2-arx5-hierarchical-vla/blob/04ca26332828760d484fe406162338fd8267236e/reports/SLA_V92_SLA_BASE_FIRST_POLICY/V96_ENTRY02_EXACT_NATIVE_ENV_CPU16_ACTUAL.json) 和 [worker bundle 资格](https://github.com/Leo-6-maker/go2-arx5-hierarchical-vla/blob/04ca26332828760d484fe406162338fd8267236e/reports/SLA_V92_SLA_BASE_FIRST_POLICY/V96_ENTRY02_WORKER_BUNDLE_CPU_ACTUAL.json) 追溯真实来源。

因此，fresh clone main 或当前执行分支都不能直接被称为已具备完整实验环境。现有 [pyproject.toml](../pyproject.toml) 是公共包元数据，不是 SLA／MuJoCo／WBC 全栈安装配方。

## main 已整合的模块

| 路径 | 导航用途 |
| --- | --- |
| [contracts/](../src/go2arx5_vla/contracts/) · [structured_action.py](../src/go2arx5_vla/structured_action.py) | 公共结构化接口与动作表示 |
| [adapters/](../src/go2arx5_vla/adapters/) · [providers/](../src/go2arx5_vla/providers/) | 已整合的适配和 provider 边界 |
| [runtime/](../src/go2arx5_vla/runtime/) · [safety/](../src/go2arx5_vla/safety/) | 生命周期与原安全接口 |
| [trajectory/](../src/go2arx5_vla/trajectory/) · [motion_api/](../src/go2arx5_vla/motion_api/) | 轨迹和 Motion API |
| [evaluation/](../src/go2arx5_vla/evaluation/) · [metrics/](../src/go2arx5_vla/metrics/) | 已整合的评估与指标实现 |
| [wbc/](../src/go2arx5_vla/wbc/) · [target_mujoco/](../src/go2arx5_vla/target_mujoco/) | 已整合的原生 WBC／目标仿真边界；具体资格依原阶段记录 |
| [data/](../src/go2arx5_vla/data/) · [task_data/](../src/go2arx5_vla/task_data/) | 数据合同与任务数据处理 |

这些目录的存在不表示它们就是 V9.6 所用封存 runtime 的同一版本。[src 索引](../src/README.md) 保持这一范围区分。

## 设计、实现与资格分别看

- AG0 已有 [CPU 影子实现](https://github.com/Leo-6-maker/go2-arx5-hierarchical-vla/blob/04ca26332828760d484fe406162338fd8267236e/scripts/sla/v96_ag0_shadow.py) 与 [旧5回合分析](https://github.com/Leo-6-maker/go2-arx5-hierarchical-vla/blob/04ca26332828760d484fe406162338fd8267236e/reports/SLA_V92_SLA_BASE_FIRST_POLICY/V96_AG0_OLD5_ACTUAL.json)；两次已知非法接触未被 abort 候选捕获，仍不可据此实控。历史 fd1_shadow 等脚本不替代它。
- F9 已有 [全动作 CPU 表示实现](https://github.com/Leo-6-maker/go2-arx5-hierarchical-vla/blob/04ca26332828760d484fe406162338fd8267236e/scripts/sla/v96_f9_full_action_cpu.py) 与 [第三版支持分析](https://github.com/Leo-6-maker/go2-arx5-hierarchical-vla/blob/04ca26332828760d484fe406162338fd8267236e/reports/SLA_V92_SLA_BASE_FIRST_POLICY/V96_F9_CPU03_ACTUAL.json)；尚未训练或取得原生执行资格。
- [V9.6 RECAP 归档 reader](https://github.com/Leo-6-maker/go2-arx5-hierarchical-vla/blob/04ca26332828760d484fe406162338fd8267236e/scripts/sla/v96_recap_archive.py) 已有源码；数学、归档和准入代码存在，不代表价值模型或 policy 更新已完成。
- 历史训练、提交、采集脚本有实际副作用。源码阅读和链接核验不需要执行或导入它们。

[研究证据](RESEARCH_INDEX.md) · [脚本索引](../scripts/README.md) · [旧 GR00T 代码地图](https://github.com/Leo-6-maker/go2-arx5-hierarchical-vla/blob/a718abb5a18a299e116326af59ead3ccb1db4e9a/docs/CODE_MAP.md)
