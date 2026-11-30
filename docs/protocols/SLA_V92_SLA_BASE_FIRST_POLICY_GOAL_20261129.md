> **2026-11-30 V9.3 latest scope — 上层VLA本体适配 / 后训练优先：** [GOAL](SLA_V93_UPPER_VLA_ADAPTATION_GOAL_20261130.md) · [PLAN](SLA_V93_UPPER_VLA_ADAPTATION_PLAN_20261130.md) · [REGISTRY](SLA_V93_UPPER_VLA_ADAPTATION_REGISTRY_20261130.json) · [RUNBOOK](SLA_V93_UPPER_VLA_ADAPTATION_RUNBOOK_20261130.md) · [CODEX_START](SLA_V93_UPPER_VLA_ADAPTATION_CODEX_START_20261130.md)。用户明确下层WBC暂时不作为研究任务；冻结WBC/L1/PD/原G40安全，已获批Governor单卡按原范围结算，不主动扩底层RL/G60/G80。旧F4/F5/BALANCE/F6结论保留，F7-A/B、D0与上层RL0为后继，工程不限次数/GPU共享保持，新增正式/组件/物理/RL角色须实际批准。以下原历史计划、资源和安全门保留；冲突的研究优先级按V9.3执行。

> **2026-11-30 F5 / 最新用户授权（优先于下方历史工程32/64和单次F4储备表述）：** [PLAN](SLA_V92_F5_CONSUMPTION_AWARE_PROGRESS_PLAN_20261130.md) · [REGISTRY](SLA_V92_F5_CONSUMPTION_AWARE_PROGRESS_REGISTRY_20261130.json) · [CODEX_START](SLA_V92_F5_CONSUMPTION_AWARE_PROGRESS_CODEX_START_20261130.md)。工程资格累计更新次数不设上限，原A32/B32/64仅历史；实际账本、有限job、Hopper80h/总320h/截止、正式/离线/物理权限保持。F4阴性关闭，原修复1K内已用500，剩500改F5（Treatment先250，精确Control可复用则余250保留，否则匹配Control250）；F5离线CPU/GPU工程及合格正式不等待完整GQ物理资格，原生仍须实际保护和角色许可。下方所有旧F4/工程上限按此修订解释，不重置实际，不自动扩B/RL。

> **2026-11-29 additive GQ amendment:** [PLAN](SLA_V92_GQ_GRIPPER_EXECUTOR_PLAN_20261129.md) · [REGISTRY](SLA_V92_GQ_GRIPPER_EXECUTOR_REGISTRY_20261129.json) · [CODEX_START](SLA_V92_GQ_GRIPPER_EXECUTOR_CODEX_START_20261129.md). Original V9.2 remains active, including existing F4 matched40 gates. Gripper capability qualification is a priority parallel diagnostic; 40 mm/s stays the immutable original contract until a separately qualified and admitted G60 version is evaluated. No new physics/optimization entitlement from plan publication. Keep original full task and A_GATE/B dependencies.

# V9.2 — SLA-base First Usable High-level Policy
**当前新执行合同；用户最新明确指令：以 SLA-base 为主权重，尽快得到可用的高层策略，π0.5 本轮不纳入考虑。** [PLAN](SLA_V92_SLA_BASE_FIRST_POLICY_PLAN_20261129.md) · [REGISTRY](SLA_V92_SLA_BASE_FIRST_POLICY_REGISTRY_20261129.json) · [RUNBOOK](SLA_V92_SLA_BASE_FIRST_POLICY_RUNBOOK_20261129.md) · [CODEX_START](SLA_V92_SLA_BASE_FIRST_POLICY_CODEX_START_20261129.md)。V9.1 `4f8d815afabaf3d410cea78176c5cdb53d4a11c7` 与原 V9 固定历史保留，本版管理所有后继派发，现役执行 PR #531 不另开调度器。

## 目标和优先顺序
1. **最快路径：** 从官方固定 SLA_base 直接做目标域单任务 FM SFT。复用已封存、真实复演通过的20条蓝块 HOLD M_FREE示范。先得到可以在原冻结WBC/L1、安全合同下完成抓持、抬升、保持的高层策略。无需先收够50条、完成所有底座模式对照、恢复π0.5或跑完多源alignment。合格后立即交付封存模型/推理入口和真实原生评价，不能以早期离线loss冒称可用。
2. **并行诊断：** 原WBC控制链可观测性、实际选中参考/消费/物理时钟与跟踪归因继续；不把尚未完成的全套A0/A1/A2作为纯离线SFT启动的硬依赖，但原生实际运行身份、原安全、同模式Teacher可行性和合法预算是不可绕过的门。不得部署未经资格的observer或更换控制器来假装原基准成功。出现实际失败再选择相应有限修复/对照。
3. **闭环纠偏：** 若SFT已能完成目标则优先验证，不强行叠加RL。若控制跟踪或学生纠偏缺口明确，分别考虑Controller-level RL/Task-level Residual RL，按独立权限、真实交互和匹配对照执行。所有新训练以SLA-base谱系为主，R4仅保护基准；任何历史R4残差比较只能在另行明确批准的诊断/研究合同下，不是默认主线。
4. **泛化：** Track B保留原V9多源准备，CPU并行、不得拖慢首版SLA。严格A_GATE_PASS（独立移动任务门）后才新派发联合GPU资格及多源正式训练。固定场景或有限DEV成功不自动升级为完整PLACE/泛化。

## 实际起点
[执行快照 `966a9727f1588f3fccf9ce6ddf41ba9cfcf5d5c7`](https://github.com/Leo-6-maker/go2-arx5-hierarchical-vla/blob/966a9727f1588f3fccf9ce6ddf41ba9cfcf5d5c7/reports/SLA_V91_TASK_MASTERY_FIRST/STATUS.md)。原SLA-base官方revision `5bbdf3012ab643554aa2eb83ddeae9ace3dce476` 已校验；A3有28条合格蓝HOLD历史示范，固定20条(10F1+10F2、20不同scene hash)、1419窗/55560真实支持点/60部分窗，20/20物理复演通过；**全部M_FREE，不是FLOAT_STAND，GPU正式准入还缺mode/评价名册和训练资格**。A0真实MRT/Core 512次合成调用8种pattern，内部selected观测CPU命令字节一致，外层节点两次身份失败，仍无原生时钟资格。B0 98/8245/323920点全复演完成；无新V9/V9.1真实GPU、优化、物理、原生、PBS提交（快照）。π0.5 GCS R2有限CPU下载在当时运行：查实际owner/状态，若仍在运行按已知任务有界安全停止或合法完成关闭；保留已有资产/部分文件/回执，不继续下载、资格或训练，不擅自清除。最新现场优先。

## 成功与权限
A_FAST_USABLE：预注册同模式独立DEV6，至少5/6完整成功、2个布局族各>=2/3、零非法接触STOP；使用原抓持、20mm抬升、1s保持及所选原任务要求的移动指标，匹配R4参考，保存部署模型/统计/codec/噪声/完整评分。只说明该高层策略在有限任务上可用，不是最终普适能力。
A_GATE_PASS保留V9.1严格门：3新布局x4噪声、候选/R4各12，完整移动抓持>=10/12、每布局>=3/4、零非法接触STOP、方向位移>=80mm、抬升>=20mm、保持>=1s，加真实控制跟踪/直接selected资格。仅通过此门才解锁B。
原批准6000+条件2000、工程64、Hopper80h、离线1800、学生/R4原生128、教师20、训练Recovery0和320GPUh硬限、2026-12-05 12:41:52 SGT截止不重置。主臂1K、取消π0.5的1K留作有证据的SLA后继，非自动花费。新物理诊断/RL/条件重分配超原授权必须独立确认；旧实耗保留。仅合法任务，实际剩余预算/owner/配额优先。
