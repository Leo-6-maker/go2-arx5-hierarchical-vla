# Codex — V9.2-GQ 执行交接
用户要求分析WBC能力、重新评估40mm/s夹爪限制并将详细计划推送。继续现役#531与唯一owner，阅读同提交 SLA_V92_GQ_GRIPPER_EXECUTOR_PLAN_20261129.md 和 SLA_V92_GQ_GRIPPER_EXECUTOR_REGISTRY_20261129.json。这不是改写现役F4、不是新增资源授权；主Goal仍是官方SLA-base尽快首版可用策略。

立即核对#531/实际PBS/ledger；c6405940快照F4 Control250完成，Treatment740520 R初始化；健康任务正常完成，原40配对及晋级门保持。GQ0/1/2 CPU并行：绑定真实task_actuation.so/source/ABI、raw H40/G7与所有真实物理保护，复用封存24输出与F4结果做首缝/实际P10/后缀分解；解耦raw限速、driver slew、actual STOP与2–42mm固定工作行程。G40原样不可变；G60只改变已绑定raw jaw gate和参考slew至60mm/s，实际物理guard/力/接触/STOP及WBC不变。原H40/P10/50ms/2ms、无GT/接管、STOP后0积分不变。CPU验证通过不等于物理资格。

GQ3独立物理scope明确准入后才开始：40/60 x6 profiles x2预登记条件，最多24短starts/196872 ticks（含初始化），8 CPU core-hours、0新GPU/模型/优化；含空载、端点、接触、臂与底盘耦合，预封存真实数值阈值、同初态、实际requested/slewed/qpos/qvel/ctrl/contact。任一真实违规停止、保留失败，60失败不升80；60通过且真实有必要才另核80，绝不直接试120/170。原角色不够则集中登记缺口，继续合法READY。

通过GQ3后、真实Teacher评价scope允许才GQ4原六格Teacher6/6回归；GQ5冻结同一个SLA候选按新完整合法门、实际provider资格、原安全和角色剩余进行6卡匹配DEV，R4为同版本参考。40未准入就NOT_ADMITTED，不能虚构配对物理分数。A_FAST>=5/6各族>=2/3、80mm移动+20mm抬升+1s保持、零非法接触STOP，标明G60版本；A_GATE严格独立12+12及跟踪资格保持，B不得提前。首版若原40已过门直接交付，不等待GQ。所有实际回执追加#531，保留原40指标、预算、权重、失败，不热改控制器、不盲目重训或放宽真实保护。