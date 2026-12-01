# V9.12 — R1-WITNESS250：从可执行见证到可学习的运动修正

2026-12-01 SGT；PR #531；父证据 3b34e4b32c919f89a15e13ca760e037a89284bc0。[V9.11完整结果](../../reports/SLA_V92_SLA_BASE_FIRST_POLICY/V911/NEXT_SCIENTIFIC_DECISION.md)；[原R1机读申请](../../reports/SLA_V92_SLA_BASE_FIRST_POLICY/V911/NEXT_SCIENTIFIC_SCOPE_PROPOSED.json)。本计划仅提议新科学分配，非实际用户grant或运行回执。原无限累计工程授权继续，原安全保护、owner/Journal/WorldLock及正式截止2026-12-05 12:41:52 SGT不变。

## 1. 唯一主线
真实42 TRAIN逐点目标见证1.269635→0.839392mm（33.89%，42/42非零；F1/F2各32.22%/35.37%）；合并TRAIN完整313/324窗0.892261→0.336586mm。证明在这些状态存在可执行参考修正，不是模型或实际TCP性能，不是全局最优。M250回缩TRAIN改善11.82%，G01恶化5.78%，raw H40原48→27，HOLD12→0。固定cubic-eight40/42退回，不训练当前R2。不继续F9或扩大同类采集。唯一新实验R1：冻结完整F7-B夹爪，仅学习六通道motion，检验可执行目标是否可由因果输入学习并保持旧功能。

## 2. 建议一次性分配（待批准）
正式最多250，100保持门通过才续150。建议从未分配1500储备划拨250，基础7500→7750、储备1250，总9000不增；当前3000，走满3250。固定R1新角色432组件，建议全局6600→7032，原F9未用359及其他角色不挪，历史2905 START/2902 COMPLETE全部保留。走满3337 START，COMPLETE据实。新增物理0，原F9自然四卡不转给新模型。
432=3端点×136=408 R1头调用＋8个完整组合检查的额外24冻结组件。真实完整组合有Control、prefix、F7-B jaw、R1四组件；预先将8个完整检查纳入同输入/端点的408清单，R1调用计一次。若独立复算不能复用，逐组件如实计数，重新固定清单或明确额外8的科学分配，不超432。工程资格调用单列。V910 A预约69943/72000秒，名义余2057秒；建议两个串行≤900秒H200预约，首100及条件150，Core评价期间释放GPU。现场重新核对队列最短walltime和实际预约/项目配额，若不满足需独立分配，工程不限不等于现场配额不限。

## 3. 冷绑定与资格
不重复V911搜索；读取真实现役状态、封存414行、原基线和scorer。拟合282旧+42新TRAIN，旧78及G01 12只作已暴露回归，G02 4无真实标签只作几何/可行性。19缺ACK(11 TRAIN/8回归)继续UNKNOWN，不造历史；原监督mask保留。
保留原2336输入、736024参数/280输出，40个jaw输出及梯度禁用。完整F7-B composite、previous jaw、decoder冻结，零头bitwise复现B0。fresh seed539700及新Adam；原固定采样B64=48旧+16新、common_fit_mask、位置/旋转Huber、AdamW clip1、20步warmup及250步cosine保持。原20mm/5°残差支持、SO(3)局部组合。重要：R1当前合同使用原Teacher目标loss、alpha之前；并非直接蒸馏CPU搜索得到的可行见证。后者若需要另立新方法。不得输入oracle标签、真值phase/gap或未来ACK。
正式前封存真实scorer路径/hash、baseline通过向量、136行/原mask/噪声、两次真实past、组件计数及停止规则。工程2步和冷恢复；fresh正式头/Adam，不继承工程权重。核验零恒等、禁jaw梯度、有限性、真实上下文、0..500ms全部11个jaw时点1e-12m隔离（含500ms右端点），非单调alpha网格、原全H40首缝及suffix。保留旧测量和索引错误，不重写。

## 4. 正式100→独立门→250
100步保存0/100完整头、Adam、LR进度、visits和START/COMPLETE。Core独立恢复并评价，保持原250步LR曲线，不把第一段改成100步cosine。原F1阶段保持、known B0 legal无新增最终L1拒绝、11点jaw及完整性不通过即结算，不续150、不挑100作为发布端点。通过则精确从同一run的100状态续101–250，250唯一晋级端点。
每端点136输入=旧78+G01 12+TRAIN42+G02 4。六档alpha[1,.5,.25,.125,.0625,0]实际检查，按原L1及全11点jaw隔离选最大通过，标签不可参与选择；alpha0精确B0。raw H40与最终L1分别报告，不将新raw门悄悄加入本轮selector。回退留在误差分母；UNKNOWN仍UNKNOWN。100步位置只诊断，不加未登记的25%早停。
250主要开发指标G01全120真实interval-start P10点、含回退，RMS≤0.75×B0=0.849865mm（基线1.133154）。原F1阶段、known B0可执行性、完整jaw保持。原48逐窗raw通过向量及F2阶段/几何退化、原P10进展、8次完整组合检查均报告，严重退化不提原生晋级。G01/78不是新盲测。TRAIN42分族报告误差、非零修正、alpha0率和见证差距捕获率(E_B0−E_R1)/(E_B0−E_witness)；不裁负值、不以全回退当学习成功。重点定位0.45/0.5/0.95s等已知时序问题。不把CPU合法当物理安全。

## 5. 条件后继
- TRAIN loss改善但raw/compiled保持失败：先诊断首缝、后缀与原能力退化。另立单因素TRAIN可行见证蒸馏，或部署时固定的P10局部残差及平滑回归B0；不能用训练标签mask作部署开关。见证自身需先检查raw阶段门，未执行候选不冒充真实Teacher标签。本轮不改loss。
- TRAIN接近见证但G01恶化：整场景支持、特征可识别性、状态分布诊断；未来F10六维base状态单因素，不混入R1。
- 全部回退或任务相关收益不足：诚实阴性，不补seed/训练步数、不发原生卡。
- 原必要门全部通过且有实际修正：新科学登记匹配B0/R1完整F1/F2诊断，场景/reset/noise前瞻固定，原80mm/20mm/1s、无Teacher、原STOP。先F1后F2，保留各自分母；独立确认性人口需新分配，不占critic/G00、不沿用F9四卡身份。A_FAST/A_GATE仍有原独立门和selected policy身份要求。
- 仅在证据指向近场CLOSE/LIFT/HOLD监督缺口时定向补采，原40mm接管不延迟，离线Teacher32和旧unsafe23不补executed标签。WBC/MPC/RL/PD/driver/L1/G40及物理门不改，不部署未资格observer。

## 6. 执行与交付
现有执行代理接续同owner与真实冷绑定；普通工程缺陷/资格/回归不重复问工程预算。新科学用途未分配时不提交正式PBS；获一次明确分配后按100门自主执行后段，无需逐次审批。所有UNKNOWN先对账，不重放；无信息重复停止。交付V912/R1_BINDING_ACTUAL.json、R1_QUALIFICATION_ACTUAL.json、R1_STEP0100_GATE_ACTUAL.json、R1_FORMAL_TERMINAL_ACTUAL.json、R1_FIXED_EVALUATION_ACTUAL.json、R1_WITNESS_GAP_AND_RETENTION.md、NEXT_SCIENTIFIC_DECISION.md、R1_SETTLEMENT_ACTUAL.json。未执行明确NOT_STARTED。本次发布新增正式/固定/物理分配为0，不是实际启动。
