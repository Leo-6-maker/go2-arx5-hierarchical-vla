# V9.14 · Task-first：完整自主任务与执行器适配优先

2026-12-02 SGT；PR #531。最新用户指令：“重新制定计划，科学主线先推进”。继承此前夜间连续多次尝试、累计工程预算不限的授权。**本计划调整V913未启动工作优先级，不叠加资源池，不打断健康运行作业，不改旧结论。** 现场owner须先核对实际进展/权限/资源，将新指令与发布SHA冷绑定；发布本身不是运行回执。

## 1. 主目标与最新证据

恢复[V9.2原目标](SLA_V92_SLA_BASE_FIRST_POLICY_GOAL_20261129.md)：SLA-base谱系、冻结WBC、完整自主移动抓取/抬升/保持；先独立可用性，再多任务、多源、跨本体。核心结果是完整任务成功和执行器适配的匹配闭环证据，不是训练/检查数量。

V912真实100步阴性仍成立：TRAIN改善12.69%，G01恶化9.39%，raw48→34；未启动101–250。近期混合自然TRAIN F1 5/5、F2 0/3，不是同一模型独立成功率。54新纠正全PREGRASP，拟合42来自两个回合，缺关键近场genuine。

本次发布前执行端并发推进到abd8a63a960cb3c334effe7b33bf5d86273e51aa，最新[V913 CPU实绩](../../reports/SLA_V92_SLA_BASE_FIRST_POLICY/V913/CPU_RESULT_ACTUAL.json)必须保留：14项450/950ms拒绝全部为内部三点差分而非padding；共同W*在42窗420点的原参考RMS 1.269635→0.514064mm（59.51%），42/42联合raw/L1/jaw合法、非零；候选1722次，仍是目标条件数值见证，不是已学会策略或achieved TCP。严格局部样条自己的可行见证改善25.01%，但共同W*经local重构仅12/42联合通过、改善3.69%；pointwise共同W*重构42/42、59.51%。M1/M2/M3/M5已CPU资格，H200实际训练结果在此证据SHA尚无。**因此保留M5（pointwise W*+旧函数保持）为最直接现有学习分支，不再强制六头全部完成。** 已健康运行的原批次继续既定边界、原100/250判定；尚未启动的其他槽暂停或降为次要。不得把local重构的低收益误读为整个local表示无效。

V910同窗失败尾部：0.5s actual TCP/mount/accepted ref下降11.713/11.641/3.557mm，最终TCP低于ref11.772mm；selected policy未知，不能唯一归责WBC。V98固定20回合14场景整场景留一，500ms TCP B2 5.150→全状态4.633mm，事后base6 4.737mm；预测证据尚非控制因果。必须把这些证据与实际任务成功连接。

本轮Q1：同模式初态的Teacher与B0究竟在哪个阶段失败？Q2：相同VLA和WBC，增加真实执行状态能否改善实际响应/净空和自主任务？Q3：现有合法目标能否学习并改善完整任务？后继由这三个问题的实绩决定，而不是继续细化代理指标。

## 2. 改变工作顺序和授权映射

P0原生最小冷核对→D0完整任务，同时运行响应模型CPU准备；已有M5按原合同推进，二者互不等待；D1非接触响应资格→D2执行状态配对→D3按证据推进M5完整任务或最小定向诊断；合格系统立即FAST/GATE。不等待M1–M6全完成、全历史回放、W*再次搜索或新神经训练才进行D0。

原F9/R1/V913的25% G01门及阴性结果完全保留。本计划新增独立task诊断用途，不把25%参考模仿改善当唯一入场门；**原raw运动包络、原完整H40/G7/L1/G40、首缝/真实ACK/时间合同、原物理保护、STOP、原80mm/20mm/1s和独立释放门不变**。新方法必须真实冷资格。不得将历史失败模型直接部署、改阈值、在安全门后修动作。

在现场核验V913已分配及实耗的前提下，重绑其未启动范围：Discovery最多24新卡（D0=8、D1=4、D2=8、D3=4），FAST12、GATE24，总≤60而非再加60。已启动消耗计入，剩余不足时优先完整任务/确认。保留现役M5最多原250步及原432固定评价，其他已经运行角色按原有限段结算；不新增正式总cap或自动挪旧R1/F9/critic/G00/B/REC_HEAD角色。原V913夜间cap1500正式新步、3104固定新增组件、Hopper首批21600预约秒不扩大；诊断512为原夜间诊断角色，不另加。CPU闭式Ridge拟合、候选数值检查及真实模型调用分账。原总320GPUh/Hopper80h、正式截止2026-12-05 12:41:52 SGT不变，实际站点配额/安全/已有owner优先。工程累计不限、每job/World有限，禁止用工程名义做额外正式调参。

## 3. D0：最早获得完整任务闭环证据（8卡）

用现有合格M_FREE运行树，B0=完整冻结SLA Control250+F7-B250（3神经组件），T=原完整Teacher。固定顺序F1-G03、F2-G01、F1-G02、F2-G02，各T/B0一对；先完成两族各一。scene hash、reset取原V97登记，policy noise新根531914000+scene_index；如冲突在任何新输出前固定合法映射。真实初态、对象、任务、物理一致；Teacher无VLA噪声不伪称神经噪声匹配。完全匹配的原Teacher归档（scene/reset/控制/评分/完整结果一致）可复用，标历史证据而非新试验；不重复旧危险轨迹/旧失败seed。B0只运行一次作为后续三臂共享对照，不扩大独立分母。

每次先验证原native入口、安全和已知共享风险；Teacher不安全则暂停该风险相关完整任务，转D1无接触机制；B0 STOP后零积分、关闭并识别风险，不能仅换模型绕过共享风险。已证实独立的其他条件和CPU工作继续。完整任务原35,703 ticks/120决策上限、每World≤1800秒窗口，原horizon不改；任务合法失败保留，不挑seed。全程仅仿真。

主要终点：完整自主成功（Teacher单列）、safe/clean/STOP、方向移动80mm、lift20mm、hold1s、first unmet phase。次要同tick记录raw→compiled→ACK→actual TCP/安装面/arm q/jaw、净空、下探与闭爪时机、实际消费进展。Evaluator可用原场景真值/phase，禁止进入Actor/选择器。T/B0只区分整条策略可行性，不冒称同状态反事实。

只重测真正受新版本影响的接口；实际selected policy ID仍缺，继续独立MRT实际选择/Evaluate观察资格及输出/时序等价性，不部署未资格observer。原冻结入口身份与安全已资格时，缺selected不阻塞有限pilot/FAST；最终GATE仍需原direct selected与跟踪资格。

## 4. D1/D2：用实际响应研究执行器适配，不先学更多参考残差

### 4.1 固定匹配预测模型

复用V98原20回合14场景、真实候选wire/ACK、共同mask。沿用B2的14维因果输入（当前TCP6、实测jaw、事前候选delta pose6、previous consumed jaw），同样六个附加槽：P0全零；P6为当前mount height/pitch/roll/vx_yaw_world/vy_yaw_world/wz_body。原v98_execution_replay.measure顺序须显式转换，实际IMU杠杆臂、qvel frame和同暂停观测时戳核实；归档定义不自动资格在线端口。预测实际TCP delta3，50/150/500ms，lambda=1 Ridge，整场景留一、训练折统计、同特征维数；未来achieved仅响应标签，不改称执行Teacher动作。按scene/family/natural/接近阶段报告；原V98保护排除不变，不使用D0/D2或确认数据拟合。P6开发入口固定500ms相对P0改善≥5%、F2不退化、其他族退化≤10%，两臂端口及预测稳定性必须资格。此5%是有限机制筛选，不是任务安全证明。锁定预测器，禁止看pilot再调lambda/补偿幅值。

### 4.2 上层响应选择器 C0/C6

同一B0，仅预测器P0/P6不同。针对已见下降跟踪偏差，有限世界竖直候选d∈{0,+2.5,+5}mm。b(t)在0..0.5s为smoothstep(2t)=3u²−2u³，在0.5..1s为smoothstep(2(1−t))，其他精确零；在原40点世界坐标增d*b(t)e_z，转换回原policy/raw坐标，实际重锚/编译后核对；姿态和完整F7-B jaw不变，零候选逐字节B0。解析平滑不代替原离散检查。

仅当当前actual TCP z低于同tick accepted z至少2mm，且B0原编译P11 jaw全部≥38mm、范围≤1mm时考虑非零（真实命令可用，不是GT phase）。候选必须通过原raw/H40/G7/真实过去两ACK/L1/G40、完整11点jaw同物理时刻隔离(1e-12m)、原源动作推进不低于B0；不靠更慢重定时制造收益。未知/拒绝候选不安装，B0自身无资格时保持原拒绝。运行时不使用GT对象/Teacher phase/未来ACK/接触，不在安全门后修改参考。

评分为预测150/500ms实际世界TCP相对**同状态B0原编译世界参考**的两时点三维RMS（不是inverse-reanchor参考模仿误差）；相对同预测器零候选预测收益≥0.5mm才选最小分数非零候选，平局小幅优先。两时域均需在实际TRAIN输入支持域：每臂每时域标准化输入整场景留一最近邻距离95百分位事前锁定。外推不采用，缺字段不补造。记录activation、所有候选拒绝、预测和实际消费；预测不是安全证书。

先复用历史失败前驱/136固定人口做有限CPU核验，至少两个不同真实F2边界出现非零候选且不新增原F1 raw拒绝，原始stage48/known128/jaw11均保持；缺ACK仍UNKNOWN。若无可用修正，停止该具体选择器、不继续扫基底/阈值。

D1最多4张无接触新鲜短探针：两族各一对，0/+2.5mm固定候选，同初态/同首参考/独立World；仅在原安全的远离目标条件、最多2完整P10探针段，真实初始化/关闭同原合同。验证候选实际消费、响应方向与同时间窗预测/实际Δz；若相反方向、明显跟踪恶化或无可识别响应，不将预测选择器晋级完整任务；不按探针成绩回调模型。正向只是局部干预证据。已有完全匹配真实干预可复用。

D2最多8新完整自主卡：C0/C6各四个D0固定条件、同seed/spec、共享原B0，先两族各一。C6-C0为base6边际对照，C0/C6-B0为整个适配器对照。两个臂都使用同一冻结VLA+WBC及原任务保护，无Teacher、无采集专用早停。只有资格通过臂启动，若未完成两臂不可声称匹配效果；全部回退不称干预成功。按实际TCP、净空、闭爪、任务阶段及完整成功/unsafe评价。

## 5. D3：既有学习分支与任务缺口（最多4卡，单一用途）

M5优先利用最新W*的pointwise完整表达，保留V913原共同W*、旧TRAIN retention、鲜Adam、原数据/seed/visits、100保持门与250端点；已运行的其他角色按原计划终态，不为新计划热改。M5通过100才续150，不重启失败旧R1。旧V913晋级结论照原25%判定。若M5-250没有达到旧25%但满足原完整raw48、F1保持、G7/L1、jaw11、G02原几何、冷恢复/端口等所有原安全与能力门，且G01不退化、两新TRAIN回合正收益、真实F2接近前驱至少两个有效非零改进（实际任务相关几何不退化），可以在**此独立新task pilot合同**下使用D3四个固定条件与D0共享B0；旧门仍记未过，不挑100。若没有真实任务相关依据则不运行。

若没有M5资格且任务失败明确指向某阶段，D3替代用于最多4张定向新鲜TRAIN短干预/非接触诊断。先锁定单一用途、差异、场景、seed及数据身份，不复用旧失败World，不故意制造碰撞。Teacher也失败→仅专家可行性/非接触响应诊断；Teacher可行、跟踪改善但未抓持→优先原完整Teacher20条的真实多阶段支持（1419窗/55560点是库存，不是全部可fit）、历史失败前驱与最小定向采集。保持40mm sticky及原安全，不延迟接管；最后真实Teacher P10+下一真实RGB/ACK后终止，Genuine/Proposal/Continuation分别记。若安全前缀不可能覆盖近场/CLOSE/LIFT/HOLD，明确缺口，不用未执行候选/延续/unsafe23充真实监督。

只在实际任务发现的缺口支持下设计后续学习：优先执行状态匹配输入（零槽vs真实6维）、全阶段真实示范及有证据的原SLA Action Expert+IO有限解冻（使用实际v91_sla_single_task filters/原FM与mask、场景隔离），不默认继续堆小头。具体新正式方法、叶子、数据及分配在取得任务证据后单独固定，本轮不自动启动全模型训练/RL/新WBC或大WM。若已取得可用系统，直接独立评价，不强制训练更多。

## 6. 独立确认与资源边界

合格候选需四个完整自然卡全部safe/clean、≥3成功且两个F2成功，且真实执行与原门合格；记录非零实际干预及B0对照。固定锁定顺序C6→M5→C0，若更早臂尚有未知/依赖未结清先对账；不按最高成功率或seed选权重。若无新合格候选且B0自身四卡过门，锁B0验证当前系统，不声称新算法提升。仅一个锁定系统进入V913未用的原新FAST/GATE人口；FAST candidate/R4各6，≥5/6且各族≥2/3，零非法接触；GATE 3新布局×4noise、candidate/R4各12，≥10/12且各布局≥3/4、零非法接触、80mm/20mm/1s与原actual-selected/跟踪资格。原scene隔离、原R4、精确任务限额/组件数在新结果前冷绑定；确认失败不重用暴露集刷第二候选。若A_GATE-equivalent通过才按原权限进入PLACE/PEG及B多源，未证明跨本体前不宣称迁移。

## 7. 长程接续与最小交付

首个实际T0后2/4/8h检查点，不是停止/审批点；有用已登记工作继续，健康已有段不干预，明确工程缺陷自动修复及受影响资格；无新证据重复失败则改变诊断，不盲重试。UNKNOWN先核对、STOP后零积分、共享风险未排除不启相关World，独立CPU继续。原截止/站点/权限/所有权/用户取消优先，全部有用工作终结才结算。

V914报告最低6份：TASK_FIRST_BINDING_ACTUAL.json、TASK_PAIRED_ACTUAL.json、RESPONSE_MODEL_AND_PORT_ACTUAL.json、RESPONSE_PROBE_ACTUAL.json、TASK_FAILURE_AND_NEXT_DECISION.md、TASK_FIRST_SETTLEMENT_ACTUAL.json。首屏完整任务尝试、成功、first unmet phase及真实分母；再报告控制响应、预测/参考误差、工程实耗。未执行写NOT_STARTED、缺测UNKNOWN；无需重复生成多层同义账本，既有Journal/onceIO/WorldLock唯一。全部权重、私有RGB和状态留现场。新计划发布的实际PBS/优化/前向/World/积分均0；执行端核对当前最新真实授权、分支及运行效果后接续，不覆盖并发提交。

**执行入口：先读本文件和最新V913真实终态，优先D0第一对完整任务与D1响应模型准备；M5保留但不阻塞。以新科学任务结果为推进单位。**

证据：[V913 CPU结果](../../reports/SLA_V92_SLA_BASE_FIRST_POLICY/V913/CPU_RESULT_ACTUAL.json) · [V913真实绑定](../../reports/SLA_V92_SLA_BASE_FIRST_POLICY/V913/NIGHT_AUTHORIZATION_AND_BINDING_ACTUAL.json) · [V912](../../reports/SLA_V92_SLA_BASE_FIRST_POLICY/V912/R1_WITNESS_GAP_AND_RETENTION.md) · [V910同窗机制](../../reports/SLA_V92_SLA_BASE_FIRST_POLICY/V910/TRACKING_MECHANISM_RESULT.md) · [V98预测](../../reports/SLA_V92_SLA_BASE_FIRST_POLICY/V98/NIGHT_SCIENCE_RESULT.md) · [F10状态端口](../../reports/SLA_V92_SLA_BASE_FIRST_POLICY/V98/F10_STATE_PORT_AUDIT_NOT_ALLOCATED.json) · [历史V913](SLA_V913_OVERNIGHT_PLAN_20261202.md)。
