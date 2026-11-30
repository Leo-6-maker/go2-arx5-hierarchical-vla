# V9.6 — 安全经验采集、Agentic进度监测与上层全动作后训练
2026-11-30 SGT。[GOAL](SLA_V96_GUARDED_EXPERIENCE_AGENTIC_GOAL_20261130.md) · [PLAN](SLA_V96_GUARDED_EXPERIENCE_AGENTIC_PLAN_20261130.md) · [REGISTRY](SLA_V96_GUARDED_EXPERIENCE_AGENTIC_REGISTRY_20261130.json) · [RUNBOOK](SLA_V96_GUARDED_EXPERIENCE_AGENTIC_RUNBOOK_20261130.md) · [CODEX_START](SLA_V96_GUARDED_EXPERIENCE_AGENTIC_CODEX_START_20261130.md)。固定父V9.5 648da95d57e44935e4237184b5e0ba9884037b6d。继续#531原单owner、Journal/PBS/WorldLock，原控制器与安全保持冻结。本计划是对待批DATA19的审阅和修订申请，不是已批准的新执行回执。Goal继续Blocked未完成；允许合法CPU新准备，不自动解除物理或科学阻塞。

## 1. 事实与根因边界
[最终阻塞审计](https://github.com/Leo-6-maker/go2-arx5-hierarchical-vla/blob/c743df79d9a5d217dc3bcd0f8a6fd1012da8f6d7/reports/SLA_V92_SLA_BASE_FIRST_POLICY/V95_GOAL_BLOCKED_AUDIT_ACTUAL.json)；[两卡实绩及归因](https://github.com/Leo-6-maker/go2-arx5-hierarchical-vla/blob/c743df79d9a5d217dc3bcd0f8a6fd1012da8f6d7/reports/SLA_V92_SLA_BASE_FIRST_POLICY/V95_SE_QUALIFICATION_RESULT_AND_RECAP_READINESS_20261130.md)；[原19槽申请](https://github.com/Leo-6-maker/go2-arx5-hierarchical-vla/blob/6aab0baf1d3fa57a26eaadd75cf38870027414db/reports/SLA_V92_SLA_BASE_FIRST_POLICY/V95_NATURAL_DATA19_SCOPE_CHANGE_REQUEST_20261130.md)；[原固定19名册](https://github.com/Leo-6-maker/go2-arx5-hierarchical-vla/blob/6aab0baf1d3fa57a26eaadd75cf38870027414db/reports/SLA_V92_SLA_BASE_FIRST_POLICY/V95_NATURAL_DATA19_SCOPE_PROPOSED_REGISTRY.json)。
实际R4 3starts：F1-G02/G03两成功（旧同场景摘要已更正），F2-G00非法接触STOP tick16647；F7-B两资格：F1-G02移动108.898mm、抬升25.141mm、保持1.144s成功，F2-G00同类link6-蓝块非法接触STOP tick18094、零后续积分、余10未启动。R4剩9关闭不重开；两次同场景不同策略/噪声非严格匹配A/B。两卡新132完整P10与R4192共324，真实终态尾部缺图/未确认tick独立保留。F7-B是冻结目标域Control250+F7-B250，不是官方PT零目标域迁移或新Head因果成功；A_FAST/A_GATE未过。
F2真实50次返回，前缀始终42mm开度，21次仅后缀闭合，最小后缀32.563mm；F1有8次明显前缀闭合。F2最后1.95s上层accepted reference下降9.245mm、实际TCP下降8.357mm；末完整原子XYZ误差(+13.341,−7.028,+0.782)mm；末约1s静态FK底座贡献−9.184mm、臂+1.006mm。原静态几何不等于真实动态反事实；selected ID未导出。问题是**时序与全臂/末端几何共同作用的合理假设**，不归咎于WBC、不声称仅闭爪能消除碰撞。F8-S原250/180阴性（20/20闭合方向但幅度/保持失败），不续训。
实际已有98条来源93Teacher+5Teacher takeover，0额外自然自主全回合；不是全历史磁盘扫描。134/134 Control非jaw恢复、132/132真实compile_link消费非jaw等价，129表示候选（1逆编码浮点边界、2实际接续逆未证排除），Actor准入0；first-two prefix/logits缺，不能声称缓存。价值/Head优化0。
真实账：formal2500/7000，engineering56/历史26，fixed2364START/2362COMPLETE of5700（旧unknown1+D8解释预检1）；余4500=REC_HEAD500+B4000，fixed余3336含3300REC_HEAD；未分配36非新权限。独立经验5/110600tick/329组合/597组件/2041.420s；GQ6/33518单列。Core unit inactive MainPID0、四租约CLOSED、Hopper无自有live PBS、当前无后台计算；现场派发前重新对账。原deadline12月5日12:41:52SGT、总320GPUh/Hopper80h与原角色不变。

## 2. 原DATA19评审：保留样本预算，修订风险和顺序
原申请19＝SE余10+关闭R4未启动9重新定向冻结F7-B，总24 starts不增加。原计划S1固定10（4TRAIN+6整场景HELDOUT）、S2条件9TRAIN。数学预算正确，但原允许同类link6-蓝块STOP经关停核验后继续下一卡的科研例外不接受：同F2-G00已经出现两次，不能将STOP后零积分等同风险已被处理。**新计划任何真实非法接触或硬STOP都暂停余卡**，独立复核，不能自动下一卡、不能重启旧World。可安全任务失败（含无非法状态的普通策略拒绝）不是物理安全失败；真实物理与所有原护栏不降低。未知、未完整shutdown、owner/时钟/TTL/限位/数值/其他故障同样暂停；任何无动作拒绝不造post/ACK/标签。任何未来实质新风险或策略行为需要对应实际scope。
原19张身份、scene hash/reset、seed、角色、原slot与原申请blob e42c08ceee659c61a10fe70ffb4d87daa77522e9 逐卡保留，新的执行顺序需另批准。只改变科学用途、队列和停止条件，不改变原F7-B行为数学、名册内场景、原噪声或模型权重。R1/R2已经关闭的波次不复活；新ID、各卡唯一World/lease，旧未启动槽不能自动调用。**G00三张（DATA_03/14/18）隔离不可执行**；保留名册以审计预算，不在本次放行。不能靠CPU证明静态安全或换seed解除。若将来上层可验证的风险缓解/新预锁Teacher可行独立TRAIN场景确有必要，另行明确审批、实际资格及预算绑定，不能事后挑选容易/失败结果。
固定后继（所有前缀均V95X_F7B_DATA_）：
|阶段|顺序|最多starts|tick|请求|组件|GPU驻留约束|
|---|---|---:|---:|---:|---:|---|
|P0a F1自然pilot|01,02|2|71406|240|720|≤2700s|
|P0b 非G00 F2 pilot|11 (F2-G02)|1|35703|120|360|≤2700s|
|S1余下固定采集|04,05,06,07,08,09,10|7|249921|840|2520|≤5400s|
|S2条件TRAIN|12,13,15,16,17,19|6|214218|720|2160|≤7200s|
|Q隔离（不可执行）|03,14,18|3|107109|360|1080|保留S2余量，非授权|
前三阶段合计仍10卡、4TRAIN/6HELDOUT，S2为6TRAIN。相对原S1将G00 03换为已固定S2的G02 11、G00 03/14/18隔离；这是明示新的科研顺序，不声称原19申请已获批准。16实际可条件执行上限571248tick/1920组合/5760组件/5h；原19名义上限678357/2280/6840/5h，仅作为包含保留三槽的总上限，不保证全跑。加已有5次真实启动，16路径最多21starts/681848ticks/2249requests/6357components；名义19路径（需另批Q）24/788957/2609/7437；原总24/856872/2880/8700/43200s与实际GPU小时/截止不增加。所有cap取真实余量与登记较小，先到即停。
新role批准后，先独立核对既有两次碰撞归因与原实际保护、真实观测/whole-arm入口、代码/场景/噪声/实际资源/租约及无在途，记录为何所选非G00场景符合固定接口原生安全。不得宣称仿真未来安全已由静态FK证明。若实际必要原生资格不满足，BLOCKED_EXTERNAL_EXECUTOR，不改WBC。首两F1一张张运行，每张真实清洁安全结束、完整非零消费/ACK/终止后才下一张；两张都满足才一张非G00 F2，独立复核原Teacher几何可行性和上层接近风险、允许安全任务失败但必须有安全非零真实消费。三张安全才启动其余S1，仍逐卡独立关闭。任何非法接触STOP即停止整批并结算，不使用原申请的同类例外。不要为凑样本而使机器人碰撞。
S1完整后若真实heldout至少2成功2失败且仍需补TRAIN，剩余6个TRAIN在数学上能够满足所需value/兼容policy门才S2，否则BLOCKED_DATA；不要为了达到数字继续无效TRAIN。若其中安全失败且完整终态、真实前后观测及实际有效动作仍可作经验；技术/未知/censored不算已知自然失败。固定heldout禁止用于拟合/事后挑样；独立场景也不等于整个SLA未见过。若需要Q替代或更多数据，根据真实缺口另审，不自动把保留三槽都跑完。
冷边界升级仅归档已计算的真实prefix/x/normalized/raw Control/logits/prev/噪声，AST/哈希、dtype、原预测和ACK语义核验，0额外前向、不热patch。首两卡缺失特征保留；实际新增前向必须由对应已批准的role且入账。冻结采集、0 optimizer，agentic只旁观，不干预行为。

## 3. AG0 — 现在可以开展的Agentic影子监测（新CPU工作，不重复旧audit）
目标不是另造高层LLM替代VLA，而是验证任务状态估计、风险及恢复决策在当前部署观测上是否可行。输入真实因果RGB/state、actual previous consumed command、已生成H40/P10、实际ACK/时钟和可部署的目标/接触估计；仿真物体真值、几何距离、最终score仅作离线评价/标签，不进部署Actor。对现5条自然轨迹和现有Teacher支持，建立规则/有限状态progress baseline（APPROACH/GRASP/LIFT/HOLD含不确定状态），以实际消费窗口检测持续无进展、前缀不闭合而后缀有意图、未抓稳、目标偏差、观测过期和可能的腕部接近风险；不将训练Teacher阶段或终态泄漏到当时输入。输出 CONTINUE / REQUEST_REOBSERVE / ABORT_CANDIDATE / UNKNOWN，**只读shadow**。记录每个episode/scene的误报、漏报、提前量、真正有效的消费动作与覆盖；样本小、同场景碰撞，按whole-episode/scene留出可行时验证，不能以2/2追溯检测宣称泛化。可用既有真实数据CPU计算，不新增LLM/VLA网络/优化/物理；若需视觉推理新模型前向另登记。不重复已有132/129和98来源审计，只增加progress与真实时序信息。
AG1未来（未批准）：可部署传感输入、风险判断和原合法cancel/STOP语义已实际验证后，独立上层abort-only/reobserve/调用已验证恢复技能的合同；不绕过原安全门、不让LLM直接输出关节/力矩、不伪造HALT后继续，无新WBC优化。改变行为后另标策略身份，因保守提前终止导致的截断不自动变成自然失败类；只有事前登记且真实终态可证才纳入任务回报。G00隔离不因AG0日志PASS而解除。

## 4. RECAP：保留原条件，但必须解决实际可达性与信用
现value混合自然TRAIN 3成功2失败、heldout0，至少补3成功4失败TRAIN及2+2 heldout=11。夹爪策略兼容数据仅F7自身两episode（1成功1失败，129表示候选、实际标签0），若R4经核验仍value-only，**至少补5+5兼容TRAIN及2+2 heldout=14**。新16路径10TRAIN+6heldout使混合TRAIN上界15、自己TRAIN上界12；自己10个新增TRAIN必须全部有兼容有效动作且恰5成功5失败才刚达6+6，没有无效/类别损耗裕量。原19若将三隔离名额经另行授权安全重绑定则上界18 mixed/15 own，多3TRAIN缓冲仍不保证类别和CLOSE支持。所有数字是容量不是结果。若S1 heldout缺类停止全TRAIN S2；若新安全失败不足以学习，不能故意制造unsafe，效率/进度学习可另立合同。
真实终态、消费时钟/ACK、真实前后RGB/mask，拒绝或终端缺图不造动作；STOP的实际非法动作不作策略监督，前面的合法动作可根据真实终态回报用于value。原V94/V95价值门6+6/2+2、whole-scene cross-fit、201-bin与时间基准MAE/AUC≥.70、实际time/terminal reward、1个P10 advantage、TRAIN 60分位、30%dropout保持；value优化1000/12000/2h真实角色不变，未达到不训练。报告行为/scene分类与校准；混合回报不是因果jaw credit。
策略数据使用原compile_link真实消费非jaw等价（原0.1mm/0.1°表示筛查非物理新门）、合法jaw逆编码、真实支持；原R4全动作可能与Control不兼容，不默认迁移其优势。候选129非实际AC标签；若特征缺且须重算，仅在原合法REC_HEAD3300角色中明确实际消耗、不可暗扣其他角色。兼容TRAIN6+6/heldout2+2，CLOSE I0/I1各≥12跨≥3TRAIN episode；通过value与动作支持才原250+250匹配Mixed-BC vs AC，完全相同数据/mask/seed/动作decoder，仅优势条件因素，正条件推理无CFG放大。实际闭环任务比较另原资格与角色，原A_FAST/A_GATE不变。若数据或价值不达，明确BLOCKED并最小新范围，不盲训、重标Teacher/DEV或把不同分布的R4收益归给夹爪。

## 5. F9 — 上层后训练下一步（仅CPU方案准备，非新正式授权）
不再直接追加F7/D8/F8-S250或完整SLA RL。新证据表明单jaw控制不能修复所有EEF几何问题。两条后继按机制选择：
- F9-M优先研究上层全动作适配：冻结SLA主体特征和WBC，轻量有界SE(3) EEF残差＋jaw，允许位置、旋转、时序与可部署的实际EEF/base state/上一实耗命令共同学习；正确局部旋转组合，完整H40/P10原硬门前输出，不改底层控制或在门后裁剪；同次合法base零残差一致性与非法base区别，实耗参考与教师标签对齐。先用已有合法Teacher在相同观测/动作定义的全动作支持和可验证真实纠正数据，BC baseline、冻结/zero adapter、同数据jaw-only对照；真正的student访问状态需另行明确的pre-contact correction/DAgger小角色，不用时间对齐假设把其他Teacher状态的动作当纠正；不以接管结果充自主。先CPU锁输入、动作界、逆编码与数据名册，真实网络/新optimizer/物理另批，避免在无真实纠正数据时凭空训练。若主要为运动/姿态瓶颈，再考虑full-action RECAP信用和后续蒸馏；完整SLA FM优势条件或SAC/RLPD未获批准。
- F9-P条件研究P10优先监督：若几何可行性经独立证据支持、主要剩余问题是前缀时序，在F8-S平滑表示基础上单独改变原全H40 loss为实际mask下.75 prefix/.25 suffix逐行Huber（仅prefix有效时全prefix）；同原F8-S数据、真实采样、架构、fresh初始化与Adam，避免回到已证零导数的hard clip。比较F8-S而非声称相对F7-B同时修改两个因素。此仅新250/180的未来候选，未授权、不挪用REC_HEAD500/B4000，不作为当前采集前置。
建议有合法匹配原生资格后，另登记Frozen Control/zero-head vs F7-B同scene/seed实际对照，量化head因果贡献；不能拿R4对照或单次成功替代。新正式/新原生对照均需具体用途，不占critic-heldout用于调参。
原最终A_FAST6自然DEV≥5/6各F1/F2≥2/3，正确物体/移动80mm/抬升20mm/保持1s/零非法STOP无接管，原科学门保留；A_GATE独立12+12、3布局×4、≥10/12每布局≥3/4、真实direct-selected原资格不变。L1训练探索不是发布。完整HOLD独立通过后PLACE→PEG→多任务Replay，B仍A_GATE锁定，底层冻结。

## 6. 自主推进与一次性具体新用途请求
P0合法CPU并行AG0、F9-M数据/动作/架构可行性准备、V96新顺序风险和实际入口审查；不反复跑已完成的旧资格/98 audit。当前长期Goal保持Blocked，直到实际有新grant和可执行角色，不把计划提交写成运行。原V9.5/V9.4已批准角色依原门继续；工程累计null/GPU sharing不重问，也不视为任意新科学许可。
**拟一次批准**：只批准V9.6名册中的16张条件可执行新角色（原19上限内；三G00隔离不放行），按表顺序与原原件、噪声、reset、scene/role，含原关闭R4未启动槽中的7张（11,12,13,15,16,17,19）重新分配至冻结F7-B，剩余原R42槽及原SE1槽隔离。明确新TRAIN诊断角色与原两卡资格失败分离但不允许任何已知STOP后自动下一卡；原安全、真实入口、阶段硬cap和截止全不变。实际合格后逐卡自动推进，无需逐卡再问；任意真实非法接触/硬STOP/未知停余批，普通合法失败可收集。16上限不加原24/856872/2880/8700/12h或总GPUh。原value/REC_HEAD在真实门通过后已批准范围内自行执行。未包含Q释放/替换、Agentic实控、F9正式、新Teacher纠正、REC_FULL/SAC/RLPD或其他预算。发布不等于用户已批准；不得伪造实际allocation/Goal/PBS。
#531追加V96_TRANSITION、真实用户角色回执、AG0结果、阶段preflight/卡终态、capture账、value/policy支持与typed BLOCKED/PASS等实际证据。无未知重试、无健康任务干预、无第二owner、所有历史原件和失败保留。原截止或资源先到封存，目标未达标如实Blocked，不重复提交空轮次。