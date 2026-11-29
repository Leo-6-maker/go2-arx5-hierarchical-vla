# V9.2-F5 — Consumption-aware task progress supervision / uncapped engineering qualification
2026-11-30 SGT. 用户明确指令：「授权不上限的工程预算，新计划推送到github」。[PLAN](SLA_V92_F5_CONSUMPTION_AWARE_PROGRESS_PLAN_20261130.md) · [REGISTRY](SLA_V92_F5_CONSUMPTION_AWARE_PROGRESS_REGISTRY_20261130.json) · [CODEX_START](SLA_V92_F5_CONSUMPTION_AWARE_PROGRESS_CODEX_START_20261130.md)。原V9.2与GQ保持，**工程预算取消预设总量上限，F5不等待完整GQ物理资格即可并行准备、真实GPU工程资格及限定离线后训练。** 这是对现役计划的增量修订，非另建owner、非放宽物理保护。

## 0. 已证实的原因与当前实绩
[最新执行快照](https://github.com/Leo-6-maker/go2-arx5-hierarchical-vla/blob/62857e5f3e6d5644d3ba7957ab46f055bd79d7e3/reports/SLA_V92_SLA_BASE_FIRST_POLICY/STATUS.md)（现场最新账本优先）。原始SLA250、F4 Control250、Treatment250共750正式更新（三条独立课程），工程20（历史26另列），原F4用500/1000、已阴性关闭；offline162尝试/161完成，Teacher6/6/141968ticks，新student/R4 native0。原Control与Treatment全250真实bank/RNG身份匹配，稳态2.31177/2.61485s/step。固定24原40共同合法原SLA18、Control17、Treatment15、R420；F4 Treatment CLOSE+1而总体-2，有新非jaw加速度与LIFT缝失败，原250→500门失败，永久保留阴性。[F4实际报告](https://github.com/Leo-6-maker/go2-arx5-hierarchical-vla/blob/793d2e0f8d2e244cf32b6e9285a1e06dfc1c4747/reports/SLA_V92_SLA_BASE_FIRST_POLICY/F4_PAIR_AND_GQ_ACTUAL_20261129.md)。
- [GQ Governor](https://github.com/Leo-6-maker/go2-arx5-hierarchical-vla/blob/e7cca5dabe7c0954a97128d577e1cd47f67891db/reports/SLA_V92_SLA_BASE_FIRST_POLICY/GQ/GQ_GOVERNOR_CPU_AND_STOP_TERMINAL_20261130.md): 原始SLA/Control/R4在40mm/s生成参考24/24通过原完整H40+first-seam，Treatment22/24；原始raw不变。真实旧内部参考源码重构16回合377498tick、motor误差0，24锚点=上一消费命令，192输出一致；非直接内部遥测。Governor未获原生资格；最大原SLA曲线改动12.461mm，真实多查询时序/饥饿/接触未验证。
- CLOSE六窗P10端点开度变化误差MAE：R4 1.7553mm，原SLA5.9169，Control5.9564，Treatment7.3159；原SLA+G40 governor反而6.1738。DIAG06模型打开0.716mm而Teacher闭14.918；DIAG11模型闭3.368而Teacher17.010。**速度合法≠任务意图；Governor不可创造闭合目标。**
- CLOSE固定6行真实FM梯度诊断：P10有效loss9.91%，后缀89.21%，padding25仅0.88%；最高矩阵精度无恢复；上一消费命令与实测开度>2mm的差异集中LIFT/HOLD，60个CLOSE为0。这支持P10进度不足/滚动重规划拖延的待证假说，不是已证明唯一根因。F4辅助梯度与FM关系仍需分开，不能再单纯增大速度惩罚。Teacher成功链5078个50ms区间实际TCP相对请求均值PREGRASP25.89/DESCEND12.71/CLOSE13.76/LIFT9.35/HOLD6.23mm；direct selected仍缺，非精确内部跟踪误差。原Teacher6/6证明当前同任务可行，不证明WBC无限精确。
- GQ前两次独立STOP尝试均技术终止，2503+6203=8706tick、0真实fault入口，G60均未启动；前者端点浮点表达式、后者完整25tick freshness拒绝单tick fault请求。正常运动已记录，不能当STOP合格。最新[ending03两卡实际授权](https://github.com/Leo-6-maker/go2-arx5-hierarchical-vla/blob/62857e5f3e6d5644d3ba7957ab46f055bd79d7e3/reports/SLA_V92_SLA_BASE_FIRST_POLICY/GQ/GQ_STOP_FULL_ENTRY_USER_ALLOCATION_ACTUAL.json): 用户明确批准2starts/12408ticks，先G40后G60、各6204，原8706保留，核查新实际终态，不重复派发已知任务。GQ3 24 profile和Governor native未获新角色分配。

## 1. 生效的用户授权与预算
**取消工程更新总数硬上限：** 原V9工程64和V9.2 A32/B32，以及继承自这些总限的per-phase累计工程上限，不再作为新工程资格阻塞。已用20/历史26全部保留；不再说“只剩12工程步”，不因超过32/64反复申请。更新机器准入的active authority（null=无固定次数上限，不是0或无限GPU权限）；旧注册/历史回执不可回写。真实forward/backward、engineering apply、冷恢复witness重做、失败/未知START、实际耗时/资源逐项账本，不以工程名义做连续科学训练。
每个具体工程job仍应有明确技术目标、必要最小有限工单、实际PBS walltime/监控、故障停止/保存/恢复；可以按新问题继续登记工程工作，不设工程累计次数天花板、不用为了耗用额度重复同一已完成检查、不因训练科学失败以“工程”无限调参。原总GPUh320、Hopper80h（A20/B44/reserve16，按真实合法分配）、截止2026-12-05 12:41:52SGT、机构项目配额/并发/权限/存储、固定离线1800、Teacher20、Student/R4128、Recovery0全部保持；不限工程次数不意味着GPUh/物理或正式训练不限。若实际剩余时长/配额不足集中说明，不重复申请工程次数。
**F5正式额度：** 根据用户采用上一轮F5建议，在原1K修复储备内部将F4未使用500重登记为F5合计最多500；F4实际500不清零，不续500/臂。F5先250 Treatment；另外250仅在无法严格复用F4 Control时补同配置新Control，若可复用保留不自动花完。F4+F5最多1000；原A_SLA_FAST未用750不自动转本实验；原6000基础+条件2000及B M0/C0各2000不扩大，条件M1另核原授权。新增工程计数无上限不是正式步数无上限。若旧实际预算/owner已有变化，先真实对账，不能超支。
授权只涉及本计划工程与上述现有正式储备使用，不新增物理/真机、RL、Teacher TRAIN/Recovery、多源或第二GPU owner。GQ现有ending03物理授权保留，GQ3/Governor原生、其他故障范围仍独立核准。原保护机制不弱化。F5离线可与GQ并行，原同M_FREE任务Teacher6/6、真实标签复演与现有WBC/ABI证据已充分支持原任务离线实验；不要求G60/完整A0/A1/新Governor原生通过才开始离线工程及合格正式。若新证据推翻原任务物理可行性或标签合同，先停止有关派发并审查。

## 2. 单变量 F5：P10 任务进度而非全H40相邻增量
唯一训练干预为 CLOSE P10物理端点进度损失；FM本体、数据、采样、模型、optimizer、LR、full32 padding/valid time、冻结权重不变。不再引入F4 delta项、P10 FM重权、state augmentation额外条件、alignment或public源。训练目标：
  qhat_k = 原物理jaw decoder(普通部署10-step flow sampler输出_k)
  qcmd = .002 + .040*a9 m；qmeas=.044*s9 m（各自语义）
  e = ((qhat_9-q_previous) - (qTeacher_9-q_previous))/.005
  L_aux = mean_valid_CLOSE Huber(e; delta=1)
  L = L_FM + lambda L_aux.
索引9是第10个真实50ms动作，目标物理尺度5mm。对同一真实上一消费命令的两个累计进度之差数学上等于端点差；不得把实测受阻位置替代命令或使用未来状态/Teacher阶段作为Actor条件。这个loss直接学习及时闭合程度与方向，不再以40点每个相邻增量的平滑平均作为目标。只对原FM64中原16 CLOSE slots、完整有效P10标签计算aux；实际mask/有效数、全支持检查、每phase/episode曝光记录。CLOSE阶段仅训练期选择；输入仍原RGB、state token、指令和原观测，禁止GT/Teacher接管。不变更已有标签、夹爪映射、2–42mm工作域或物理执行速度。原H40/P10保持。所有LIFT/HOLD/APPROACH仍通过原FM学习且在评估中防退化。
用已有F4真实合格可微采样实现，重新检查本图普通与可微的10步同实际noise/normalized/physical parity（TCP<=.1mm、SO3<=.1deg、jaw<=.05mm原资格门），不使用近似FM单步伪装最终输出。aux复用每slot真实FM观测及增强/dropout，原银行和每slot确定性辅助噪声流派生方式先封存。16 CLOSE轨迹可按4个一组进行真实内存/吞吐资格，按有效行数精确全局累积，再与FM合并一次global clip/AdamW/EMA；分组差异与实际数值明确校验。无额外独立样本数，不把辅助采样记成新示范。禁止straight-through、修改sigmoid或静默clamp；若真实梯度在端点饱和，登记失败而不是更换解码语义。
### lambda 校准与工程 gate（正式前锁定）
在4个预封存TRAIN校准批（尽量与固定24诊断行不重合，明确TRAIN非独立）计算完整实际FM、aux梯度，三组范数、weighted ratio、cosine、实际Adam方向aux投影、close方向/端点及饱和率。候选lambda={.03,.1,.3,1}，只按校准梯度中位加权norm ratio最接近.25、允许中位[.1,.5]且每批<=1，平局较小；若无可行非零有限aux/持续冲突或更新不产生预期方向，先查目标/解码/数值，不盲放大，不进入正式。该值与阈值在正式输出之前注册冻结；不根据fixed24/DEV效果挑lambda或反复调系数。区分raw梯度、combined范数、global clip、Adam真正更新、EMA，记录真实有限值与冻结字节。正式前必须完成可复现真实H200 forward/backward/apply、全状态封存/冷恢复/同配置next-update witness、原provider ABI、实际吞吐/显存和对照等价。工程次数按真实需要，所有消耗按独立工程账本，资格权重不得作正式父。

## 3. 固定配置和对照
- 官方 haofuly/SLA_base@5bbdf3012ab643554aa2eb83ddeae9ace3dce476 + 新Adam/EMA，从fresh base而非R4、旧失败250或工程状态。VLM LoRA+Expert+IO可训练，非LoRA VLM/SigLIP/WBC/L1冻结。B64/micro64、已资格快速JIT、donation/prefetch、原BF16/FP32数值路径；不再追求FP8/FusedAttention等无必要变量。
- 原20条M_FREE蓝HOLD/1419窗/55560支持点/60部分窗；原真实2K银行/seed529910、每步64/各phase16、两布局族均衡，原state dropout.25、RNG/tau/增强/噪声、统计/tokenizer/action codec、full32/valid mask、LR与真实episode曝光固定。保存0/100/250完整raw/EMA/Adam/RNG/cursor，warmup100/2K cosine到.1峰、Expert/IO1e-5、LoRA2e-6、AdamW(.9,.95,eps1e-8,wd1e-10,clip1)、EMA.999，原调度不重启。正式250=16000重复FM访问。
- 优先复用F4 Control250：它实际lambda0直接走标准fast FM update。必须实读同基础、参数叶、source/math、随机与银行250步身份、dtype/clip/EMA、同checkpoint provider与评价；以F5 lambda0分支真实工程匹配原baseline更新/next-input，若必要利用旧step0/100及已封存状态，不把F5资格更新作为对照正式。若无法证明完全匹配，正式开始前注册新FM-only Control250，用另250储备；不能以旧micro8原SLA冒充严格匹配Control，若不足则明确BLOCKED或仅探索不作因果晋级。R4为保护参考，不作父。单种子对照限制保留。
- F5_0/1 CPU立即准备，F5_2实际H200资格后F5_3正式250，不等待G60/新Governor/完整A0物理闭合；原完整安全对真正的原生仍不变。实际Hopper owner、现场配额、完整当前账本、source+data封印、qsub JobID与Q/R真实记录；单一owner，PBS异步，Corelab并行GQ。各job有限walltime基于实测，编译/恢复/失败分别计；不得自动重提未知作业。没有GPU证据不声称已训练。

## 4. 科学评价与继续条件
F5正式输出前固定：原same24真实actor packets/actual noise/物理评分、额外24个TRAIN机制行（四phase各6、F1/F2平衡、尽可能不同episode且与原fixed24行不重合；仅既有数据，无法满足则先锁定实际数和限制，不将TRAIN称独立测试）。原独立6 DEV/12 TEST保护，不能打开结果调lambda/采样。所有额外推理计原offline1800内。对原Control、F5、R4用同provider/raw或EMA选择、实际noise；100/250早期评价，优先最早实际合格候选，保留失败。主指标CLOSE P10端点变化MAE，闭爪方向和逐格进度，不以合法数或loss下降作为唯一判定。建议预注册必要条件（此处在新结果前确定）：
1. 原24 CLOSE 6行MAE相对严格匹配Control至少下降25%（旧Control5.9564mm的参考门4.4673mm；若新匹配对照另有实际值则按比例预先定义）；Teacher要求闭合的6行方向正确；DIAG06/11两行的绝对端点误差均较Control改善，不能用单个新成功抵消重大缺口。已知行是机制验证，额外panel同步检验，独立DEV才测任务成功。
2. 原非jaw完整H40速度、加速度、姿态/位置不得在Control或R4原合法条件引入新非法；HOLD维持6/6；LIFT有效进度/不松手、APPROACH方向/误差的数值非劣容差由旧匹配数据与物理合同在正式输出前明确，不事后放宽。额外panel同方向MAE改善且无新非jaw安全退化；任何不满足报告阴性/具体缺口。
3. 同时报告原raw G40所有检查、只读G60敏感性、合格/待资格Governor生成参考的合法率及每格改动/延迟。不能把编译后通过算原始模型合法；不因旧40 raw不足而把任务意图学习判为必然无效，也不因为新口径全过就原生准入。若新生成器改变物理合同，必须实际STOP/跟踪、几何接触资格、same-mode Teacher6/6、直接因果内参/时钟、预登记distortion/progress及实际权限通过，保留原hard STOP和完整非jaw gate；原40或其他实际合格合同的合法候选也可直接进入原生，不等待完整速度搜索。
4. 正式250结算后，不自动500或追加新臂。若用原Control且尚余250，只保留有证据的后继方案另注册，不盲续；F5失败先查真实方向/进度/可见状态、梯度及WBC/执行；若缺状态则单独考虑上一真实消费命令或残差状态；若有安全进展但无法恢复则另提有界RL；不得同时改多个科研因素。若F5已经可用，直接发布首版，不等消融完成。
5. 原生验证保持 A_FAST >=5/6且每族>=2/3，正确抓取、80mm方向移动、20mm抬升、1s保持、零非法接触STOP/原保护、无接管，匹配R4同版本；A_GATE独立12+12（3布局x4，>=10/12且各>=3/4，direct-selected/物理跟踪资格）不变。原生之前的离线结果不算任务成功，B仍锁定；后续同物体完整PLACE，再插销，另核数据/任务范围。

## 5. 执行顺序与交付
优先F5_0 actual reconcile+authority transition→F5_1 CPU设计→F5_2真实工程资格（**工程次数不限**）→F5_3正式250→F5_4固定配对→F5_5合法原生。GQ独立既有授权的ending03 STOP按现场实际状态并行推进，原GQ3/4/5/Governor各物理角色门不改，不能以工程无限额度掩盖原生权限。原F4 closed，不另开多源/π0.5/RL；A_FAST通过后按原门独立评价。Vanda暂停，Hopper单optimizer owner、Corelab单native world，监控10–20min加关键事件；不重复申请用户已授权的工程次数，但仍遵守实际资源硬限制。 
#531在原reports/SLA_V92_SLA_BASE_FIRST_POLICY/追加 F5_PLAN_TRANSITION_ACTUAL、AUTHORITY_ENGINEERING_UNCAPPED_ACTUAL、F5_REGISTRATION、DATA_AND_CONTROL_MATCH、GRADIENT_LAMBDA、QUALIFICATION、FORMAL_PBS_ACCEPTED、FORMAL_TERMINAL、FIXED24_AND_EXTRA_MATCHED、DECISION、TASK_LEDGER。每项标明READY/BLOCKED/实际实耗、科学/技术负结果分开、封存原权重与账本。不公布私有原始数据/控制器。计划发布不等于已运行；用真实JobID及optimizer receipts结算。
