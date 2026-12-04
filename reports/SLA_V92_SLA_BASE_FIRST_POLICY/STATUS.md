# V9.2 SLA-base first — actual execution

## 2026-12-04 20:20 SGT 核查

F7-B 在 F1 的历史自然 TRAIN 有三次完整移动抓持、抬升和保持。最新 F1-G03 任务的 B0、C6、C0 各 0/1。Teacher 在两个布局均成功。M1/M2/M3/M5/M4 均在 100 步触发原保持门，M6 缺少合格 pilot，A_FAST/A_GATE 尚未启动。

原240次选择均复现。改用物理意图评分后，可比较窗口中C6非零修正39→1，C0为51→23。两臂在旧腕碰前最后五次查询仍给零修正。另完成8格真实冻结前向。历史成功首次消费明显闭爪在query77，失败轨迹于query60触发STOP。最新只读更正确认，query60固定噪声换观测时，实际当前TCP相差9.688mm，中心化P10平移意图RMS仅差0.252–1.135mm。原先的二次坐标变换已在机器回执中纠正。

Core计数器为新增1385 START/1385 COMPLETE，固定累计4581/4577，正式3600/9250，本夜原生13启动、188789 tick。Core GPU进程列表为空，有限诊断服务已退出，Hopper查询该owner无活动PBS作业。最近新增模型前向发生在12月2日，12月4日新增的是现场复核与坐标更正。[评分、交叉实验和时间线报告](V914/PHYSICAL_INTENT_AND_NOISE_RESULT.md) · [机器结算](V914/NOISE_OBSERVATION_CROSS_SETTLEMENT_ACTUAL.json) · [更正回执](V914/POSITIVE_TIMELINE_CENTERING_CORRECTION_ACTUAL.json)

## V9.14 C6/C0完整任务结算：安全完成，抓持0/2；局部修正发生跨P10累积 · 2026-12-02

已批两卡均完整结束：C6/C0各35,703tick、120决策、1,200确认atom，原安全与记录清洁，均无Teacher、无STOP、无技术中断；底座移动169.00/184.23mm，但均未抓持、抬升0、保持0，首个缺口GRASP。两臂120份实际噪声逐份匹配；实际初始TCP差0.1052mm、接受参考差0.0666µm，不声称状态完全相同或独立发布结果。选择器真实到达各120次，C6/C0非零41/52次。C0在74/86/109查询有3次d=0回退的raw阶段诊断否，原L1编译通过；不改判raw，不晋级FAST/GATE。

**新机制证据：** 所有41/52次非零修正只推进10个source atoms，均未消费到第20点的回落。原native解释器、真实两次过去ACK的同状态参考分解中，C6 118/120、C0 119/120可计量；额外垂直参考差累计+175.000/+222.415mm，对应基线垂直增量−162.506/−190.025mm。它是条件于已观测状态的参考分解，不是替代B0物理轨迹。query0缺过去ACK、C6 query10端点复演差39.6µm仍UNKNOWN，1e-7m原比较阈值未放宽。

C6/C0实际TCP最近物体原点仍111.79/111.18mm，原成功Teacher为12.97mm；两组消费jaw始终42mm。接收参考相对TCP全程RMS43.19/36.75mm（不是未导出的MRT实际选中参考），不能以没有旧B0腕碰撞宣称任务进步。旧暴露缓存已有CLOSE/LIFT/HOLD闭爪行为；D9新54段仍全PREGRASP，42 TRAIN/12留出，未填补新近场阶段。下一CPU工作先核对物理意图与重锚控制参考的评分目标，再独立研究累计修正约束，不同时改两因素、不追加SFT或新物理角色。

新增两卡71,406tick、240请求、720/720组件；本夜累计13启动188,789tick：Teacher2/2、原B0 0/1、C6 0/1、C0 0/1、意向C6技术失效1及探针7分开保留。正式仍3600/9250；固定4557 START/4553 COMPLETE of10136，历史缺4保留；五头后150不续、M6未READY。当前四租约CLOSED、已记录全部进程终态、Core无自有GPU计算进程；05:56 Hopper无owner PBS。原控制/物理保护与单owner/Journal不变，Goal未完成。

[完整科学结果和限制](V914/F1_SHARED_PAIR_RESULT.md) · [真实两卡终态](V914/F1_SHARED_PAIR_TERMINAL_ACTUAL.json) · [结算](V914/F1_SHARED_PAIR_SETTLEMENT_ACTUAL.json) · [匹配与合同分项](V914/PAIR_MATCH_AND_CONTRACT_ACTUAL.json) · [夹爪/阶段/跟踪](V914/TASK_JAW_STAGE_PUBLIC_ACTUAL.json) · [原生参考分解](V914/BUMP_REPLANNING_AUDIT_ACTUAL.json) · [评分目标源码契约](V914/SCORE_GOAL_SOURCE_CONTRACT_ACTUAL.json) · [下一CPU-only范围](V914/REFERENCE_CARRY_CPU_SCOPE.json)。以下为此前时点快照；旧在途状态不作为当前状态。


## V9.14 共享显存实测通过；已批F1原生任务启动 · 2026-12-02 05:28快照

原已封存B0 query49在冷态.60/.50完整Control→prefix→F7-B链均完成3/3组件，实际噪声不变、输出与历史.75逐字节一致；不是全部输入数值等价。实测.50活跃峰值14,011,418,368 B、池峰值16,897,179,648 B、RSS峰值7,472,541,696 B。新版本计算配置预留完整.50容量17,175,674,880 B及原2GiB余量、32GiB主存准入，24GiB进程组上限；旧.75/36GiB胶囊和旧plain-Control冷态负结果保留，原物理保护不变。6/512诊断组件独立计账，新固定1361/1361、global4557/4553 of10136；正式仍3600/9250。

旧等待PID3175011在零模型/World/积分时核验终态并关闭；沿用原有限执行器、owner、Journal和WorldLock冷绑定原C6→C0两卡，没有第二调度器。两个真实native入口及原site的CLOSED-owner拒绝通过。已启动服务sla-v914-f1-shared50-01（代码24028abf），模型READY PID3201930，C6原生PID3202198。05:28已见20次真实P6选择器记录（19次已出QUERY_ACTUAL），含17次5mm、1次2.5mm非零选择；不能把选择器到达等同实际跟踪收益或任务成功。最新安全评分10453tick，底座94.74mm、尚未抓持；非终态。已结算11启动117383tick，当前另1卡在途，原C0尚未启动；不预填最终tick或成功率。首卡技术/安全失败仍关闭C0，最多原2启动/71406tick/240请求/720组件，无新增训练或物理人口。五头保持失败、条件150不续，FAST/GATE未启动。

[共享资源完整结果](V914/SHARED_COMPOSITE_RESOURCE_RESULT.md) · [.50实测](V914/SHARED_COMPOSITE_DOT50_ACTUAL.json) · [版本化计算配置](V914/SHARED_F1_RESOURCE_PROFILE_01.json) · [实际任务挂载](V914/SHARED_F1_LAUNCH_ACTUAL.json) · [模型READY](V914/SHARED_F1_MODEL_READY_ACTUAL.json) · [有缺测说明的资源结算](V914/SHARED_RESOURCE_ACCOUNT_V02_ACTUAL.json) · [T0+4h完整快照](V914/FOUR_HOUR_CHECKPOINT.md)。以下均为更早时点；旧“等待”描述按当时状态保留。


## V9.14 Task-first：Teacher两族2/2；B0首次自主0/1；F1首卡技术失效、C0未启动 · 2026-12-02

**03:30 SGT更新：** 首个后台等待进程3163762已在零GPU/World/积分状态关闭：补查真实运行环境时发现选择器缺v914_probe_math导入路径，原冷绑定检查未覆盖这一运行依赖。已将原合格NumPy数学依赖完整放入新不可变运行目录，用实际native解释器及未来后台环境确认选择器/数学模块导入，并重新通过两卡入口预检。新等待进程3175011实查存活，路径V914/F1_ONLY_TECH02_WAIT02，每600秒检查原资源门，通过后才新建窗口、取得原owner/WorldLock并执行已批C6→C0；首卡技术/安全失败即不启第二张。等待不持GPU/World租约，不增科学样本，不重开旧World。全局GPU保守上界采用原完整夜间池21600秒作为上界，以覆盖后续合法Hopper作业；实际夜间预约仍为900秒，不把上界冒称实耗或新预约。原11启动117383tick、Teacher2/2、有效B0自主0/1不变。[零副作用关闭](V914/WAIT01_ZERO_EFFECT_DEPENDENCY_CLOSE_ACTUAL.json) · [真实运行依赖与两入口资格](V914/WAIT02_NATIVE_RUNTIME_IMPORT_ACTUAL.json) · [新等待进程回执](V914/WAIT02_RESOURCE_OBSERVED_01.json)。

M4已真实完成并停止在100步：PBS744673.hopper-m-02，H200/hopper-23，F/Exit0，墙钟65秒。2次工程资格及跨进程完整恢复后，fresh100正式更新、6400访问逐行匹配，0/100完整状态已Core独立恢复；不继承失败头/Adam。它只加当前base6，前驱M3由事前CPU类别固定。TRAIN42/420点参考RMS：B0 1.269635mm、M3 1.061202mm、M4 0.996964mm（较M3改善6.05%），但ROW_061/DIAG02/F1接近在400ms线加速度约0.269799>原0.25m/s²，仍新增拒绝，原必要保持失败。Hopper已收到false门，原续训入口实拒于qsub前；不续150、不原生。267缓存START=COMPLETE，47/48已知阶段窗口覆盖；完整SLA组合槽缺测保留，不称完整资格。首次必要门在原生解释器因原评分器SciPy缺失中止，后继只用其既有SLA CPU环境及原源码/阈值筛查，无预测重跑。五发现性头均否决后150，M6完整pilot前置尚无。正式累计3600/9250，新固定1355/1355，global4551/4547 of10136；夜间预约1800/21600秒，旧A70843/72000保持。当前无本owner live PBS。主线继续已批C6→C0，原后台PID3175011实查存活，尚等原Core资源门，无新物理。[M4匹配结果与局限](V914/M4_MATCHED_RESULT.md) · [真实终态](V913/M4_TERMINAL_ACTUAL.json) · [Core否决门](V913/M4_CORE100_ACTUAL.json) · [实际续训拒绝](V913/M4_NO_CONTINUATION_ACTUAL.json) · [当前任务接续](V914/POST_M4_TASK_PRIORITY_ACTUAL.json)。

新增冻结响应模型只读验证：沿用原掩码，原B0回合61查询中59合格（query0缺过去安全记录、query60不足完整P10），50/150/500ms共177窗口、354次冻结Ridge数值预测，零神经/拟合/物理。500ms P0/P6实际TCP位移RMSE3.135/3.056mm，改善2.51%，保持当前TCP基线4.647mm。未来ACK只核验预先已下发参考（590段pose7差异0），未来TCP仅作标签。一个已暴露回合的重叠窗口不是独立试验，也不证明C6闭环收益；原8%场景CV与原准入门保留，不调参或加训。抽查未发现所疑50ms索引偏移，未改选择器。[完整结果](V914/D0_RESPONSE_VALIDATION_RESULT.md)。

执行固定计划`0d3bc20e`，沿用原owner、Journal、WorldLock/PBS。F1-G03 Teacher完成移动107.64mm／抬升24.96mm／保持1.098s；新鲜F2-G01 Teacher完成91.54mm／25.28mm／1.246s，均原保护、安全清洁关闭。两族Teacher为2/2，不是自主策略成绩。B0在F1-G03为0/1，20,803 tick腕部x5_link6与蓝块非法接触STOP，之后零积分；最后安全评分20,703 tick已移动111.35mm、尚未抓持，首次未完成阶段已纠正为GRASP，原始缺终态detail及旧BASE80报告保留。

冻结B0的61个输出中，P10最小jaw41.813mm，实际消费最小也为41.813mm；5个完整H40有<38mm的较晚闭合意图，但没有进入P10。夹爪时序缺口不能全部归责执行器。 新的真实native CPU时间轴复演表明，五个闭爪预测的L1时间网格均未延后；query49/50的计划时刻分别18553/18778 tick实际由query51/52的42mm张爪命令消费，另三项计划时刻晚于最终STOP。相关43段编译命令与真实消费零差异；不是驱动压制已收到的闭爪，也不证明改长前缀就会成功。[完整时序证据](V914/JAW_REPLANNING_RESULT.md)。响应模型P6的500ms留场景预测误差比P0降低8%；两臂有限选择器在原136输入上保留128已知L1、8 UNKNOWN及原raw48，135项选择相同，仅1项不同。不是自主任务或六维状态带来任务收益的证据。

真实非接触探针已完成：1次技术记录失败5753 tick原样保留，随后4次安全短探针，再用原D3中的2次固定F2独立复验；共7启动42,971 tick，零模型前向／训练。F1匹配对500ms实际上移1.541mm，P6预测1.429mm，通过局部门。F2首对虽实际上移1.550mm，但首参考相差0.222µm，超过事前0.200µm匹配门；独立复验初始TCP相差0.866mm、150ms相对响应反向4.004mm，仍未资格。不能将未匹配的反向响应归因于执行器反向作用。原D2全族门保持未通过，不回调模型／幅值／容差。

用户随后明确批准[独立F1单族两卡范围](V914/F1_ACTUAL_ALLOCATION.json)：从原D2八槽中使用两槽，C6先、C0后。首卡实际6703 tick／5请求／15组件完成，40段消费确认，无安全STOP，因新鲜pause ACK文件缺失技术中止；C0按条件未启动，原范围关闭。随后发现原episode在函数内部导入compile_link，覆盖了模块级挂接，因此选择器实际调用0次。此前256项数学对照、native解释器4项检查和入口元数据检查没有覆盖完整真实调用点，不能据此声称C6被真正执行。这一首卡属于意向C6的技术失效，保留启动／资源分母，不计为C6策略性能证据。

修复将真实局部import绑定到选择器、记录实际episode变换哈希，并在消费前检查选择器证据；暂停读取仅在原1秒外层等待内处理暂时ENOENT/JSON错误，仍要求新ACK序号、原packet/quota相等和冻结时钟计数。真实native解释器完成8个封存边界的完整episode调用点回放、8次缺选择器拒绝检查及10项ACK读取测试，零模型／积分；其中初始化、请求与消费是明确的CPU回放stub，不冒充物理资格。暂停文件缺失的唯一根因仍未知。用户已批准新的两卡技术后继，并授权已批主线无人值守推进；旧卡和未启动C0不被复用，原全族D2阴性与全部物理门保留。

V913 H200作业744326.hopper-m-02已F/Exit0，216秒完成M1/M2/M3/M5各2工程＋100正式步；总400正式步，累计3500/9250。M5 Core固定0/100共287 START=COMPLETE，TRAIN参考RMS1.269635→1.121302mm、G01 1.133154→1.125471mm，但raw48仅46通过，新增F1/F2接近拒绝各1，原F1保持门失败。其他三头完整0/100状态及各267次CPU缓存评价已完成，零新增前向的[必要门筛查](V913/OTHER3_CACHED_NECESSARY_SCREEN_ACTUAL.json)发现M1/M2/M3各3/2/2个已知F1接近线加速度拒绝；TRAIN42参考RMS分别1.022374/1.018938/1.061202mm。全部四头不接力150或原生，真实否决回执已交Hopper；其他三头完整SLA组合仍缺测，不冒称完整资格，未用额度不转用。合计1088新固定START=COMPLETE，global4284/4280 of10136。导入/显存拒绝均在组件START前。没有新PBS或续训。

[实际任务配对](V914/TASK_PAIRED_ACTUAL.json) · [F2新Teacher完整终态](V914/F2_TEACHER_TERMINAL_ACTUAL.json) · [闭爪真实消费归因](V914/D0_JAW_TIMING_ACTUAL.json) · [首组探针](V914/RESPONSE_PROBE_ACTUAL.json) · [独立F2复验](V914/D3_F2_REPLICATION_ACTUAL.json) · [保持未通过的D2门](V914/D2_RESPONSE_QUALIFICATION_ACTUAL.json) · [M5原保持门](V914/M5_CORE100_ACTUAL.json)。长期独立自主移动抓持目标仍未完成；冻结WBC/MPC/RL/PD/driver/L1/G40/2ms/STOP，未新增训练课程或第二调度器。

## V9.12实际R1-100已结算：学习到部分修正，原F1保持失败，不续250 · 2026-12-01

用户已明确批准324fa04a的完整条件包。真实PBS **744122.hopper-m-02 F/Exit0**，NVIDIA H200／hopper-15，55秒：工程2步及完整冷恢复后fresh R1正式100步，6400访问逐行匹配原250×64表前100行，0/100完整状态封存并由Core独立恢复；所有更新有限，禁用jaw输出/梯度始终0，没有继承工程/F9 Adam，原250步LR不变。

零端点函数/wire恒等通过。100端点raw/编译后11个jaw时点、128个已知L1合法输入保持，但原F1运动新增8项raw拒绝，故保持门失败。原48窗raw通过48→34（APPROACH12→7、CLOSE12→12、LIFT12→10、HOLD12→5）；14个新增拒绝全部是线加速度，首次11项在450ms、3项在950ms。未悄悄增加raw selector或放宽门。Hopper续训入口真实拒绝于qsub之前，第二PBS和250端点均NOT_STARTED，未用150不转用。

新TRAIN42全420点参考RMS1.269635→1.108485mm（改善12.69%；捕获原L1见证差距37.46%），均非零修正；G01全12窗1.133154→1.239551mm，恶化9.39%。独立缓存复算仍为1.240812mm，8个F1阻塞项均不在重算槽中，原结论不变。旧见证raw筛查只有29/42通过，13回退后改善9.39%，不直接当全合格蒸馏目标或最优界。100步停止只因原保持条件，未新增25%位置早停。

固定评价291 START／290 COMPLETE：272主头、3独立复算、15冻结组件完成，另1个已知网络前RGB尺寸拒绝计账不退款；找到原256原图且原resize/state/noise一致后修复，没有新模型/场景或未知前向重放。完成0/100的136×2输入和5次完整组合，余250三次未启动；8个旧ACK缺测持续UNKNOWN。原scorer/数据/mask/角色不变，修复异步记账和布尔JSON时保留旧错误版本。

正式累计3100/7750，储备1250不动，总9000；固定科学3196/3192 of7032，原3缺完成保留、新1已知预检失败，R1余141不自动转用。A预约70843/72000秒。Core无模型/native/GPU计算进程、9原租约CLOSED，Hopper无本用户live PBS；新物理/积分/采集0，底层控制与Vanda未操作。唯一后继只登记P10局部时间支撑的CPU单因素提案，未新训或原生晋级。[完整实际结果](V912/R1_WITNESS_GAP_AND_RETENTION.md) · [真实100门](V912/R1_STEP0100_GATE_ACTUAL.json) · [固定评价](V912/R1_FIXED_EVALUATION_ACTUAL.json) · [结算](V912/R1_SETTLEMENT_ACTUAL.json) · [下一决定](V912/NEXT_SCIENTIFIC_DECISION.md)。长期独立自主操作仍未完成；以下保留历史时点。

## V9.11 CPU研究已结算：逐点目标见证阳性；现有M和固定平滑候选不晋级 · 2026-12-01

执行固定a24e65f0，复用54段真实安全纠正和414行数据。395行有完整过去两条消费ACK，19行UNKNOWN（TRAIN11、回归8）；另4个G02锚点。单列工程登记后完成282份B0＋42份M250冻结CPU小头重建，324 START/COMPLETE，0新SLA/Control、0优化、0PBS、0物理。418个raw零残差逐字节恒等，399个完整上下文原L1/P10/wire恒等；UNKNOWN未补历史。

原M250的16拒绝明确为15项工作夹爪行程越界（首次P10 8、后缀7）及1项运动加速度/接续；冻jaw后仍有7项全幅运动拒绝。固定六档、真实首缝和完整0–500ms jaw检查后，已有M250回缩在G01误差1.133154→1.198625mm，原48窗raw H40从48通过降为27，含F1新增12个拒绝，不能晋级。

真实TRAIN42逐点oracle见证全部非零、P10参考RMS1.269635→0.839392mm（改善33.89%；F1/F2各32.22%/35.37%）。固定cubic-eight仅改善0.14%、40/42回退；不能拿旧数据平均收益证明新纠正收益。313/324 TRAIN可完整编译，缺测11留在总人口；参考误差不冒充实际TCP跟踪或自主成功。

独立复核发现并修复初版遗漏500ms右端点的3个jaw隔离错误，原结果保留。原阶段评分器初始显式索引null的偏差也已披露，实际源码与固定计划SHA一致；G01/78是已暴露回归，非新盲测。唯一后继仅登记新鲜、冻结jaw的R1-WITNESS250提案（250步/432组件，当前分配0），不自动训练R2、不续F9或新采集。原formal3000/7500、科学固定2905/2902 of6600及全部历史消耗不变。

Core本轮CPU/GPU worker退出，9原租约CLOSED；Hopper本用户无live PBS。WBC/MPC/RL/PD/L1/G40/物理门保持。原F7-B自然TRAIN成功、V9.10及更早失败全部保留，长期独立A_FAST/A_GATE仍未取得。[完整决定](V911/NEXT_SCIENTIFIC_DECISION.md) · [拒绝定位](V911/REFERENCE_REJECTION_LOCALIZATION_ACTUAL.json) · [目标见证](V911/FEASIBLE_TARGET_WITNESS_ACTUAL.json) · [工程结算](V911/ENGINEERING_SETTLEMENT_ACTUAL.json) · [后继仅提案](V911/NEXT_SCIENTIFIC_SCOPE_PROPOSED.json)。以下保留历史时点。

## V9.10已结算：54段安全纠正准入；F9匹配实验阴性，不晋级原生 · 2026-12-01

按固定c74b489d和原单一owner执行三张新鲜采集卡：3/3安全清洁，44,109tick、54个Student组合、162/162组件；取得21+21条TRAIN及12条纠正留出genuine，0延续凑数。真实末次RGB/ACK与原准入通过，540新消费点全部有公共表示支持；原360条缓存复用，合并414行。54段全部PREGRASP，不能称完整抓持数据或54个独立试验；A2实际触发仍为0，旧unsafe23不准入。

**PBS743887.hopper-m-02 F/Exit0**：真实J2/M2资格及冷恢复后fresh J250/M250，504/504有限更新，32,000正式样本访问，0/100/250完整状态封存并在Core独立恢复。360个固定配对头评价、54个F7-B基线及16个G02头诊断完成。M250纠正留出位置RMS从J250的1.133154降至1.035191mm（−8.645%，未达25%），原F1 raw联合门退化；原native解释器/L1 CPU通过为留出0/12、G02为0/4，故四张自然卡、A_FAST/A_GATE均未启动。raw联合门包含jaw，J运动本身未改变，不能将此说成纯运动或WBC跟踪失败。

纯复用输出的反事实：M运动+冻结F7-B夹爪只恢复L1留出8/12、G02 1/4，完整冻结F7-B为12/12、4/4；两分区都有执行函数退化。Teacher尾部同钟诊断保留参考下降、实际跟踪/安装面侵蚀间隙的共同证据，真正selected policy ID仍缺失，不唯一归责WBC。离线32个固定Teacher锚点报文检查32通过、静态shadow27通过，全部未执行，不作训练标签。

经验累计15启动293560tick/665组合/1605组件/5021.198596秒原生模型驻留及噪声。formal累计3000/7500；F9固定541 START/540 COMPLETE，含1次技术输出缺失且计账，global2905/2902 of6600，旧2缺完成保留。本轮H200实际109秒、预留3600秒；无自动续训。全体原生/模型进程与9租约关闭，Core无计算GPU进程、Hopper无本用户live job；WBC/MPC/RL/PD/L1/G40及物理保护不变。

[完整科学结论](V910/LONGRUN_SCIENCE_RESULT.md) · [F9结果与偏差](V910/F9_MATCHED_RESULT.md) · [完整分母](V910/NATIVE_TASK_RESULT.md) · [跟踪机制](V910/TRACKING_MECHANISM_RESULT.md) · [最终结算](V910/LONGRUN_SETTLEMENT_ACTUAL.json)。当前V9.10预定正/负科学分支已完成，长期自主操作目标仍未达成；新正式方法/人口不自动分配。以下保留此前历史时点。

## A2新F1已停止：23真实纠正；Teacher-only腕部触块，F2/F9暂停 · 2026-12-01

获批b1705aa4后以6646987f冷绑定运行1卡，22,077tick/23组合/69组件。真实23genuine、22次T1返回，40mm原接管线后Teacher-only。q65 DESCEND中x5_link6–蓝块接触（0.101404mm、8.504094N）触发原STOP，后0积分。A2触发0，不能称其实际加速度救回或归因此碰撞。原F9拒绝unsafe回合及缺最终索引；23段仅隔离诊断，未以19段Teacher延续凑数。原两张F2和F9未启动。

全部native/模型进程退出、三租约CLOSED，service inactive/MainPID0/空cgroup。新增356.463805 GPU秒；累计12启动249451tick/611组合/1443组件/4311.791390 GPU秒，formal2500/fixed2364/2362不变。只登记独立“采集专用终止”提案，不自动补新卡或挪用旧范围，不修改WBC与原保护。

[真实结算](V99/A2_NATIVE_RESULT_20261201.md) · [原生机器证据](V99/A2_NATIVE_SETTLEMENT_ACTUAL.json) · [采集专用后继待批准](V99/COLLECTION_ONLY_SUCCESSOR_REQUEST.json)。下文为历史时点。

## Student加速度A2已完成CPU机制与后继登记，未启动新卡 · 2026-12-01

固定29个真实Student边界，原完整L1通过28、A1/A2通过29；28个原合法结果wire完全不变，唯一救回是已知q6。峰值在原内部第37点；A2保留全部40点并局部时间展开，完整schedule4.10s、首P10路径1.798mm/原动作推进4间隔；原完整窗口最大平移/角加速度0.213730/0.909246，原阈值0.25/1不变。CPU结果不代替真实保护或自主成功。

真实旧卡genuine-only核验仅3项，排除68 continuation，原F9仍拒绝。已登记1个新鲜F1资格槽和原两张条件F2共用A2的科学范围；尚未取得该新增样本/执行因素分配，未部署或启动。三卡只能选真实genuine，原选中10–24不填延续，原每卡≥8及完整F9准入保持。所有物理保护、Teacher/T1、数据身份和实际消耗不变，新增模型/积分/优化/Hopper均0。

[机制与后继](V99/STUDENT_ACCELERATION_RESULT_20261201.md) · [PLAN](../../docs/protocols/SLA_V99_STUDENT_ACCEL_D9_SUCCESSOR_PLAN_20261201.md) · [REGISTRY](../../docs/protocols/SLA_V99_STUDENT_ACCEL_D9_SUCCESSOR_REGISTRY_20261201.json)。以下历史原生结果继续保留。

## V9.9真实T1恢复已完成：辅助成功，genuine 3/8，F2/F9未启动 · 2026-12-01

用户批准后完成唯一新鲜F1-G03卡：24,203 tick、4个Student组合/12组件、0训练。真实S→T→S→T→S→T，q3/q5两次T1返回均完整P10 ACK；Teacher辅助底座+x移动112.569mm、抬升25.072mm、保持1.12s，非自主成功。q6第四次Student提案未通过原完整EEF加速度门、未安装；按原协议Teacher-only后仅3 genuine与7 selected continuation，原8 genuine数据门失败，F2/F9不启动、不补卡。

零积分native CPU回放定位q6平移加速度1.709837m/s²（限0.25）、角加速度7.273981rad/s²（限1.0），原16个L1候选耗尽；夹爪速度未超限。单元inactive/dead、MainPID0/空cgroup，三租约CLOSED、全部记录进程退出；无技术/安全STOP。领域退出1仅表示数据门未通过。经验累计11启动227374tick/588组合/1374组件，GPU3955.327585s；formal2500/fixed2364/2362不增。下一单向DAgger方案是未部署新科学因素，不能自动挪用F2或保留槽。

[完整原生结算](V99/T1_NATIVE_RESULT_20261201.md) · [真实机器回执](V99/T1_NATIVE_SETTLEMENT_ACTUAL.json) · [q6原编译器诊断](V99/Q6_EEF_REJECTION_REPLAY_ACTUAL.json)。以下均为历史时点，原失败及消耗保留。

## Goal服务实际Blocked，未完成：第三次连续STOP/数据阻塞核验完成 · 2026-11-30

Goal API已实际返回blocked、epoch1796052630，objective未修改。本波3卡终态、753组件、5个已退出记录PID、5租约CLOSED及剩余13未启动均再次核对，冻结bundle哈希保持；同一单元inactive/MainPID0/空cgroup，Hopper本用户无live PBS。原16卡及7R4＋9SE槽绑定保持，G00三槽不释放。

固定机读计划17工作包逐项核验：AG0自然8回合/Teacher20支持与F9全部获批CPU准备已交付；新F2非法接触要求暂停余13；value TRAIN5S3F/heldout0、自身Actor3S2F/heldout0与信用门不足；F9正式/新纠正/Agent实控未授权；A_FAST/A_GATE及B/PLACE/PEG后继未达。原条件性value/REC_HEAD授权保留，正式/固定/经验/GPU预算不重置。未新增任何前向/优化/积分或第二调度器，不以余额继续危险卡或失败谱系。

[完整阻塞与17项核验](V96_GOAL_BLOCKED_AUDIT_20261130.md) · [真实Goal服务状态](V96_GOAL_SERVICE_BLOCKED_ACTUAL.json) · [第三次现场审计](V96_POST_STOP_GOAL_AUDIT03_ACTUAL.json)。以下历史active/blocked快照按原时间保留。

## V9.6停止后补充：Teacher进度组件与8条自然经验的跨场景准入已完成 · 2026-11-30

原3卡终态/753组件哈希不变，同一单元inactive/MainPID0、5租约CLOSED，余13暂停和G00隔离保持。新增CPU实绩：复用原20条Teacher的1419查询，封存AG0本体进度计算AST/阈值不变，真实抓持220个查询中TP180/FN40、非抓持TN1199/FP0，20条检测延迟均1s；终末HOLD的可评价查询为0，不补终态或假图，不以Teacher成功补自主分母。

另从原spec/result/登记核对8条自然经验，4个TRAIN场景与2个critic-heldout场景无重叠，四个按场景fold的训练子集均有两类，但原6+6/2+2总类数不通过。当前结果完全按family分离：F1五成功零失败、F2零成功三失败；这是样本混杂提示，不能将未来value分数直接当jaw信用，未拟合新模型或AUC。F9原CPU合同保持，无正式/原生授权扩展。

本回合0新前向/优化/物理，未提交PBS或新调度器；Hopper本用户无live PBS。正式2500、fixed2364/2362、经验8启动190265tick/580组合/1350组件均不变。相同安全/数据阻塞第二次复核，Goal未完成且服务保持active。详见[新CPU结论与完整工作包边界](V96_TEACHER_PROGRESS_AND_VALUE_SCENE_AUDIT_20261130.md)。

## V9.6首三卡已结算：2个F1成功，F2-G02触发原非法接触STOP，余13卡暂停 · 2026-11-30

DATA01/02成功保持原记录；DATA11 F2-G02在20759tick、61查询触发x5_link6–蓝块非法接触（穿透0.126237mm、法向7.319389N）。本波3启动79665tick、251组合/753组件全部已知；0普通安全任务失败、0技术原生失败、0未知。STOP后0积分，最后6tick无完整原子监督，未伪造终端post RGB。单元inactive/MainPID0/空cgroup，全部5租约CLOSED，记录PID均不存在。余13卡无NATIVE_REQUEST/native-01，G00三槽隔离；不重启World、不自动进入S1/S2。

新251观测/特征已逐数组验证，248完整消费P10经原compile_link复演非jaw全等价，247表示候选，1个严格逆编码浮点边界保持拒绝，Actor准入0。混合value自然TRAIN5成功3失败、heldout0；F7自身TRAIN3成功2失败（信用门前上界）、heldout0，value/REC_HEAD更新0。新旧经验合计8启动190265tick、580组合/1350组件、3374.122797s GPU保守实耗；formal2500/fixed2364START2362COMPLETE不增加。

新F2最后实际消费宽度最低39.119mm，未实际抓持；raw后缀2mm闭合未消费。末约1s TCP下沉11.909mm，静态base贡献−13.825mm、arm＋1.916mm；末段accepted reference也下降9.564mm，不归为唯一WBC原因，selected policy ID仍未知。AG0原封存规则对新碰撞继续漏报、11次abort候选均在两成功卡，保持纯shadow；F9完整动作CPU/逆标签/局部敏感性及736024参数候选合同已完成，无新训练或物理授权。

当前真实阻塞是原物理范围暂停与价值/策略数据不足，不是工程预算；长期目标未完成。CPU合法工作已结算，不追加失败谱系SFT或绕过原条件。Core最终RAM可用39.39GiB、HDD可用411.72GiB；有独立IsaacLab计算，未干预；本波记录计算PID已退出。Hopper已实际核对无本用户live PBS，未新提交。

[本波完整结算](V96_GUARDED_PILOT_SETTLEMENT_20261130.md) · [STOP与全部租约](V96_ENTRY02_TERMINAL_VERIFIED_ACTUAL.json) · [新归因](V96_NEW_G02_CONTACT_ATTRIBUTION_ACTUAL.json) · [真实经验](V96_RECAP_REAL_ARCHIVE_ACTUAL.json) · [本轮AG0](V96_AG0_NEW3_ACTUAL.json)。以下为按时间保留的历史快照。

## V9.6首两F1真实自然TRAIN成功；F2-G02后台接续，AG0/F9 CPU实绩已提交 · 2026-11-30 22:52 SGT

同一有限后台单元 `wm02-V96-F7B-DATA16-02.service` 已实际运行，不是仅准备计划。DATA01 F1-G03在30703tick/100查询成功：抬升22.609mm、保持1.076s、任务方向底座移动91.153mm；DATA02 F1-G02在28203tick/90查询成功：24.736mm/1.140s/93.649mm。两卡正确抓持、clean shutdown、原ACK/trace完整，无unsafe或缺测native interval。这是冻结Control250+F7-B250的自然TRAIN诊断，不是零目标域SLA-PT或独立A_FAST/A_GATE。首两安全非零资格满足后，按登记自动进入F2-G02 pilot；余卡仍逐阶段受原保护/完整性/类别容量门约束。

AG0旧5自然回合329查询只读shadow完成：2次已知非法接触都未提前ABORT，7次abort候选出现在成功回合；不能接管安全控制。原规则配置保持封存，不按新结果调阈值。F9同观测缓存360窗的全动作标签按真实interval-start消费复演通过；候选运动残差20mm/5°全部覆盖、候选夹爪10mm有329支持点不可表示，保持未准入。零输出原样保留raw base（含非法base），不门后裁剪；完整动作头未训练。原型行列约定错误与错误nominal-intent对照保留，均0新网络/优化/物理。

正式2500/7000与固定2364START/2362COMPLETE of5700未增加。两张已关闭新卡58906tick/190组合查询独立记录，现役卡不得当最终分母。价值/REC_HEAD尚未满足真实类别与信用准入，未派发；G00三槽不放行。原技术冷入口0World结算及15.446s GPU消耗照计，不重复noise。后续阶段/STOP终态以新回执为准，不覆盖下面历史。

[完整新进度](V96_PROGRESS_AG0_F9_ACTUAL_20261130.md) · [现场快照](V96_PROGRESS_01_ACTUAL.json) · [AG0阴性](V96_AG0_OLD5_ACTUAL.json) · [F9全动作CPU](V96_F9_CPU03_ACTUAL.json)

## V9.6首个后台入口技术失败已独立归零；实际子进程环境16/16修复资格通过 · 2026-11-30

ENTRY_01模型真实冷启动成功，13.529GB实测峰内存，但原生子进程在导入时缺少复用V94依赖目录而退出，未创建任何World/native-01/控制子进程。旧监督记录的1个无结果入口尝试保留；独立查原owner.log、0NN/0物理、已退出PID/空GPU、三租约CLOSED后，归为已知技术入口失败，不是自然策略失败，也未消费16卡科学样本。GPU驻留14.634s＋原noise0.812s共15.446s照计，不重置阶段或总GPU时长。

新CODE_RUNTIME_02/ENTRY_02仅修正真实native PYTHONPATH复用路径，CPU测试调用与实际派发共用同一native_environment函数，原实际解释器16/16、worker/import/site合格；原Teacher风险复演按相同名册和冻控制hash复用，不重复。所有原卡ID/scene/reset/seed/模型/物理参数不变，不重开旧入口或未知任务。保留原5h科研deadline，新worker时长扣除旧15.446s；暂无新原生结果。下一步仅可派发这个已完整修复的新冷版本，首三卡/STOP/隔离条件不改。

AG0规则配置已在修复后原生启动之前预锁，现5条旧轨迹作为回顾分析；新16卡结果未用于改阈值。AG0无实际控制/新前向。formal2500、fixed2364/2362、经验5/110600、value/Head0均不变。

[旧失败及独立归零](V96_ENTRY01_ZERO_NATIVE_RECONCILED_ACTUAL.json) · [真实子进程CPU16](V96_ENTRY02_EXACT_NATIVE_ENV_CPU16_ACTUAL.json) · [新worker资格](V96_ENTRY02_WORKER_BUNDLE_CPU_ACTUAL.json)。历史原件保留。

## V9.6已获用户明确批准并恢复active：16卡CPU/噪声/冻结入口通过，尚未启动原生 · 2026-11-30

固定1b8072ae五文件已完整读取且远端Git blob一致；actual user grant已封存Core，原19申请未批准规则不沿用。新顺序01,02→11→04,05–10→条件12,13,15,16,17,19；03/14/18 G00隔离，原R4七槽和原SE九槽明确重绑定。任何新非法接触/硬STOP/未知停余批，无已知接触自动继续例外；所有原控制、物理保护、预算及截止不变。Goal服务实际active，旧blocked回执保留历史。

16原实际native解释器CPU入口、1920真实CUDA噪声/旧三sentinel/无实耗329重合、实际worker imports/原site纯CPU fixture通过。预测AST与archive-only V95完全一致；去除纯归档两句后与旧实际F7-B预测数学一致。五个固定场景均有真实Teacher同native/controller字节成功，静态采样最小link6–蓝块净空1.584–7.821mm；这是可行性和入口证据，不证明新策略未来安全，不解除G00隔离。新冷版本只保存已算features/raw/noise，无新网络或优化因素。

本快照新模型前向/物理均0，仅新噪声GPU时间独立入账；formal2500/7000、fixed2364/2362 of5700、原5启动110600tick保持。准备用原有限后台runner逐卡执行第一F1，之后按阶段门自动推进；AG0与F9 CPU并行。不是已经取得16卡结果，也不把原F7/D8/F8科学失败改为通过。

[实际用户用途授权](V96_USER_ALLOCATION_ACTUAL.json) · [固定16名册](V96_ACTUAL_GRANTED_ROSTER16.json) · [原生CPU16](V96_NATIVE_CPU16_ACTUAL.json) · [Teacher/风险复核](V96_RISK_REVIEW_ACTUAL.json)。以下历史回执保留。

## Goal实际状态：Blocked — 等待科学范围变更确认 · 2026-11-30 21:40 SGT

同一阻塞连续三个Goal回合复核，现已由Goal服务实际标记blocked，未标记完成。当前Core原单元inactive/MainPID0、四租约CLOSED、无模型/原生计算；Hopper qselect无本用户现役PBS。PR530仍为648da95d，PR531已发布6aab0baf来源审核和待确认登记，没有新科学用途确认或后台任务可等待。

原SE两卡条件因F2物理STOP未通过；现有3成功/2失败/无heldout不足value，既有98条无可替代自然回合；F7/D8/F8已结项、A_FAST/A_GATE/Head/B仍受原门约束。获批且不依赖这些门的CPU归档、接触归因、P10/后缀、实际消费兼容和数据来源工作已完成，不重复执行。新19槽仍NOT_GRANTED/NOT_READY，既有确认问题保留，不重复询问工程预算或派发已关闭/未知作业。

[逐工作包阻塞审计](V95_GOAL_BLOCKED_AUDIT_ACTUAL.json) · [待确认科学范围](V95_NATURAL_DATA19_SCOPE_CHANGE_REQUEST_20261130.md)。所有实际消耗、成功与安全失败保留；本次新前向/更新/物理均0。以下原实绩和历史快照保留。

## 既有98条经验来源复核完成；后继19槽新用途仅申请、尚未批准 · 2026-11-30

既有98条/8245窗索引内：93教师示范＋5教师接管，不能转为新自然自主价值回合；本次只读取已封存spec/result，不重做窗准入或RGB解码。当前3自然TRAIN成功/2失败/无heldout不变，value/RECAP仍0。旧PR摘要将R4两个成功称同场景有误：原件为F1-G02和F1-G03，场景SHA/不同reset均匹配原预锁名册；成功分母和原始回执未改。

[新范围申请](V95_NATURAL_DATA19_SCOPE_CHANGE_REQUEST_20261130.md)已锁定原SE未启十槽＋旧R4首轮未启九槽的新F7-B用途/固定顺序，共13TRAIN/6整场景heldout。它明确请求：原资格失败不改，原STOP始终结束该World，仅在已知接触STOP已完整独立结算后允许下一新回合；另明确重绑定旧九槽。总24启动/原GPU时长/原各安全条件不增加。新19卡为PROPOSED/NOT_GRANTED/NOT_READY，0模型/0更新/0物理/0新租约，不由预算余额或工程授权自动执行。原两卡停止条件继续生效。

[来源审查](V95_EXISTING98_NATURAL_EXPERIENCE_ACTUAL.json) · [场景更正](V95_R4_SCENE_IDENTITY_ERRATUM_ACTUAL.json) · [待确认固定登记](V95_NATURAL_DATA19_SCOPE_PROPOSED_REGISTRY.json)。以下两卡真实结果和全部历史快照保留。

## V9.5两张原生资格已结算：首个F7-B TRAIN HOLD成功＋F2真实STOP；余10未启动 · 2026-11-30

冻结Control250＋F7-B250：F1自主正确蓝块抓持、沿方向移动108.898mm、抬升25.141mm、保持1.144s，26703tick/84请求；F2在抓持前x5_link6碰蓝块于18094tick触发原STOP，之后0积分，50请求。合计44797tick/134组合/402组件，服务、全部子进程和4租约CLOSED。首张安全消费通过，次张失败；原两卡条件未满足，剩余10不启动、不重试。TRAIN已见场景，不是官方PT零目标域训练迁移；旧F7/D8/F8阴性和A_FAST/A_GATE保持。

132完整P10转移、134真实查询观测已封存；STOP尾16未完整确认tick和终态缺RGB不伪造。CPU静态FK显示末约1s浮动底座贡献F7-B TCP下降9.184mm，但accepted reference末1.95s自己下降9.245mm，不单独归责WBC。134次原Control normalized可原codec直接重建，132/132非jaw消费参考等价，129段动作表示候选；3段严格逆编码/完整消费逆映射未证保留排除，Actor实际准入0。F2的50次预测P10始终约42mm张开，21次只在后缀出现闭爪；这是时序证据，不是额外训练因素授权。

独立经验累计5启动/110600tick/329组合/597组件；3自然TRAIN成功、2安全失败、0heldout，132+192=324完整转移。value/RECAP更新0，原6+6/2+2数据门不足；至少还缺11个分类/分配合格回合，数目不自动授权新增样本。formal2500/7000、engineering56＋历史26、fixed2364/2362 of5700不变。Hopper无live PBS，Core模型/原生均退出，不为等待数据重复派发训练。

[本轮完整实绩与边界](V95_SE_QUALIFICATION_RESULT_AND_RECAP_READINESS_20261130.md) · [两卡终态](V95_SE_FIRST_TWO_TERMINAL_ACTUAL.json) · [当前准入](V95_SE_RECAP_READINESS_ACTUAL.json)。长期目标未完成。以下历史时点保留，不覆盖旧运行中快照。

## 首个F7-B真实TRAIN移动HOLD成功；第二资格卡运行中 · 2026-11-30

V95_F7B_SE_R2_01自然自主成功：移动108.898mm、蓝块抬升25.141mm、保持1.144s；26703tick/84组合252组件/840真实消费atom，非法接触和STOP均无，原trace/ACK及安全消费资格通过、case租约CLOSED。冻结Control250＋F7-B250，实际RGB/state/真实前耗命令，无Teacher/GT actor；已见TRAIN场景，不是官方PT零目标训练迁移或A_FAST/A_GATE晋级。第二张原固定F2卡在首卡实际安全结算后运行，结果仍待。余10未派发。

真实噪声1440已封存、完整actual-worker/site/原生两卡CPU通过，后台unit为wm02-V95-F7B-SE-QUAL2-01，当前阶段只含两卡71406tick/240请求/720组件。R4已闭合3卡65803tick195请求。value样本上界审查：当前R4三卡＋SE最多六TRAIN仅9，原需12TRAIN，不重标Teacher/DEV；value/RECAP更新0。当前在途物理不做虚假全局终态合计。

[首个真实成功与限制](V95_SE_FIRST_F1_SUCCESS_20261130.md) · [实际结果](V95_SE_FIRST_F1_RESULT_ACTUAL.json)。原F8-S/旧门阴性仍保留，下一项是完整结算第二卡及后继判定。下文历史时点保留。

## V9.5实绩：F8-S250/180阴性关闭；R4192真实转移；SE12原生CPU入口通过 · 2026-11-30

742458.hopper-m-02 F/Exit0，4工程/冷恢复后fresh250，实际16000访问和全部250batch匹配B，22成员SHA回Core。F8-S250全部20 CLOSE方向正确、LIFT大幅改善；固定/额外/head留出CLOSE4.208/2.737/3.695mm，额外raw25%与保持门未过，两端点不准入原生、不续训。156头＋8冷请求24组件全部180/180闭合，原资源profile网络前拒绝保留。

R4首轮2成功/1真实接触STOP/9未启动，65803tick/195组件；192真实非重叠P10转移封存，STOP最后19未确认tick/缺失RGB不造transition。value仅2成功1失败无heldout，value/RECAP0；实际Control动作兼容目标0。已批原R2重绑定SE12名册锁定，原实际native解释器12/12 CPU通过；真实CUDA/完整worker/资源租约与前两张原生资格仍待，F7物理0。

formal2500/7000、engineering56/历史26、fixed2364/2362 of5700；REC_HEAD500/B4000保留，旧未知1/D8预检1不抹，GQ6/33518不变。全部底层冻结。

[完整结果与READY后继](V95_F8_S_RESULT_AND_SE_READY_WORK_20261130.md)。长期Goal继续，不把本轮结项当研究完成。下文历史时点保留。

## V9.5已批准切换：R4首轮2成功/1真实接触STOP/9未启动；F8-S单因素CPU通过 · 2026-11-30

固定648da95d五文件已读且Git blob匹配，formal cap7000/fixed5700；其他原额度、截止及全部底层冻结不变。R4真实195/195请求，3启动/65803tick，前两自然移动抓持成功，第三x5_link6接触蓝块触发STOP、之后0积分；全部租约关闭，九卡不重试。原R2未启动、F7探索未派发。value两成功一安全失败/无heldout不足，不训练。

保存516输出+180基线CPU诊断：六个不闭爪B250端点对早期logit递归导数0，prefix strict clip90–100%；按预锁触发选择F8-S，单decoder不加P10权重。全部13230Teacher点可逆、零头原48安全通过，零头相对旧最大变动0.132813mm明确保留。H200四工程/冷恢复→fresh250入口已备，尚未派PBS。formal2250、engineering52/历史26、fixed2184/2182，独立经验195组件/65803tick，value0。

[完整V9.5实际转入报告](V95_TRANSITION_AND_R4_R1_20261130.md)。下文历史状态不改写。

## D8固定评价与冷检查全部完成：阴性结项，无原生/续训 · 2026-11-30

742266.hopper-m-02 F/Exit0。原78窗100/250、新12窗与匹配B共204头评价及7次冷端到端21组件全部闭合。新CLOSE H40误差改善21.18%，但P10变差5.16%，LIFT/HOLD及全闭合方向未通过；两端点均不准入原生、不续训。D8共418尝试/417完整，已解释网络前预检1保留；全局formal2250/6750、engineering52/历史26、fixed2184/2182 of5520，GQ6/33518不变，经验/value仍0。Hopper当前无在途作业。

[完整D8负结果及后继](D8_DATA_ONLY_NEGATIVE_CLOSEOUT_20261130.md) · [机器终态](D8_SCOPE_TERMINAL_ACTUAL.json)。RECAP经验转入原R4独立诊断合同的CPU资格核验，旧DEV不转TRAIN、不冒充新SLA成功。下文保留历史时点。

## D8真实250与跨站封存完成，100/250固定评价入口已锁 · 2026-11-30

**742266.hopper-m-02 F/Exit0**，真实4工程/冷恢复后fresh头/Adam250，PBS44s、小头缓存训练10.91s，不是整SLA吞吐。250实际batch逐一等于封存名册，12000旧+4000新、每phase4000/每family8000，250+4实际START/COMPLETE全部闭合；无旧失败参数/Adam继承，原SLA/Control/WBC未训练。完整0/25/50/100/250与22成员19.43MB SHA已回Core。全状态恢复一致、next loss差0、next-state指纹不逐位同作为诊断保留。

原78窗及新增锁定12窗评价代码/指标已在首次头评价前锁，100/250候选180+匹配旧B24=204头调用；随后7真实冷端到端21组件，D8全部尝试418/420含旧预检1。尚未运行这204评价、不宣称科学合格。新formal2250、engineering52/历史26、fixed1959/1957，物理/经验/value更新仍0；RECAP Head500和B4K保留，前置门不绕过。

## D8缓存/逆编码/跨站读取通过，批准角色进入H200资格派发 · 2026-11-30

修订原始RGB256入口已实际完成**192/192**新组件，原360+新增96合并456窗、354训练窗；16590支持点逆编码最大误差8.67e-19m。全部250预锁batch和约7.07MB四成员数据已SHA转Hopper，不传模型/Adam。新头250来自V9.4 II新增750中的D8角色，先有限4工程与完整恢复再fresh头/Adam，100/250配对，正式前资源/owner/PBS检查仍需通过；本快照D8正式0，不声称已提交或已成功。

旧正式2000、engineering48/历史26保持。fixed当前1959尝试/1957完成，包含旧未知1及新已解释网络前预检拒绝1；D8角色已用193尝试/192完整，后续225使总418/420，不重置失败。原B4K和RECAP Head500保留，A_GATE与value数据门均未通过。另附原Windows授权JSON序列化原件对账：Git发布会规范换行，但消费CRLF原件、SHA和base64保全，不修改历史权限或身份；新未消费D8 grant固定LF。

## F7 A/B科学阴性关闭；D8单数据因素准备完成 · 2026-11-30

A180/180；B179/179含首个端到端技术请求的2组件，8请求尝试/7完整/1技术，缺失输出保留。B250固定/额外/head留出CLOSE为2.133/3.359/2.054mm，改善A但额外仍差于raw2.682mm，LIFT/HOLD原非劣失败；两臂100/250均不进原生、不续500。保存输出CPU分析发现两臂250全部18个HOLD窗支持点均在2.000mm边界，Teacher约2.004mm；严格clip区的局部导数为0，无新增网络/梯度，不改旧门或D8解码器。

D8原96窗/6train+2head留出/12评价和250数据替换批已封存，计划旧12000+新4000访问。初次BASE在原raw256入口拒绝，实际网络0，1个START/无COMPLETE保留为已解释预检拒绝。现用归档原始256，96个完整部署Observation与原锁定224预处理逐位同；不放大图、不放宽Provider。先验缩live为7，请求总418/420：技术1+缓存192+候选180+旧头24+live21。修订缓存尚待真实运行，正式D8尚0；当前formal2000、engineering48/历史26、fixed1767/1765（旧未知1+新已解释预检1），GQ6/33518不变。经验/value仍按真实资格门等待。

[完整A/B结果、饱和归因与D8合同](F7_AB_CLOSED_AND_D8_DATA_ONLY_20261130.md)。下文保留所有历史时点。

## F7-B250后台完成；A180组件阴性关闭；D8与REC0 CPU实绩 · 2026-11-30

**742166.hopper-m-02 F/Exit0**：F7-B实际4工程+250正式，0/25/50/100/250与完整Adam封存，Core22成员SHA传输通过。完整恢复逐位同、同next batch loss差0、有限梯度，next-update state fingerprint不逐位同作为诊断保留，不以严格浮点等价中断。B100/250固定评价尚未执行；不预报科学收益。累计新formal2000、engineering48/历史26；A全部180/180闭合，offline1587/1586，旧未知1保持。

D8按输出盲身份锁两条F2完整head留出（03/05），其余6训练，96缓存候选、12评价窗、原每阶段/族B64中最后2槽替换的新数据规则已锁；采用B技术资格通过的状态结构，不按最好的面板成绩事后选。96个实际reader输入指纹及R4标签/相机/原Control统计已回读，零网络/训练/物理；缓存须按独立D8角色计192，不借旧47。

REC0已验证10归档的真实终态：当前自然HOLD只纳入2条Teacher/140条真实前后观测，另20个真实50ms尾atom无末帧仅提供时间与终态证据，不补造RGB。140条MC回报、真实时间成本/失败惩罚/终态bootstrap/跨gap与干预拒绝CPU通过。Teacher不算自主类别，value仍BLOCKED_DATA、RECAP Head未启动，原生采集须有合格上层和原安全资格。PR531单owner不变，无新增底层研究。

## F7-A250真实封存：有界参考通过、意图门阴性，条件B已激活 · 2026-11-30

PBS **742151.hopper-m-02 F/Exit0**，工程4及完整冷恢复通过，fresh零头/新Adam正式250，0/25/50/100/250全部封存。Core22成员SHA验证并独立恢复，100/250固定156头调用完成。250固定CLOSE 5.975→2.649mm，额外2.682→4.127mm，头留出4.085→2.400mm；78窗行程/G40首缝与48原几何门全通过，但额外CLOSE、全闭合方向及LIFT/HOLD非劣失败，两端点均不进原生。当前8次普通SLA冷端到端检查后台执行，最多24组件，不预报通过。

[完整实际报告与B触发](F7_A250_RESULT_AND_B_TRIGGER_20261130.md) · [156配对](F7_A_HEAD100_250_ACTUAL.json) · [真实H200资格](F7_A_H200_QUALIFICATION_ACTUAL.json)。实耗command与机械测量在LIFT/HOLD平均相差16.55/17.08mm；按已批V9.4条件B，仅增加Actor因果previous输入，fresh头、同数据/250实际批/decoder/loss/LR，先4工程再250；不继承A、不扩500。当前formal1750、engineering44/历史26、offline1563/1562＋在途最多24，GQ6/33518不变。旧下层研究不重启，A_GATE与可用自主策略未完成。下文为原历史时点。


## 当前V9.4条件包已获用户明确批准：F7先行、RECAP为长期主线 · 2026-11-30

固定a816f0a3的GOAL/PLAN/REGISTRY/RUNBOOK/CODEX_START已完整读取；用户明确批准I（F7-A及条件B各250/180）、II（新增750/3720）、独立经验和价值角色，按Registry准入自主推进，不逐job重问。新基础正式cap6750、固定offline5520；原条件2000、B4K、GPU小时/截止和安全均不变，旧账formal1500、engineering40/历史26、offline1407/1406不重置。完整SLA RECAP、新SAC/RLPD和其他新物理范围不在批准内。

[真实打包授权](V94_USER_BUNDLED_ALLOCATION_ACTUAL.json) · [F7-A用途授权](F7_A_USER_ALLOCATION_ACTUAL.json) · [现场对账/切换](V94_PLAN_TRANSITION_ACTUAL.json)。Hopper暂无现役job、Core GPU无计算占用，原Governor1/6203已结项、不重启。F7-A将用原owner/admission/Journal先4次真实H200工程/冷恢复，再fresh零头/新Adam250；B仅有实际状态缺口才接力，D8/REC0 CPU并行。经验只在上层/原生保护合格后采集，价值只在真实样本支持门后训练。停止新底层研究，Vanda暂停。

## F7训练部署准备完成，科学分配仍待确认 · 2026-11-30

Hopper已回读F7输入/代码SHA，未创建F7 PBS或新更新；原admission/Journal入口要求明确250正式/180组件角色，4次真实GPU资格和完整冷恢复在正式之前。原全部250batch逐步绑定、fresh零头与同GPU原F6初始化身份、float32参数/梯度和同loss/LR均有实际检查。确定性零头原G40两面板24/24，但CLOSE误差6.254/2.847mm；282训练行decoder数学梯度均非零、未支持点梯度0，CLOSE边界饱和22.77%，不等同学会操作。新科学调用/更新/物理均0，资源许可不伪造。当前F7-A角色请求已提交用户，F7-B与RL不自动派发。

## V9.3三个CPU工作包完成首轮真实证据 · 2026-11-30

F7复用360窗：13230支持Teacher点逆编码最大误差4.34e-19m，原F6实际250个无放回batch逐批匹配，实际previous命令/时钟来源匹配；原48完整评分和前九通道逐位保持。纯decoder NumPy/JAX数学误差1.39e-17m、端点向内梯度/完整JIT/float32头参数与梯度/屏蔽NaN通过；前两次局部dtype CPU技术错误保留，独立head进程启用x64解码，普通SLA配置不改。尚无H200资格或新正式分配。

D0原98/8245/323920物理复演不重跑；重用96份metadata，只补两份早期标签219926字节和旧C1因果字段。98均M_FREE，蓝HOLD28（当前20＋额外8）、红HOLD26、PLACE36、REACH8；62 scene hash、condition仅2条source-reference血统。87个连续CLOSE事件而非261个独立窗口。数据新增因素不混入F7。

RL0按输出前task/split身份锁定10条归档，得到906个真实非重叠10atom/250tick Transition；ACK/消费/前后因果query匹配，最后10个缺下一RGBquery的窗口排除。拒绝不造post、STOP mock阻断后续，未启动真实交互；没有残差逆动作/奖励合同，不能直接给Residual RLPD训练。

[完整CPU报告](V93_CPU_PROGRESS_20261130.md) · [F7-A250/180待分配请求](F7_A_FORMAL250_OFFLINE180_REQUEST.json)。新科学前向/更新/积分0，formal1500、engineering40/历史26、offline1407/1406保持；底层新专项不推进。

## 当前主线V9.3：上层F7、D0、RL0，冻结底层 · 2026-11-30

按用户最新要求完整读取PR530固定00e59ac5的GOAL/PLAN/REGISTRY/RUNBOOK/CODEX_START，继续#531单owner。已批Governor卡1/6203已安全结项，累计GQ6/33518，未重复。新TTL候选仅CPU归档，后继两卡未分配/未派发；不再主动开展下层扩展。WBC/MPC/L1/PD/夹爪驱动/原G40与物理保护冻结。

现场PBS无现役作业、Core两张GPU无计算占用、MemAvailable约56.38GB；真实formal1500、engineering40/历史26、offline1407/1406保留。立即F7有界表示/Teacher逆编码/cache复用、98/8245数据库存审查、RL0真实transition接口准备。F7-A250/180仍是新用途候选，CPU与工程准备不伪造正式分配，F7-B/RL/新数据/物理均不自动启动。以下旧研究/申请状态作为历史保留。

## 自然EEF期限的同步STOP隔离候选已通过CPU链准备，独立两卡待分配 · 2026-11-30

在不改原WBC/L1/driver/物理门的前提下，候选额外wrapper在整条EEF参考过期时同步锁存并在下游控制/积分前返回，避免将HOLD当STOP。14个CPU场景、原合格ELF链200次到期前逐位控制相同/到期后4次零下游、20份真实ACK期限绑定/5种错误刷新拒绝通过。自然期限专用5878→5904的26tick故障窗口CPU几何9组检查通过，正常25tick路径不变；完整实际advance/once-ENTER和服务入口仍须最终复演。未部署、新积分/模型/更新0。

[具体申请](GQ/GQ_EEF_DEADLINE_NATIVE_REQUEST.json)两张无接触卡：TTL5904上限、首卡通过后新链坏包回归6204，总12108；每卡新租约，零训练/模型，不含接触/Teacher/Student。原Governor单卡已完成，不能自动转为新ELF/TTL物理分配。[准备说明](GQ/GQ_EEF_DEADLINE_PREPARATION_20261130.md)。

## G40 Governor首张真实无接触卡PASS · 2026-11-30

原单owner/新租约执行已批1卡：6203积分、20真实查询/安装ACK/25tick消费、12408同线程API记录，内部slew参考逐步误差≤3.47e-18m；双指实测峰行程19.48mm，故障前速度约40mm/s。原43mm坏包STOP后0积分/0ctrl写入/0新增安装；所有进程退出0、父子租约CLOSED。未提高任何原物理门限，WBC/L1/driver保持。

[完整结果](GQ/GQ_GOVERNOR_FIRST_NATIVE_RESULT_20261130.md)。本轮无模型/更新/Teacher/Student/TRAIN；旧5/27315保留，GQ累计6启动33518tick。只通过实际API驱动的无接触参考生成与坏包STOP，不等于whole-reference TTL、接触、臂底盘或任务能力通过。F6-A保持阴性，不因Governor结果续训或晋级。下一步推进TTL同步停止保护的独立工程资格与范围，再接触/Teacher回归；以下历史申请状态已由后来的用户明确分配及本次终态替代。

## 首张Governor卡已获明确分配，完整冷入口准备通过 · 2026-11-30

用户批准061e178d登记单卡。新增参考生成body在未注册的冷overlay经过完整bootstrap/501快照/20波形及整段execute_episode CPU边界夹具复演；严格native validator仍拒绝缺科学分配。CPU复演发现旧N1的终点净位移判据不适用于回到开放端点的反向波形，现按登记“实际运动”要求保留>=0.5mm阈值检查全段每指最大位移，故障前真实速度仍须>=1mm/s。consume真实返回测量状态，消费边界从observe及真实ledger验证。未修改driver/观察器/物理保护。将新授权绑定新runtime/独占租约后仅启动登记1卡/6204tick；当前此快照新增积分0。

## Governor实际API归档回放完成，独立无接触单卡待分配 · 2026-11-30

N1真实20命令区间500个2ms内部参考复算全部误差0；原20mm/s合法目标由Governor编译仍逐位保持。实际API reader501个有效快照通过、15个异常/部分/故障/过期夹具拒绝。预定20次极端目标query的完整H40/首缝/原工作域CPU通过，未新增物理、网络或优化更新。具体[独立单卡请求](GQ/GQ_G40_GOVERNOR_FIRST_NATIVE_REQUEST.json)为1启动/6204tick、原G40/driver/observer/WBC，零训练/模型，需新明确物理分配及完整入口CPU/独占租约；N1授权不含Governor。TTL真正整机STOP仍单独未合格，不把HOLD当STOP。见[说明](GQ/GQ_G40_GOVERNOR_READY_AND_SCOPE_20261130.md)。以下F6/N1已结项不重开。

## F6-A250结项阴性；GQ-N1读取与坏包STOP通过 · 2026-11-30

**真实PBS741994.hopper-m-02 F/Exit0；工程4＋新头正式250已完成，Core完整恢复及100/250固定156评价、8次端到端完成。** 冻结Control组件/SLA参数/Adam未训练；同次输入输出EEF0…8逐位保持。250固定CLOSE MAE5.975→3.985mm（−33.30%），额外2.682→4.338mm（+61.74%），留出4.085→3.879mm；LIFT/HOLD夹爪误差退化，工作域全H40拒绝20/24、16/24、23/30。不晋级、不续训、不自动F6-B，不声称可用自主策略。

实际课程批内采用无放回采样，登记为有放回；完整数据隔离/阶段曝光通过，但本端点不称严格登记采样实验。评分技术中断额外重算1次头部已计入：F6共853/853组件（672cache＋156头评价＋技术1＋24端到端），总900内，分类偏差保留。两冷进程baseXYZ峰差≤0.04155mm、头jaw峰差0.27385mm；结构隔离不等于跨进程逐位重复。

**GQ-N1实际1卡/6203积分，12408 API记录与实际step线程/时钟匹配；43mm坏包后0积分/0ctrl写入/0新增安装，全部进程退出、租约CLOSED。** 前两次服务0物理入口技术失败保留。仅G40读取与坏包STOP通过，非TTL/Governor/接触/Teacher/Student资格；旧GQ分母4/21112保留，累计5/27315。

[完整报告](F6_A250_AND_GQ_N1_RESULT_20261130.md) · [课程与分类偏差](F6_EXECUTION_DEVIATIONS_ACTUAL.json) · [头250逐窗](F6_HEAD_STEP0250_ACTUAL.json) · [真实读取/STOP独立复核](GQ/F6_N1_INDEPENDENT_READBACK_ACTUAL.json)。新formal累计1500，engineering40/历史26，offline1407/1406（旧缺完成1）。两站本轮服务关闭，未盲续新训练。以下均为历史时点，不覆盖本结项。

## F6-A与GQ-N1已获独立授权，360窗真实特征缓存完成 · 2026-11-30

用户明确批准F6-A900组件前向与原A_FAST预留定向250正式、GQ-N1单卡6204tick。F6-B不自动启动。两项真实授权回执已绑定39b1b03d合同；工程不限次数、GPU共享和原预算/安全门保持。

360窗CPU封包与原48 Actor观测在canonical F0输入处逐位一致；复用先前已核验RGB224与输入库，不重新扫描8245窗。已在Core真实完成**672 START/COMPLETE**＝312 ordinary基准动作＋360独立prefix，复用48份同输入/噪声/哈希的Control动作；不存在未知新调用。小型cache5.48MB已全部SHA转到Hopper，未传旧Control Adam/模型权重。当前offline1226尝试/1225确认（旧缺完成1保留）；formal1250、engineering36/历史26、physics0新增。

首轮缓存路径检查在任何模型START前技术退出，旧CACHE_01失败保留；已核对正确受保护Control250封存身份后另起已关闭前向0的后继CACHE_02，成功完成。头部部署合成另外修正为host端复制原float64 EEF再只加jaw残差，避免JAX训练视图float32重写XYZ/rotation；零/非零头float64逐位检查及特征/prefix函数AST一致验证通过，科学参数/输入/目标未改。

新GQ读API完整单卡入口CPU通过（原成功clock/full25tick freshness源码完全一致，新driver/observer正确绑定），尚无新增积分。Hopper将先在真实cache上完成4次工程更新与完整冷恢复，再全新零头/Adam正式250；不从资格头继承。实际JobID与新API卡结果随后追加，不将准备当作运行。

## F6与G40真实读取资格进入CPU准备；新增科学范围尚未分配 · 2026-11-30

按用户附上的BALANCE审计，停止继续搜索全局梯度权重。BALANCE的6/8阴性、554/553离线分母、正式1250与工程36/历史26保持。新F6采用冻结Control250运动组件＋零输出夹爪头，不继承其Adam/EMA；这一新架构组件例外仍待实际分配。

已完成：400个不同窗口（120/60/180/40）锁定，原48机制窗不训练头部；四个episode头部留出，实际训练282窗（87/37/136/22），新留出面板30窗（8/8/8/6），总实际cache活动集合360。冻结基准曾见过全部20episodes，不称端到端独立测试。320808参数头部CPU结构/单位/自动微分通过，零头整体复现、非零头仍逐位保持EEF前九通道。真实prefix资格/cache/正式未运行。

控制器并行完成新的同进程API读取观察器：open/close/invalid_high/reordered四个CPU完整guard-chain场景，实际动态加载新driver API、记录pre/post序号/时钟/TID/内部参考，控制调用结果与旧R2相同；真实MuJoCo积分0，新ELF未部署。已登记独立新API坏包STOP单卡请求6204tick，完整native入口/新独占租约与实际样本分配是前置，不转移旧STOP资格。

[新PLAN](../../docs/protocols/SLA_F6_FACTORIZED_GRIPPER_PLAN_20261130.md) · [RUNBOOK](../../docs/protocols/SLA_F6_FACTORIZED_GRIPPER_RUNBOOK_20261130.md) · [REGISTRY](../../docs/protocols/SLA_F6_FACTORIZED_GRIPPER_REGISTRY_20261130.json)。F6-A拟申请最多900前向组件调用＋真实资格通过后的250正式头部更新；B独立另行，工程次数不设上限，正式/总GPU/物理预算不重置。新增实际SLA前向、优化更新、物理均0。以下BALANCE结项与所有旧结果保留。

## 当前最终实绩：BALANCE250＋96次配对完成，250通过6/8但不晋级 · 2026-11-30

**741716.hopper-m-02 F/Exit0，250次真实更新，完整0/100/250；Core96 START/COMPLETE、0未知新调用、全部raw输出SHA及配对packet/noise一致，服务success/Exit0/MainPID0。** 正式作业未续训，两站算力已释放。唯一因素仍是用户批准的全局辅助梯度比例0.25，从官方SLA-base fresh参数/新AdamEMA开始，原数据/身份/评分/WBC/L1/PD与安全门保持。

250固定CLOSE MAE **5.975→2.733mm（−54.25%）**，额外却 **2.682→3.416mm（+27.35%）**。两个面板非jaw均24/24，HOLD参考均6/6，恢复了原F5_250的非jaw6/8与HOLD0/3退化；raw全参考合法17/24、12/24与Control相同。固定关键DIAG06/11明显改善，所有CLOSE方向正确，但DIAG09过闭合误差9.176mm及额外四窗退化保留。

原8项必要门中250通过6项，仍失败于额外CLOSE改善和LIFT非劣：4窗垂直参考相对Control少0.1125–0.2130mm（原容差0.1mm），其中EXTRA13 jaw相对宽0.3566mm（容差0.05mm）。这是短前缀参考差异，不是已经执行的20mm实际抬升失败；不放宽原门。100通过2/8。**不进入原生，不自动续训，未声称任务成功或独立泛化。**

训练全局裁剪0/250、梯度峰0.2724、末25FM均值0.008072（Control约0.007980、原F5约0.036018）；梯度与训练尺度改善不替代行为评价。实际3.4675秒/步，PBS26分34秒。

只读G60使250固定/额外raw合法20/24、15/24；假设内部参考等于上一消费命令的Governor G40可生成24/24、24/24合法参考，但最大改动8.059/5.063mm，真实内部状态与时序/接触未验证，不改写原G40结果。192次CPU生成没有新增模型或物理。快照接口14类CPU拒绝完成，未部署新读取ELF或Governor。

当前累计：正式新1250（五条独立250），工程新36/历史26，离线**554尝试/553确认**，旧1次缺完成保留。本轮新增原生/积分/TRAIN/Recovery均0。无本用户live PBS，Core无计算进程，未清理历史资产。Hopper scratch实际可用248.11GB，Core可用内存56.39GB/HDD448.00GB。首版可用自主移动抓取、A_FAST和独立A_GATE仍未完成。

[完整结项报告与缺口](F5_BALANCE250_AND_PAIRED96_RESULT_20261130.md) · [训练真实终态](F5_BALANCE_FORMAL_TERMINAL_ACTUAL.json) · [96次配对终态](F5_BALANCE_PAIRED96_TERMINAL_ACTUAL.json) · [250原判定](F5_BALANCE_STEP0250_DECISION_ACTUAL.json)。以下均为保留的历史时点，不覆盖此结项、不叠加计数。

## BALANCE250实际封存并释放H200，96次配对评价待完成 · 2026-11-30

741716.hopper-m-02已F/Exit0，250次START/COMPLETE连续完整、0未知更新。完整0/100/250与32个冻结成员身份核验通过；全部250步FM/aux数据、bank/RNG/噪声/dropout/标签证据与原F5一致，课程label与本次唯一改变的coefficient不作数据身份比较。[实际终态](F5_BALANCE_FORMAL_TERMINAL_ACTUAL.json)。

真实稳态中位3.468秒/步，worker总1583.64秒，FM16000/aux4000次重复访问。全局梯度最大0.2724、裁剪0/250（旧F5为183/250）；末25步FM均值0.008072、进度Huber0.3004。全部实际参数变化在FM梯度方向的点积为负，aux方向为负213/250；原始梯度几何界不能保证Adam每步同时改善两目标。最大比例0.25000003属于记录中的有限浮点误差，原5e-6技术容差内，没有新严格浮点门。训练loss与这些梯度量不证明行为能力保持。

正式新累计1250为五条独立250课程；工程新36/历史26、离线458尝试/457确认暂未增加。100端点63成员已完整交接，250端点交接进行中；二者完成后以原.60配置串行执行100/250各固定24+额外24，共最多96。旧Control/R4结果复用。未自动续训，原生/物理仍0新增，首版可用策略与A_FAST/A_GATE尚未完成。

## BALANCE已完成真实首批更新 · 2026-11-30

741716仍R，已获得真实H200并核对官方base初始参数/冻结指纹，完整step0已封存。首批回执记录25次已完成更新及1条当时在途START；已完成更新全部有限、CLOSE16全部有效、动态加权比例最大0.25。暂态稳态中位3.461秒/步（24个非首步样本），编译75.869秒；编译内存上界44.73GB，不能当实测峰值或把90%显存池当工作集。[首批真实回执](F5_BALANCE_FORMAL_FIRST_UPDATES_ACTUAL.json)。正式新累计1025是此时点快照，非训练终点，不与旧快照相加。离线458/457、工程36/历史26、物理0新增保持。继续封存100/250后完成已批96次配对，不自动续训。

## BALANCE正式作业已启动：741716.hopper-m-02 · 2026-11-30

原PBS入口已接收并返回R，实际分配hopper-29/1*12，单H200/12CPU/225GB/1小时；使用官方base fresh参数/新AdamEMA、唯一0.25全局辅助梯度配重。完整0/100/250，不自动续训。授权与合同SHA、项目资格、原owner、真实账户scratch可用约262.44GiB及60GiB/在途存储门已复核。登录过期在qsub前被拒后按既有授权刷新，无额外任务产生。原源代码/数据保留hpctmp，新状态存于已核验scratch，经原owner单别名发现，不建第二调度器。

[真实接收回执](F5_BALANCE_FORMAL_PBS_ACCEPTED_ACTUAL.json)记录接收时0次更新；PBS运行不代表端点或科学成功。Core并行准备100/250固定/额外24各一组，最多96次新前向，复用原匹配Control/R4。Governor与控制器只推进合法准备，不新增未经分配的原生样本。此前待授权段落均为历史时点。

## F5-BALANCE250已获明确分配，进入现场派发复核 · 2026-11-30

用户已明确批准将备用Control250重分配为单变量BALANCE250，并配套最多96次离线评价；完整0cff9db0合同不变。[真实授权回执](F5_BALANCE_FORMAL_ALLOCATION_ACTUAL.json)绑定原机读合同SHA，官方base fresh参数/新AdamEMA、梯度比例上限0.25、原数据与评价、单owner及安全门保持。正在复核实际资源、存储、PBS及项目资格；本授权回执本身不代表已提交或已训练。此前等待授权的段落为历史状态。

## 当前状态：梯度平衡后继已准备，待剩余250步用途确认 · 2026-11-30

原F5正式250和240次匹配评价已完成：CLOSE误差改善86.36%/63.34%，但非jaw、接近/抬升及HOLD能力保持门失败，未开放原生、未自动续训。独立30次梯度计算确认后期辅助/FM失衡；新的全局0.25比例方案已通过6次H200工程更新和完整冷恢复，尚无新课程的科学结果。

从官方SLA-base fresh参数/新AdamEMA开始的单变量250步及最多96次离线前向，代码、固定合同、原对照复用、存储写读、Core评价入口和16项判定验证均已准备。账户scratch实测可用约262.44GiB，保留原60GiB门和在途预留。沿用现役owner/PBS/Journal，未创建生产胶囊或新调度器。

固定F5计划将剩余250仅留作无法复用Control时的补训。该对照已严格复用，现已向用户提出一次科研用途重分配确认；这不是工程次数或GPU共享申请。分配前不提交新PBS，不伪造授权回执。见[完整合同](F5_BALANCE_FORMAL_CANDIDATE.md)和[真实准备回执](F5_BALANCE_FORMAL_READINESS_20261130.md)。

等待期间新增[已有六批梯度的参数组分解](F5_GRADIENT_GROUP_DECOMPOSITION_20261130.md)：F5_250 bank382/527的IO分别占全局负点积约99.69%/52.73%，后者Expert也占约47.24%；不支持将冲突统一归于LoRA。全局0.25限制不是逐组限制，更不直接保证Adam更新或策略行为保持。仅CPU标量分析，0新增模型调用/更新/物理。

当前累计正式新1000（四条独立250）、工程新36/历史26、离线458尝试/457确认；本准备阶段新增原生/积分/TRAIN/Recovery均0。冻结副本合并三次均在数组替换前停止，实际删除/替换/释放0；现有scratch空间已足够，不使清理继续阻塞训练。首版可用自主移动抓取、A_FAST与A_GATE仍未完成。以下段落均保留各自历史时点，不叠加计数。

## Actual balanced-gradient engineering6/cold complete;1419-row control-state audit — 2026-11-30

**741127 F/Exit0**,8m1s,Hopper-19. Finiteengineering6actualSTART/COMPLETE fromfreshofficialbase/newAdamEMA:4consecutive+reference/coldnext. Actualweightedaux/FMratio max.25,allfinite,all16auxsupported,parameters/Adam/EMA/loss/coefficient/frozen coldexact. All6actualparameterchangeshave negativeFM/auxprojections; no behavior-retention claim or formal/native parent. No newformalcourse. Engineeringnew36/history26,formalnew1000,offline458/457unchanged;30modelbackwardcomputations belongtothesixengineeringapplies,notnewevaluationcalls. H200released/noliveself-ownedPBS.

Core1419rowscalarread confirms measuredopening isnotpreviousconsumedcommand: LIFT180rowsmeanabsgap16.57mm,HOLD40rows17.08mm,all220>5mm. Originalcodec0.044*observedfraction matchesrecordedmeasurementwithin1.81e-9m; actioncodecunchanged. Phaseinventorycountsarenotbankexposure (still16/phase/64). ThisdoesnotproveidenticalfullRGB/stateoruniquecausalreason. CPUreference-typesubstitutionlikewiseprovesall220LIFT/HOLDfirstintervals emptyifmeasurementismistakenforbothinternalreferencesunderG40/G60; notnativefailures,realinternaltelemetrynotclaimed.

Boundedread-only4closedengineeringcheckpointfrozen-copyaudit finds25.17GBunsharedallocatedcandidates,**0actuallyfreed**. FullfileSHA/readerchecksrequiredbeforeanyrebinding;originalbase/R4/formal/Adamprotected. CurrentHopperavailable27.42GBsnapshot. Nextlegalpreparationisboundedstorageverificationandconcreteformalsuccessorcontract;remaining250roleisnotautomaticallyrepurposed. See [engineering and control-state results](F5_BALANCE_ENGINEERING_RESULT_20261130.md). OriginalF5scientificnegativeandallGQphysicalscopeconstraintsremain.

## F5 final240 matched generations and30 real gradient diagnostics complete — 2026-11-30

**Local CLOSE learning is positive; retention and native promotion are negative.** All10current shared-profile conditions completed24START/COMPLETE each,240raw files SHA-verified. Fixed/extra250 CLOSE MAE Control5.975/2.682mm versus F5.815/.983mm (86.36/63.34percent reduction), bothF5closingdirections6/6. Yet rawG40jointlegal17/12 ->2/3 of24, nonjaw24/24 ->6/8 of24 and HOLD6/6 ->0/3 of6.100alsofails. Both paired prelocked decisions are negative; no automatic500/1K or native launch.

Hopper readonly **741075 F/Exit0**,30forward/backward calls,zerooptimizerapplies,unchangedparameter/frozenfingerprints/inputhashes. F5_250 samepresealedbanks382/527 nowaux/FMnormratio42.30/24.13,cosine-.212/-.222,versusinitial~.1. Actualformalcurve retains183/250clipped and third-update7709norm spike. Initialbalancing didnotpersist; no claimfixednewlambda curesbehavior. Allsource/rawnegative outcomes preserved.

Completed576CPUchannelcounterfactualreferences and30CPUscalargradientcounterfactuals,0newmodel/physics/updates. JawGovernor alonecannotrepairnonjawdefects. ControlEEF+F5jawcanbecome24/24referencelegal onlyunderexplicitinternal-referencehypotheses, notonepolicy/nativequalification; F5jawstill~2mmwiderthanTeacherinLIFT/HOLD. Nooutputfusiondeployed, noTeacherphaseoracle. Sameprevious-commandanchorcancelsinendpointloss; Actorhasnotreceivednewconsumed-commandconditioning.

Finaloffline458attempts/457confirmed (originalhistoricalmissing1kept), formalnew1000=fourseparate250courses,engineeringnew30/history26separate,aggregatecapnull. This diagnosticadds0native/physics/TRAIN/Recovery. SharedCoreunitExit0/MainPID0/inactive, ownGPUcomputereleased; Hoppernoliveself-ownedPBS. Otheruserjobsuntouched. ExistingGQbadpacketSTOP2/2result remains limitedscope; fullG60/Governor/selectedWBCreferencephysicalqualificationisnotclaimed. Longgoalnotachieved.

See [complete F5 decision](F5_DECISION.md), [computed paired source-hash summary](F5_FIXED24_AND_EXTRA_MATCHED_ACTUAL.json), [final250 gates](F5_MATCHED_STEP0250_DECISION_ACTUAL.json), [actual separate gradients](F5_POSTTRAIN_GRADIENT_ACTUAL.json), [terminal reconciliation](F5_POSTTRAIN_GRADIENT_TERMINAL_ACTUAL.json). Older sections below are historical snapshots, not current pending jobs or additive usage.

## Actual matched250: closure improves86.36percent; execution/retention still fails

Samecurrentprofile24actors/actualnoisetensors: Control250 CLOSE P10endpointMAE5.97518mm versus F5_2500.814841mm (86.36percentreduction), closingdirection5/6->6/6. DIAG06F5error1.479mm andDIAG11.424mm, with correctclosure. This is real offlineTRAINmechanism improvement, not grasp success. Original rawG40 jointlegal17/24->2/24, nonjaw24/24->6/24, jaw17/24->11/24, HOLD6/6->0/6. F5has18linearacceleration illegalwindows, one additionallylinearvelocity/angularacceleration. JawGovernor alone cannot repair this. No nativeadmission orautomatictrainingextension.

Trainingcurve audit shows combinedgrad norm max7709.16 atthirdformalupdate and183/250clipped, despite initialcalibrationratio.1035. Last25FMmean.036018vsControl.007980 whileprogressHuber drops3.33->.1899. Localprogresswaslearned with substantialretentioncost; actualaux/FMposttraining gradients are not inferred from loss magnitudes. A finite necessaryread-only H200 diagnostic **741075.hopper-m-02 was acceptedR**, up to30model forward/backwardcalls, **zerooptimizerapplies**, fixedinitialcalibrationbanks382/527 onControl250/F5_100/F5_250. No newscientifictraining orfailedlineagecontinuation; existingPBSowner/admission/Journal andactualtime/project/offlinecapschecked. Core completes remaining R4/extra24conditions concurrently.

Firstfourfixedpanels completed96calls; snapshotoffline284attempts/283complete, subsequentregisteredcallsinflight. Actual all250F5/Control FMrows,slotkeys,FMnoise,tau,dropout identitiesmatch; dataexposureconfound not supported by recordedinputs. Fullpairedextra/R4decision pending; currentnecessaryretentiongate already negative. See F5_FIRST_MATCHED250_FIXED24_ACTUAL.json and F5_POSTTRAIN_GRADIENT_PBS_ACCEPTED_ACTUAL.json.

## First actual F5 matched100 fixed24 is negative; full registered panel continues

Current shared-profile same24actor/noise comparison: Control100jointlegal14/24, F5_1000/24; CLOSE P10endpointMAE12.7519->17.8258mm (39.79percentworse), correctclosingdirection4/6->3/6. This is an offlineTRAINmechanism panel, **not24native failures**. Separate original nonjawchecks pass21/24Control vs3/24F5; jaw40check16/24vs2/24. F5has21linearacceleration,7linearvelocity,7angularacceleration and2angularvelocity illegalwindows; simplegripperGovernor cannot remove those nonjaw defects. This crosses preregistered necessary gates negatively without relying on oldcachedbaseline or tinycoldvariance.

Keep the independent250andextra24/R4panels running to completion under their fixedscope; no newoptimizer/native/data launched. Noformal500ornewlosscoefficientselection. Actual completed48panelcalls gives snapshotoffline236attempts/235complete; later in-flightSTARTs are reconciled separately. See F5_FIRST_MATCHED100_FIXED24_NEGATIVE_ACTUAL.json and fullrawmetricreceipts. No usableF5candidate/nativeadmission is claimed.

## Current shared-profile Control100 first24 complete; F5pending

The running matched panel actually completed its first24Control100 generations, allactualSTART/COMPLETE, same locked actors/noise and original rawG40 gates. Jointlegal14/24, CLOSE endpointMAE12.7518786mm; same-step relative25percent gate is9.5639089mm by the preregistered formula, originalControl250absolute4.467296mm promotion benchmark unchanged. This is the100-stepControl, not the250-step17/24result and not F5 improvement. Offline snapshot212attempts/211complete; no newoptimizer orphysics. F5fixed100 is next/actuallystarted loading under the same owner.

## SharedGPU current-profile matched240 panel actually accepted

R4originalprovider/loader restored and completed one knownDIAG06 generation under own24GiBcgroup/.60pool. ActualRSSpeak10.886GB/GPUpeak9.733GB, oldR4normalized/physical output bitwiseequal (TCP/jaw/SO3difference0). This is memory/one-point restore evidence, not newtasksuccess. Total4knownresource/cold probes complete, offline188attempts/187confirmed, optimizer/physics0.

Existing Journal accepted **wm02-V92-F5-SHARED-MATCHED-EVAL-01.service**, finite10x24max240calls, max2h/ownMemoryMax24GiB, nooptimizer/physics. All63endpoint files are verified. A versioned common compute profile uses.60pool, nonpreallocate, measured-memory-based32GiBhostadmission, original headroom and model/physical gates unchanged; original36GiBprofile refusal and all cold numeric negatives retained. Newly generated currentControl100/250andR4fixed/extra baselines avoid declaring oldControlcache numerically identical; every packet/noisetensor pair remains matched. Current-source/registryhashes were checked and previousprobeowners actuallyterminal before dispatch; no second scheduler or otheruser interruption. The first launch precheck had a typo before anyJournal/service/model effect; corrected once before actual acceptance. NoF5score is claimed until actual panel receipts.

## Explicit GPU sharing; independently labeled common-resource evaluation prepared

User explicitly confirmed GPUsharing. A finite oldControl250DIAG06 probe under.60pool uses actualRSS7.48GB/GPUpeak14.01GB, showing co-residency fits with a24GiBowncgroupcap. Its historical jaw replay differs0.234mm beyond original0.05mm physical parity; negative retained. Two cold diagnostics under original.75and.60 also differ from old cache and from each other (jaw0.052–0.261mm); no numerical qualification PASS or sole pool cause is claimed. Three new known-input forward calls are confirmed, offline187attempts/186complete; optimizer/physics0.

To proceed scientifically without relabeling those negatives, a new **common shared resource profile** is registered before anyF5output. All oldControl100/250andR4 fixed/extra reference panels will be generated under the same current profile, not silently cached reuse. Ten24call conditions=240newpanelcalls within1800; old panels preserved, original action/physical gates and predeclared25percent progress criteria unchanged. Ordinary model/provider/infer math/codec/noise unchanged, .60pool/nonpreallocate/32GiBhostadmission/ownMemoryMax24GiB apply only to separately versioned compute resource admission. R4originalprovider one-known-input memory proof is actually running before panel admission; no newF5evaluation result or native grant is claimed yet.

The actual new paired scorer passed CPU checks against24oldControl outputs: anchored endpoint error exact, identity gain1 cannot satisfy25percent improvement, actual noise mismatch rejected and0.100001mm injected LIFT loss detected. A submit receipt had an incorrect hardcoded source label; original retained, exact actual7e780a2e/sourceSHA correction published; no relaunch or source mutation.

## F5 complete250 and three verified transfers; Core resource admission pending

Hopper740933 isF/Exit0, actual250START/COMPLETE,16000FMvisits/4000auxiliarytrajectoryvisits, full0/100/250sealed with frozenbytes unchanged. End-to-end median3.50636s, total1279.17s including init/compile/saves; actualPBS21m24s. Confirmed newformal cumulative1000 (four independent250courses), engineering30/history26, F5used250/500 and noautoextension. Three inference subsets (F5 100/250 and oldControl100) each verify all63members;11.69GBfrozen shared per subset, only1.83GBactive transferred. Independent paired results remain pending.

Core launch preflight found new UID1001IsaacLab tasks on bothGPUs, GPU0free25377MiB and MemAvailable37333176kB. Original25.76GBallocator-plus-headroom and36GiBhost admission refused before service/model creation. Otheruser tasks preserved; no GPUcall/physics/optimizer from this refusal. Existing service notfound/MainPID0, not a stuck/unknown evaluation. Continue CPU scoring and presealed paired100/250 preparation; no second owner or threshold change. RawG40 and same-stepControl comparisons remain fixed. See F5_FORMAL_TERMINAL_RECONCILED_ACTUAL.json and F5_CORE_EVAL_RESOURCE_PREFLIGHT_ACTUAL.json.

## F5 real qualification F/Exit0; formal250 accepted R — 2026-11-30

Qualification740908 is terminalF/Exit0. Actual10engineering applies:4independent Adam probes+2lambda0Control updates+Treatment2/reference1/cold1. Full cold parameters/Adam/EMA/loss/frozen fingerprints match, fixedlambda1 and ordinary/cached sampler parity pass. All250oldControl actual banks and slot keys match; reuse its250 instead of repeating it. Actual engineering cumulative30 (history26 separate), no aggregate count ceiling. Read-only diagnostics22complete; offline cumulative184attempts/183confirmed, original missingcompletion retained.

Existing PBS owner/admission/Journal now accepted **740933.hopper-m-02, actuallyR**, fresh officialSLA-base/newAdam/EMA formal0->250,lambda1,B64/micro64,original2Kschedule,checkpoints0/100/250,1h. Qualification checkpoint/failed weights are not parents. Before submission actual storage/free and checkpoint reserve, project membership/balance, noother live optimizer and original time/deadline were checked. **No new formal update or endpoint is counted until its actual ledger/seal.** Current confirmed formal750 remains three old250courses. GQ not required to finish before this offline course; native remains separately qualified. Core extra24actors/raw-provider tensors/real previous-command andTeacher endpoint labels match. Formal evaluation/relay are prepared, no new inference or physics from preparation.

## F5 four calibration batches and independent Adam probes complete

On actualH200 job740908, all4presealed TRAIN calibration banks completed fullFM64 plus four groupedCLOSE4 sampler gradients. Separate three-group gradients are finite/nonzero. Lambda1 is the only registered coefficient with an allowed median norm ratio:0.10348499, individual0.0993–0.1183. Other candidates.03/.1/.3 are below the allowed median0.1. Two rawFM/aux cosines are negative and two positive; all4actual independent Adam parameter changes have negative auxiliary projection. This is a local first-order direction check, not observed task success or loss decrease. Four real engineering probe applies are confirmed; the total active job count is still reconciled at terminal, never assumed to be its reserved10. Model diagnostics completed22calls (2parity+4FM+16aux-group backward), preserving the original incomplete historical call. Control replay and full cold qualification remain pending; formal250 is not yet admitted. See F5_GRADIENT_LAMBDA_ACTUAL.json. Scalar progress loss2.50–3.75 does not mean it dominates gradients: auxiliary norm is only about10% ofFM atlambda1.

## F5 real GPU initialization and10-step sampler parity pass

PBS740908 is actuallyR onHopper-18 and initialized the pinned official base. Ordinary and differentiable ten-step generation on the same4realobservations/noise match with0normalized/TCP/jaw differences and2.78e-17degreeSO3 difference;2sampler calls/8trajectory visits. Actual device-memory live14.04GB/initial peak27.68GB, reserved pool135.10GB: pool reservation is not live model usage. No new engineering apply or selectedlambda/cold qualification is claimed by this milestone. Four sealed TRAIN gradient batches run next. Formal250 remains gated on actual qualification; independent masked data/extra24 evaluation/transfer source preparation continues without new native starts. See F5_GPU_STARTED_ACTUAL.json and F5_SAMPLER_PARITY_ACTUAL.json.

## F5 accepted by PBS; engineering count ceilings removed — 2026-11-30 00:59 SGT

Actual qualification **740908.hopper-m-02** was acceptedQ and subsequently observedR onHopper-18. This is oneH200/12CPU/225GB/1h, finite10engineering updates maximum/0formal; no aggregate engineering count ceiling. Project-report login expired before capsule creation, was refreshed under existing user authorization, then all admission checks were repeated before one actual submission. No GPU sampler/gradient/optimizer success is claimed before its actual receipts. Existing F4/code/negative states are preserved. Core extra24realactor/scoring packets are now sealed from6episodes with original support40x18,20x6;0model/physics/updates. Formal250 source/preflight is prepared separately, never hotpatched into the running qualification and never dispatched before real qualification terminal.

Latest explicit user goal adopts PR530 fixedF5 `89e03b01fc761acbb27999cf3aa83a591a1c7909`, read in full and cherry-picked into this existing execution branch. Active engineering aggregate/A/B update caps are now null; old20new/26historical actuals and all original receipts remain. Each qualification still has a finite technical work order; time/GPU/project/offline/formal/physical caps remain. F4 stays negative/closed; its unused500 repair reserve now holds F5first250 plus conditional matchedControl250 only. No GQ completion dependency for isolated offline F5.

Hopper reconciled all9knownjobs terminal, no live self-owned optimizer. New Hopper/A reservation upper39343s, conservative combined GPU bound674653s before new qualification, both within original time budgets; original deadline unchanged. Core CPU data and three actual FM batch input comparisons pass: same64row bank, keys/noise/tau/dropout/augmentation/FM tensors, all16CLOSEslots eligible P10 in all2000banks. Four output-independent TRAIN calibration banks382/527/751/916 and24extra mechanism rows are sealed, disjoint from fixed24. HOLD extra rows retain10/20real support; no fabricated fullH40 labels. Grouped masked Huber values/gradients and units pass CPU. Actual GPU gradient/lambda/cold/Control-match qualification is next, not yet claimed passed or formally trained. See F5_DATA_CPU_ACTUAL.json, F5_INPUT_CPU_ACTUAL.json and AUTHORITY_ENGINEERING_UNCAPPED_ACTUAL.json.

## Native invalid-packet STOP passes both cards — 2026-11-30 00:36 SGT

The explicitly allocated full-entry successor completed **G40_STOP_LATCH-03 and G60_STOP_LATCH-03, both PASS for invalid-packet STOP only**. Each completed5703startup+500unloaded-motion ticks. On actual call6204 the driver consumed the registered43mm invalid packet and raised INVALID_GRIPPER_PACKET: **0 further integrations, 0 changed q/v/ctrl fields and 0 new planner accept/install events**. Original inner tokens, outer observations and driver journals agree on6203actualticks per card. Actual post-initialization SIGINT handler and loaded libraries were observed. All owned processes exit0, case/parent leases CLOSED; service04 terminal success/MainPID0.

This panel used2starts/12406ticks within12408. Including both earlier technical interruptions, GQ cumulative is **4starts/21112ticks**, two real driver-fault entries. Old2503+6203 negatives remain; neither unstartedG60 was silently reused. No Teacher/student reassignment, new model call, optimizer update or TRAIN data. Original G40 default/WBC/L1/physical bounds/F4 results remain unchanged. This does not qualify G60 speed, contact, arm/base coupling, other native fault classes, repeated native calls after STOP or Governor deployment.

An additional2510-case original-source CPU TTL audit passes. Normal legal complete-atom windows end before reference expiry; the receiver's expiry action is HOLD, not an integrator-STOP primitive. Deliberate whole-reference expiry remains separately untested. F4 stays CLOSED_NEGATIVE; no blind continuation or new multi-source work. See [native STOP result and limits](GQ/GQ_STOP_NATIVE04_RESULT_20261130.md) and [independent terminal review](GQ/GQ_STOP_NATIVE04_INDEPENDENT_TERMINAL_ACTUAL.json). First usable policy/A_GATE remain unachieved.

## Actual unloaded motion; fault clock gate technical rejection — 2026-11-30 00:20 SGT

The allocated successor G40 completed5703startup+500motion ticks, actual6203, final fingers22.919/23.020mm. Its intended invalid packet never reached the driver: original complete25tick EEF freshness validation rejected the proposed one-tick fault clock grant before ENTER. G60unstarted, all children exit0/leases CLOSED. GQ cumulative2technicalstarts/8706ticks,0driverfaultentries, no native STOP PASS or unsafe violation. Both negative panels are closed without retry.

Full real advance/freshness/once-ENTER CPU rehearsal now passes14cases, preserving original25tick EEF freshness/normal route and6204hard physical cap. This fixes the missing entry-path test; no TTL/safety relaxation. A concrete ending03two-card successor scope is proposed separately, not allocated. F4 stays closed, original G40 default unchanged, no new training/modelcalls. Source-reconstructed Governor and5078atom tracking evidence remain useful but not deployment qualification.

## STOP successor actually allocated/accepted; reference reconstruction audited — 2026-11-30 00:13 SGT

The technical successor grant arrived explicitly, newG40/G60 ending02cards,2starts/12408ticks max, prior2503ticks unchanged. Cold repaired entry passed CPU and wm02-V92-GQ-STOP-NATIVE-03 was accepted by the existing registry/launcher; physical outcome pending. No additional fault/capacity/Governor scope or new training allocation.

Source-causal replay across16archive cases/377498actualticks reproduces every finger motor control exactly (max error0N). All24diagnostic internal references inferred at query boundaries equal previous consumed command;192compiled Governor outputs are bitwise unchanged with these reconstructed inputs. This is strong offline source-replay evidence, not direct telemetry. Independent Teacher nominal tracking analysis covers5078confirmed50ms atoms, HOLD TCP RMS3.25–10.82mm; direct controller-selected reference missing5078/5078, so tracking/A_GATE qualification remains incomplete. Governor still cannot repair missing closure intent; no F5/multisource or blind continuation launched.

## Governor CPU mechanism checked; physical STOP remains unqualified — 2026-11-30 00:04 SGT

New Governor prototype and384 generated-reference evaluations completed with0new model calls/updates/physics. It preserves all raw output and non-jaw fields, uses causal command/internal-reference inputs and rejects invalid/infeasible goals. Under explicitly synthetic internal targets equal to previous command, full evaluator legal counts atG40 become original24/24, Control24/24, Treatment22/24, R424/24. This is compiled-reference legality, not original raw compliance, task success or runtime admission.

Governor cannot create missing closure: originalDIAG06 still opens+0.716mm vsTeacher closing14.918mm. CLOSE endpoint MAE original5.917→6.174mm underG40; R4stays1.755mm. Original maximum curve distortion12.461mm. Actual internal reference telemetry, physical STOP/capacity, preregistered distortion/task-progress and cold-provider admission remain unresolved. F5 remains a conditional design only, no new SFT/multisource/GPU launch.

Original STOP panel is closed:1technical request/2503actualticks, fault not reached, all processes exit0 and leases closed; G60unstarted. Technical input endpoint repair passed original-gate and20H40 CPU checks; a concrete successor2starts/12408ticks request is pending, not taken from old unused slots. See [complete CPU/STOP actual report](GQ/GQ_GOVERNOR_CPU_AND_STOP_TERMINAL_20261130.md). Long-term first-usable-policy goal is not achieved.

## Actual first STOP card technical terminal — 2026-11-29 23:58 SGT

User allocated the two GQ STOP cards; first actual G40 reached2503ticks then its first hold reference was rejected by the unchanged Python working-range gate. Literal.042/.044 exceeds canonical(.044-.002)/.044 by two ULP. Fault injection and task gripper motion were not reached. All owned processes exit0, leases CLOSED, outer/inner/driver counters agree2503. **1 new technical native start/2503ticks, no STOP PASS.** Per the fixed order G60 remains unstarted; no retry consumed its slot. Earlier parent-import bootstrap used0 starts/ticks and is preserved separately.

Corrected all normal hold/waveform expressions use original contract constants; CPU checks all20 H40s and first seams and reproduces the rejected literal. Independent read-only instrumentation additionally caught a partial-left-control write on right-finger fault; the isolated R2 common repair validates both fingers before accepting a packet or writing controls. Sixteen fault/recovery cases, exact normal path and full guard-chain CPU checks pass. WBC/L1/safety bounds and G40 default unchanged. Actual post-initialization fault STOP remains unqualified.

A concrete new technical successor scope (2starts/12408ticks, prior2503retained) is registered for explicit allocation; original failed card is not retried under leftover allowance. Latest review7257914304 read in full: F4 remains CLOSED_NEGATIVE, no500/newSFT/multisource; Governor CPU-only preparation is READY independently. Full capacity/Governor native and other faults have no new grant.

## GQ stop-latch CPU repair and contact setup feasibility — 2026-11-29 23:15 SGT

Fresh PBS reconciliation shows no active Hopper optimizer; prior Core paired evaluator is terminal Exit0. Core GPU0/1 idle apart from display, about52GiB available host RAM and457.7GB HDD free. No new job, model call, update or native world was launched. F4 stays closed at250 per arm after its failed preregistered extension gate.

The exact native ELF passes ROS init option3 (None verified using the build headers), preserving its explicitly registered returning SIGINT handler at that call. Separate negative-path stop-latch proposals passed16 fault/repaired-input tests each, three exact normal-source CPU comparisons and12 complete configured-library CPU-chain scenarios each. They are additional common repair proposals, not current defaults or a silently changed G40/G60 experiment. Original WBC/L1/PD/physical caps remain unchanged; native STOP still requires actual testing.

Archived successful Teacher first CLOSE occurs28–31seconds after5703-tick initialization. Those exact contact preparations do not fit a5-second/8203-total-tick card; no time compression or live state reset is substituted. Two unloaded STOP qualification cards are now proposed,2starts/12408ticks total, with static geometry and sealed20mm/s full-H40/first-seam preparation complete. New-role allocation=false; no Teacher/student reclassification. Existing-entry CPU dry-run, explicit scope/contract coverage and independent leases must precede dispatch. Original24 capacity panel remains unallocated.

See [GQ repair and first native scope](GQ/GQ_STOP_REPAIR_AND_FIRST_NATIVE_SCOPE.md) and its linked machine evidence. No additional training, RL or B unlock follows from this CPU progress.

## F4 paired250 closed at original40; GQ audit extended — 2026-11-29 22:43 SGT

Both formal jobs740410/740520 are F/Exit0 at250, full endpoints sealed. Matched banks/RNG match all250 updates; Control2.31177s/step, Treatment2.61485s/step. New cumulative formal750 is three separate250 courses, not one750 model; F4 actual500/1000, engineering20/A32. Both63-file inference transfers are verified.

The independent same24 original40 diagnostics are complete: **Control17/24, Treatment15/24, R420/24**, historical originalSLA25018/24. CLOSE0/6→1/6, but Treatment adds DIAG03/05 approach-acceleration and DIAG17 lift-seam failures where Control is legal. Its -2 legal gain fails the preregistered >=+2 requirement and non-regression requirements. HOLD remains6/6. **Stop this repair at250 per arm; no500 continuation and no native admission.** Fixed-offline cumulative162attempts/161confirmed; present pair48complete. All earlier failures stay. Student/R4 native0, Teacher6/6/141968ticks unchanged.

Attempt02 was systemd-oomd killed before any model call. A sequential mmap/H2D loader preserves all61 payloads and actor/inference math, with no system policy change; attempt03 completed both arms, Exit0. Live Core RAM62.07GiB/52.52GiB available, swap8GiB nearly full; this is not currently exhausted RAM. Exact prior pressure trigger remains unmeasured. See CORE_MEMORY_AND_F4_RECOVERY_ACTUAL.json.

Additive GQ a31c0c1 is implemented only in isolated CPU/archive work: original whole-driver ELF exact; fixed2–42mm working range independent of40/60, actual-speed250mm/s STOP and motor8N unchanged. Exact configured guard ELFs were CPU-loaded with a nonintegrating downstream stub. Packet SIGINT does not itself latch that chain when the test handler returns; actual native GUI/STOP still requires qualification. Six existing Teacher per-tick journals cover all141968ticks; peak measured finger speed64.392mm/s and per-pad summed normal contact6.9353N over full initialization+task archives are observations, not new thresholds.

Sealed-output G60 sensitivity: originalSLA21/24, Control20/24, Treatment19/24, R423/24. None is full24 and this does not alter the F4 fixed40 decision. GQ new starts/ticks/model calls/updates all0. G60 is not deployed/qualified. Physical numeric profile acceptance, full native STOP proof and actual new-role allocation are still required; no Teacher/student budget reclassification, G80, new SFT, RL or B unlock.

See [complete actual analysis](F4_PAIR_AND_GQ_ACTUAL_20261129.md), [fixed40 decision](F4_FIXED24_MATCHED_DECISION_ACTUAL.json), and [GQ current evidence](GQ/GQ_STATUS.md). WBC/L1/old safety and the existing owner/admission/Journal remain unchanged.

## Formal Control250 complete; matched Treatment running — 2026-11-29 20:55 SGT

**Control job740410.hopper-m-02 is F/Exit0** with250/250 START/COMPLETE updates,16000 repeated FM visits, official-base/newAdam ancestry and complete0/100/250 raw/EMA/Adam states. STEP0250 complete SHA1dee5c67ae7733517464279ba3e0e86cfd281fa49663b0bf0ae5a4cdeda46f48. Across249 post-first updates, actual end-to-end median2.31177s; data/model init, compile and checkpoint saves included in total914.99s (15m15s). PBS wall15m24s. This reproduces the performance gain over a real250-step formal run, approximately12.24x versus the old28.3011s step median; different H200 allocations remain a comparison limitation. It does not prove a task gain.

**Treatment job740520.hopper-m-02 has been accepted and is actually R on Hopper-30**, singleH200/12CPU/225GB,1h cap. At20:54:56 it was still initializing, with no completed optimizer ledger yet. It starts fresh from the same official SLA-base/newAdam/EMA and differs only by the registered0.1 physical command-delta term. No failed250 or qualification state is loaded. Prior Control terminal, fresh membership/balance/disk and original caps passed before submission. Existing PBS owner/admission/Journal reused; no second scheduler. Treatment receipt is F4_TREATMENT_FORMAL_PBS_ACCEPTED_ACTUAL.json.

Confirmed formal cumulative500 means **two separate250-step courses**, old original and new matchedControl; it is not a single500-step endpoint. Engineering cumulative20 (A remaining12/32). The F4 repair has spent250/1000 formal updates before Treatment; its pending250 is reserved, not already consumed. Student/R4 native0, Teacher6/6 and all earlier safety failures unchanged. Both new F4 endpoints still require the locked24 raw diagnostic before choosing native DEV; old original25018/24 versus R420/24 is not relabeled as the new Control result. Continue Treatment and move Control's sealed inference subset to independent Core evaluation; no blind500 extension.

## F4 real qualification complete — 2026-11-29 20:08 SGT

Job740362 is F/Exit0. Both arms completed exactly4 engineering START/COMPLETE invocations,8 total: two updates, next reference and restored next replay each. In the exec-restarted interpreter phase, parameters/Adam/EMA/loss/frozen fingerprints matched both reference witnesses. Ordinary/cached H40 physical parity passed before updates, all three active gradient groups finite/nonzero, frozen bytes unchanged. This is an engineering qualification, not a task result. New engineering cumulative20/32A, remaining12; formal still250. See F4_DELTA_QUALIFICATION_ACTUAL.json and F4_DELTA_QUAL_TERMINAL_ACTUAL.json.

The formal host pipeline now accepts the original two-batch/two-worker prefetch without changing model update/step/sampler functions. Real banks0/1/2 CPU inputs, all leaves and evidence hashes match the qualified direct path exactly; function-source hashes for the neural kernels are identical. The running qualification's immutable CODE_F4_DELTA_Q1 was never edited. Full formal0/100/250 writer/metrics and single-arm existing-PBS admission are prepared; they require the terminal qualification, fresh budget/site and source checks. No formal admission is claimed until a real Job ID exists. Each formal arm will initialize official base and new Adam/EMA; qualification states are not parents.

## Actual F4 qualification dispatch — 2026-11-29 19:55 SGT

First real GPU/sampler milestone: official-base initialization completed. Ordinary and differentiable cached10-step samplers were compared on the four same real auxiliary observations/noise. Normalized/TCP/jaw maximum differences are0, SO(3)2.78e-17degree; the preregistered physical parity gate passed. Two sampler calls/eight trajectory visits completed, not a task success. CONTROL has begun its first actual engineering invocation; update/cold qualification is still pending, so do not count the reserved8 as completed or dispatch formal training. See F4_DELTA_SAMPLER_PARITY_ACTUAL.json and F4_DELTA_GPU_STARTED_ACTUAL.json.

The existing PBS admission accepted **740362.hopper-m-02**, source08c30f3be585d4a64e9570d74d215d2a52d35465, and the latest scheduler check shows R. This is a singleH200/12CPU/225GB,1h, at most8 engineering applies/0 formal qualification: two fresh-base arms, sampler physical-parity check before updates, full2-update save/reference and cold next replay for each arm. Qualification states cannot parent formal training; no automatic formal successor. Original F_PERF8/8 is not reopened. See [actual PBS receipt](F4_DELTA_QUAL_PBS_ACCEPTED_ACTUAL.json).

Initial submission stopped at expired project-report authentication **before** any capsule/qsub. Existing user-authorized interactive login was refreshed, then actual owner/member/balance/space/caps rechecked and the still-absent capsule admitted once. No duplicate job or permission expansion. First observed R snapshot was still in model initialization, with no optimizer ledger or qualified endpoint. A-engineering before job12; maximum qualification8 reserved, not8 actual updates yet. New formal remains250. Sampler parity allowance2 calls is reserved within fixed-offline114 maximum, not preclaimed completed.

Real FM64+aux4 CPU payload, locked independent auxiliary noise, full40 supported selection and source SHA passed. Hopper's pinned field-extraction/import and sidecar member SHA preflight passed without a model call. All previous diagnostic processes are terminal. Continue other READY preparation while this immutable qualification runs; inspect its first sampler/update/seal/failure events and reconcile terminal before any formal admission.

## Latest mechanism evidence — 2026-11-29 19:38 SGT

Gradient PBS740303 is F/Exit0,20/20 read-only calls,0 optimizer, frozen bytes unchanged. In the fixed CLOSE batch padded25 contributes0.88% of FM loss/6.04% of effective-channel gradient norm; effective suffix contributes89.21%, and gripper channel accounts for41.49% of total loss. This does not support padding dominance as the first closure repair. Core's earlier managed-OOM remains2 starts/1 complete, no limits changed.

All1419 real previous-command contexts were recovered. Command/measured differences>2mm occur in220 LIFT/HOLD rows,0/60 CLOSE; CLOSE median0.04969mm. The previous command is not a current neural input, but this inventory does not establish it as the new CLOSE failure's cause. Eight precision calls also completed: two new cold processes repeat exactly for each precision, but highest fails both selected closure cases and does not rescue behavior. Preserve old base cold negatives and old250 DIAG08 rejection; new default's near-threshold DIAG08 pass does not replace it. Original provider and safety remain fixed.

See [actual mechanism report](F4_MECHANISM_ACTUAL_20261129.md). A single physical command-delta auxiliary is now [registered as the bounded matched F4 candidate](F4_PHYSICAL_DELTA_MATCHED_REGISTRATION.md), Control0/Treatment0.1, both fresh official SLA-base. CPU data/unit checks passed; actual sampler parity, combined gradients/cold recovery and formal training are not yet qualified. No formal500 or native request has been submitted. New totals remain250 formal/12 engineering;90 sampler calls plus21 completed FM gradient calls and1 uncompleted START, conservatively112 charged fixed-offline attempts/111 confirmed completions. All diagnostic processes are terminal. New typed resource receipt distinguishes the inherited+Hopper subtotal from a conservative bound covering both Core GPUs since the authority snapshot; no claim of measured GPU hours is made.

## Latest actual snapshot — 2026-11-29 19:05 SGT

**Performance engineering passed; policy science gate has not.** Formal250 job740019 is F/Exit0 with the complete raw/Adam/EMA endpoint and16000 FM visits. New performance job740235 is F/Exit0: micro64 full-step JIT/donation/prefetch median2.29917s per real compiled end-to-end update versus original formal28.3011s, an observed cross-job12.309x ratio. Micro32 is2.30019s, effectively tied over3 updates per arm. Eight actual engineering invocations completed, including the fresh-process next-update repeat; parameters/Adam/EMA/loss/frozen fingerprints matched exactly. Actual H200 update telemetry median100%GPU utilization;0.90 pool configured. Pool reservation is not live tensor use. Kernel traces/TensorCore occupancy remain unmeasured. Full report: [F_PERF_END_TO_END_ACTUAL_20261129.md](F_PERF_END_TO_END_ACTUAL_20261129.md).

The first performance job740191 failed before any optimizer update; its257s and negative are retained. R2 spent446s conservative actual time: combined703/3600s and8/8 performance updates. New engineering cumulative12 (F1 four plus performance eight), formal250, fixed offline82, Teacher6/141968ticks, student/R4 native0. No quota reset or extra engineering allocation.

The fixed24 matched original H40/G7 diagnostic improved14/24 at100 to18/24 at250; protected R4 is20/24. Approach and HOLD now6/6, lift5/6, but CLOSE1/6 versus R4's3/6. DIAG08 andDIAG11 remain new illegal CLOSE cases where same-input/same-actual-noise R4 is legal. Original40mm/s and full-H40 gate remain. Candidate250 is not native-admitted; no formal500 was submitted. The corrected physical jaw-delta rescore changes no original gate value or decision. All6 DEV Teacher tasks did succeed under the original executor; this is not student success. See [matched comparison](F3_FIXED24_100_250_R4_COMPARISON.json).

The actual inactive camera is right_wrist_0_rgb in this SLA-base input mapping. CPU-only structural removal preserves retained masks/positions in48/48 real row/dropout cases (1008→752 tokens); full model/gradient/action equivalence and GPU benefit remain NOT_RUN. Fused attention and changed Remat are not enabled. Scientific follow-up prioritizes closure/previous actual command mechanisms and one bounded registered repair, rather than automatic extra steps or more speculative performance spending. WBC/L1/safety, A_GATE/B_GPU lock and Vanda pause remain unchanged.

The sections below retain dated historical snapshots. Their earlier RUNNING/PENDING counts are not the current state and must not be added together.

Governing plan: PR #530, `3af4c69f74f1e907bc520fc32655918d72cfdd48`. All five files were read in full and merged into the existing execution branch/PR #531. The active Goal uses V9.2. The only new base is official `haofuly/SLA_base@5bbdf3012ab643554aa2eb83ddeae9ace3dce476`; R4 remains a protected comparison model. The original single PBS admission/Journal is reused.

## Live training entry

**Current formal PBS Job740019.hopper-m-02** was accepted and entered R on hopper-25 at16:30SGT,2026-11-29. It starts from pinned official SLA-base with fresh Adam/EMA, never from qualification weights. Segment0→250, B64/micro8, one H200/12CPU/225GB, hard wall3h; save0/100/250; no automatic successor. Real remaining membership/balance and228,247,207,936B free storage passed. At admission actual formal updates0; job acceptance is not a saved endpoint or scientific result. Binding/source: F2_FORMAL_PBS_ACCEPTED_ACTUAL.json, source commit449d048113f6294a4fd43f07337c0d051e6ac51e.

**F1 has actually passed.** Job739989.hopper-m-02 closed F/Exit0 at16:24:28SGT after13m56s PBS wall and14m51s CPU, peak host memory59,178,152KiB. Four real engineering optimizer invocations, three trainable groups finite/nonzero, full19,020,843,736B save, fresh-process cold restore and matching parameters/Adam/EMA/loss on the next update, frozen bytes unchanged and finite ordinary [1,40,32] H40 generation all passed. Full receipt: F1_R2_TERMINAL_ACTUAL.json. No native physics/task success is implied.

Original qualification Job739984.hopper-m-02 closed exit1 after1m39s wall,0 model FM forward/0 optimizer, because full official LoRA leaf names were not recognized. Its negative result remains. Revision used an immutable CODE_R2 tree and source22791a6cb036d8d025de8abe486ed5f826f8bd2f; no active code was changed. Qualification step0 took49.19s including compilation and step1 took26.03s. These are engineering timings, not steady formal throughput. Both1h reservations remain in the conservative upper ledger.

Qualification initializes the official SLA-base with a new Adam/EMA state, runs two real target-only updates, saves full trainable/frozen/Adam/EMA/cursor state, computes a next-update witness and execs a fresh process to restore and repeat the next update. The repeated witness is counted as another actual engineering optimizer invocation:4 total, not3. Then it checks ordinary H40 generation. Actual full-model gradients, finite state, frozen parameter identity and cold restore are gates, not inferred from CPU tests. No formal course auto-starts from the engineering endpoint. A later formal capsule starts again from official base, with fresh Adam.

After obtaining the real Job ID/owner/resource binding, work switched to Core evidence and the formal/evaluation handoff; the main process does not wait on a training loop. Low frequency PBS monitoring remains10–20minutes plus critical first-GPU/update/seal/failure events. Healthy or unknown jobs are never duplicated.

## F0 completed and reused

- Exactly the already fixed20 M_FREE blue-HOLD TRAIN episodes,1419 windows,55560 supported points and60 partial windows. No new teacher collection and no second inverse transport. The original8245-input journal is preserved, not scanned again wholesale.
- The1419 selected real input hashes, including RGB/state/actions/prompt/masks, were individually matched to the old journal **before** replacing only normalization-dependent tensors/tokens with the previously sealed20-episode TRAIN statistics. Both normal and state-token-dropped token streams are saved. Original body and single physical wrist slots are retained.
- All20 original actual Teacher results were checked: genuine grasp,>=20mm lift,>=1s hold **and>=80mm directional motion** under M_FREE with the original controller. These are historical feasibility results, not20 newly executed trials and not proof the new DEV scenes are feasible. `F0_HISTORICAL_TEACHER20.json` preserves each original result identity.
- The complete2K bank and five logical RNG-key streams are locked before any new candidate output. Every batch64 has16 examples from each of approach/descend, close, lift and hold;32 F1/32 F2;8 different episodes per phase/family cell. This is explicit event/episode sampling, not a uniform-window course. First1K is64000 **repeated visits**, not new independent data. The sparse60 CLOSE/40 HOLD windows receive substantial repeated exposure; actual accesses/gradients/results must decide later continuation.
- Fixed24 TRAIN mechanism windows span four phases,6 distinct episodes per phase. The six DEV entries use protected, non-TRAIN scene hashes (three per family), fresh reset/noise identities and identical R4 matching. Prior project evaluation exposure is explicitly possible; no claim of historically virgin layouts. TEST layout candidates are disjoint but their history/independence and physical qualification remain pending; A_GATE cannot use them without that audit.
- CPU checks exercised a real eight-example batch through upstream preprocessing, state dropout, mask/noise and real NNX state metadata restore. The initial graph-pickle approach failed on local initializer closures; cloudpickle was unavailable and not installed. The corrected path reconstructs the graph from pinned code/config and saves the complete array tree/metadata, including bfloat16 recovery. These failures were CPU only, with zero model/optimizer/physics effects.
- Hopper received the592,814,080-byte portable target/source package. All201 official SLA-base files were SHA256-verified at the training site,12,471,050,953B total, matching Core's pinned member list. No failed-lineage weights or optimizer states were used. This transfer is necessary training-site staging; public data preparation remains Core work.

## Fixed course and gates

`A_SLA_FAST`: B64/micro8, full Action Expert + target IO + VLM LoRA; frozen SigLIP and non-LoRA VLM. Standard FM-only over all32 channels, canonical invalid labels before noise, valid-time loss mask, original H40/P10 and clocks. State-token dropout0.25, EMA0.999, one global clip1 before AdamW(.9,.95,eps1e-8,wd1e-10). Peak Expert/IO1e-5, VLM LoRA2e-6,100 warmup and the **V9.2 fixed2K cosine**. The earlier V9.1 CPU-only1K schedule is historical and not this course's schedule. No spatial teacher/alignment, public replay or added auxiliary loss.

First formal tranche remains at most1K; save0/100/250/500/1000. Qualification and fresh-process restoration have passed. The bounded0→250 formal segment is actually running with3h reservation; screen actual250/500/1000 endpoints early. At most two six-case candidate DEV screens, paired R4 up to6; the earliest eligible candidate is evaluated without rerunning scientific failures. The canceled pi0.5 arm's1K is only an evidence-triggered SLA reserve, not automatically transferred/spent.

`A_FAST_USABLE` still needs>=5/6 actual complete outcomes,>=2/3 per family, zero forbidden-contact STOP across all attempts, no rejection on admitted successful cards, original grasp/lift20mm/hold1s/direction80mm, no takeover. Deliver the actual restored model/provider/native evidence only after this gate. This is finite task usability, not broad generalization or full PLACE.

Full WBC observability/mode matrices are no longer prerequisites to pure offline F1/F2. Exact original runtime/safety, actual training qualification and same-mode Teacher feasibility remain mandatory. The limited DEV uses only the qualified frozen original executor; no unqualified observer is installed. Missing direct selected-reference evidence is declared. The independent A_GATE still requires the complete actual selected/tracking qualification and its12+12 mobile test (>=10/12,>=3/4 each layout,80mm/20mm/1s,zero contact STOP). **Track B joint GPU qualification and formal training remain locked.**

## Parallel D0 evidence completed since the previous public snapshot

The previously failing outer-node identity was resolved using official pinned rclcpp28.1.22 headers in a **private task directory**. The original whole node object, disabled-hook node object and disabled complete controller binary now reproduce the frozen byte identity. No system header/library was downgraded. The observer candidate itself has not been deployed in native physics.

Real ROS nodes were tested in a private localhost namespace with synthetic MPC/clock messages, no MuJoCo or solver. Original/observed40 measured command messages match exactly, with40 direct selected-use→ROS-delivery joins. Held clock emitted no extra command, expired policy emitted none, stale odometry generated the actual HOLD request. Both nodes exited cleanly. This is ROS delivery/clock evidence, not actuator ACK, physical tracking or real-time qualification.

Three closed real D1 archives supplied81454 correctly mapped PD callback pairs. All17 retained callback channels match original PD algebra within sensor-recording quantization;46884 exact actual-physics-use comparisons cover all18 SDK motor channels and also pass.116240 physical step-token/post-state joins were exact. The original callback trace truncates the final3 actuator cells: these are kept missing at that callback, while the complete separate physical packet is joined only at a proven step/time/order boundary. Direct internal controller-selected targets remain missing in those old archives. Original unsafe/assisted-recovery denominators remain unchanged; no physics was added. Receipts remain in `../SLA_V91_TASK_MASTERY_FIRST/`.

## Authority and remaining work

Old actual10100 formal/26 engineering/46 student/17 Recovery stays unchanged. V9/V9.2 qualification cumulative actualengineering4; formal0 at formal job admission, native0, physics0. Historical2-update and4-update snapshots are not additive. R1 consumed0 engineering updates; its reserved hour is retained in the conservative resource upper bound. Real qualification model calls/updates will be counted from the worker and PBS terminal; they are not predeclared successes. H200 qualification reservations2h plus live formal3h remain inside the prior80h ceiling and320h inherited cap; conservative inherited reservation upper after formal admission590400s (164h), distinct from actual consumption; the historical159h is a reservation upper bound, not measured consumption. Deadline2026-12-05 12:41:52SGT remains. Fresh authority/site snapshots are adjacent. No additional RL or controller-only physical scope is implicitly allocated.

pi0.5 R2 download had already closed and verified all29 objects before the user's cancellation. Files, partial R1 dependencies and receipts are preserved. **No pi0.5 download, model qualification, forward, training or comparison successor remains.** Original WBC/L1/PD/leg policy and safety are unchanged; Vanda is paused.

Next: keep the existing healthy formal PBS owner, inspect key GPU/first-update/seal/failure events at low frequency, and prepare original-ABI provider and fixed offline/native screening on Corelab. No pi0.5 successor remains. In parallel complete the necessary native runtime/safety/DEV Teacher checks and independent layout audit. Do not wait for full controller factorial experiments, and do not start formal training merely because a job was accepted.

The formal checkpoint writer now reuses immutable, unchanged frozen arrays as actual same-filesystem hardlinks to STEP0000; each checkpoint still contains readable full-state members, original hashes and complete raw/EMA/Adam arrays. CPU save/restore/hash/inode verification passed (`CPU_SHARED_FROZEN_SAVE_ACTUAL.json`). This is storage/I/O reuse, not reduced model or optimizer state. No active qualification source was changed.

F3 input seam:24 real raw RGB256/state/instruction samples now reproduce sealed F0 deployment observations exactly (state maximum error0, token/masks/images/padding all equal). The initial harness compared post-Observation float RGB to pre-Observation uint8 and falsely rejected all images; R1 is preserved, the corrected harness compares through the identical pinned conversion, and no provider behavior changed. This is CPU input parity only, not a GPU provider or native pass. The sealed formal STEP0000 inference subset may now be relayed to Core for early deployment qualification without optimizer/EMA or a training-reader dependency; candidate250 evaluation remains later.

At16:41:32SGT formal job740019 remained R with14 real completed updates/896 FM visits, new engineering cumulative4. Post-first-update median26.856s across13 completed updates; this is a short formal timing sample, not final throughput. STEP0000 is completely sealed (manifest125fdd796e6e4eea3fef0b2ff9ac219632e9a08f675160f6d456b3106be9b06c). No new native attempt/tick. See F2_FIRST_ACTUAL_TRAIN_PROGRESS.json; cumulative snapshots must not be summed.

The four real actor-only packets (fixed DIAG indices0/6/12/18) are sealed without phase/object/teacher/future/label inputs. The initial inference subset is in an active coordinator binary relay:13,525,220,032B array bytes/61 model arrays plus inference manifest/tree, no Adam/EMA. Its source is immutable STEP0000 while training proceeds; a transfer intent is not completion, actual reader or inference qualification. Preserve/reconcile active transfer rather than repeat it. After all member SHA checks finish, qualify the real Core cold provider under the original GPU0 owner lock and actual resources, within fixed offline budget. This initial check is not a candidate native screen. Continue DEV Teacher role/lease/static qualification in parallel and retain original safety/scene/reset contracts.

## Actual17:23SGT milestone and F_PERF steering

- Formal job740019 remains healthy; **100 complete actual updates/6400 repeated FM visits** are sealed. STEP0100 full manifest05399b15cf4709d7b4243ceb036196e867e65d4ff9171ddc76513782beee73a6, raw+EMA/Adam/cursor complete, frozen bytes unchanged. No250 endpoint or student task success exists yet. The100 inference subset is being relayed now: only changed1.832GB parameters/metadata are sent; Core locally verifies/hardlinks11.693GB immutable frozen arrays from its complete initial transfer.
- The initial transfer finished:63 inference files/13.525GB, allSHA verified,848.97s. Real Core GPU loaded the raw reader in fresh processes and performed5 calls; its strict cold-repeat check **rejected** (normalized0.117; TCP translation0.0146mm, jaw0.0119mm). A fixed4-call follow-up found exact within-process repeat in both processes, but cross-process jaw can differ by0.9949 nominal fraction at some knots. Other physical pose differences remain small. Cause is unresolved; this is NOT approved as negligible floating-point variation, NOT a passed deployment repeat, and NOT a reason to stop the healthy training. Original masks/weights/noise were unchanged and every call is retained. New fixed offline cumulative10 including the H200 qualification generation. Initial4 actor packets had3 original full-G7 violations; no unsafe output is repaired or physically executed.
- The fixed24 real actor packets and separate privileged scoring context are now sealed before any candidate output. Original world/policy and accepted-reference frames were checked against real TCP; accepted!=direct selected remains declared. No phase/object/teacher/future values enter the provider.
- New DEV Teacher service02 is actually running under the original single-world lease/Journal. At17:21 two closed successes from3 actual starts, with one pending. First case24.87mm lift/1.15s hold/102.76mm direction; second25.11mm/1.094s/106.50mm. Closed48406ticks; successful outcomes are Teacher, not students. All are QUAL-only, zero new TRAIN admission. Original HOLD runtime is35703ticks/120queries; the earlier50703 preparation was an outer budget, not a supported HOLD duration. All future paired actors retain the same original35703/120. R1 service bootstrap rejected the new plan before creating any case/physics; its exact terminal0-request evidence is retained, lease closed, separate service02 used after repair. No safety or frozen control change.
- User added F_PERF via comment7253650992. Code preparation now includes full-step gradient scan/global clip/Adam/EMA JIT, per-slot batch preprocessing, bounded two-batch host prefetch and micro8/16/32/64 candidates. CPU real-row/dropout/cursor identities match; toy full32 FM/Adam/EMA updates match across micro sizes. CPU image preprocessing differs by at most1.788e-6 from fused-vs-unfused arithmetic, retained as a diagnostic requiring real full-model review, not a scientific/safety gate relaxation. Zero actual neural updates were run by CPU tests. No H200 speedup/qualification is claimed.
- F_PERF reserves at most8 engineering applies and1h only within remaining A28 engineering/A15h reservation at this snapshot, after current250 F/Exit0 and single owner free. Prepared design uses6 actual applies; fullgrad-only benchmarks are explicitly not training. Same-source/rows/RNG/loss/active/frozen/Adam/EMA/LR/clock/ABI remain fixed. The existing job has no kernel telemetry; bounded allocated-node SSH reads were terminated with exit-signal255, so real GPU-util/peakHBM/SM/Tensor metrics are **missing**, not inferred from PBS host memory. Do not modify credentials/access or inject changes into the healthy job; instrument the isolated next qualification inside its allocation. F_PERF3 only after actual250 scientific admission, qualified fast kernel and remaining resources. See F_PERF_REGISTRY.json.

## Actual endpoint100 and all six Teacher outcomes

The six locked DEV Teacher evaluations have now all completed successfully, with real loaded frozen controller identity verified per case, independent leases closed and service exit0. Total6 requests/141968ticks; lifts24.82–25.11mm, holds1.094–1.190s and all original80mm direction predicates pass. Teacher remaining14/20. No new TRAIN admission; student/R4 native remains0. These qualify the numerical DEV layouts only, not the learned model.

The sealed100 subset transferred in166.73s:1,831,909,079B actual wire files,11,693,345,728B frozen arrays locallySHA-verified and hardlinked. Fixed24 actual candidate100 forwards completed (fixed offline cumulative34, not34 new calls). Geometry16/24, G7 16/24 and both14/24 pass. Per-phase geometry/G7: approach4/6 and6/6; close2/6 and1/6; lift4/6 and3/6; hold6/6 and6/6. Candidate100 is NOT native-admitted. Full first-failure observed values/thresholds are in F3_STEP100_FAILURE_ATTRIBUTION.json. Original250 health/endpoint scope continues; no blind500 or performance-derived expansion.

R4 matched24 offline baseline is now running via its protected original provider/statistics. Its direct-key sampler receives2026111200+the sealedV92 logical ID so its **actual noise tensor** matches candidate100 exactly; IDs alone were not assumed equivalent. Candidate100 outputs and law remain unchanged. No new student/native attempts. F_PERF worker and existing-owner submission code are staged only; real H200 qualification waits current250 F/Exit0, remaining authority and grant. It cannot release a formal successor before the actual scientific gate.

R4 fixed24 baseline has actually completed:20/24 are jointly original geometry/G7 legal versus14/24 for SLA100. All24 actual noise tensorSHA match despite different predictor ID conventions; original R4 parameters/statistics/provider are unchanged. Candidate100 has6 new illegal cases where R4 is legal:2approach,2close,2lift. Candidate100 raw safety gate fails. Its8 G7 violations include6first-seam exceedances and2with legalfirst seam but illegalinternal/suffix;8geometry failures first attribute2linear-acceleration and6finger-velocity,3inP10/5suffix. This does not prove a causal input or loss defect by itself. No500 expansion is authorized merely by speed orloss. Fixed offline cumulative58 including all earlier actual calls; native student/R4 attempts0. The complete250 same-roster result remains the next scientific decision point.

## Formal250 actual terminal and independent F_PERF admission

Job740019 finished F/Exit0 after2h08m09s PBS wall; all250 optimizer START/COMPLETE invocations are present and steps0..249 contiguous,16000 repeated FM visits. Full250 manifest1225cca7e17505bffaa35af1ab8ccb8bb76be0a352d4f78936935118fdee8b9d is sealed with raw/EMA/Adam/cursor and frozen identity unchanged. Post-first-update median28.3011s across249 actual updates; this is training throughput, not task success. Formal500 has NOT been submitted. The250 changed inference arrays are in the same sealed/hash-verified transfer route to Core and fixed24 same-noise screening is next.

F_PERF job740191.hopper-m-02 was actually accepted Q only after the prior formal owner was F/0 and actual project/member/balance/disk/caps passed. SingleH200,12CPU225GB, hard1h,6actual engineering invocations maximum within original8suggestion/A32; new engineering actual before this job4, formal cumulative250. GPU qualification has not yet passed or produced acceleration evidence. Source10e1dc094d8950ad07cc12a3e558cb3116564393 is in separate immutable CODE_PERF; original formal CODE_FORMAL remains fixed. Project conservative reservation upper now594000s/165h (not measured consumption), A reservations6h of20h. No automatic formal successor and no performance endpoint becomes a formal parent; original250 science/resource gates govern later decisions. Actual scalar timings, HBM/util/MIG and optional operator trace will be collected inside the allocation, not inferred from hostRAM.
