> **Current revision 2026-11-29: V9.2 supersedes this file for new dispatch.** [GOAL](SLA_V92_SLA_BASE_FIRST_POLICY_GOAL_20261129.md) · [PLAN](SLA_V92_SLA_BASE_FIRST_POLICY_PLAN_20261129.md) · [REGISTRY](SLA_V92_SLA_BASE_FIRST_POLICY_REGISTRY_20261129.json) · [RUNBOOK](SLA_V92_SLA_BASE_FIRST_POLICY_RUNBOOK_20261129.md) · [CODEX_START](SLA_V92_SLA_BASE_FIRST_POLICY_CODEX_START_20261129.md). SLA-base only, first usable high-level policy prioritized, pi0.5 deferred, no wait for full diagnostic matrix before offline training. Historic original pinned commits remain unchanged; below is preserved historical content, not current execution authorization.

> **2026-11-29 revision notice — superseded for new dispatch.** Current plan: [GOAL](SLA_V91_TASK_MASTERY_FIRST_GOAL_20261129.md), [PLAN](SLA_V91_TASK_MASTERY_FIRST_PLAN_20261129.md), [REGISTRY](SLA_V91_TASK_MASTERY_FIRST_REGISTRY_20261129.json), [RUNBOOK](SLA_V91_TASK_MASTERY_FIRST_RUNBOOK_20261129.md), [CODEX_START](SLA_V91_TASK_MASTERY_FIRST_CODEX_START_20261129.md). Historical original remains pinned at `9df4a3a999890a02ae43fec7292b7f143c1500ef`. Track A mastery gate precedes new Track B GPU qualification/formal training; do not continue reading the historical instructions below as current authorization.

# V9 详细科学计划 — official SLA-base + corrected Go2 + multi-source alignment

## 0. 定位与固定来源
以 [GOAL](SLA_V9_BASE_MULTISOURCE_GOAL_20261129.md)、[REGISTRY](SLA_V9_BASE_MULTISOURCE_REGISTRY_20261129.json) 为边界。旧 FE 完成但保持失败；新训练不再从 MAIN/R4/FE 或 residual 权重加载。R4-200 原 provider manifest e825a48ed540b5d4d6c3623da24ac56d5aa3b51f2bf3aa488b313f21e044da5e 仅作对照，不改写。用原 SHA 留存历史。官方参考 commit db09d6141f58b113261aaba840a835df5883c2cc：
- [RoboTwin config](https://github.com/OpenHelix-Team/Spatial-Forcing/blob/db09d6141f58b113261aaba840a835df5883c2cc/SLA/src/openpi/external_config/train_robotwin.py)；[align loss](https://github.com/OpenHelix-Team/Spatial-Forcing/blob/db09d6141f58b113261aaba840a835df5883c2cc/SLA/src/openpi/models/pi0_align.py)；[train_align](https://github.com/OpenHelix-Team/Spatial-Forcing/blob/db09d6141f58b113261aaba840a835df5883c2cc/SLA/scripts/train_align.py)；[data loader](https://github.com/OpenHelix-Team/Spatial-Forcing/blob/db09d6141f58b113261aaba840a835df5883c2cc/SLA/src/openpi/training/data_loader.py)；[optimizer](https://github.com/OpenHelix-Team/Spatial-Forcing/blob/db09d6141f58b113261aaba840a835df5883c2cc/SLA/src/openpi/training/optimizer.py)；[freeze filter](https://github.com/OpenHelix-Team/Spatial-Forcing/blob/db09d6141f58b113261aaba840a835df5883c2cc/SLA/src/openpi/models/pi0_config.py)。
- 项目[全量物理标签](../../reports/SLA_HOPPER_ARX5_SOURCE_EXPANSION_V6/V7_FULL_PHYSICAL_LABEL_REPLAY_20261128.md)、[C1 CPU实读](../../reports/SLA_HOPPER_ARX5_SOURCE_EXPANSION_V6/V71_C1_COMBINED_REAL_READER_ACTUAL.json)、[控制上下文](../../reports/SLA_HOPPER_ARX5_SOURCE_EXPANSION_V6/V71_EARLY214_CAUSAL_CONTEXT_20261129.md)、[SOURCE608](../../reports/SLA_HOPPER_ARX5_SOURCE_EXPANSION_V6/V64_ADAPT_DISPATCH_ACTUAL_20261127.md)、[梯度诊断](../../reports/SLA_HOPPER_ARX5_SOURCE_EXPANSION_V6/V7_L0_GRADIENT_AND_RETENTION_ACTUAL_20261128.md)。
上游 model/teacher revision 与 SHA 尚待实际本地读取，不猜测。官方 30K/B256/8设备/EMA.999 与空间对齐0.5不等于本项目配方；我们冻结 SigLIP、分域 IO/horizon、掩码和分组LR是显式改动，不称原样复现。禁止未经许可上传原始私有数据、模型或视频。

## 1. 数据、训练-部署合同
1. 从冻结的 A93(93/7916)+R3(3/115)=96/8031（HF固定版 https://huggingface.co/datasets/leoyuer/go2-arx5-embodiment-a93-r3/tree/098afd49a39363d56be284a45b4500ed8882aacc）复用修订标签，315480支持点曾通过复演。新214来自两条同红色场景家族后缀，组成98/8245；CPU reader已实读7088唯一窗，GPU组装/真实训练仍0。优先全部98；未资格通过则三臂统一使用96。额外40旧恢复窗不自动混入。完成冷读取与全支持点复演，状态/真实上一宽度/接收参考/原tick/图像/prompt/mask绑定。
2. 既有 transport 的同系同钟公式 p_cmd=p_ref+p_raw-p_actual, R_cmd=R_ref R_actual^T R_raw；前像 p_pre=p_inst+p_actual-p_ref, R_pre=R_actual R_ref^T R_inst。位置没有额外旋转项，旋转顺序不能交换；直接读取已修订标签，禁止二次逆重锚、官方DeltaActions叠加、重新标时或把区间末边界作起点。保留实际2–42mm指令与实测44mm机械开度的独立定义、原 GripLogit codec、真实支持 mask。Accepted reference 不声称 controller-selected。
3. 各协议 pin label_kind (命令/未来记录状态等)、坐标、旋转、手别、夹爪、时间、相机、统计、源许可和身份。Go2 H40/20Hz,P10; RoboDojo现有封存 H50/30Hz(不是新探测25Hz); Ville H40/20Hz; LIBERO H10与原reader频率现场核实；SC-VLA H30/15Hz首轮不混入。每域 native graph 同一共享参数、兼容协议私有 IO；不能把记录状态冒充实际动作命令。无强制跨频重采样；新转换另设实验。
4. 按原始episode、场景家族、raw hash及转换谱系分TRAIN/DEV/TEST；相邻窗不跨划分，所有已保护条件排除训练。现有37 TRAIN只作诊断。源域预先登记独立评估及通用物理/固定评分单位。缺失视角、letterbox padding mask实际验证。保持图像、语言语义和视角顺序；仿真GT、Teacher阶段、未来状态不作为student输入。
5. 每个协议仅用TRAIN拟合q01/q99并保存旧/新范围审计。检查Recovery离散token饱和、旋转和jaw端点；新统计必须完整可逆、同一冻结版本供全部三臂，R4保留自己的统计。不同统计下源域归一化MAE不得直接互比，转共同评分统计或物理单位。目标旧 label replay与新stats roundtrip通过后方能正式。无有效数据新输入不可默认为0真值。

## 2. Batch & sampling
有效batch128：Go2 64(50%)、RoboDojo32(25%)、Ville16(12.5%)、LIBERO16(12.5%)。RoboDojo 499优先/307后备，Ville58优先/30后备；SC-VLA51有工程证据但本轮0。所有选择先统一封存，不能中途热替换。兼容任务→episode→window均衡；去重、记录独立episode/unique window与重复访问、时间支持及真正事件覆盖。Go2每步64 = 常规HOLD16+PLACE28、关键抓取8+关键释放8、Recovery早2+晚2。关键事件根据实际接续、闭合、抬升、入区、下放、打开/撤离时钟定义。早214未准入则原R3四个distinct槽可行时替代，否则事前登记可行重分配和实际差异；无伪造槽。不沿用旧48/46/2；本轮新bank独立。
官方 WeightedMixedDataset 概率 p_d∝N_d*w_d；固定配额优先，若使用官方随机混合必须 w_d∝p_d/N_d 并核验实际曝光。域均值按 p_d 加权一次，或128样本均值一次，不双重加权。每2000步128×2000=256000 FM访问；目标128000、Robo64000、Ville32000、LIBERO32000；三臂分别记账，不把重复访问算新示范。存全银行4K和随机流，按真实GPU消费写账。

## 3. 初始化与模型图
从官方base实际加载兼容张量，清单逐叶shape/dtype/hash，明确加载、新建、冻结和训练范围。兼容IO从base复制，不兼容新叶独立确定性初始化；不得从任何项目后训练导入。已有兼容官方LoRA保留，新LoRA rank16 alpha16 A小随机/B零（不同于官方双随机）；若官方加载结构不兼容先登记修订，不擅自丢权重。检查未改分支相同输入噪声step0输出，目标新IO允许因合法新协议变化但需正确加载、有限值、非零梯度，不能要求base复现R4。训练 VLM LoRA、共享 Expert、域IO、align projector/gates；冻结VLM非LoRA、SigLIP(本项目首轮选择)、OmniVGGT、WBC/L1；C0相同student参数空间，align系数0、无需教师计算，非活动projector不影响部署，检查共同初始化。每域共享参数实例/更新语义一致，不是各域独立复制Expert后分别训练。pi05状态token、0.25 state dropout，训练和推理各自合同明确。连续A2/S2不加入首轮。部署无教师，不修改原图像语义、H40/P10或G7。
单卡H200，microbatch8起、teacher chunk4起，真实显存/耗时资格后固定，可用已校验等价的梯度累积；不同horizon使用静态shape域图，所有微批梯度按实际样本数累积后单次AdamW，不逐域clip。确证可训练VLM路径和冻结图像编码器，不能将旧frozen-prefix缓存用于可训练LoRA而截断梯度。

## 4. Loss & optimizer
域 d 样本：epsilon~N(0,I), tau~Beta(1.5,1)*.999+.001, x_tau=tau*epsilon+(1-tau)*a, u=epsilon-a。保留32维FM，按各样本有效时间与32维归一；无有效未来时先将原label规范成固定padding再构造x_tau；保留有效位的原完整32维噪声，invalid time不计loss。测试更改unsupported原值不影响有效loss/gradient；明确invalid time token的attention政策、与采样的匹配，不把padding velocity强制为0。尾窗有效前缀保留；物理通道、padding、P10、suffix、阶段分项单独监控。
L=sum_d p_d*(FM_d + lambda*ALIGN_d), M0/M1 lambda=.5，C0 lambda=0。官方OmniVGGT最后层、VLA adaptive layers/config12、bilinear pooling、VGGT PE、VLM norm、ignore image padding、use_camera_params=False，冻结教师且mask真实视角/像素；复核几何增强配对，C0用相同sf_align预处理及随机量，避免关闭align顺带开启随机crop/rotate。教师缓存仅在相同图像预处理/权重/池化/增强和mask键可核实且获准时使用，不能缓存学生梯度；若改教师缺失视角处理或增强须在资格前登记，验证空视角不会影响无效token以外的目标语义或报告限制。梯度直接到VLM LoRA，不只训练投影。M0和C0共有FM随机流，独立seed流用于增强/dropout、FM noise/tau、teacher，实际hash配对。首轮不叠G7/width/P10 reweight/retention/A2/C2，否则无法分辨align。
AdamW b1=.9,b2=.95,eps=1e-8,wd=1e-10,global clip1.0；建议Expert/IO peak1e-5,VLM LoRA2e-6,align heads5e-5。200步线性warmup，固定4K cosine至各峰值10%；三臂同一曲线的首2K，不额外IO-only预热。EMA .999 + raw完整状态，冻结参数避免多副本；记录EMA初值滞后与实际raw/EMA。所有选择在DEV上锁定，TEST不选模型。microbatch、精度、LR可因真实工程不合格在正式前一次性更新合同，三臂一致、原试验保留；不得看到科学结果后改门。
工程资格 <=64真实更新提案：先CPU mock/shape/real-reader，后实际各域forward/backward/梯度合成与clip；至少两步有效联合更新、非零VLM/Expert/IO梯度、对齐路径梯度、冻结字节身份/Adam作用域、完整冷保存恢复及一次真实续训（计工程），核验实际噪声/采样游标、训练-部署原始输出与decoder ABI，错误注入mask与恢复；测显存、步时、保存、磁盘余量。工程端点不能作正式父。若无法在授权工程预算内合格，封存失败，不假称训练已开始。

## 5. 主实验与有限接力
M0 seed529900 align=.5, 2000；C0 同seed、同初始化、同样本、同tau/noise/dropout/augmentation, align=0，2000；M1 seed529901 独立复验align=.5，2000。M1不是C0第二seed。每臂重建Adam/EMA/cursor，不继承资格或失败状态。R4零更新基准。基本6000正式步；M0条件延至4000额外2000，共上限8000；不能自动延长 C0/M1 或开10K。实际使用新4K调度前2K，resume不重置LR、Adam、RNG、EMA或bank。端点0/100/250/500/1000/2000及条件4000；500/1000只看固定离线趋势，干净base不要求早期保持R4；非有限、梯度/数据/恢复/安全合同错误、预算不够则及时关闭，不用训练loss作为成功。2K完成后才按注册门原生评价；M0延长仅当可用预算、2K数据一致且500→1000→2000显示预登记关键指标有实际改善、无新的系统性越限趋势，或2K通过门但有明确任务瓶颈；先写依据和延长后评价名册，再提交。若2K出现持续全面退化或技术问题，关闭扩步；不把长训当修复。首次三臂为整体配方可行性与单seed align对照，不隔离base初始化、数据比例等全部因素，不宣称多源已证迁移。后续如需研究base vs R4，另登记相同新配方R4对照；如需来源效应，固定Go2/总源访问量进行原源vs扩展源配对。

## 6. 评价、选择、停止门
旧37格(诊断、非独立)、额外12 TRAIN状态×3实际独立噪声(选择前固定，历史未用)、源固定Robo24/Ville18及新LIBERO24独立窗(未准入则明确missing)。500/1000/2000/条件4000采用同一固定名册，源/目标同格真实噪声；不同horizon不要虚构同shape噪声。raw vs EMA 两者诊断若额度不足按登记规则：主要37和source使用预注册默认raw；EMA用同一预登记小子集并单列，不从TEST选raw/EMA。对每个候选的原生准入至少完整raw/指定部署版本的所有登记面板。离线调用预算1800（历史已发生不重计；额外EMA与确定性复验占同一新额度；超预算优先保全主要端点与候选完整准入，不以缺测作通过）。固定37门：R4合法32无新增raw非法，关键抓持和Recovery OPEN full-H40 <=40mm/s；Query84向上>=95% R4，四Teacher LIFT>=90%，Teacher30总体XYZ<=105%、jaw<=105%、SO3<=110%，各phase XYZ<=110% R4。这些为新提案，绝非旧门被事后修改；若原合同更严保留更严，登记全部精确阈值。其余5个R4原非法只能用于机制诊断，实际部署仍需原安全门；不等同接受非法动作。额外12×3无新增非法R4合法条件、全部有限，预先固定绝对/参考阈值；来源>10%共同评分退化警告须关闭或登记明确缺测、不得称保持通过。任何必要项缺失不准原生；不得将裁剪/重定时后的合法性称raw通过。
DEV 每候选8：PLACE4(2布局×2噪声)、HOLD2、预登记安全恢复起点2(学生独立执行，reset/历史命令一致，无teacher接管)。先补齐同条件R4的8，原生评价采用原评分、期限、2ms/50ms、完整H40检查、STOP后0积分。预登记全部条件/种子/初态与资格，失败完整保留；不通过离线的候选不消耗原生名额。选择优先无新增配对接触STOP且不降低R4的HOLD成功数/PLACE抓持数，完整PLACE数优先，再按入区/抬升/安全裕度与源域保持，最后优先计算成本较低者，tie按预定 M0,C0,M1,M0_EXT顺序。若无候选满足保留/安全门，诚实结算，不解锁TEST。必要teacher资格≤20只用于评价环境物理可行性，不能计student成功或TRAIN新增纠正。
最终锁定一个候选及raw/EMA、全部统计/decoder/模型hash后，10个从未参与选择的新布局×4实际独立噪声，每候选与R4各40，配对同任务物理初态/种子，R4原stats、原预处理。报告总尝试、valid/technical分开、累计阶段、条件阶段率、STOP/拒绝/超时；布局簇bootstrap/paired差异与区间，10布局仍小，不能作40独立布局推断。DEV24+R4 8+TEST80=112；条件延长+8=120；技术重试预留8、最多128新native尝试，不能为科学失败重跑。独立TEST全部锁定，不在中途替换候选或用作训练；硬STOP后0后续积分、安装和许可；不得借teacher/GT、降低安全门或修改WBC获得成功。首次独立完整成功只作里程碑；目标/负结果/阻塞均需完整关闭。

## 7. 依据证据选择后继，不盲目续训
- 训练学不动：优先排查加载、mask、实际梯度、stats与状态信息；若工程错误修复按新版本匹配，非科学结果不伪造。
- 共享训练源提升而Go2降：多批按域/阶段/参数分区梯度Gram、真实Adam方向，固定目标曝光改变源组成或共享LR单因素。旧STEP251只是一个批次，不能概括全量。
- P10不足：B2 前10权重2，剩余1，按真实有效权重归一，完整窗25%→40%；独立control、H40硬门不变。Padding先分解梯度，不直接移除。
- 安全接缝：B4候选从真实采样的物理宽度/速度计算，训练裕量38、执行40mm/s，width scale2mm，建议无量纲aux=.1起；辅助8抓取2/释放2/Recovery2/HOLD2(真实full H40、无法满足时登记)。对照同样预算/数据/噪声；10步可微scan须同正式采样等价，不把FM速度当物理动作。记录首缝、P10内部、suffix分别。
- A2/S2：六维accepted-reference–actual残差(episode固定mount, m/rad)、上一真实消费宽度、连续状态；同结构neutral vs real，验证FM/部署/aux三路，不用未来/GT，不将accepted误称内部selected。
- C1/C2：真实早期后缀与普通teacher配对，按接管时间分层，报告独立episode与真实访问；只有新合格student可执行迭代DAgger，先登记真实学生状态和安全handoff、原teacher后缀，成功数据准入，至少保留原2次Recovery给后续合格Student，新增采集额度另请。不得使用DEV/TEST训练；未确认实际selected不作直接真值。
- 多源扩展：SC-VLA51 native H30已单独工程验证但五域联合未验证；可在固定总源预算、固定目标曝光中与已合格源比较；不一次叠加多项。
- 如果视觉理解不足：单独比较SigLIP受控解冻、官方空间对齐方案/消融或场景扩展；当前首轮已冻结SigLIP。
后继均需事前独立注册样本、随机种子、对照、精确预算和成功/停止门。P12只提出/准备，未获新更新额度不能执行额外正式训练。保持所有负结果与原失败权重身份。

## 8. 算力/截止
当前旧正式/工程配额用尽，建议新预算详见REGISTRY；不是已有授予。80 H200卡小时取实际剩余额度与硬截止的更小者，预留16h，正式训练目标6000/8000若以64h可用估算完整更新平均需<=38.4/28.8秒；工程/编译/保存/对齐和诊断消耗均计实耗，不能使用旧FE5秒推算。根据真实资格和费率按分段预计墙钟、检查剩余存储，保留终止/保存余量，不能通过重提作业绕过上限。Hopper仅训练及必要资格，Corelab数据/CPU/合法推理/原生；Vanda暂停，单owner。旧权重精确退役另行审核，不删除唯一祖先、原始资产、数据或必要机制端点。跨站保存内容身份和实际占用，禁止靠checkpoint数量宣称进步。
