# V9.10 · 从采集可行推进到可判定的科学结果

日期：2026-12-01，Asia/Singapore。基准证据 SHA：`1b856016c6a65db96370ed4a2d165e4ad441eac2`。现役执行 PR：#531。

[GOAL](SLA_V910_COLLECTION_TO_SCIENCE_GOAL_20261201.md) · [REGISTRY](SLA_V910_COLLECTION_TO_SCIENCE_REGISTRY_20261201.json) · [RUNBOOK](SLA_V910_COLLECTION_TO_SCIENCE_RUNBOOK_20261201.md) · [CODEX_START](SLA_V910_COLLECTION_TO_SCIENCE_CODEX_START_20261201.md)

**发布范围：详细任务设计及当前用户工程授权的持久记录。新增远端启动、物理积分、模型前向、优化更新均为零。** 下文的数值目标是前瞻任务设计；“实际”仅用于有来源的既有结果。实现、冷绑定及资源资格尚待执行代理完成。

## 1. 为什么现在调整推进方式

最新结果已经证明交接链路能长时间取得真实纠正。采集卡随后继续 Teacher 完整任务尾部，发生非法接触，使所有纠正无法进入原 F9。应当先把“取得同状态纠正”与“完成完整抓持任务”设成各自可验证的实验终点，同时保留完整任务的风险调查。

| 已知结果 | 实际证据 | 允许的结论 |
|---|---|---|
| A2 CPU | 原 28/29，A2 29/29；原合法输出不变 | 固定真实边界的参考编译机制成立 |
| A2 F1 前缀 | 23 genuine、22 次 T1 返回；每段真实 ACK/RGB 已核对 | 该回合持续交接与纠正前缀真实存在 |
| A2 原生激活 | 0 次 | 没有原生加速度救回证据，不能将样本增加归因 A2 |
| 最后任务尾部 | Teacher→Teacher DESCEND，腕部触块，STOP 后 0 积分 | 该整回合安全资格失败；不是 Student/A2 碰撞因果证明 |
| 数据覆盖 | PREGRASP 23；gap≤40mm 1、40–80mm 14、>80mm 8 | 不能声称已经覆盖 CLOSE/LIFT/HOLD |
| F9 | old unsafe 23 段准入 0；两张 F2 与 F9 未启动 | 仍没有本轮新学习/自主成功结果 |

最后 Student 完整消费至碰撞相隔 10.248s。最后 0.5s 的实际 TCP、安装面、accepted 参考高度分别变化 −11.713、−11.641、−3.557mm，最后完整边界 TCP 比参考低 11.772mm。它们是同时窗观察，不能相除得到因果贡献比例；实际 selected MPC policy ID 仍未知。[E1]、[E2]

## 2. 授权和预算合同

### 2.1 当前授权

本轮用户明确要求“制定长程自主推进任务，授权不设上限的工程预算，详细计划推送到github”。它消除了本任务工程修复、资格与准备工作的累计项目额度限制。执行代理应继续完成已授权且有价值的工作，不因每一轮修复、一次冷恢复或有限工程窗口结束而重复请求同一授权。

工程授权覆盖：项目自有用户态代码与依赖、真实入口/生命周期/序列化/时钟 join、采集终态与数据索引、不可变缓存、CPU 机制分析、实际 GPU 工程资格、保存恢复、明确缺陷修复后的最小独立仿真资格。若工程资格需要作用于世界，必须有新身份、有限 spec 和原安全门；它不是正式成功率人口。

第一执行目标是实现并验证 [E3] 已登记的 collection-only 后继，再在实际门通过后继续原两张 F2 和已有批准的 F9。当前长期任务是新的任务指令来源；旧提案中的未批准状态不能被当作用户还没有给出本轮任务。运行端仍需产生真正的授权来源绑定、现场资源与执行回执，计划中的意图不能替代它们。

### 2.2 预算的具体处理

| 类别 | 本任务解释 |
|---|---|
| 累计工程尝试、工程更新、工程 CPU/GPU 工时 | 不设任务累计上限；按实际消耗记录，不逐次申请工程额度 |
| 单 job / 单 World | 有限 walltime、tick、请求数、lease 和关闭余量；无限工程总额不等于无限循环作业 |
| 首批采集窗口 | 沿用提案 Q 1000 GPU s、F2 各 1800 GPU s；它们是初始运行窗口，不是总工程授权上限。需变更时在冷边界按实测耗时登记有限新窗口，不能延长已冻结科学 horizon |
| 历史工程总 GPU 限额 | 新工程任务可单独以现有 Journal 的 `V910_ENGINEERING` 角色记账，不再由旧工程累计额度阻断；不得减去、覆盖或重置旧实际消耗，也不侵占保留的正式角色 |
| 正式 F9 | 已批准 J250+M250=500；原匹配设置、900 固定组件及相关评价范围保持 [E5]、[E6] |
| 原正式/固定全局账 | 2500/7500 正式、2364 START/2362 COMPLETE of 6600 为起点；未分配条件储备 1500 仍未分配 |
| 新方法/新确认性样本 | 必须独立、前瞻登记且有真实科学分配；工程授权不能洗成无限正式调参或无限评估重试 |
| 现场资源 | 实际集群配额、权限、可用 VRAM/RAM/存储、已有作业所有权继续约束。使用既有获准计算环境和通道 |
| 时间 | 4/12/24h 是进度检查点；原正式截止 2026-12-05 12:41:52 SGT 保持。工程预算授权本身不重写正式截止 |

若当前程序把所有角色一律锁在旧 5400/6000 GPU s 或旧工程次数中，应在新的冷版本把“工程累计预算”和“有限作业/科学合同/安全门”分开。保留旧源码与账，不能删除整个 validator 或用更大的万能常数绕过检查。所有费用/算力必须真实计入已有账本；不另造调度器和重复账本。

冻结范围：现役 WBC 权重、MPC cost/solver、腿部策略、PD/gain、driver、G40、原物理模型、2ms 安全与 STOP；保留 H40/P10、50ms 网格、原完整检查、40mm 角色切换。A2 是已登记的上层时间候选，不能写成原 L1 合同从未变化。不得以本任务启动底层补偿、WBC/RL 调参、实际硬件运动或解除旧隔离场景。

## 3. 长程任务图和优先次序

| 工作线 | 第一个要回答的问题 | 依赖 | 可交付证据 |
|---|---|---|---|
| A：终止与真实采集 | 在完整 Teacher P10+真实 post RGB 后结束，能否产生合格安全数据？ | 冷实现/资格、原控制与数据门 | 新 World 终态、逐 genuine join、原准入器结果 |
| B：匹配学习 | 同一数据下，开放运动残差是否比 jaw-only 更好？ | A 的三卡全准入 | J/M 0/100/250、完整留出/旧能力结果 |
| C：尾部机制 | 下探超差来自哪一段参考/执行/机身耦合？ | 现有真实归档即可启动 | 对齐证据、可区分假设、独立资格结果 |
| D：成本与复用 | 时间花在哪、每单位时间得到多少可准入数据？ | 现有日志与新运行计时 | 分段 wall/resident/busy、缓存收益和失败损耗 |
| E：完整任务 | 合格候选能否完成 F1/F2，再达到独立释放门？ | B 原离线门+真实 native 资格 | 原四卡、条件性 A_FAST/A_GATE 分母与终态 |

Core 同时只有一个真实 World mutation owner；C/D 的 CPU 工作可与主线并行，不能争抢同一 native 世界或增加控制关键路径等待。Hopper 训练在真实数据准入后才分配；等待数据时不占用 H200 驻留。每条线更新自己的就绪/阻塞原因，总任务不因某条线 STOP 而自动结束。

## 4. WP0：接续现场与最小工程准备

1. 只读确认当前 PR head、运行服务/PBS、实际 owner、World/模型 pid、租约和既有未知 START。GitHub 的关闭记录是历史证据，现场状态必须当前核对。
2. 健康在运行的作业继续原身份，不重复派发、热切换代码或改变途中 spec。UNKNOWN 先核对效果归属，不直接补跑。
3. 在冷工作区基于现役真实源码实现 collection-only；现有 `scripts/sla/v99_a2_native_execute.py` 已绑定用过的 A2 卡、目录与 grant，不能再次执行它来冒充新后继。
4. 沿用 `v97_d9_episode.py`、`v97_d9_native_entry.py`、`v97_d9_run.py` 的已有路径，作明确版本化 adapter/终止分支；不重新实现物理/evaluator/Teacher/WBC。
5. 新任务身份与本次用户授权引用由执行端冷绑定。记录实际解释器、依赖、代码/控制 hash、数据角色与有限窗口。不能用计划 JSON 代替通过的 binding。
6. A2 的 29 边界、T1 的 46 边界、历史负例在相关输入和代码 hash 不变时复用。仅重测受本次终止/入口变更影响的接缝。

**WP0 完成：**真实 cold entry 能到达新终止/数据索引代码，能拒绝不完整终态；新运行命令从实际代码与环境生成。当前发布不提供猜测的远端路径、服务名或尚不存在的 CLI。

## 5. WP1：采集专用终止的精确定义

### 5.1 唯一新因素

保持 Student composite、T1、A2、S/T 规则和全部保护，只在第一次原 sticky takeover 的必要消费与真实观察完成后结束采集，不继续 Teacher-only 任务尾部。不是达到第 10 个标签就任意提前停机，也不是按旧回合 tick17203 硬编码终止。

执行顺序：

1. 直接复用原角色状态机：原 gap≤40mm/UNKNOWN、Teacher 闭合/真实抓持、已完成 40 个 Student P10 或原拒绝条件触发 sticky。保留 `student_complete` 的实际消费计数，不另写一个不同的请求数策略。
2. 若上一真实消费者是 Student：执行原规则要求的一个 Teacher 完整 P10，核对 10×25 tick、连续 ACK 和原 guard。
3. 若上一真实消费者已经是 Teacher：只完成当前已有完整消费边界的观察，不新增 Teacher continuation。
4. 在精确暂停的同一 World 边界调用真实 capture，生成下一 RGB/状态/previous-reference/时钟身份。这个 terminal observation 不发起 Student 模型请求、不生成 Teacher 新动作、不推进物理。
5. `v99_genuine_only_selection.select` 需要 `q+1/INPUT_META.private.json`；原 `complete_boundary` 必须核对最后实际 P10。不能在 `consume` 后直接 break 而遗漏最后标签，也不能复制旧图或伪造 query action/ACK。
6. 原 STOP 优先于所有“采集完成”分支。取消引用并按原路径关闭，核对零非预期积分、模型/子进程/服务与 lease 清洁退出。

分别写 `collection_completed`、`data_admission_pass`、`task_success`、`autonomous_success`。采集完成可以伴随 `task_success=false`；辅助采集从不进入自主成功分母。原 `audit_native` 不以完整 task_success 为必要条件，但要求真实安全清洁终态与消费证明。[E7]、[E8]

### 5.2 必要验证

对实际改动做以下验证：Student→sticky、Teacher→sticky、拒绝后 sticky、RESET 就 sticky 且没有上一完整 P10、缺 post RGB、部分 P10/ACK 缺口、终止前 STOP、8/9 genuine、重复终止调用。RESET 无真实 Student 前态时安全关闭并数据失败，不制造 genuine 或 terminal join。检查捕获最后 post RGB 后没有额外模型/动作/积分；确认原 unsafe 卡仍被拒绝，Q 未准入时 F2 不启动，三卡未准入时训练在导入 GPU 前被拒绝。

这些是针对风险的工程验证，不扩大为重复全历史验收。CPU fixture 只证明分支行为；新鲜 World 的安全关闭只能由真实 native 资格证明。

## 6. WP2：首批真实采集与逐卡门

| 顺序 | 卡 ID | scene / reset / policy seed | 角色 |
|---|---|---|---|
| 1 | `V99_D9_F1_COLLECT_ONLY_QUAL_01` | F1-G03 / 1721046573 / 531987000 | TRAIN、独立新鲜资格 |
| 2 | `V97_D9_F2_FIT_01` | F2-G02 / 943530236 / 531981000 | 原未启动 TRAIN |
| 3 | `V97_D9_F2_HEAD_HELD_01` | F2-G01 / 2627487594 / 531982000 | 原未启动 correction-head held-out |

每卡固定最大 35,703 tick、40 Student 组合、120 组件。首批三卡最大 107,109 tick、120 组合、360 组件；仅第一张是新增资格身份，两个 F2 保留原用途并显式绑定新采集终止合同。旧 World 不恢复，旧 A2 的 23 段不转成新训练数据。[E3]、[E4]

逐卡必须满足：

- 真正 S→T→S→T，两个角色有非零完整消费；所有原接触/力/工作域/时钟/trace/关闭门通过。
- 按时间选最早最多 24 个有效 genuine；每卡选中 10–24。原至少 8 genuine 与选中总数同时满足时，本方案有效下限是 10；8/9 仍失败。
- 每个 TRAIN 卡至少 8 个公共可表示 mask 支持项；不把“角色数量足够”当成数组准入。
- 前一 Student 实际消费、同状态 Teacher、当前与下一真实 RGB、实际上一 jaw、完整 ACK/输入 hash 精确 join；不重叠、不补 suffix、不用 continuation 填数。
- 三卡分别核对旧 282 TRAIN/78 保护窗、新 G01 留出与跨卡真实重复。G01 是纠正头留出，base 曾见过该场景，不能称全系统未见场景。

顺序 Q→F2-G02→F2-G01。任一卡 STOP/技术/UNKNOWN/数据门失败，暂停本批余下原生卡，转 WP5/WP6 的对应支线。已经成功但条件未完整的卡原样封存，不能通过跨卡拼接伪造原每卡下限。

### 6.1 Q 失败之后如何继续

| 原因 | 自动下一步 | 不允许的替代 |
|---|---|---|
| capture/索引/依赖/冷绑定的明确工程缺陷 | 定位缺陷、最小修改、受影响回归；旧效果完整结算，新版本独立资格 | 重新运行已用 ID、改写旧失败 |
| 原提案拒绝使 genuine<10，但安全结束 | 分析具体拒绝和参考可行性；在真实冻结状态 CPU 回放定位；有证据才开发后继 | 延迟 40mm 接管、继续 Student 冒险、补 Teacher 延续 |
| 单卡数据合同在安全范围内系统性低产 | 前瞻设计独立“多个短安全回合聚合”协议，先锁定新人口/角色/分析；明确其不能直接进入原 F9 | 把新聚合协议伪装成旧三卡已通过 |
| 物理非法接触/STOP | 关闭该 World，隔离数据，转同时窗机制诊断；证据充分的修复在独立冷资格验证 | 原 World 恢复、同方法换 seed 直到成功 |
| 合法科学阴性 | 保留完整分母，回答该设计未解决的问题；准备下一独立科学方案 | 将阴性称工程错误而无限重训 |

独立工程资格后继无需再次申请工程次数；必须有实际缺陷/变更/预测观察，而非仅改名字。工程资格数据不自动替换首批三卡或进入 F9；确需新采集身份时，先保留旧失败与全部尝试分母，前瞻锁定新身份、数据角色和准入关系，不能看结果挑卡冒充原批次成功。新的聚合训练配方或新确认性人口不由工程预算自动获得正式分配。即使该主线需新科学决定，WP5/WP6 与已有准备继续，不让整个任务只停在“待批工程预算”。

## 7. WP3：原 F9-J/M 匹配实验

三个回合原 native/data/mask/genuine-only 全通过后才启动，不以 expected count、拟批准标志或旧 unsafe 前缀替代。

### 7.1 数据及训练

使用原 `v97_f9_dataset_contract.py` 和 `v97_f9_pair_train.py`。冻结已验证 Control/prefix 缓存及原 stats；2336 输入，真实上一消费 jaw 在两臂相同的预留槽。头部 2336→256→256→280，共 736,024 参数。J 禁六个运动输出，M 开放七通道；初始隐藏层、零末层、Adam、采样、mask 完全匹配。

原 batch64=48 旧 TRAIN+16 新 genuine，每个 TRAIN 回合各 8；seed539700/539701，原 LR/Huber/clip 不变。两臂各 2 次工程更新及冷恢复后，从 fresh 头/新 Adam 各正式 250，保存 0/100/250。正式总 500，不从工程参数续训。尽量使用现有已批准单 PBS 内顺序两臂的入口；真实资源回执优先于计划配置。[E5]、[E6]

### 7.2 运行时版本提前绑定

采集启用原获批 A2 候选；Teacher 标签仍是实际 Teacher P10。collection-only 只适用于辅助数据卡。训练前写出采集 adapter、标签时间/消费 mask、训练特征、候选部署 adapter 的版本表。

原 F9 自然四卡继续其固定完整任务合同，不默默继承采集终止或改成 A2 新自然条件。若已有自然 runtime 未启用 A2，则保持原设置；如研究 A2 自然收益，必须另立匹配 runtime 对照和分母。所有用于同一对比的 J/M/parent 使用相同解码与保护；明确域差异，不把采集运行时可执行当作自然部署可执行。

### 7.3 事前固定的判定

- 250 为既定候选，100 仅诊断，不能看结果换端点。
- G01 纠正留出有效 P10 位置 RMS，M250 相对 J250 至少改善 25%；零分母/不可评价按原失败处理。旋转、jaw、全部原支持点和表示外点单列。
- 原 F1 APPROACH/LIFT/HOLD 通过向量不新增失败；CLOSE 保留实际 P10 进展，不能以未消费 suffix 代替。
- F2 静态风险/四个 G02 anchor 与原完整 H40/G7/L1 等按原判据；静态几何不是动态安全证明。
- 全部满足才晋级；不自动追加更新、调阈值、改 mask 或搜索最好的种子。[E5]

此对比支持“相同纠正数据下开放运动残差”的离线结果，**不单独识别新增数据本身的因果收益**。若没有原无新数据匹配臂，不写成 DAgger 数据使成功率提高。

## 8. WP4：完整自主任务和进一步释放

原自然四卡固定 M250，顺序 F1-G02→F2-G02→F2-G01→F1-G03 新 seed；每卡原 35,703 tick/120 组合，原 spec 的全部身份和 scoring 保留。没有 Teacher 接管、没有采集提前结束，必须按原抓持/抬升/保持/移动条件执行完整任务。

四卡全部 safe/clean，至少 3 成功，且两个 F2 均成功，才进入下一层。任一非法接触/hard STOP/UNKNOWN/技术失败暂停余卡，转机制分析。该四卡只有 M 的 TRAIN 诊断，不能声称 J/M 闭环因果优势或泛化显著性。[E5]

条件性后续沿用已有授权/角色和原门：

1. A_FAST：独立 DEV6，≥5/6 且两族各≥2/3，零非法接触 STOP；保留原匹配 R4 参考、部署模型/统计/codec/噪声/完整评分身份。
2. A_GATE：原 3 新布局×4 噪声，候选/R4 各 12；候选≥10/12、每布局≥3/4、零非法接触，方向位移≥80mm、抬升≥20mm、保持≥1s，另需原真实 selected-reference/控制跟踪资格。
3. 仅 A_GATE 通过后，才按原已授权角色考虑 PLACE→PEG→多任务/多源；原 B、critic、G00 隔离不挪用。
4. RECAP 只有原自然类别/动作信用/whole-scene held-out 门通过才推进；辅助 Teacher 回合不能填自主成功/失败类别，不为了凑负例触发碰撞。[E9]

若正式剩余配额、截止或未授权科学角色阻止后续，发布精确缺项及已得结论；工程任务继续有信息的工作，不伪造释放。不能保证在首个 24h 或既有截止前完成所有层次。

## 9. WP5：Teacher 尾部和执行跟踪机制，主线并行

### 9.1 首先做无需新积分的同时钟分析

复用 A2 末段和至少一个既有安全 Teacher/辅助成功回合；分别标出历史开发/回归身份。按相同 ACK/native tick 对齐 accepted EEF、实际 TCP、安装面 pose、arm q、jaw、Teacher phase、参考有效期及可见 MPC 候选，不把不同窗口拼成因果分解。

区分三种解释：上层参考/Teacher 几何已经使腕部风险增加；参考合法但实际跟踪/安装面运动侵蚀间隙；观察/消费 policy 时钟不一致使离线归因错误。每个解释列出支持和反证、缺失测量和能区分它们的最小下一观察。

### 9.2 补 selected policy 身份，保持控制行为

优先复用已有导出/observer 接口。若仍无法得知真正被控制器使用的 policy，应在独立诊断版本中捕获实际选择时刻/ID/参考来源；不能把“过去32个候选之一兼容”写成真实选中。

观察器可能改变锁与时序，不默认零侵入。只作诊断身份观测时，先检查同输入控制输出一致和时间开销，再在独立有限无接触资格中核对实际接口；未经该资格不混入主线控制版本。此项不阻塞纯离线准备/三卡采集，但原 A_GATE 所需直接身份门不能靠计划通过。

### 9.3 有证据才修复

项目自有上层 Teacher 几何、参考生命周期或时钟接口出现明确错误，可在独立工程版本修复，写出预期差异并验证原门。保持现役 WBC/腿策略/MPC/gain 不变；不凭同期下降直接加高度 bias 或启动底层优化。

新 Teacher/observer 因素不静默混入首轮 collection-only/F9。若必须改变主线因素，先封存当前科学阴性，再独立版本、重新登记数据与对照。对接触已知风险，不为“验证一次”复跑完整危险尾部；使用现有归档定位，只有修复和最小静态/无接触资格支持后才做有限真实验证。

## 10. WP6：让每一份采集开销产生更多信息

### 10.1 必须实测的成本

分别记录模型加载、Student 三组件前向、Teacher 生成、渲染/读图、native 积分、等待/IPC、初始化/复位、索引/关闭的墙钟耗时；同时记录 GPU resident、可获得的 busy/利用率以及资源来源。并发/嵌套时间不得简单相加。busy 未观测就写 UNKNOWN，不以 resident 替代。

核心指标：admitted genuine / wall-hour、admitted genuine / GPU-resident-hour、安全准入 episode / starts。另报 raw、可表示支持、selected、最终 admitted、排除原因、阶段/gap 覆盖、unique episode/scene、人工介入次数。

原 A2 单卡为 356.463805 GPU 秒/23 raw genuine≈15.50 resident 秒/raw 段，但 admitted=0；不应把这个成本解释成稳定吞吐或货币成本。旧轨迹 tick17203 到22077 的差为 4874 tick=9.748s 模拟时间，是回看差值，不能直接承诺同等 GPU 或墙钟提速。[E1]、[E2]

### 10.2 直接可做的加速工程

- 复用已有 frozen Control/prefix 缓存、原输入/噪声/权重 hash；只算新增合格状态，不重新推理整个旧库。
- 训练小头直接使用已封存特征，避免在 head 迭代中反复加载大 VLA；现有 F9 已按此设计，完善缺失实现即可，不将既有设计再算新成果。
- CPU 回放/几何/索引可按互不变的输入并行；有状态 World、共享 owner 和模型一次性调用账不可并发乱序。
- 每个真正新版本只做受影响资格；已验证 immutable 内容只在传输/版本边界核验。不要每轮重复全部历史检查。
- 根据计时决定是否保留模型驻留、缩短等待、优化渲染或批量离线计算。只把 CPU 任务分走不会自动减少真实 rollout 所需 Student 推理。

### 10.3 独立离线专家候选试验

在原 TRAIN 归档中前瞻锁定最多 64 个真实 Student anchor，按 episode/phase/gap/失败前驱/新颖性分层并去重；先固定排序与选择规则，再生成候选。排除保护78、G01纠正留出、critic-heldout、G00隔离；旧 unsafe A2 只入独立诊断桶。

用真实因果观测、已消费参考与 Teacher 所需历史生成候选；无法恢复的隐藏状态明确标为估计/不可恢复，不用未来轨迹补齐。通过原 H40/完整门/静态几何只意味着候选检查通过，不能证明物理执行。

数据类别必须分开：`EXECUTED_SAFE_GENUINE`、`OFFLINE_TEACHER_CANDIDATE`、`UNSAFE_EPISODE_DIAGNOSTIC`、`INVALID_OR_UNKNOWN`。离线候选、模拟补图和未消费 H40 不进入原 F9 executed 标签合同，不能补 RECAP transition。

试验输出每候选 CPU 耗时、有效率、拒绝/恢复缺口、阶段覆盖及相对真实标签的可用比较。只有确有支持才设计新的候选标签学习对照；该新正式对照不是当前 F9 的自动续训。无可信候选即得到明确负结果，停止扩样。

## 11. 长程状态机：持续推进且不盲重试

使用既有执行器/Journal 存储每 WP 的 `READY/RUNNING/PASS/SCIENTIFIC_NEGATIVE/BLOCKED_DEPENDENCY/UNKNOWN/STOPPED_UNSAFE`，每次边界从实际回执计算下一动作。文件本身不是已经实现的新状态机。

| 当前事件 | 影响范围 | 自动下一动作 |
|---|---|---|
| 健康作业运行 | 当前作业 | 观察并完成原终点；并行不争资源的准备 |
| 确认无副作用的前置失败 | 当前入口 | 修复并重新冷验证，保留零效果失败 |
| 已发生效果的技术失败 | 当前 run 与依赖 | 完整结算；修复、不同新身份工程资格；不重放 UNKNOWN |
| STOP/unsafe | 当前 World 永久终结，依赖原生分支暂停 | 离线定位/对照设计/缓存与成本线继续 |
| 数据不足 | 当前训练入口关闭 | 明确支持缺口，执行已登记诊断，必要时形成独立新数据方案 |
| 合法科学阴性 | 当前假设/版本 | 报告全分母，转预定可区分解释，不改种子选赢家 |
| 同一失败指纹再次出现且无新证据 | 相关原生重试停止 | 转具体测量/代码诊断，不靠无限预算循环启动 |
| 某个工作包阻塞 | 该包及依赖 | 从其余 READY 包选择；不是整个 Goal automatically blocked |
| 全部有价值工作均缺外部条件 | 整体 | 输出具体条件、已得结论/消耗/关闭证据，诚实 blocked |

常规工程失败不触发重新申请预算。涉及新的科学分配时，先把可审阅的完整方案、已知证据和现有授权映射完成；仍然继续其他已授权工作，不以一个待决事项使所有任务空转。

## 12. 统计与结论约束

独立统计单位是 episode 或预注册 scene cluster。23 个相邻 P10 不是 23 个独立回合；1383 个相邻时间 anchor 也不能扩成独立试验。每个阶段报告 attempted、technically valid、safe、admitted 的各自分母，所有 STOP 与合法任务失败保留。

匹配对比按实际配对输入/场景报告差值；原 F9 一种训练 seed 和单纠正留出回合只支持 pilot。完整任务给 episode 成功/不安全率和适当区间，同时说明小样本、场景相关性、已见 base 场景和选择过程。不能以 4 卡 ≥3 成功推出显著泛化，也不能以单一成功末次运行覆盖此前失败。

A2 若仍零触发，结论保持“CPU 机制通过、该 native 条件未触发”；若真正触发，分开记录候选通过、实际 P10、跟踪/安全与任务结果，不从前一层跳到后一层。

## 13. 时间安排与最终交付

以下从执行代理真正启动时 T0 计算，是优先级检查点而非成功承诺、等待时长或新增审批。

| 检查点 | 应完成/说明的内容 | 失败时继续 |
|---|---|---|
| T0–4h | WP0/WP1 实现与受影响资格；首张 Q 尽早得到真实终态；WP5/6 同时开始 | 精确缺陷/数据/资源证据，而非泛称待批准 |
| T0–12h | 三卡逐门结果；满足条件则 F9 工程资格/正式已推进；成本分解首版 | 并行机制与候选标签研究，禁止无信息补卡 |
| T0–24h | F9 对比或数据否定结论；能晋级则原自然四卡；机制解释更新 | 发布可复查中期科学报告，不把计划当结果 |
| 每日与正式截止前 | 检查剩余真实授权/时间，推进 A_FAST/A_GATE 或结论收敛 | 不在旧正式 deadline 后静默续跑 |

在既有报告目录下新增 `V910/`，最低交付：

1. `COLLECTION_TERMINATION_NATIVE_ACTUAL.json`：逐卡身份、终止原因、post RGB/ACK、actual effects、关闭及原准入结果。
2. `DATA_ADMISSION_ACTUAL.json`：raw/support/selected/admitted、场景/阶段/gap、duplicate/mask 排除。
3. `F9_MATCHED_RESULT.md` 与机器结果：两臂完整参数/优化器端点身份、正式实耗、固定评价与未通过项；若未启动，明确记录 NOT_STARTED 及实际门。
4. `NATIVE_TASK_RESULT.md`：已执行完整任务逐条件结果；未执行卡明确 NOT_STARTED。
5. `TRACKING_MECHANISM_RESULT.md`：同窗口证据、已排除/待识别解释和观察器身份边界。
6. `COLLECTION_COST_ACTUAL.json`：实际耗时与有效产率；缺少计时项明确 UNKNOWN。
7. `LONGRUN_SCIENCE_RESULT.md` / `LONGRUN_SETTLEMENT_ACTUAL.json`：最终支持/否定结论、原始分母、全部消耗、代码/数据/配置 hash、进程/lease 结算及下一唯一优先问题。

这些是未来输出名称，当前发布不创建伪造 ACTUAL 文件。原始 RGB、私有状态、厂商/WBC 源码与权重留在既有授权位置，公开只发布允许的汇总、身份和 hash。

## 14. 证据索引

- [E1：最新 A2 原生结算](https://github.com/Leo-6-maker/go2-arx5-hierarchical-vla/blob/1b856016c6a65db96370ed4a2d165e4ad441eac2/reports/SLA_V92_SLA_BASE_FIRST_POLICY/V99/A2_NATIVE_RESULT_20261201.md)
- [E2：A2 机器结算](https://github.com/Leo-6-maker/go2-arx5-hierarchical-vla/blob/1b856016c6a65db96370ed4a2d165e4ad441eac2/reports/SLA_V92_SLA_BASE_FIRST_POLICY/V99/A2_NATIVE_SETTLEMENT_ACTUAL.json)
- [E3：采集专用后继原提案](https://github.com/Leo-6-maker/go2-arx5-hierarchical-vla/blob/1b856016c6a65db96370ed4a2d165e4ad441eac2/reports/SLA_V92_SLA_BASE_FIRST_POLICY/V99/COLLECTION_ONLY_SUCCESSOR_REQUEST.json)
- [E4：A2 与 genuine-only 固定合同](https://github.com/Leo-6-maker/go2-arx5-hierarchical-vla/blob/1b856016c6a65db96370ed4a2d165e4ad441eac2/docs/protocols/SLA_V99_STUDENT_ACCEL_D9_SUCCESSOR_PLAN_20261201.md)
- [E5：F9 原匹配合同](https://github.com/Leo-6-maker/go2-arx5-hierarchical-vla/blob/1b856016c6a65db96370ed4a2d165e4ad441eac2/docs/protocols/SLA_V97_RISK_DAGGER_FULL_ACTION_PLAN_20261201.md)
- [E6：F9 已有真实授权](https://github.com/Leo-6-maker/go2-arx5-hierarchical-vla/blob/1b856016c6a65db96370ed4a2d165e4ad441eac2/reports/SLA_V92_SLA_BASE_FIRST_POLICY/V97/USER_ALLOCATION_ACTUAL_20261201.json)
- [E7：原 F9 实际准入器](https://github.com/Leo-6-maker/go2-arx5-hierarchical-vla/blob/1b856016c6a65db96370ed4a2d165e4ad441eac2/scripts/sla/v97_f9_dataset_contract.py)
- [E8：genuine-only 实际选择器](https://github.com/Leo-6-maker/go2-arx5-hierarchical-vla/blob/1b856016c6a65db96370ed4a2d165e4ad441eac2/scripts/sla/v99_genuine_only_selection.py)
- [E9：原完整任务释放目标](https://github.com/Leo-6-maker/go2-arx5-hierarchical-vla/blob/1b856016c6a65db96370ed4a2d165e4ad441eac2/docs/protocols/SLA_V92_SLA_BASE_FIRST_POLICY_GOAL_20261129.md)

[E1]: https://github.com/Leo-6-maker/go2-arx5-hierarchical-vla/blob/1b856016c6a65db96370ed4a2d165e4ad441eac2/reports/SLA_V92_SLA_BASE_FIRST_POLICY/V99/A2_NATIVE_RESULT_20261201.md
[E2]: https://github.com/Leo-6-maker/go2-arx5-hierarchical-vla/blob/1b856016c6a65db96370ed4a2d165e4ad441eac2/reports/SLA_V92_SLA_BASE_FIRST_POLICY/V99/A2_NATIVE_SETTLEMENT_ACTUAL.json
[E3]: https://github.com/Leo-6-maker/go2-arx5-hierarchical-vla/blob/1b856016c6a65db96370ed4a2d165e4ad441eac2/reports/SLA_V92_SLA_BASE_FIRST_POLICY/V99/COLLECTION_ONLY_SUCCESSOR_REQUEST.json
[E4]: https://github.com/Leo-6-maker/go2-arx5-hierarchical-vla/blob/1b856016c6a65db96370ed4a2d165e4ad441eac2/docs/protocols/SLA_V99_STUDENT_ACCEL_D9_SUCCESSOR_PLAN_20261201.md
[E5]: https://github.com/Leo-6-maker/go2-arx5-hierarchical-vla/blob/1b856016c6a65db96370ed4a2d165e4ad441eac2/docs/protocols/SLA_V97_RISK_DAGGER_FULL_ACTION_PLAN_20261201.md
[E6]: https://github.com/Leo-6-maker/go2-arx5-hierarchical-vla/blob/1b856016c6a65db96370ed4a2d165e4ad441eac2/reports/SLA_V92_SLA_BASE_FIRST_POLICY/V97/USER_ALLOCATION_ACTUAL_20261201.json
[E7]: https://github.com/Leo-6-maker/go2-arx5-hierarchical-vla/blob/1b856016c6a65db96370ed4a2d165e4ad441eac2/scripts/sla/v97_f9_dataset_contract.py
[E8]: https://github.com/Leo-6-maker/go2-arx5-hierarchical-vla/blob/1b856016c6a65db96370ed4a2d165e4ad441eac2/scripts/sla/v99_genuine_only_selection.py
[E9]: https://github.com/Leo-6-maker/go2-arx5-hierarchical-vla/blob/1b856016c6a65db96370ed4a2d165e4ad441eac2/docs/protocols/SLA_V92_SLA_BASE_FIRST_POLICY_GOAL_20261129.md
