# V9.2-GQ — Gripper executor capability and speed-contract requalification
日期 2026-11-29 SGT。**现役 V9.2 的增量专项，优先解决夹爪动作接口不必要的硬限制，不替换官方 SLA-base 首版高层策略主目标，不推翻已注册 F4 对照。** [REGISTRY](SLA_V92_GQ_GRIPPER_EXECUTOR_REGISTRY_20261129.json) · [CODEX_START](SLA_V92_GQ_GRIPPER_EXECUTOR_CODEX_START_20261129.md)。原[主计划](https://github.com/Leo-6-maker/go2-arx5-hierarchical-vla/blob/3af4c69f74f1e907bc520fc32655918d72cfdd48/docs/protocols/SLA_V92_SLA_BASE_FIRST_POLICY_PLAN_20261129.md)及[F4实际注册](https://github.com/Leo-6-maker/go2-arx5-hierarchical-vla/blob/c6405940a726cb865d52e8cfc1dc1292f51b86a0/reports/SLA_V92_SLA_BASE_FIRST_POLICY/F4_PHYSICAL_DELTA_MATCHED_REGISTRATION.md)保留。本文件是新实验计划，不是新执行结果或无条件资源授予。

## 0. 实际起点与决策依据
最新核查 [#531 STATUS](https://github.com/Leo-6-maker/go2-arx5-hierarchical-vla/blob/c6405940a726cb865d52e8cfc1dc1292f51b86a0/reports/SLA_V92_SLA_BASE_FIRST_POLICY/STATUS.md) 固定SHA c6405940a726cb865d52e8cfc1dc1292f51b86a0，2026-11-29 20:55 SGT。原始SLA250固定24共同合法18/24，CLOSE1/6，R420/24；Teacher原M_FREE六卡6/6、141968物理积分、0 STOP。F4 Control740410终态250/250，Treatment740520已接收R初始化、目标250，未确认端点；8工程资格已做、A工程累计20/32、F4 formal实际250+预留250/1000；总新正式500（两个独立250），新学生原生0。吞吐优化已真实复现2.31177s/step。复用现有资产、原始数据、资格与日志，不重跑健康作业；先核对更新后的现场/执行PR。
- [ADR003](https://github.com/Leo-6-maker/go2-arx5-hierarchical-vla/blob/c6405940a726cb865d52e8cfc1dc1292f51b86a0/docs/adr/ADR-003-parallel-gripper-channel.md)：WBC仅Go2 12+ARX5 6=18轴，夹爪是独立执行通道，非原WBC内在速度上限。
- [历史固定底座配置](https://github.com/Leo-6-maker/go2-arx5-hierarchical-vla/blob/781b47f6128ed1bf9b35e0e8c29c103ff53eb01e/scripts/pi0291_arx5_data/config.py): 40mm/s target slew,250mm/s actual stop,44mm each slide,8N motor cap。 [历史移动overlay](https://github.com/Leo-6-maker/go2-arx5-hierarchical-vla/blob/c6405940a726cb865d52e8cfc1dc1292f51b86a0/scripts/pi0294/task_actuation.cpp): 限速目标+PD，独立于18轴；不能直接认定该历史源码就是当前加载so。[当前原生绑定](https://github.com/Leo-6-maker/go2-arx5-hierarchical-vla/blob/c6405940a726cb865d52e8cfc1dc1292f51b86a0/reports/SLA_V92_SLA_BASE_FIRST_POLICY/F3_NATIVE_PREPARATION_ACTUAL.json)记录实际二进制/outer、安全库SHA，必须在现场完成源码/编译/行为映射。
- [工作行程契约](https://github.com/Leo-6-maker/go2-arx5-hierarchical-vla/blob/c6405940a726cb865d52e8cfc1dc1292f51b86a0/scripts/pi0294/task_gripper_contract.py): MARGIN=SPEED*COMMAND_DT导致速度变化会连带改变工作端点及标签。先解耦。
- [历史R2真实失败](https://github.com/Leo-6-maker/go2-arx5-hierarchical-vla/blob/c6405940a726cb865d52e8cfc1dc1292f51b86a0/reports/PI0294/20261014T072142Z-incoming-pi0294-r2/FINAL_REPORT.md): 额外耗散反馈前5项通过，第6项耦合臂运动仍发生右指45.022982mm旧端点越界；该修复未采用。旧版本不等于当前失败，证明必须覆盖臂/底座动态条件。
- [ARX5 SDK配置](https://github.com/real-stanford/arx5-sdk/blob/36eabcb618c2668dfdff228b18b30507fde71784/include/app/config.h)与[控制实现](https://github.com/real-stanford/arx5-sdk/blob/36eabcb618c2668dfdff228b18b30507fde71784/src/app/controller_base.cpp)：300mm/s作用于88mm完整开口参考坐标，理想双指对称折算150mm/s单指；这是外部研究SDK默认命令设置，非本实验硬件认证/实际速度能力。
- [固定24实际输出](https://github.com/Leo-6-maker/go2-arx5-hierarchical-vla/blob/c6405940a726cb865d52e8cfc1dc1292f51b86a0/reports/SLA_V92_SLA_BASE_FIRST_POLICY/F3_DIAG_STEP0250_ACTUAL.json)：仅对已保存夹爪峰值及其余原记录指标重新计算，阈值40/50/60/80/120/170mm/s时共同满足18/19/21/21/23/24，CLOSE1/2/4/4/5/6。不是物理能力或成功率。60为有收益的最低优先候选；80对这组无增益；170仅使已知样本全过，绝不是选择默认安全速度的理由。DIAG06内部103.24，DIAG11首缝167.19/内部56.58，DIAG12首缝105.20而内部近静止。还存在方向错误、闭合时机及P10进度不足，不能单独用速度阈值解决。

## 1. R0/GQ0：确定实际执行链和能力限制
先读现役#531真实head、PBS/job/owner/ledger、运行时完整冻结文件与执行spec；保留健康F4实际合同。锁定原controller 9e8ce468…、native39e51366…、outer(task_actuation.so)1d40b6c8…、mobile_safety38635077…（详REGISTRY），实际当前运行映射优先。查源/生成器/构建日志/编译命令/ELF和加载路径，重新构建或证明原执行等价。不能用旧Python固定底座driver替代现役移动overlay。若源和实际库无法绑定，GQ2/3 BLOCKED，保留CPU审计。
逐项列明所有硬编码和调用点：action codec、数据标签/Teacher generator、raw nominal/compiled/reference H40、G7 first seam、L1 transport、wire units、驱动每physics tick限速、力/位置/速度/穿透/接触保护、时间戳/expiry、工作区/关节限位、native STOP。分别标记 provenance: actual running/configured, archived source, software command cap, physical stop, derived hypothesis, unknown. 明确实际18轴WBC和两指驱动所有权，实际scene actuator/joint mapping、qpos/qvel/ctrl、gear、接触几何、物体参数。输出能力表：臂/底座参考/实际速度与加速度、控制跟踪误差、位置/力矩饱和、姿态与负载，不能把URDF配置最大值称为真实能力；D0 observer尚未取得原生资格，不部署未资格observer。

## 2. GQ1：零新增GPU和物理的冻结结果归因
使用封存SLA250/R4及F4 Control/Treatment真实paired24（后两者实际封存后再读），相同观测、噪声、统计、原codec、raw/EMA身份；禁止重新推理凑结果，复用F4合法调用。保存原40判定逐卡完全一致。仅离线反事实重算40/50/60/80/120/170，不写回原结果；每卡区分:
- first seam：真实上一条已消费外部命令→新首点，且另列底层slewed reference→新首点、左右实际slide→参考；不能将实测开度替换前一命令。抓住40mm物体时2mm目标而实际约19mm是受阻夹持可能正常，并非命令缝必然不连续。
- consumed P10内部：由真实消费时间戳/索引定义，严格区别9→10（零基索引）的未消费连接和未来后缀，不直接照搬旧summary的region文字；确认full-H40是否被MPC用作preview，不能仅因不消费就默认无影响。
- 真实raw closure方向/到达开度/前缀进度、LIFT方向、HOLD不松手、峰值/位置/旋转/加速度、原STOP和原固定24合法性。
输出分项数值及边缘超限与大接缝错误，解释“反事实合规”不是native安全或成功。不要从提高阈值选择能让当前模型全部通过的数值。继续F4原配对：Control/Treatment250两臂以原40、原固定24、原registered margin和晋级门结算；不使用G60结果替代F4原延长门。可用原候选先评价交付，不等GQ完成。

## 3. GQ2：独立契约与实现（G40不可变）
初始候选只改变一个物理速度因子，对应两处必须一致的值：raw dense jaw full-H40+first-seam门与内部参考slew。它是**整体接口版本**的比较，不宣称能分离raw gate与driver的独立因果效果。可在同一原合法40参考下对照两driver跟踪，辅助诊断实际响应；不单独放开raw门而保持低层限速并声称提速。
以单指等效m为唯一内部坐标:
- mechanical joint range [0,.044]；command working range [.002,.042]，两端2mm margin独立常量，不由新speed乘50ms自动计算；action qcmd=.002+.040*a9，state qmeas=.044*s9，完整gap=g0+qL+qR。实际左右关节分别检查，不能用平均掩盖越界。固定原数据、stats、codec、动作H40/P10和50ms命令、2ms物理。
- G40：raw gate=.04,slew=.04，原版本、原二进制不变；G60：raw gate=.06,slew=.06，仅独立候选，默认未资格。G80=.08仅后继候选，60安全资格和Teacher通过且存在实际时序需求才另行准入，不因60失败自动升级。
- 保留原38mm/s训练裕量为历史诊断；F4损失、参数、数据和权重均不改。若新训练有不同物理裕量须再注册。原40/60 raw metrics双轨记录。
- 实际物理速度STOP（历史.25m/s，现场确认）、每指力/ctrl cap（历史8N，现场确认）、joint range、接触、穿透、finite、stale/sequence/expiry、原非夹爪H40/几何及L1/原WBC/PD/MPC/腿策略保持真实原值；不得同比增加、不用8N假定接触峰值也8N。所有STOP后0积分，保留高频原生终态优先。
- 不改变MJCF geometry、摩擦、质量、阻尼、gain、dt、物体姿态、接触求解或真实关节状态；不增加隐藏外力、不weld、不clip qpos/qvel、不把任务阶段/物体GT送入Actor；只允许隔离配置/最小source差异，不热改基线。真实runtime兼容性/期限/消息协议和保护链须验证。原始动作不能被静默裁剪或重定时。若新的2mm端点裕量不足，直接判G60不合格；新的减速策略或工作行程另注册，不能顺便调参数。
- CPU测试覆盖旧40精确输出/旧拒绝结果复现，单位换算、50ms每指2/3mm界，边界与epsilon、NaN/Inf、旧速度40/60候选差异、左右极限、过期/乱序、全部H40与first seam、实际STOP后无执行，原非jaw保护完全相同；绑定源/so/config SHA、ABI和真正加载验证；不能CPU-only标为物理资格。

## 4. GQ3：控制器物理能力包络，首轮24次短诊断（新scope，先登记许可）
目的不是证明越快越好，而是找到在当前物理任务分布内可稳定实现的参考速度。G40和G60固定同一物理模型、初始状态/姿态、命令目标、clock及原安全，6种profile x2独立预登记条件/seed x2版本=最多24个starts。各profile最多5703初始化+2500实际任务ticks(5秒)，每start最多8203；总196872ticks，含失败、初始化和STOP；一world，CPU预算建议8 core-hours，0新GPU/模型调用/优化。此是申请上限，不是实际许可或必须跑满。尽量复用完全匹配的已有真实物理基线；不能把Teacher6或历史静态实验当成同profile重复。
| Profile | 内容 |
|---|---|
| P1 | 远离物体安全姿态空载开→闭→开、换向和保持 |
| P2 | 工作端点附近向端点接近与反向，检查双指超调与实际制动 |
| P3 | 原任务刚性物体对称闭合、保持、受控释放，测接触冲量/稳态 |
| P4 | 预封存不同尺寸/合法轻微偏置或负载，所有版本相同、非碰撞起点 |
| P5 | 原可达臂运动中开合/保持，包含抬升换向、记录实际底座与臂耦合 |
| P6 | M_FREE原可行底座运动条件下夹爪开合/保持和合法参考切换，独立记录命令新鲜度与物理结果 |

按P1/P2→P3/P4→P5/P6的低风险到复杂顺序；每项先原40匹配基准，确认任务几何与安全可行，再在同条件G60。任何真实违规/STOP立即停止当前attempt，G60候选淘汰，不继续提高速度；若40本身失败则对照不可用，优先归因而非降门。不能重试科学失败；技术失效单独登记，仅合法原剩余授权才安排，计实际消耗。
物理前封存实际profile轨迹、合法姿态/scene、seed、完整reset及初始化状态、实际传感器/命令时钟、独立运行库身份、原硬保护和几何/力学容差。定义参考跟踪误差、到达/稳定时间、最大超调、实际最大速度/加速度、左右差、最小净空、姿态扰动、接触峰值与冲量、滑移、保持、ctrl饱和率。速度能力需记录open/close和接触/无接触分别的实际稳态及峰值，不以指令速度冒称实测。按照实际对象几何、允许误差、真实原保护和已知baseline变异预先写入数值验收；不能以原8N motor cap代替contact力上限，无法建立可靠数值依据则BLOCKED。候选须所有必做profile 12/12完成且零安全STOP，保持原实际边界/净空、无超出预注册追踪/接触/稳定性容差、无新增滑移/掉落，关键实际参考/跟踪证据完整。原物理时序trace以每2ms pre/post state为准；完整记录requested/transported/last consumed/slewed target/ctrl/qpos/qvel/contact和arm/base状态；旧trace未记录的字段明确unknown。日志不得改变控制语义；如使用新observer先真实原生时钟资格，不替代现有安全。
若60已经达到有效任务节拍，结束速度搜索；仅60通过物理及Teacher6/6且新任务仍有证据表明速度不足，80可另行申请12 starts/98436ticks，复用严格匹配G60/G40数据；本案总最多36 starts/295308ticks，不派发120/170物理。速度升档只看独立控制资格、实际节拍与稳定性，不看某个模型恰好能否通过固定24。

## 5. GQ4：Teacher与新契约任务回归
G60物理资格、原控制器及安全身份、真实角色预算核对完成后，在原F3六个锁定DEV scene/reset条件下运行同一个Teacher（原40六卡已完成，准确匹配可复用）。G60最多6新Teacher evaluation，沿用每卡35703总ticks/120查询原HOLD合同，最多214218物理ticks；不生成新TRAIN/Recovery，不用成功Teacher轨迹替学生做决策。实际6/6抓持正确物体、方向移动>=80mm、抬升>=20mm、保持>=1s且0非法接触STOP/原高频违规，原全部判定不变，记录实际闭合、到达和抓持时间、物体滑移、接触稳定。仅物理资格成功但任务回归失败，不能推广G60；保留失败并退回G40。六卡小面板不是泛化认证，不在DEV上反复调速度。

## 6. GQ5：冻结SLA候选匹配闭环，先验证系统收益，不重训
等现役F4两臂原40真实配对结算。优先从已实际恢复、同一官方SLA-base谱系的原250或F4 Control/Treatment250按预登记证据选择单一冻结候选；保留模型/RAW或EMA、stats、provider、实际noise与case身份。原F4优先继续合法评价，即使GQ尚未结束。GQ新候选须通过自己版本完整H40+G7且原非jaw全部门、正确closure方向/P10进度、原LIFT/HOLD意图、真实GPU provider冷资格及同模式Teacher资格；仅阈值重算21/24不自动原生准入。未过不得以新速度为理由开启不安全任务。
计划比较同权重G40 vs G60同6格DEV，R4在G60同6格作为匹配参考，原40数据只有exact identity可复用；模型输入为真实新观测闭环，不能播放旧动作冒充自主。原40未取得原生准入的候选标NOT_ADMITTED，不运行不合法轨迹、不虚构6次物理失败；可单独选择原新均合格的冻结策略获得真正配对，必须先注册并核对权限。将“原始准入受限 vs 新准入”与“实际闭环因果差值”分开。最多6+6候选尝试（原既定2x6屏幕剩余）+6匹配R4（既定R4 DEV余额），如已被F3使用需重新核对，不能超128或隐藏新尝试。每卡原35703ticks/120 queries，至多18卡/642654ticks/2160 native calls（仅规划上限，不是已授予新model-call额度；另核对原native角色调用上限）。原生查询与固定离线1800、训练交互不同账本，不能借用。
通过A_FAST_USABLE_G60：候选完整>=5/6、2布局族各>=2/3、0非法接触STOP/高频安全违规、80mm/20mm/1s及正确目标、无Teacher接管、原完整评分；同时报告相同G60下R4与历史40 raw合规、真正修改幅度、实际跟踪与任务失败层。若无合法匹配R4，不称完整A_FAST配对通过，只报独立有限DEV。新G60是独立version；不能称为原40 F4通过或已可靠泛化。严格A_GATE独立12+12移动验证（3新布局各4，>=10/12且每布局>=3/4，直接selected/跟踪资格）仍然保持；若G60采用则全套评价/Teacher/数据兼容与R4 matched同版本，B正式仍需真实A_GATE_PASS。

## 7. GQ6/GQ7：决定是否采用新接口及后训练后继
根据独立物理/Teacher/原生证据选择:
- G60合格且冻结SLA有实际任务收益：交付明确版本的高层策略+夹爪执行契约+原生证据，继续独立移动鲁棒性；不要求先重训或加入pi0.5。建议是否晋级为新的默认执行契约，正式切换必须记录实际授权、所有调用点/数据/评价合同版本，保留G40 rollback。
- G60安全且合格但任务仍失败：分析具体闭合方向、P10进度、首缝/旧参考、实际接触与WBC跟踪；不直接提120/170。固定G60下仍需新SFT时，只从官方SLA-base或已合格谱系、单因素、实际授权内推进；不得继承失败权重或擅自重分配F4储备。只改许可速度而不改变2–42映射，原物理标签可保留，但必须实读验证原标签与新执行契约、Teacher/Student观测分布；新速度示范采集需新TRAIN权限。
- G60不合格/缺证据：原40不变，保留停止与反例。若根因是端点或耦合，单独提出受控driver修复/限加速度，不修改物理守卫。若主要是跨chunk请求缝且速度提不上，另注册目标级开度+参考生成器（reference governor）研究：冻结模型原输出，记录原始目标、生成轨迹、延迟/残差，最终门检查生成后的全部实际执行合同且原始异常单报；避免gate后clip、虚假原始合规、先抬升后未闭爪、GT/Teacher接管、改变标签而不重验。该方案不是G60的隐式后处理，当前未获执行许可。
- F4 Treatment若按原40注册晋级门有效，保留原计划合法续训选择；GQ不给原F4任何新准入/更新。若F4失败且GQ仍未决，优先低成本控制验证/已有冻结权重对照，不为满足未经标定的40反复大规模SFT。Task/Controller RL仍条件且独立资源；抓放/插销按原路线推进，未改变B门。

## 8. 执行、预算与交付
GQ0/1/2立即推进合法CPU、只读或隔离代码准备；实际物理诊断GQ3属于原V9未明确覆盖的独立角色scope，最多24短starts/196872ticks/8 CPU core-hours（条件G80另12/98436共享CPU cap），需核实/取得范围许可、实际站点资源及独占owner，不能把它计作Teacher/Student来绕过授权。Teacher/Student评价仅在真实原角色额度和修订契约许可成立后使用：快照Teacher已6/20、剩14，G60建议6；学生0/128但A candidate screens/R4角色子额度仍遵守，不把余额当自动新授予。每项真实starts/physics/queries/CPU/GPUh/optimizer单列；技术失败与未执行、科学失败分别记。新增优化/GPUh/训练数据/Recovery/RL授权=0。原V9 6000+条件2000、64工程、Hopper80h、离线1800、Student/R4128、Teacher20、trainRecovery0、总320GPUh和截止2026-12-05 12:41:52SGT不重置；现役F4所有实耗与预留不重置。不得扩大原权限或偷偷取消在途job。
Hopper仍异步单optimizer owner，F4合法运行时Corelab做GQ CPU及已准入评价，native单world；实际JobID/owner/status对账、不重复提交、不停健康作业、不并发争抢同一GPU。Vanda暂停。若缺授权集中列一次精确scope缺口，继续所有合法READY。不发布私有WBC/资产/原始日志。
执行#531追加 reports/SLA_V92_SLA_BASE_FIRST_POLICY/GQ/：PLAN_TRANSITION、AUTHORITY、runtime绑定、原40复算、versioned contract与diff/hash、CPU parity/faults、physical preregistration及真实profile结果、Teacher6结果、frozen paired结果、decision/ledger。每个PASS依赖真实受约束证据；没有物理实测不能声称60安全或已启用。保留原版本、失败和负结果；未通过不修改默认40，更不推广到真机。
