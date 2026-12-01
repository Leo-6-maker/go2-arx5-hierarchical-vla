# V9.13 · 夜间执行手册

[计划](SLA_V913_OVERNIGHT_PLAN_20261202.md) · [登记](SLA_V913_OVERNIGHT_REGISTRY_20261202.json) · [启动指令](SLA_V913_OVERNIGHT_CODEX_START_20261202.md)

用户已授权登记内的连续尝试与必要工程修复。此手册交给具有实际Core/Hopper访问能力的现有执行代理；GitHub发布本身不启动远端进程，不另建cron、第二调度器或第二物理owner。

## A. 接手后先做什么

1. 读取同一提交中的四份V913文件以及证据父SHA。若PR继续前进，保留并核对后继提交，不reset、不覆盖活跃代码。
2. 使用现有owner/Journal/WorldLock核对当前Core进程、GPU、Hopper PBS、World、lease与待定START。计划引用的旧CLOSED只是历史事实，必须确认此刻现场状态。
3. 健康的授权作业继续运行；未启动的任务才进入新冷胶囊。旧run不因文件名更新而重启。UNKNOWN先对账，不猜终态。
4. 将本轮用户原话与发布SHA登记到新的NIGHT_AUTHORIZATION_AND_BINDING_ACTUAL。该文件必须由实际执行者核对当前身份后生成；这不是再次请求人类GO。旧V912的硬编码plan/hash及旧actual/proposal文件保持原状。
5. 新角色使用新合同入口，核验方法/数据/资源后才允许导入模型或产生副作用。不要把旧v912_r1_contract的PLAN字符串改掉来伪装旧条件已通过。
6. 冷绑定原scorer的真实完整依赖、原L1/decoder/G40/安全、源RGB256、缓存、基线、mask、visit表、过去ACK、owner资源及原截止。已有信任资产只在版本/传输边界核验，未变化的大资产不反复全量校验。

四份文件的plan/registry参数必须一致。计划不是完成的运行实现；现有执行代理应自主完成必要方法模块、资格和真实绑定，不因缺一个新wrapper再次询问工程预算。

## B. 先完成CPU，再批量训练准备好的角色

### B1. 原端点语义

对旧14项拒绝及匹配B0只读复算，核对450/950ms处原三点导数、prefix/padding/end-stop和raw/compiled时轴。原scorer不能在主研究中换成更宽松版本。若scorer依赖不在Git中，读取实际现场冻结源并记录哈希；不得靠本文文字重写评分器。

### B2. CPU-P10与W*

- P10第一项比较严格保持原预测/selector，只换full/local时间支撑。
- 封存basis和数值次序，再评价。
- W*按计划每新TRAIN窗最多41个固定候选构造；只在TRAIN使用Teacher误差选目标。
- 真实ACK不足标UNKNOWN。不能以B0本来应该合法为由填PASS。
- 检查NumPy/JAX local顺序、投影后幅度越界、11点jaw、alpha0字节恒等。
- 支持越界是单个alpha的REJECT_SUPPORT，继续其他alpha；非有限数、缺输入、哈希错误等不得被同一catch吞掉。
- 复用NativeCase/缓存时，不能复用污染过的可变历史。对受影响实现做必要的同输入A/B/A或独立实例一致性检查，原积分禁止器始终生效。
- local不足5%且pointwise合格：M1/M2/M3 SKIP，M5继续，M4复制M5后仅加base6。local合格时M4固定复制M3，不以G01挑前驱。
- CPU候选都阴性时，继续约束活跃项/数据支持/参考身份/成本研究；不为填满6槽强行训练。

### B3. 五个发现性方法，独立身份、可合并PBS

对已具备条件的M1/M2/M3/M5/M4：

- 各自预封存method、W*（如适用）、同visit表、初始权重规则、loss、全部端点评价人口和100门。
- 只做受影响的两步真实工程更新、全状态保存与独立恢复。fresh正式参数和Adam，不把工程更新记作正式。
- 可以在同一个有限PBS里顺序训练多个已资格方法到100，以减少queue/import/transfer。不能因为合并了作业，跨过某方法的100门。
- 每方法独立完整保存参数、Adam、LR进度、visits、START/COMPLETE、源身份。进程异常不能让其他方法假报完成。
- GPU释放后Core批量独立评价100；通过的准确恢复101–250，可再合并一个有限PBS。失败方法关闭自己的条件150，其他方法继续。
- 原R1-100和原M250保持封存，不做旧负结果续训。

如果某方法只改loss而其他路径不变，可复用未受影响的资格证据，但真实两步更新/恢复要验证该loss入口。避免每方法重新搭一个完整控制环境。

## C. 评价与选择

每方法0/100/250固定136人口；8个完整四组件检查的头调用属于对应136槽，额外冻结组件计24。完整组合必须使用原256图像来源与实际噪声身份，不能将224缓存冒充原图。确有额外复算，计入新DIAG_COMPONENTS，不占旧141，也不隐瞒START。

完整alpha网格、原48 raw向量、原F1门、已知L1、jaw11、误差全分母/回退、两个TRAIN回合、G01/78暴露身份分别报告。不能用最终L1 PASS替代raw保持，不能用W*拟合loss替代对原Teacher消费参考的误差。

100只判断既定保持与完整性；250才判断原G01改善25%及原生晋级。未达到250不选100部署。

M1–M5方法选择顺序固定。原生PILOT最多为前三个离线合格方法分配独立块；每块必须保留B0配对，不能用某个旧世界结果替代本块B0，也不能把第二个方法的成功补进第一个方法分母。

## D. 原生与唯一确认线路

1. 冻结原四TRAIN场景的真实reset spec；新World/seed/角色身份在任何新输出前核对和封存。
2. 每PILOT方法4对：F1-G02、F2-G02、F2-G01、F1-G03；前两对B0先、后两对candidate先。每卡原35,703 ticks / 120组合，原2ms保护。
3. 普通safe任务失败继续其固定余卡；STOP立即零积分并关闭该方法的原生块。候选新方法的启动须先排除共享风险，不能以换方法绕过未知安全原因。
4. 按方法顺序第一个完整PILOT_PASS＋offline_PASS锁定具体250 capsule。没有“挑最高成功率”或“挑M6更好权重”。
5. 同时登记M6独立初始化复核和唯一FAST/GATE确认线路。M6阴性保留并说明复现性不足，不临时阻断原合格capsule的确认；共享实现/输入/安全缺陷例外。
6. FAST/GATE新人口先封存，原R4实际provider、统计、codec、输入、噪声和真实任务spec逐项匹配。旧prepared候选不等于独立性或原生资格已经通过。
7. 逐卡冷绑定T_i、Q_i、实际组件数c_i，按registry公式登记精确资源；预算估算不是改horizon的理由。纯计数修正已在本轮授权，不要求用户再次批准。
8. FAST失败不启GATE；GATE失败结束确认线路。不得将已暴露确认卡换给另一方法、seed或端点再试。
9. 真正selected policy/reference或跟踪资格不足时GATE保持BLOCKED，平行离线诊断继续。加入observer须有独立工程资格，不能偷偷改活跃控制capsule。

全程只在仿真中执行。本计划没有真实硬件运动、解除G00/目标隔离或变更底层控制授权。

## E. 无人值守故障处理

| 状态/故障 | 处理 | 接续条件 |
|---|---|---|
| SCIENTIFIC_NEGATIVE | 记录所检验的有限假设、全部分母和关闭原因 | 按固定顺序找其他READY角色 |
| REJECT_SUPPORT / 某alpha原门拒绝 | 原样记录该候选拒绝，继续其余固定网格 | 不放宽门、不重训同一端点 |
| 确认的用户态工程缺陷 | 保存失败证据，说明缺陷与预期差异，修复受影响入口，冷资格 | 来源/状态确定且原合同不变 |
| 同一无新证据故障重复 | 不做第三次相同盲重试；改诊断或封存该支路 | 有新证据/实际修复才进入新尝试 |
| 远端断连或命令中断 | 独立核对PBS/Journal/输出；不能凭客户端超时认定未执行 | 原副作用状态可确定 |
| qsub/optimizer/World UNKNOWN | 冻结同一幂等键的进一步作用，对账；不重发 | 核定COMPLETE/FAILED/NOT_STARTED后 |
| 候选STOP | 停当前World，关闭capsule该块，原STOP保留 | 排除共享风险，新方法独立资格，使用新World |
| B0/R4 STOP或共享driver/history风险 | 暂停相关所有原生卡 | 明确缺陷修复与新冷资格；CPU仍可继续 |
| 配额/资源不足 | 保持有限排队/资源状态；做独立CPU准备 | 真实资源满足，不能动别人作业 |
| GitHub发布失败 | 保留本地真实结果；核对远端SHA后再写 | 绝不因此重做训练或World |

“第三次”只是停止**同一无信息盲重试**，不是把全部工程授权变成最多两次。明确修复后的新版本、新假设和新的观测可继续；必须记录为什么不同。

有副作用的失败重试只在NOT_STARTED或明确安全可恢复的状态下进行。ACTIVE/UNKNOWN不创建替代作业。恢复训练须恢复完整Adam/步数/访问进度；正式条件一旦有效失败，不作为工程retry重跑。

## F. 最小实现与效率要求

复用现有owner循环、Journal/onceIO、WorldLock、PBS入口、NativeCase、Provider、数据contract、原scorer和发布路径。只增加/修改必要的V913方法、loss、表示、合同与score适配；不建立新权限层或调度平台。建议模块名只是实现职责，不是本次已存在并可执行的程序：

- motion方法：full/local矩阵、支持拒绝、零旁路、原jaw保持。
- witness构造：有限候选、原编译器检查、共同W*。
- head训练：各方法显式配置、fresh初始化、完整端点与batch计数。
- scoring：固定136、原48向量、真实历史L1、11点jaw。
- existing dispatcher的新角色登记：依赖、状态、budget、下一READY分支。

计时至少区分queue、prepare、load、train、transfer、CPU-score、native、report、shutdown。GPU resident不等于busy；并行/嵌套阶段不相加。每个方法结束才刷新汇总，不让全量历史审计或反复发布占用控制临界路径。

## G. 持久运行与交付

- T0+2h/+4h/+8h更新报告和已有任务通道的进展；不等待用户回复。
- 每个候选终态保存一次；每次外部副作用先START，核验后COMPLETE/FAILED/UNKNOWN。
- 原deadline前留足关闭与发布余量。8h是检查点，不承诺60卡都能在8h完成；有已授权且有信息工作就继续。
- 达成目标、全部候选科学结算、截止、用户取消或没有任何有用可执行分支时，真实结算；不为了“跑满整晚”空转。
- 8份必需交付见plan/registry。NOT_STARTED用状态明确表示，不生成不存在的训练/native receipt。
- 关闭只作用于本owner的进程/作业/lease。不要删除checkpoint/数据，不做系统/NFS/权限/凭据改动。
- 最终推送PR #531并逐文件回读当前提交；存在并发变更时保留它们，正常快进，不force、不merge主分支。
