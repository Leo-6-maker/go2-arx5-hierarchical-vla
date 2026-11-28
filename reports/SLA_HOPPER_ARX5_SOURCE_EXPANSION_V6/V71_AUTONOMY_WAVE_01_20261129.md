# V7.1-A无人值守波次01：真实reader、独立TRAIN名册、C2和全身归因

按固定计划`694cd1a20b1eca96afb12000f921ab1ba79e0a6a`，继承V7.1`c4364780327924a0db71f84082b7c6b4a54f3bb8`。现场接管从2026-11-29 01:25 SGT核验开始；最新Hopper核验02:25 SGT。原执行父提交`07c433dd24ad359933a0b4c7381a10e12373abf2`，本地保留各工作包新增文件，不改活跃/历史capsule。

## 现场与异步执行方式

Hopper `qstat -u e1192548`当前为空，最后B6 PBS739007已F/0，未重复提交。scratch可用281,879,248,896B（262.52GiB），hpctmp100,046,209,024B（93.18GiB）；两盘独立。AMGR现有会话的余额查询返回token expired，**当前项目剩余GPU小时未核实**，旧320GPUh不是已确认余额。没有修改凭证/系统/网络/权限，也未重启Vanda。

Corelab实测20个可用CPU、MemAvailable约46.34GiB；GPU0总32,760MiB/空26,642、GPU1总16,376/空10,444。两卡各有既有5,460MiB计算进程，未触碰。SSD约58.18GiB、HDD471.65GiB空闲。原D1三张卡的根/worker/case租约均CLOSED，原神经owner锁独立取得并释放；本波未启动新神经或物理owner。

采用用户最新异步要求：优先核实际授权、PBS和owner；一旦合法提交获得真实Job ID，立即在既有账本记录代码/合同/终点并切换READY包。活跃作业按10–20分钟建议间隔低频观察，只在获GPU、首步、封存和异常事件核验；不新造守护进程/调度系统，不把超时当终态。**本波没有新Job ID**：工程24/24仍无余额，不能将异步要求当作新增2步资格授权。资格→正式250的门保持，未排队占用H200空等权限。

## C1组合reader已真正读取

复用原`data_scope`及R4逆重锚绑定、原`read_added`、`Target`、R3 Recovery reader，按8031＋100＋114拼接8245行/98回合；原课程和C1银行不热替换。实际读取**7088个不同样本**，覆盖两臂250行全部已采样索引、新214窗全部、98回合边界及尾窗。检查真实RGB、原state/token/prompt、action/mask、有限值、尾部零填充，逐行封输入指纹。

原94共同槽在全部250行实际输入指纹一致；另外在第1/125/250行真正构建两臂各96个host样本，递归核图像、token、state与action的前94槽完全相同。12个实际aux样本与原8031 reader逐项相同，250行aux索引均未改变。

首次CPU实读已完整写出7088行，但host图像包含多层字典，旧比较只处理一层而退出。修正递归比较后，原完成journal按SHA复用，**没有重读7088样本、没有重跑模型或改标签**。这是工程修复，不是一次科学模型失败。

此结果完成目标侧完整组合reader和host组批；源域合并、CUDA实际noise/tau/state-drop/aux随机流及完整模型训练资格仍未通过，训练访问仍0。[真实回执](V71_C1_COMBINED_REAL_READER_ACTUAL.json)。

## 额外TRAIN评价名册已冷封

4条完整PLACE TRAIN回合、4个不同scene，全部不在原37格episode人口和scene人口内，与保护scene无交集。按未用scene优先、scene hash/episode固定排序，选择CLOSE/LIFT/OPEN各一个中间完整H40窗，共12份真实六字段模型输入；不看候选输出挑格。独立读回复查原始图像、状态、Teacher标签、有效位、上一真实消费开度/wire及时间。

- `MEV1-TRAIN-F1-NEAR_NEG-01-PLACE-blue-left`
- `EF5_DIVERSE_PLACE_012`
- `EF5_DIVERSE_PLACE_005`
- `CHV1-TRAIN-F1-PLACE-red-right-06`

三份不同noise ID固定529710/529711/529712；**实际CUDA噪声字节尚缺，72次新模型前向尚未分配/运行**。它是未参与候选选择的TRAIN诊断，不是未见训练数据或独立原生泛化。物体几何只在单独审计文件，不进入模型六字段INPUT。[名册](V71_ADDITIONAL_TRAIN_PANEL_ACTUAL.json) · [独立读回](V71_ADDITIONAL_TRAIN_PANEL_READBACK_ACTUAL.json)。

## C2时间分层的真实可行性

在原500差异槽中，HANDOFF25、(0,2]s75、后续早期路径400可精确满足；每个reset各250次。原C1 Treatment精确作为C2 Control，新Treatment只改变末2槽，其余94槽、原phase/scene/task/完整H40、Robo/LIBERO、aux及rates保持。原bank未改。

两reset的HANDOFF/前两秒/后续访问分别13/37/200和12/38/200；各使用43和47个不同窗口，最大单窗重复22和26次。提高首接管曝光也降低当前差异槽的不同窗口数，应在未来净效应解释中保留。未将反复同窗当新状态，也未加入后段释放数据。实际训练0，真实CUDA资格/正式Control复用未获通过。[C2回执](V71_C2_STRATIFIED_BANK_CPU_ACTUAL.json)。

## 蓝17与红15/19：真实阶段对照

读取原三卡所有Teacher消费原子与状态：1000／415／1140个完整50ms原子，原接触STOP及蓝卡后6tick部分终态保留。按PREGRASP/DESCEND/CLOSE/LIFT分别对齐，蓝卡未到达LIFT标缺测，不计成一次LIFT失败。直接读取原PD数组、q/qdot、接受wire和TCP/mount，静态重建使用冻结MuJoCo几何且禁止积分。

| CLOSE阶段 | 红15 | 蓝17 | 红19 |
|---|---:|---:|---:|
| 完整消费时长，s | 1.50 | 0.75 | 1.50 |
| TCP高度变化，mm | −1.626 | **−12.711** | +0.226 |
| 接受参考高度变化，mm | −4.190 | **−2.423** | −1.685 |
| 安装座高度变化，mm | +0.523 | **−17.799** | +1.105 |
| 完整原子末端最小指垫净空，mm | 14.984 | **1.078** | 14.580 |

这些整阶段数值不替换之前最后250ms的−11.129mm TCP/−0.450mm参考/−17.991mm安装座结论；时间区间不同。蓝卡最终STOP状态另有实际接触，不能把50ms完整原子末端1.078mm净空当停止前一直安全。两红LIFT实际TCP上升20.255／20.532mm，参考上升31.059／30.933mm。

修正了两个纯读回假设：无STOP红卡的`integrations_after_first_STOP`原为null，不能伪写成“已测0”；蓝卡STOP后为0。另按真实FL/FR/RL/RR球形geom识别足部，腕距只采用碰撞兼容geom73，排除视觉mesh72。足部世界位移包含合法移动/踏步，**不是原安全门的支撑期足漂误差**。此前未完成的CPU读回保留，原档和旧科学结果均未改写。

内部controller-selected reference仍只有`DERIVED_ONLY_NO_SELECTED_POLICY_ID_EXPORTED`，arm/base字段是请求数量，不是请求向量；PD18轴映射尚未确认。此处是不同reset的描述性阶段对照，不是低层因果干预，也未证明应加固定高度补偿或修改WBC。[全段回执](V71_WHOLEBODY_RED_BLUE_STAGE_ACTUAL.json)。

## A2/S2与Frozen Expert资格入口

A2六维＋valid、S2七维＋valid的独立候选接口已实现，保留原token、action统计和继承中性scalar参数；两支路不同时叠加。原FM、部署H40及aux钩子已有候选接线实现，**尚未用完整模型证明三路径等价或梯度**。CPU合成检查覆盖过期/未来、跨episode/frame、partial消费、错wire/单位、源域误用、零投影/缺失/丢弃掩码等；可选CPU toy导数有限非零，仅证明投影fixture。[明确标注合成回执](V71_CONDITION_SYNTHETIC_CPU_ACTUAL.json)。实际TRAIN物理尺度和全量接口绑定继续独立准备，不把fixture尺度当正式设计。

新Frozen Expert真实资格worker基于实际B6 `LongLearner` SHA`bb9a12ea3d7418e166b7c6c9140ced1048fa40492f041a33098e5865b91dba91`及原snapshot；显式额外分配缺失时在模型导入前拒绝。15项纯记录/CLI负例通过。代码准备覆盖恰两次真实apply、共享权重/moments/count/decay保持、活动IO梯度/clip、已发生AdamW方程核验及完整Core恢复；没有额外shadow optimizer oracle。但这些真实路径尚未运行，**不称GPU资格已通过**。[CPU权限拒绝回执](V71_FROZEN_QUAL_ADMISSION_SYNTHETIC_ACTUAL.json)。

## 实耗、下一READY动作与未完成目标

本波新增模型前向0、模型优化0、物理积分0、原生attempt0、PBS0。正式5100/8000、工程24/24、学生46/50、Recovery17/20不变；至少2次Recovery继续保留下一合格学生。原WBC/OCS2/PD/腿策略/L1、2ms/50ms、H40/P10、40mm/s G7及保护split保持；没有删除资产。

继续推进真实A2/S2输入绑定、L0多个真实邻接批次名册与异步冷派发准备。Frozen Expert缺合法2工程步分配、有效现场GPU余额/完整冷绑定；独立TRAIN实际CUDA噪声/前向和后继原生也需原合法资源。缺授权的项只记录BLOCKED_AUTH，不阻塞其余READY包，不反复提相同问题。

未取得新的学生模型端点、真实Frozen Expert资格、C1/A2训练、完整自主PLACE或独立布局确认。本波交付是推进科研所需的真实数据/输入/归因证据，**不是长程目标完成**。
