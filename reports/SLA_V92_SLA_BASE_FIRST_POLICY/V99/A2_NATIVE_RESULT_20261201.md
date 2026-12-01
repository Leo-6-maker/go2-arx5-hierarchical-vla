# A2条件包真实结算：23段纠正，但Teacher-only下探触发原STOP

用户批准固定提案b1705aa4后，使用冷绑定代码`6646987f1241336d34ec48d025d9aadad933ce26`实际启动唯一新鲜F1卡`V99_D9_F1_A2_QUAL_01`。**本卡在tick22,077触发原非法接触STOP，安全资格失败，两个F2和F9均未启动。** 不是技术失败或未知作业，不自动补卡，不恢复World。

## 必须分开的三个结果

| 结果 | 实际证据 | 能否据此晋级 |
|---|---|---|
| 完整轨迹加速度CPU修复 | 固定29边界原28/29、A2 29/29 | 只构成CPU机制证据 |
| 真实双向交接和纠正 | 23个Student P10、23段genuine，22次T1返回均消费 | 有真实前缀证据，尚非整回合准入 |
| 新F1整体安全/数据资格 | Teacher-only DESCEND中腕部碰蓝块、原STOP | **失败；F2/F9暂停** |

本卡23个Student提案都由原L1正常接受，**A2实际触发0次**。因此23段纠正增加不能归功于A2修复，不能声称已取得A2原生加速度救回；新seed与旧T1卡不匹配，也不构成A/B改进率。A2静态原门与几何保持结果保留，不因本卡失败被改写。

## 实际接触与执行时间线

- q0–44含23个Student完整P10；q1/3/…/45为23段真实Student前态Teacher纠正。q1为原首次初始化，q3至45共22次T1返回。每段均有完整原ACK及下一真实RGB/状态。
- q45的腕部Oracle gap为39.844mm，按原≤40mm规则转为永久Teacher-only；该Teacher P10完整消费至tick17,203，下一真实RGB在。
- 最后一段Student结束tick16,953。STOP在tick22,077（44.154s）；相隔**10.248s**，期间没有Student动作，也没有A2候选。
- 终止发生q65、Teacher→Teacher、DESCEND、夹爪仍约42mm张开。原物理记录为`ILLEGAL_CONTACT`：`x5_link6` geom73接触`task_blue_cube` geom79，距离**−0.101404mm**，法向力**8.504094N**。这是腕部接触，不是成功夹持。
- 完整原子654；q65只确认4个原子，物理剩余部分24tick，其中ACK观察到23tick、STOP末tick没有完整后继ACK。不得把这部分补成完整P10或伪造终端RGB。

原trace通过，STOP后**0积分**。全部四个native子进程和模型worker退出，三租约CLOSED；单元inactive、MainPID0、空cgroup。回合结束不代表能力通过。

## 跟踪事实，不作过强因果归因

在最后完整ACK终点tick22,053，对同一时间窗口核对：

| 完整区间 | 实际TCP高度变化 | 实测安装面高度变化 | accepted参考高度变化 |
|---|---:|---:|---:|
| 0.5s | −11.713mm | −11.641mm | −3.557mm |
| 1.0s | −14.284mm | −11.676mm | −7.125mm |

最后完整边界实际TCP比accepted参考低11.772mm。参考本身在下降，实际下降更多，安装面同期也下降；不能用这些不同来源的变化相除成因果比例，或唯一归责WBC。真正selected MPC policy ID仍未导出。没有修改WBC/MPC/RL/PD、L1门或任何物理阈值，也没有开展底层优化。

## 23段真实纠正为何仍不进入F9

独立genuine-only读取器验证全部23段，Teacher阶段均PREGRASP；gap≤40mm有1段、40–80mm有14段、>80mm有8段。19个完整Teacher continuation只作审计，没有填入纠正数；终止的部分Teacher P10也未加入。

**真实前缀可验证不等于整回合可准入。** 本卡`unsafe=true`，异常退出前没有生成最终D9数据索引；原F9准入器如实拒绝`ACTUAL_SAFE_CLEAN_NATIVE_TERMINAL_REQUIRED`及`REAL_D9_SELECTED_DATA_MISSING`。两张F2无实际spec/result，F9仍拒绝。23段全部保留为隔离诊断材料，F9拟合准入为0，没有事后修补旧回合为“成功”。

## 消耗与余卡

本次1启动、22,077tick、23个Student组合、69 START/69 COMPLETE、0更新。GPU驻留355.938867s＋噪声/旧F2核验0.524938s＝**356.463805s**。

经验累计**12启动、249451tick、611组合、1443组件、4311.791390 GPU秒**；D9累计937.668593/6000秒。正式仍2500/7500，固定仍2364 START/2362 COMPLETE of6600。两张F2和四张F9自然卡未启动，旧用途与保留槽不挪用。原数据、失败、首次CUDA空可见环境的0效果拒绝和全部冷入口记录保留。

## 唯一后继：独立登记“纠正采集结束”，不再自动跑Teacher任务尾部

CPU回看显示：第10段genuine及其post RGB在tick10,703已具备；第一次近40mm接管的真实Teacher P10及post RGB在tick17,203具备，距最终STOP还有9.748s。**这不是新的安全回合或提前停机实测**，不能据此把本卡改为准入。

新的数据卡可研究：保持相同S/T、T1、Student/A2和原保护，只在原sticky接管要求的首个Teacher完整P10及下一真实RGB取得后结束采集，不继续Teacher-only下降/抓持尾部。这样研究问题是同状态纠正数据，不附带Teacher完整HOLD能力；仍需新鲜World的安全清洁终态及原F9所有数据门，未达10 genuine仍失败。

该**终止合同是新的科学因素**，已列为待批准独立提案，未部署、未分配新样本，不从本卡截取前缀冒充实施结果。完整范围见[采集专用后继提案](COLLECTION_ONLY_SUCCESSOR_REQUEST.json)。本次不自动执行它，不重复优化A2，不做新训练或WM拟合。

[完整机器结算](A2_NATIVE_SETTLEMENT_ACTUAL.json) · [原F9实际拒绝](A2_ORIGINAL_F9_ADMISSION_ACTUAL.json)。公开保留标量、身份和hash；原始状态、RGB及供应商控制源码仍留现场。
