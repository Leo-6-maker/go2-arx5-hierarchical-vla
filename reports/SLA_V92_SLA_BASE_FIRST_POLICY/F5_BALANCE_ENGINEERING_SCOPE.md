# F5 后期梯度失衡：有限工程资格合同

本工单沿用 PR #531、固定F5计划 `89e03b01fc761acbb27999cf3aa83a591a1c7909` 第11–15行的工程授权：允许针对新技术问题登记有限工程job，工程累计次数无上限；不得将连续科学训练改名工程。它**不重新分配剩余正式250步、不授权原生或发布新策略**。

## 新问题与唯一修改

[完整F5结果](F5_DECISION.md)已实际证明：初始四批aux/FM梯度比median0.1035，F5_250两批为42.30 / 24.13且cosine均负；固定与额外面板闭爪改善、非jaw和HOLD退化。仅根据初始校准选择固定λ，未保持全程平衡。正式F5阴性保持关闭。

本工程只将组合梯度改为

`g = g_FM + stop_gradient(min(1, .25*||g_FM|| / max(||g_aux||,1e-30))) * g_aux`。

0.25取自原F5事前目标比例，上界1为原已使用λ。没有从任务结果搜索新系数。单一全局范数覆盖原三个参数组，不逐通道改变权重；FM、原可微10步P10端点Huber梯度、标签、mask、H40/P10、codec、batch、LR、Adam/EMA、一次全局clip和冻结范围均不改。当前比例不约束Adam实际更新方向，故另记录真实舍入后参数差与FM/aux投影；不能据此声称行为保持。

## 有限工单，最多6次工程更新

1. 真实官方SLA-base fresh参数、新Adam/EMA，与旧fresh初始化指纹一致，工程/失败/R4权重均非父模型。
2. 原bank0–3完成4次连续工程更新，检查实际全图有限值、16个有效aux、全局ratio上界0.25和冻结状态。
3. 完整保存STEP0004；bank4完成1次参考更新。
4. 新进程完整恢复STEP0004，bank4重放1次，核验parameters / Adam / EMA / loss / coefficient / frozen与参考匹配。

共6次实际apply，包括两次相同bank4的恢复见证，不冒充6条独立数据。每次FM64一次与aux16分4组四次模型前后向，共最多30次**工程训练计算**，另记工程账本；无额外离线评价/校准调用、无新增示范或物理积分。不重做未改变的普通采样parity、四批初始校准、资产读取8245窗或240次已完成评价。

CPU已用10组实际已观测梯度几何、跨组全局比例、零范数、NaN传播及系数stop-gradient完成资格；它不是新的真实模型梯度证据。GPU入口必须再次检查最新owner/PBS、来源哈希、项目余额、GPU时长、deadline及完整checkpoint+编译缓存+原存储余量。使用既有PBS held admission与Journal，单H200/12CPU/225GB/最多1小时，不创建调度器；未知状态不重提。

每次返回apply先如实记录COMPLETE及有限性，再判断技术门；失败保留START/COMPLETE和全部消耗。完整工程权重仅用于恢复资格，**不得成为正式/原生父模型**。此job结束不自动提交正式课程，也不从少量更新的loss/几何推断抓取收益。后继科学训练仍须另有合法的具体实验合同与正式分配。

机器登记：[F5_BALANCE_ENGINEERING_REGISTRY.json](F5_BALANCE_ENGINEERING_REGISTRY.json)。CPU实测：[F5_BALANCE_CPU_ACTUAL.json](F5_BALANCE_CPU_ACTUAL.json)。原[闭爪阳性、保持阴性的完整判定](F5_MATCHED_STEP0250_DECISION_ACTUAL.json)不变。
