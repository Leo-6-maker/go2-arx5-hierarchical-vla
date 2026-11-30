# V9.8-NIGHT 实际科研结算 · 2026-12-01 SGT

本轮执行了已批准的 D9 F1 clock successor，并完成执行器响应预测及实际参考消费分析。**没有获得新的自主任务成功，没有启动 F9 训练。** F1 发生技术失败后，严格进入夜间计划的独立 CPU 科学分支，未补卡、未放宽准入或物理保护。

执行延续 PR #531、原 owner、Journal、WorldLock 和有限运行入口。实际原生上层代码提交为 `d73206f93a62773d8509df690951c07e4643ae54`；原生执行 spec、冻结程序、模型和逐文件身份另见机器回执。供应方源码与原始轨迹没有公开上传。

## 1. D9 双向交接是否成立？

**尚未成立。** 本轮只有一张新鲜 F1-G03、seed 531984000，来自明确重分配的 DATA05；旧失败 World 未恢复。

| 项目 | 实际结果 |
|---|---:|
| 新启动 / 已分配本轮后继 | 1 / 1 |
| 物理积分 | 6,453 tick，含 5,703 tick 初始化 |
| 完整实际 P10 | 3 段 / 30 个动作点 |
| 实际角色 | S → T → S |
| 学生组合 / 组件 START、COMPLETE | 2 / 6、6 |
| 真正 Student 前态上的 Teacher P10 | 1 |
| F9 准入纠正 | 0，原门要求至少 8 个 genuine correction |
| ACK / trace | 通过；无未确认消费 |
| 非法接触 / 物理 STOP | 0 / 0 |
| 终态 | 技术失败，清洁关闭，全部租约 CLOSED |

原生 Python 在第二次 Student→Teacher 交接时延迟导入 `scipy.spatial.transform`，抛出 `ModuleNotFoundError`。此前 CPU 准备使用的模型环境包含 SciPy，原生预检没有实际触发这条延迟导入路径。这是入口资格检查遗漏，**不能解释成模型或 WBC 不具备任务能力**。

阶段结算中的 selected_genuine=0 是因为异常前未写出最终选择文件；角色消费归档已明确保存一个 genuine P10。两者不得混为“没有真实纠正”。由于该卡已产生物理积分和模型调用，零效果冷入口重试例外不适用。

依据：[阶段终态](D9_CLOCK_SUCCESSOR_STAGE_CLOSE_ACTUAL.json)、[结算与实际纠正](D9_CLOCK_SUCCESSOR_SETTLEMENT_ACTUAL.json)、[入口资源](D9_CLOCK_SUCCESSOR_LIVE_ADMISSION_ACTUAL.json)。

## 2. Teacher 能否恢复 Student 访问状态？

**目前不可识别。** 唯一完成的 Teacher P10 在腕部净空 105.656mm 的远场状态起步，结束净空 117.164mm。该 500ms 内 TCP 高度实际增加 14.174mm，accepted reference 高度只增加 0.071mm，底座安装面高度增加 10.806mm；垂直跟踪残差从 −37.204mm 变为 −23.101mm。

这些是同一时间窗内的实际观测。没有匹配的无 Teacher 反事实，不能把底座自然响应全部归因为 Teacher，也不能据此宣称恢复了抓取能力。

两张已失败 F1 各保留一个真实纠正，共 2 个审计样本，均在 80mm 以外；它们不进入本轮 F9 拟合。F2 训练纠正和 correction-heldout 均为 0。此前腕部碰撞前驱约 4.7–20.2mm 的区域仍没有真实 Teacher 纠正覆盖。

**去除依赖后还存在独立的交接可行性问题。** 使用已有 NumPy/旋转实现，在实际原生 Python 中回放本轮真实封存状态，已消费 Teacher 轨迹精确复现，最大误差为 0。但第二次接管的 H40 跨度为 **15.619006mm > 原 15.000000001mm**，被原 `CONTINUOUS_TEACHER_RETAINS_15MM_H40_SPAN` 拒绝。初始估计参考速度为 `[8.332, 2.791, −1.491] mm/s`，其模长已高于 Teacher 7.5mm/s 命令上界；这不自动证明物理不可行，却证明当前交接状态估计不能直接满足原 Teacher 规划合同。

没有裁剪参考、改阈值或安装该 CPU 候选。新候选仍未准入；不能只修复导入就再启动物理实验。

依据：[覆盖报告](CORRECTION_COVERAGE_NIGHT_ACTUAL.json)、[原生 CPU 首次回放](D9_FUTURE_NATIVE_CPU_R1_ACTUAL.json)、[跨度观测](D9_FUTURE_NATIVE_CPU_R2_ACTUAL.json)。

## 3. J/M 匹配结果及 F9 自主效果

**均未执行，不能比较。** 两张 F2、F9-J/M 工程资格、J250/M250、900 固定离线组件以及四张自然 TRAIN 卡都没有启动。新增正式更新、工程更新、F9 checkpoint 和 Hopper PBS Job ID 均为 0。

原 78 保护评价窗、F2-G01 correction-heldout、critic 保留和独立 DEV/TEST 身份不变。未消耗 REC_HEAD 或 B 课程，不从失败端点继续训练，不选择事后最优端点。A_FAST/A_GATE 均未通过、未据本轮结果放行。

## 4. 执行器状态是否有额外预测价值？

**对 TCP 有开发阶段跨场景证据，对夹爪并不一致。** 主比较在查看结果前固定 λ=1、50/150/500ms 时域、共同评价 mask 和 500ms TCP 位置 RMSE。采用整场景留一，所有同场景回合一起移出拟合；使用原 TRAIN 池中的 **20 回合、14 个场景**，其中 Teacher 14、自然 Student 6。每个时域 1,383 个共同锚点，总计 4,149 行；重叠时间窗不能算独立试验。

保护的旧 head-validation 场景、critic 场景及未来 F2-G01 correction-heldout 场景均排除。未用独立 DEV/TEST 或发布场景拟合、归一化或选择超参数。

B2 输入为当前 TCP/实测夹爪、执行前已存在的候选参考及上一真实夹爪参考。B3 增加当前底座状态、速度、因果历史和当前跟踪残差。前瞻姿态来自首个安装 wire，逐点核对完整 P10 的 ACK；ACK 只负责标签审计，不进入特征。未来夹爪参考缺乏同样的事前证明，因此两组均省略，不能把这项夹爪预测称为完整动作条件动力学。

| TCP 位置 RMSE | 50ms | 150ms | 500ms |
|---|---:|---:|---:|
| B0 当前实际状态保持 | 2.107mm | 4.574mm | 6.731mm |
| B1 理想参考跟踪 | 20.424mm | 20.393mm | 20.014mm |
| B2 当前状态＋候选参考 | 1.777mm | 3.814mm | 5.150mm |
| B3 加执行状态及历史 | 0.883mm | 2.823mm | **4.633mm** |

主指标改善 **10.022%**，刚超过事前 10% 门。F1 改善 12.071%，F2 改善 8.214%，满足各 family 不退化超过 10% 的护栏。14 个场景中 13 个改善、1 个退化约 1.66%。自然 Student 子集为 4.909→4.375mm；Teacher 子集为 5.242→4.733mm。

需要保留的重要阴性结果：**500ms 夹爪 RMSE 从 B2 的 1.468mm 恶化到 B3 的 2.309mm；自然 Student 子集从 1.196mm 恶化到 3.817mm。** 不能把 TCP 的收益推广到全部通道，也不能据此自动部署动力学模型。

主结果之后又进行了固定特征分块诊断，全部对照都有 41 列输入，不开放的列置零，仍用相同数据、mask、分割和 λ；明确属于事后机制诊断，不是独立确认实验。

| 500ms 对照 | TCP RMSE | jaw RMSE |
|---|---:|---:|
| 零控制块 C_ZERO | 5.150mm | 1.468mm |
| 仅底座高度/姿态/速度 C_BASE | 4.737mm | 1.443mm |
| 仅历史 C_HISTORY | 4.854mm | 2.152mm |
| 仅当前跟踪残差 C_TRACK | 5.030mm | 1.404mm |
| 全部 B3 | 4.633mm | 2.309mm |

底座块是有依据的后继候选，但尚无 F9 实绩，不因此启动 F10。上一实耗夹爪参考已经在 F7-B/F9 最后一个输入槽，实测宽度也已在当前状态中；重复添加它们不能声称引入新信息。

依据：[事前合同](WM_E_TASK_PRESPEC_ACTUAL.json)、[主比较](WM_E_TASK_PREDICTION_ACTUAL.json)、[分块事前登记](WM_E_FEATURE_BLOCKS_PRESPEC_ACTUAL.json)、[分块实测](WM_E_FEATURE_BLOCKS_ACTUAL.json)、[F10 接口审查](F10_STATE_PORT_AUDIT_NOT_ALLOCATED.json)。

## 5. 现役执行器审计的新证据

ZIP 的 306 个成员全部与 manifest 匹配；306 个源码/配置成员及另行核验的腿策略共 **307/307** 与现役树匹配。现役控制器、求解器、独立夹爪插件、任务 MJB、native receiver 和时钟身份已封存。这是源码/文件与程序托管身份核验，不是可复现构建或新控制器资格。

11 回合的归档策略与真实下发命令对照支持：

- 机械臂位置 150ms 前瞻：71,929 / 71,949 命令在 1e−5 容差内兼容。
- 机械臂前馈速度乘 0.4、按 10ms 采样：71,929 / 71,949 兼容。
- 底座姿态 300ms 前瞻、IMU 垂直偏移语义：71,906 / 71,948 兼容。

对照只在此前已收到的最多 32 个 policy 候选中比较，**仍不知道实际选中的 policy ID**。这些参数同时出现在成功 Teacher 和失败 Student，不能单独作为失败原因或把兼容性当作 controller-selected 跟踪资格。

其他关键界定：

- 现役使用显式 world、41 wire 点、立即发布的 pinned native receiver；不能把默认 ee_trajectory_node 的 10Hz 重绑定行为直接归到现役链路。
- `use_sim_time=true` 已核对；不能推断所有 steady-clock watchdog 同时冻结。
- 独立夹爪 G40 参考速度/内部 slew 为 40mm/s，实际关节速度 STOP 为 250mm/s，工作指令每滑块 2–42mm；包过期内部 HOLD 不等于整个 World 物理 STOP。
- 42.32mm 是待核查的 IMU/trunk/高度参考语义，未证明 FK 或现役高度控制错误。名义刚体坐标关系可相加闭合，但归档同时刻变换比较仍有最多 1.55mm 差异，不能宣称传感器完全同步。
- 历史 nominal height.gain=0 模型在自然 F2 的 500ms 高度 RMSE 为 55.5mm，状态保持仅 4.2mm；遗漏 gait residual、历史隐状态和命令对时限制仍存在，不能泛化为“所有状态零响应”。
- 腕部 capsule 的 120mm 包含端帽，不能称为中心线长度。旧报告 −11.909mm TCP 与 −9.564mm 参考来自不同时间窗，80.3% 因果比例无效；在参考的同一窗口，实际 TCP 为 −13.327mm，剩余变化也只是描述性残差。
- MrtObserver 未重链接、未部署，运行时序与输出等价性资格仍缺失。

依据：[完整现役合同](EXECUTOR_CONTRACT_ACTUAL.json)、[运行输出兼容性](RUNTIME_POLICY_COMPATIBILITY_ACTUAL.json)、[历史响应](HISTORICAL_RESPONSE_REPLAY_ACTUAL.json)。

## 6. 预算、终态与下一步

本轮新增 1 次原生启动、6,453 tick、2 个学生组合、6 个组件 START/COMPLETE；模型驻留约 96.865s，新噪声约 0.263s，合计 **97.128 GPU 秒**。D9 所有历史入口累计 **202.702 / 6,000 GPU 秒**，未重置此前失败。完整经验总计 10/24 启动、203,171/856,872 tick；V97 自身为 2/8 启动、12,906/285,624 tick。

新增正式更新为 0，原账本仍为 2,500/7,500，条件未分配储备 1,500 不变；固定离线 START/COMPLETE 仍为 2,364/2,362，上限 6,600。新 CPU task/分块共 336 次闭式 Ridge 拟合，另复用本轮 NIGHT 前已完成的 42 次；这些不是 SLA 优化更新。预测分析峰值记录约 452MiB，使用 CPU 18–19；命令兼容性分析耗时约 296s，无 GPU、仿真或模型前向。

**唯一优先后继：先解决上层 Teacher 交接状态与原 H40 可行域的相容性。** 导入修复已有原生 CPU 证据，但真实新状态仍违反原跨度合同，不能立即补卡。需先获得严格保留原约束的前瞻可行性证据，再登记独立后继样本。F9、F10、WM 控制部署和独立发布评价均暂缓；原因分别是纠正数据未准入、F9 未完成、仅有离线预测证据、自主资格未通过。

本轮夜间失败分支已结算；自主移动操作的长期目标仍未完成。完整机器索引：[NIGHT_RESULT_ACTUAL.json](NIGHT_RESULT_ACTUAL.json)，后继决策：[NIGHT_NEXT_DECISION.md](NIGHT_NEXT_DECISION.md)。
