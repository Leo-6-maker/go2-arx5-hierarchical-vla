# V9.3切换与三个上层工作包的真实CPU结果

已完整读取PR #530固定`00e59ac565d75b79f5e74899619540e61a30ee5f`的GOAL、PLAN、REGISTRY、RUNBOOK和CODEX_START，继续现役#531和单一owner。**新TTL/控制器范围不派发**，其旧CPU候选只作归档；不扩速度、不做底层RL、不改WBC/MPC/L1/PD/driver或原物理门。

原已批Governor单卡已结项1/6203并通过独立回读，累计GQ6/33518；计划中5/27315是旧快照，不重复启动。真实formal1500、engineering40/历史26、offline1407/1406保留。现场复核Hopper没有现役PBS、个人scratch可用约248.08GB；Core两GPU无计算进程、MemAvailable约56.38GB。没有新训练、模型科学前向或物理积分。

## F7_0：固定缓存、真实因果锚点和有界表示

- 原F6缓存360行/282训练、48机制、30头留出全身份复用，旧SLA普通生成/prefix缓存不重跑。实际前耗命令从已封存1419因果清单按episode/anchor/local row匹配，真实query/source/native clock一致；额外保存float64锚点，避免用实测或原float32缓存替代真实命令。
- **旧F6实际250个训练batch逐批完全匹配**，按真正执行过的批内无放回方式登记F7；保留旧F6原登记偏差。
- **13230个支持Teacher点全部可逆编码，最大还原误差4.34e-19m**。没有裁标签或给未支持后缀造标签。
- 确定性零头decoder保持274/360原已合法base逐位相同；其余为新参数化基线，不能改写raw合法性。全H40和首缝最大参考速率0.040000000000000036m/s，属于原门浮点尺度；完整原48评分实际执行，前九EEF通道逐位保持。最大base投影17.082mm，必须单列确定性转换与学习收益，不当作模型新技能。
- NumPy部署数学与JAX64训练数学最大差1.39e-17m。端点向内梯度、中央有限差分、完整JIT head自动微分、未支持NaN标签屏蔽通过；参数与梯度仍float32，初始化在相同CPU路径与F6逐位相同。没有实际optimizer apply。

最初两版CPU在JAX0.5.3的局部x64上下文反向传播处技术退出，均0科学组件/0更新。最终在**独立头部训练进程启动时**启用x64，显式锁定头参数/特征/梯度float32与loss scalar float32；冻结SLA的ordinary infer配置不改。该选择遵循[JAX精度文档](https://docs.jax.dev/en/latest/101/default_dtypes.html)，避免上下文退出导致的dtype变化，不作新的数值等价阻断门。

[固定数据/decoder检查](F7_CACHE_AND_DECODER_CPU_ACTUAL.json) · [JIT与dtype检查](F7_JIT_HEAD_GRADIENT_CPU_ACTUAL.json)。这里是CPU数学/合成夹具和真实标签审查，不是H200资格或训练效果。

## D0：库存比当前课程更丰富，但策略与物体覆盖有限

复用原98条/8245窗/323920支持点的完整物理复演回执；只读新的任务、阶段和因果metadata，不再执行逆重锚/整库RGB读取。首版已完成96份metadata，最后两份早期数据缺少previous/future-width字段时停止；后继直接复用96份，仅补读219926字节的两份标签，并从已验证C1/8245 sidecar恢复对应真实previous。缺少的早期future-width标为NaN/缺测，留给RL0真实native ledger，不冒充Teacher标签。

|现有任务|episode|
|---|---:|
|M_FREE HOLD-blue|28|
|M_FREE HOLD-red|26|
|M_FREE PLACE|36|
|M_FREE REACH-ORIENT|8|
|合计|98|

其中93条TRAIN、3条既有Recovery后缀、2条既有早期纠正数据。全部为原M_FREE，不把旧站姿失败、评价或其他本体混成同域数据。

当前Control/F6课程仅使用蓝HOLD的20条，另有**8条既有同任务蓝HOLD**可供独立新增数据实验审查。62个scene hash不等于62种Teacher：原condition只显示**2条source-reference策略血统**。连续phase按实际native step和episode分组后为87个CLOSE、36个OPEN事件；261个CLOSE窗不是261次独立抓取。物体几何/接近状态与角色在逐episode报告保留。不能仅因库存属于TRAIN就宣称每个历史端点真实读过；本次只核验当前Control20实际成员，其他旧训练曝光未全部重查。

[D0逐episode库存](V93_D0_INVENTORY_ACTUAL.json)。先完成F7匹配实验，不把8条新数据悄悄加入当前F7；目前无需因凑数量而立即申请采集。

## RL0：真实Teacher Transition已准备，Residual Replay仍有明确缺口

在输出前按task/split/episode身份hash锁定10条分层归档，独立读取真实native命令和安装ACK，核验原始文件SHA。得到**906个非重叠P10 Transition**：每项严格10个真实25tick atom、250实际历史tick/0.5s、连续消费序号、真实前后query观测身份、前耗命令、安装ACK与任务事实。没有把重叠H40监督窗直接计作独立Transition。10个没有下一份因果RGB query的最后窗口明确排除，没有复制上一张图或造下一状态。

Gym-like上层契约区分COMPLETE/PARTIAL/STOP/REJECTED/UNKNOWN。拒绝没有虚构post state；STOP的CPU夹具在一次后端效果后封闭后续step。没有启动任何真实reset/step、模型或RL优化器。

Teacher实际物理动作与任务object/grasp事实分别保存；Actor观测只保留可部署state/RGB/task/previous命令，不包含phase/物体真值。未锁定reward权重，因此不赋造scalar reward；没有同输入base/F7-head与可逆1D残差时，不伪造Residual SAC/RLPD动作，**这些Transition尚不准入Residual RLPD训练**。真实live后端及完整P10消费资格仍是实际执行依赖，不把mock通过说成原生资格。

[RL0归档与契约结果](V93_RL0_TRANSITION_AUDIT_ACTUAL.json)。计入的是过去已完成的历史250tick区间，**新积分为0**。

## 下一步可执行边界

F7-A可进入具体资源分配与真实H200工程资格准备：[250正式＋180组件请求](F7_A_FORMAL250_OFFLINE180_REQUEST.json)，从A_FAST剩500定向250，保持原总额/GPU小时/截止；100/250固定156头评价与8次端到端共24组件。资格与全状态恢复通过后才fresh零头/Adam正式。F7-B、新TRAIN/Recovery、RL交互及原生任务均不自动启动。

先取得上层可用策略，再按原安全和角色范围检验自主HOLD→PLACE→PEG；必要固定接口依赖集中报告，不主动重新展开下层研究。所有旧阴性与技术偏差保留。


## 补充：正式入口已准备，等待真实角色分配

F7训练worker与原PBS admission源码已准备并传到Hopper，只有既有小缓存、3KB真实previous侧文件及代码；完整SLA权重/Control Adam没有再搬运。Hopper重新读取SHA通过，尚无F7分配回执、无PBS提交、无GPU更新。入口硬性要求真实F7-A250/180授权、实际资源/原预算、旧全部250batch匹配及同GPU原初始化身份，再条件执行4工程/冷恢复→fresh正式250。原失败/工程头不得作父。

确定性零头decoder在原固定/额外各24窗都通过完整G40，但CLOSE MAE为6.254/2.847mm，不能把可执行性当成任务能力。真实282训练行的decoder数学梯度均非零，未支持点梯度严格0；CLOSE支持点clip边界比例22.77%，梯度有限。这里只有数学变量的自动微分，没有新头/冻结SLA科学前向或optimizer apply。真实训练后仍需原严格保持/意图门与实际原生评价。

[F7 Hopper读取](F7_HOPPER_INPUT_CODE_READBACK_ACTUAL.json) · [实际decoder梯度/饱和](F7_REAL_DECODER_GRADIENT_AND_SATURATION_ACTUAL.json) · [确定性基线](F7_ZERO_DECODER_BASELINE_CPU_ACTUAL.json)。
