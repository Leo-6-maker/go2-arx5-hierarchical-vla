# F5-BALANCE250：单变量后继正式合同（待用途分配）

## 研究问题与已有实绩

在不改数据、模型可见状态、解码器、H40/P10、WBC或安全门时，将F5固定λ进度梯度改为有上限的当前梯度配重，能否保留闭爪收益并恢复接近/抬升/HOLD能力？

原F5正式250已完整结算：固定/额外CLOSE误差降低86.36%/63.34%，但非jaw与HOLD必要门失败；后期两批aux/FM梯度比例42.30/24.13，均与FM冲突。[6次真实H200工程资格](F5_BALANCE_QUALIFICATION_ACTUAL.json)已通过有限值、比例上限0.25及完整冷恢复；工程不是任务评价，工程权重不作父模型。

本合同**尚未分配正式用途，不是自动接力**。固定F5第1节只把剩余250留给无法复用Control时的对照补训；该对照已成功复用，因此需要明确将这250改分配给本新单变量课程。工程累计次数无上限不替代这个决定。

## 固定的课程与唯一因素

| 项目 | 合同 |
| --- | --- |
| 新父模型 | 官方`haofuly/SLA_base@5bbdf3012ab643554aa2eb83ddeae9ace3dce476`，fresh参数、新Adam/EMA |
| 禁止的父 | R4、原F5/F4/其他失败端点、工程STEP0004及其Adam |
| 数据 | 原20条M_FREE蓝色HOLD / 1419窗；原BANK2000、slot keys、RGB、mask、真实标签和0.25 state dropout |
| batch/计算 | B64/micro64，原BF16/FP32路径、完整JIT/donation、2批异步预取 |
| 可训练/冻结 | 原VLM LoRA + Action Expert + target IO；其余VLM/SigLIP/WBC/L1/PD冻结 |
| 原目标 | full32 FM + 相同CLOSE16的10步生成P10端点Huber，scale5mm，原有效行归约 |
| 唯一新因素 | `g = g_FM + stop_gradient(min(1,.25*||g_FM||/max(||g_aux||,1e-30)))*g_aux` |
| 更新语义 | 原全局clip1、AdamW、EMA0.999、2K学习率日程与100步warmup；一次逻辑批一次更新 |
| 终点 | 250正式更新；完整0/100/250；不自动500、1K或其他臂 |
| 资源 | Hopper单H200/12CPU/225GB/最多1小时，现役owner/PBS admission/Journal |

0.25来自原F5事前梯度目标比例，1为原λ上界，不从任务输出选系数。资格源`v92_progress_balance.py` SHA256锁定为 `f8093fd8e123601e2d0fab48a462971d67aefc6ded6f1d1a761af4ecb794c1ca`，正式直接复用，没有加入A2/RTC、Teacher相位输入、动作投影、夹爪锁定或新loss。Actor仍未新增上一实耗命令通道，该变量单独保留后继研究。

普通FM基线复用原严格λ=0路径已验证的Control0/100/250；250 seal为 `1dee5c67ae7733517464279ba3e0e86cfd281fa49663b0bf0ae5a4cdeda46f48`。原F5固定λ=1负结果作为额外历史机制比较，保留图融合数值路径变化和单训练seed的限制，不将两条新图称逐元素相同。

## 固定离线评价：最多96次新前向，零新增物理

新100/250 × 原固定24/额外24，共96次；复用当前相同资源配置下的Control/R4输出及封存packet/实际noise，不重复已完成240次评价。保留每次START/COMPLETE和失败/技术中断。使用同一raw参数而非按成绩选EMA，原streamed Provider、codec、`F5_60_CURRENT_MATCHED`与原G40/H40首缝评分；GPU共享许可沿用，但现场余量和所有者重新核验。需要跨版本重建的基线须先登记，不能静默增加96额度。

这些是TRAIN机制面板，不是独立DEV/TEST。沿用事前门：CLOSE误差相对匹配Control下降至少25%、绝对门4.4672958mm、正确闭合方向、DIAG06/11改善、额外面板改善、无新增非jaw违规、接近/抬升非劣（原0.1mm TCP /0.05mm jaw容差）、两个面板HOLD均6/6。raw、G60敏感性及假设Governor参考分别报告，不用重评分覆盖raw。100/250均预先固定，不因某个窗口结果重选行、噪声或参数。

即使全部离线门通过，仍不因此授权原生。原A_FAST的6卡/每族、80mm方向移动、20mm抬升、1s保持、无接管与原保护，以及独立A_GATE12+12/direct-selected跟踪资格保持。没有包含新的GQ、Teacher、Student/R4、接触、Recovery或RL物理样本。

## 资源、实现与派发边界

正式更新从1000变为最多1250（五条独立250课程）；F4+F5修复总量仍不超过原1000，仅将最后250的用途从fallback Control改为本候选。离线尝试从458最多到554，原缺完成1次保留；工程36/历史26不变。原Hopper A20h/总80h、总320GPUh、项目余额、deadline均不变。

原正式存储门为至少**60GiB**，且覆盖完整0/100/250状态与原20GiB在途预留；不降低。已关闭工程冻结副本合并只保留相同字节的完整checkpoint，不将候选空间当实际空间；现场准入仍按df实值。队列/运行状态未知不重复提交，健康任务不打断。

现场输出路径修订：源数据/代码继续保留原hpctmp，新增完整checkpoint输出放到已存在的个人scratch空间下独立版本目录。`/scratch/e1192548`的plain `df -B1`账户视图为1TiB、可用约262GiB；深层目录或`--output/-P`可能显示全局PB池，不能用作个人余量。准入查询账户根并核验输出目录与其同一文件系统、同UID，保留原60GiB门和在途预留。原owner根仅在取得正式分配后建立一个明确记录真实NFS位置的控制别名，既有`*/ACCEPTED_ACTUAL.json`发现逻辑仍只看到一个作业；不宣称节点本地存储、不创建新调度器。当前物理胶囊及控制别名均不得提前创建。

冻结副本合并的三次技术停止均发生在Journal/数组替换前，实际释放0。现有scratch空间满足后继需求，该清理不作为训练前置，不再为了扫描系统会话进程的fd改变权限或继续放宽检查。

已准备 `v92_balance_formal_worker.py` 与 `v92_balance_formal_submit.py`，正式更新与工程更新独立记账，后台PBS接收后立即切换Core工作。提交入口要求真实 `F5_BALANCE_FORMAL_ALLOCATION_ACTUAL.json`，其状态必须为用户批准本候选250正式更新、96次离线前向及原fallback用途重分配；缺失时必须在创建胶囊/项目扣账/qsub前拒绝。准备检查不创建作业。**当前不得伪造该分配回执。**

已准备独立命名的`v92_balance_eval.py`与`v92_balance_decision.py`，复用原Provider/评分与16项（100/250各8项）判定的CPU适配验证。CPU夹具仅复制旧F5结果到隔离目录验证路径适配，不是新的BALANCE策略推理或成绩。

每个正式apply返回即如实记COMPLETE，再判断有限值与技术门；nonfinite、mask/来源/冻结身份不一致、真实比例越界等立即停止，保留已消耗更新、完整端点及未知START。普通有限浮点差异不是新的逐元素等价阻断门。终态释放H200，再由Core独立读取并评价；无自动后续课程。

机读合同：[F5_BALANCE_FORMAL_CANDIDATE_REGISTRY.json](F5_BALANCE_FORMAL_CANDIDATE_REGISTRY.json)。原F5与本工程全部正负结果继续保留。
