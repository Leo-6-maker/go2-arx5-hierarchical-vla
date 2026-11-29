# V8权重退役只读审核：旧中间状态可形成候选，尚未删除

2026-11-29 SGT。执行基线`c2e14fb912a1536643e0fe8fb979f2490b7d0b91`。按协调者的V8保留优先指令，检查本人项目中已知V6.5、V7-A、B6、FE目录；未扫描其他用户目录，没有删除、移动、模型加载、优化器调用或PBS提交。现役R4及递归预训练/数据/代码依赖、必要负对照和分区反事实保留。Core新5K冷副本正在由协调者交接，未纳入候选或重复触碰。

## 实测容量与候选层级

按`st_blocks×512`统计，使用`st_dev+st_ino`去重；本次所读1520个payload成员的`nlink`均为1。不同文件系统的容量不能互相代替。下表为**待后继核验的上界**，不是已释放量，也不是删除批准。

| 所在盘/分类 | 组数 | 原文件数 | 唯一物理分配B | GiB |
|---|---:|---:|---:|---:|
| Hopper scratch：V65资格及中间端点 | 19 | 398 | 92,161,282,048 | **85.8318825** |
| Hopper hpctmp：V65中间端点 | 11 | 155 | 71,315,030,016 | **66.4172974** |
| Hopper hpctmp：B6资格/100步/恢复资格 | 4 | 56 | 25,924,493,312 | **24.1440659** |
| Hopper hpctmp：V7-A两臂250步中间端点 | 2 | 28 | 12,965,380,096 | **12.0749512** |
| **Hopper旧中间候选合计** | **36** | **637** | **202,366,185,472** | **188.4681969** |
| Core HDD：旧V65-300、B6-100两臂及B6资格完整副本 | 4 | 见逐文件清单 | — | **18.0643229** |
| Core HDD：V65/V7-A/B6八组重复推理导出 | 8 | 见逐文件清单 | — | **13.6493568** |
| **Core旧中间/导出候选合计** | **12** | **296** | **34,052,304,384** | **31.7136798** |

Hopper完整审计人口为51组、889个payload成员、**238.2029648 GiB**；Core明确命名目录完整人口为28组、631成员、**75.2089992 GiB**。候选之外仍有必要机制/负对照端点。以前已经释放的R1/R2及262.51 GiB scratch旧工程试验权重**没有重复计入**。

## 具体候选及删除后果

逐组绝对路径、逐文件绝对路径、逻辑大小、物理块、device/inode、nlink、uid、mtime及原seal预存的每文件SHA均在[精确候选清单](V8_CONDITIONAL_WEIGHT_RETIREMENT_CANDIDATES_20261129.json)。没有使用整个目录的`du`大小冒充权重可释放量，没有列为删除训练代码、配置、原始示范或失败实验记录。

Hopper重点是：

- V65 1K的资格2步及100/200/250/300/400/500/600/700/800/900步；原1K末端保留。
- V65后继3K的1100–2900中间保存（scratch段1100–1800，hpctmp配额接力段1900–2900）；完整3K末端保留。
- V7-A Control/Treatment各250步；各500步必要负结果保留。
- B6两臂100步、共享锚定资格2步、100→250恢复资格101步；两臂250步必要机制对照保留。

清理这些完整中间状态会丢失该中间步的Adam/RNG精确恢复和相应真实梯度回放能力。原100→101、250→251、500→501旧L0计划只是历史用途，不自动等于当前活跃消费者；若协调者仍需要其中某个端点做V8机制对照，应从候选中移出。不能仅因已有最终权重就声称中间恢复用途不存在。

Core的八组推理导出各约1.70617 GiB。虽然保留了对应完整训练端点，但本审计没有新做这些Dense导出的完整重建与推理比对。需先用受保护完整端点恢复、重导出、逐数组/完整推理身份核验并重绑定现存消费者，才可退役导出副本。原分区反事实四个组合及其必要源身份不列候选。

## FE：已完成只读数组重建，仍不直接退役

Core FE250、FE1K的两个原始ABI provider，各29个数组都已真实读字节核SHA。每个provider的**21个共享Expert/LoRA数组与R4完全相同**；8个私有IO数组合计8,664,192 B，必须保留。用保护R4的21个数组SHA和原8个私有IO SHA按原顺序组合，精确恢复原provider的aggregate推理身份：

| Provider | 原始/重建identity SHA | 可去重共享块GiB |
|---|---|---:|
| FE250 | `375a6295c934aa8b1f77bfc81a99d67e7178f3ccb2b4aa26c1905bce9fc3a809` | 1.6980743 |
| FE1K | `00a91f92af72221911e23350bc25db38e5ab5fe17deb745e3fb63bd8fc9c4213` | 1.6980743 |

两个导出的共享副本合计**3.3961487 GiB**，与上面的Core旧中间候选不重叠。该项只完成了**数组字节与推理身份的只读重建**。没有创建独立私有IO包、没有切换reader/路径、没有重建完整Adam/RNG训练状态，也没有新运行模型输出。因此它仍是条件候选，不能直接删掉共享数组、整个provider或FE完整checkpoint。

FE100/250/500/1K/5K及新5K交接所需状态明确保护。其余FE2K/3K/4K、旧资格端点也仅列为`FE_RECONSTRUCTION_REQUIRED_NOT_DELETE_READY`，不混入188.47 GiB旧中间候选。协调者正独立完成私有IO＋R4引用的真实materialization/读取与原始推理比对，最终采用其更强回执决定是否可退役。

## Core的root UID是挂载映射，不是越权归属结论

精确项目目录的caller为UID2009；目录和payload显示0:0、mode777，`findmnt -T`为：

`/mnt/local/hdd1 /dev/sda2 fuseblk rw,nosuid,nodev,relatime,user_id=0,group_id=0,allow_other,blksize=4096`

这些目录的本人实际读取/搜索、目录写权限及父目录写权限均为true。没有修改挂载、权限或ACL。仅凭`st_uid=0`不能断言属于其他用户，也不能断言本人无权限；项目归属应由明确命名路径和原创建/封存/冷恢复回执共同证明。只读V2原记录中的保守UID阻塞被后继挂载事实澄清，V5采用`OWNERSHIP_BY_PROVENANCE_REQUIRED_MOUNT_UID_IS_NOT_DECISIVE`，原回执没有改写。

## 活跃引用、原seal和仍未闭合的条件

- Hopper本账号实时`qstat`为空。首轮观察到FE5K交接进程引用SEGMENT5000/run，后继快照该进程已不再出现；这不授权清理该必要端点。
- 对可读的本人进程argv、文件描述符和显式项目脚本/配置检查，未观察到候选payload的打开引用或直接路径消费。Core读到4个本人长期服务脚本，源码没有引用本批候选根；它们并未因此被停止。
- 部分本人进程的`/proc/*/fd`访问被系统拒绝，且未来/跨项目恢复引用没有穷尽。状态保留为未知，不能写成“完全没有消费者”。未知引用继续保留。
- 所有889＋631文件都有原checkpoint/provider seal中的预存SHA，seal自身此次重新读回并哈希；**本次没有为238＋75 GiB所有payload再次全量读字节**。因此原seal列表可作删除前绑定，但不等同于新的完整payload一致性证据。
- 原配置/回执中的路径文字作为历史引用单列保存，不自动视为活跃消费者；必要科学控制、有效后继恢复和真正活跃配置必须继续保护。
- 硬链接按inode去重；共享extent/reflink未被FIEMAP另行证明。即使候选全部通过，实际释放仍以删除后的同一文件系统`df`变化核实，不能把逻辑文件大小、共享池空闲或扫描块数当已释放容量。

保护R4 provider为`/var/tmp/sla-interface-v1-e0.zR0vKd/v6-retention-20261126-01/R4_STEP0200_PROVIDER`，manifest SHA为`e825a48ed540b5d4d6c3623da24ac56d5aa3b51f2bf3aa488b313f21e044da5e`。R4 inference identity为`3eae531b9a0bea5cf2da8f3e19ebf77bb3ac152d9db0cd96a57b49210f7245e6`。其中foundation/frozen/state/action/tokenizer等外部身份有opaque SHA，不能仅由本目录反推所有磁盘locator；它们及原始预训练、R4完整父状态、有效数据、代码/回执依赖均不在本候选范围，未闭合locator必须保留。

## 安全后继入口与当前结果

[只读复用脚本](../../scripts/sla/v8_retirement_audit.py)支持`--site hopper`或对Core逐个明确指定`--root`；Core fuse映射目录另加`--read-root-owned-explicit`只允许读取，绝不授予删除。`--verify-provider-reconstruction`可重新真实核验29个推理数组，但不会恢复模型或训练。脚本只向stdout输出，可从SSH stdin运行，不必在服务器落代码；无递归删除、移动、写挂载或提PBS入口。

下一冷操作应是：按候选清单逐组明确仍需保留的科学控制 → 核所有当前/后继消费者及真实权限/挂载事实 → 重新核原seal与payload → 若保留替代则先完整重建和真实reader验证 → 确认旧owner/作业终止、路径重绑定 → 在另行明确授权的清理步骤才删除**清单成员文件**，保留代码/配置/哈希/失败证据 → 实测该文件系统容量和消费者。FE必须先有独立compact IO＋保护R4的读取/推理证明；完整训练state另需Adam/RNG/cursor恢复证明。

当前已释放**0 B**，删除/移动文件**0**，模型/优化/PBS/物理调用**0**。所有组`delete_ready=false`，本报告没有把候选审核冒充已执行清理。

## 权威原件

- [Hopper最终seal绑定只读清单](V8_HOPPER_RETIREMENT_SEAL_BOUND_READ_ONLY_ACTUAL_20261129.json)，SHA `adff5d9233138e1f4dc4c507b6b839244b2197f28db09831cf7d9773a9dd7608`
- [Core最终seal绑定只读清单及挂载事实](V8_CORE_RETIREMENT_SEAL_BOUND_READ_ONLY_ACTUAL_20261129.json)，SHA `4e755ded1dd0e12db25b84bf185b79cd750fe98611a8bd73470eca4055b5bf2d`
- [FE250/1K真实数组读回重建](V8_CORE_RETIREMENT_READ_ONLY_V2_ACTUAL_20261129.json)，SHA `bc2703611dc0259d547b1c5a3d60680d46207c171298fbe6c26bd80122066ce8`
- [逐文件条件退役候选](V8_CONDITIONAL_WEIGHT_RETIREMENT_CANDIDATES_20261129.json)，SHA `d784bc6bc4d62877513590e6a2d06f71884efa5479a7d61a7fcf97b14e782984`
- 最终审计代码SHA `c4cc0d4bf3b28f0988850f7a1851e92095e8e83767369e23e796b904b84ad631`
