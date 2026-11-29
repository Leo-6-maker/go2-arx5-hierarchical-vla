# 最小退役批次建议：仅V65 STEP2800的三个大数据blob

**本文件只做可审查建议，未删除或移动。** 在协调者确认不再需要旧2800精确恢复/全链payload复演，并完成三文件当前全量SHA与活跃引用核验后，可单独评审本批；不能把188 GiB大清单直接全部执行。

## 精确目标及用途

Endpoint绝对路径：

`/hpctmp/e1192548/SLA-HOPPER-ARX5-V6-20261126-01/recovery-adapt-v65-quota-20261127-01/SLA-HOPPER-V65-RECOVERY-3K-20261127-01-from-2500/run/STEP2800`

该点是V65从2500继续到2800后的有限保存/接力边界，不是100/250/500多批L0名册成员，不是1K/3K正式任务评价端点。原run terminal为`MANAGED_CHECKPOINT_SEGMENT`，step/各Adam计数/bank cursor均2800。原job **737920.hopper-m-02** 当前历史查询为 **F/0**，walltime00:32:57；其后继from2800的 **737978.hopper-m-02** 为 **F/0**，walltime00:21:55。

2800原seal SHA `d402c4347a7ce0d0005020083d09d4646f7e8c3540d999cc9d2f0bdb9814e750`，原terminal SHA `bcfb7eec414e2027443d543307d519152057f01dbf1dcebd7c2d4b789ead0313`。后继3K BINDING的previous_boundary精确绑定该路径、2800、上述两个SHA；原成功时间线保留。

## 仅建议三个成员；其余11个全部保留

下表路径都相对于上面的精确endpoint；分配块列为`st_blocks×512`，不是逻辑文件大小。

| 相对路径 | 逻辑B | 分配B | 原seal SHA-256 |
|---|---:|---:|---|
| `ocdbt.process_0/d/eaa1958c8b5d9179ed9d11ce471895be` | 123,650,048 | 165,437,440 | `86073b137c15814a4252a3ef3d5fd9863c0ddc06fa466d1d9a09eb1fffaaa6f0` |
| `ocdbt.process_0/d/cc75aced992ac13083581521279e7cc7` | 2,191,020,032 | 2,928,607,232 | `02ee4aac43f6281b3ee8f1cf3975a60bb1f88bb175027a43ee69ce35093ed30c` |
| `ocdbt.process_0/d/dcd53749941c21030c7e5b1fb550fa61` | 2,535,636,992 | 3,389,136,896 | `f5651694c433e8d64ac32798147bc0bd7c7e9ea13b626464f0fb4ccecfaddc37` |
| **合计** | **4,850,307,072** | **6,483,181,568** | **约6.03793 GiB潜在，不是已释放** |

这三个均为caller e1192548拥有、nlink=1的独立inode。其余11个小成员（`_CHECKPOINT_METADATA`、`_METADATA`、`_sharding`、array_metadatas、两个manifest及小OCDBT状态/索引blob等）全部保留；本次已实际读取这11个字节并与原seal逐一匹配。3个大blob只核stat和原seal，**当前全量SHA重读尚待协调者执行**。目录外的原seal、BINDING、TERMINAL、JOB、代码、日志、原消费/训练账本和失败记录也全部保留。

## 后继完整3K已经独立恢复的证据

保护的Core目录：

`/mnt/local/hdd1/UserData/liuyu-nfs/Projects/GR00T-WBC/WM02/sla-v65-step3000-crosssite-20261128-01`

其`CPU-ENDPOINT-READBACK.json` SHA为`6c33fdfe47543ac7d6dacfa83a775e3a5a0f11e8367a9e6a63a422545632b586`：`complete_training_endpoint=true`、`rng_restored=true`、四个Adam计数均3000、35个参数leaf，绑定3K seal `6def8f651196a0e5f07bb4e4f99a5c7c5edd2cd5f5f3690d7d47eb847f39dea5`、terminal `0d704535f176756a30bd2e406d0924290a1122b343153cc1f17805b2010e838f`及原R4父。

`FINAL-HOPPER-READBACK.json` SHA为`2ac352ddec2953a242a2be608c38e20bd37b7c1ab3d3e64d7880245006c83523`，记录1K→1800→2200→2500→2800→3000的完整已执行时间线、3100实际付费更新（含100未封存实耗）及最终737978 F/0。该证据为已发生的独立完整恢复；本次没有再恢复模型或调用优化器。执行清理前后仍须重新核存活3K和R4的可读性及必要模型入口。

## 活跃消费者和无法完全读取的FD

当前本人队列为空；在可读取的本人argv、候选目录FD和已知当前配置中，没有观测到这三个blob被消费。后继3K BINDING保留2800的历史文字/哈希引用，是已关闭的恢复血缘，不能单凭这段文字当现役消费者。

但以下3个本人进程的FD目录由系统拒绝：

| 精确路径 | errno | 实际进程性质 |
|---|---:|---|
| `/proc/716476/fd` | 13 / EACCES | `sshd-session`，本次只读登录会话；UID均22182，sleeping |
| `/proc/3284669/fd` | 13 / EACCES | 另一本人`sshd-session`；UID均22182，sleeping |
| `/proc/3767367/fd` | 13 / EACCES | 本人`(sd-pam)`会话进程；UID均22182，sleeping |

它们不是已观测模型/训练进程，但不能据此断言隐藏FD绝对不存在。PID为该次快照，后继需重新观察，不复用已消失PID作活跃证明。原始行中status/uid/gid/errno完整保留。未知引用仍按保留处理，不修改ptrace、系统权限或会话以消除这个限制。

## 退役后果与操作边界

若这3个文件退役，2800不再是可恢复的完整checkpoint，原全链payload复核/从2800重启不能继续原样执行；不得声称所有原始中间state仍在。应以外部退役journal保留原SHA、完整历史终态和保留的最终3K状态，未来读取终态独立恢复证据。R4与其递归预训练/有效数据/代码依赖、V65完整1K/3K及当前V8必要对照都不动。

建议协调者最小冷流程：重新查job/owner/队列和消费者 → 对3个精确成员真实全量SHA核原值、确认独立inode/没有新引用 → 再核R4与保护3K状态读取 → 在明确有效清理授权内只删除这3个payload文件 → 保存外部退役回执，原metadata不修改 → 重新读取R4、3K与原配置并用同文件系统`df`核实际释放。**本子任务没有执行任何删除步骤。**

## 回执与可复用入口

- [只读Hopper精确原件](V8_MINIMAL_STEP2800_HOPPER_SOURCE_ACTUAL_20261129.json)，SHA `d9999dcf44019f5d6f8575b03713b626206f77ba6cbf419f70255f4d7b2b470c`
- [Core完整3K后继证明读回](V8_MINIMAL_STEP2800_SUCCESSOR_READBACK_ACTUAL_20261129.json)，SHA `4be8ce4a85e9acdf9f836e57dad32a0eaf01b2c679514bd4d03f79416a34b921`
- [只读最小检查脚本](../../scripts/sla/v8_minimal_retirement_readback.py)，在Hopper的`bash -l`中经stdin运行；无删除、移动、模型/优化器/PBS提交入口。

本批当前`deletion_ready=false`，删除/移动/模型/优化更新/新PBS均0。
