# 已关闭工程checkpoint的冻结副本合并

沿用用户已明确授权的项目自有、无活跃消费者、可完整验证重建的冗余副本退役范围。本操作只合并字节相同的冻结数组，**保留所有checkpoint逻辑路径、完整参数/Adam/EMA、清单哈希与原科学身份**；不删除唯一模型、原始base、R4、数据或失败证据，不清理整个历史根目录。

受保护的唯一引用为现役命名空间 `F5-TREATMENT-FORMAL-0000-0250-01/STEP0000` 中32个冻结成员。它的COMPLETE SHA256必须为 `90f9b68338b5a9bc6589dbe0fa8c211b1f4cdbf408f4baf2264d5821eb763951`。仅处理下面五个**已关闭工程状态**的同一树路径、同一shape/dtype/长度/SHA成员：

- `F_PERF-QUALIFICATION-02/STEP0253`
- `F4-DELTA-QUALIFICATION-01/CONTROL/STEP0002`
- `F4-DELTA-QUALIFICATION-01/TREATMENT/STEP0002`
- `F5-PROGRESS-QUALIFICATION-01/TREATMENT/STEP0002`
- `F5-BALANCE-ENGINEERING-01/STEP0004`

所有既有PBS必须终态且本账号无live作业，沿用现役SUBMIT owner锁及Journal。只在Hopper项目自有同一文件系统、同一UID、普通文件、相同权限、无打开checkpoint文件时操作。先完整SHA校验、NumPy完整成员读取（包括原bfloat16视图恢复规则），再逐成员建立临时硬链接并原子替换已有相同内容副本；每次效果以现有Journal记录。已硬链接的旧F4两份按实际inode及全部链接覆盖核算，不能按目录重复计空间。

操作后全checkpoint成员再次按原reader读取，parameters/frozen/optimizer/EMA的角色、dtype/shape和全部manifest身份保持。相同且mtime/size不变的inode复用本次已验证SHA，不重复读几十GB；新路径必须指向已验证的受保护inode。此处是文件读取/完整性证明，不冒充新的神经前向或GPU冷恢复。

原正式启动门仍为至少60GiB可用空间，不降低。记录旧inode全部链接覆盖所对应分配块与文件系统净可用量变化；共享文件系统的净变化可能含其他用户活动，不能全归因于本操作。无CPU/GPU科学训练、物理积分、新调度器或新正式授权。

[小文件资格](F5_FROZEN_COALESCE_CPU_ACTUAL.json)通过不同字节拒绝、越界路径拒绝、共享两链接合并、完整四角色成员读取及损坏Adam拒绝。首个HDD夹具因映射UID为root而被原所有权保护拒绝，未触及真实checkpoint；在项目拥有的Core本地临时目录完成资格，未放宽保护。旧版 `F1-QUALIFICATION-02/STEP2` 缺少新版成员角色字段，已明确排除，不修改其历史schema。

任何未知文件效果、SHA不一致、活跃消费者或权限差异立即停止，保留Journal和原始回执，不自动重试。

首轮已完成全量SHA和完整成员读取，随后在检查自己的`sshd-session`进程fd时遇到系统权限限制；未创建Journal，也未进行任何数组替换。R2独立修订仅允许忽略**当前操作自身的SSH传输祖先进程**的不可读fd；未知工作负载、非祖先SSH或实际打开的checkpoint仍拒绝，不修改系统权限。旧完整SHA回执仅在原COMPLETE身份不变、文件mtime/ctime均早于回执且长度不变时复用，变更成员重新哈希；新链接后的inode仍指向已完整核验内容。旧技术停止和全部原件保留。

R2另被一个非祖先的闲置SSH连接拦截，仍无Journal和数组替换。现场核验其UID为本账号、root SSH父进程、title为`e1192548@notty`、sleeping且无子进程。根据该元数据与[OpenSSH上游session实现](https://github.com/openssh/openssh-portable/blob/master/session.c)（内部SFTP另设`@internal-sftp`title）将其推断为非工作负载的闲置传输。R3只额外识别这一完整组合，不泛化忽略不可读进程；SFTP、子进程、其他账号、未知父进程/应用及真实checkpoint打开者仍拒绝。新增7个反例CPU检查通过，字节替换和完整reader函数与已通过版本AST一致，未重复已完成的大文件SHA。它不是对未知工作负载的运行状态猜测，也未关闭任何SSH连接。
