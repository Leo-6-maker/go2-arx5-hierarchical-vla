# F6-A250与GQ-N1：冻结运动隔离成立，夹爪策略仍阴性；新读取API与坏包STOP通过

2026-11-30，现役PR #531，原单owner/PBS/Journal。用户已明确批准F6-A冻结Control组件、900组件前向/250头部更新和GQ-N1单卡6204tick。原WBC/L1/PD/安全条件不变，未运行F6-B、续训或学生接触任务。长期可用自主移动抓取目标未达成。

## 结论与执行偏差

F6成功把新训练对同次输入的EEF0…8影响隔离为零，但当前夹爪头未达到可用标准。250步固定CLOSE误差改善33.30%，额外面板恶化61.74%，LIFT/HOLD开度保持退化，并出现绝对开度越界。没有用Governor或裁剪改写raw结果，不进入原生。

**本次存在必须保留的合同偏差**：计划要求各阶段/任务族有放回采样，worker实际使用`rng.choice(..., replace=False)`，每格批内8个不同窗口、跨步重复。282训练窗、四阶段各4000访问、原48和头部留出episode隔离均实际通过，但不能称严格复现登记采样合同，也不能用本端点单独否定完整预登记方案。无自动补跑或追加250。

名册156次头部评价之外，旧评分入口首次遇到真实越界输出时技术退出，输出未保存；确定终态后重算一次并计账。实际头部预测157＝成功固定156＋技术1，额外1明确保留；总F6组件853≤900，未隐去此分类偏差。[详细偏差](F6_EXECUTION_DEVIATIONS_ACTUAL.json)。

## 真实H200课程与恢复

- **741994.hopper-m-02，F/Exit0**，hopper-15，单H200/4CPU/16GB/30分钟上限，实际PBS40秒。旧admission助手原期待12CPU/225GB导致已接收作业HOLD；按F6登记资源读回修复，使用同JobID和原Journal释放，未重复qsub。
- 真实工程4次更新、全状态fresh-process恢复通过；下一批loss差0、下一状态指纹相同。正式重新零输出头/新Adam，未继承资格头或Control优化器。320808参数，仅phi进入优化器。
- 正式250 START/COMPLETE，工程4 START/COMPLETE，无未知更新；0/25/50/100/250完整封存。16000头部访问覆盖实际282窗，APPROACH/CLOSE/LIFT/HOLD各4000。梯度有限，clip5/250，最大范数2.03153。
- 正式内部循环9.773秒，非首步更新中位0.626毫秒，属于**缓存上的小头训练**，不与完整SLA/H200训练秒步直接比较。360窗真实冻结组件缓存另用了672组件调用。
- 17个完整头部状态/绑定/训练记录文件共11715379字节交Core，全成员SHA校验，Core独立恢复0/100/250完整头部与Adam。零头完整float64输出逐位等于基准；无SLA权重/Adam交接。

[训练独立回读](F6_HEAD_INDEPENDENT_TRAINING_READBACK_ACTUAL.json) · [资格](F6_HEAD_GPU_QUALIFICATION_ACTUAL.json) · [正式终态](F6_HEAD_FORMAL_TERMINAL_ACTUAL.json) · [转交](F6_HEAD_TO_CORE_TRANSFER_ACTUAL.json)。

## 100/250同cache评价

原48 TRAIN机制窗不训练新头；新30为四episode头部留出。冻结Control曾见过这20episode，因此不是端到端独立DEV/TEST。所有评价与零头采用同冻结base/feature/Teacher支持mask，不把未支持后缀作为训练标签。

|CLOSE P10端点MAE，mm|同cache零头/Control250|头100|头250|
|---|---:|---:|---:|
|固定6窗|5.97518|4.97571|3.98546|
|额外6窗|2.68221|3.11078|4.33831|
|头部留出8窗|4.08518|3.49822|3.87863|

250固定改善33.30%；额外恶化61.74%；留出改善5.06%，但其完整支持H40误差4.62717→4.70557mm，不能说整个留出轨迹都改善。DIAG06误差15.6513→7.5763mm、DIAG11为13.4784→12.6716mm，改善仍有限。额外EXTRA09/11方向转为张开，Teacher要求闭合。没有只挑关键窗或均值中的收益。

LIFT P10开度误差：固定0.00047→0.20639mm，额外0.07101→0.44668mm；HOLD固定0.00015→0.04221mm、额外0.00011→0.10192mm。头部留出的LIFT/HOLD也退化。EEF0…8逐位保持只证明结构隔离，不证明夹爪保持或闭环能力。

250工作域全H40拒绝固定20/24、额外16/24、头部留出23/30；其中实际P10越界分别13/24、11/24、16/30。最大越界1.496mm。固定3窗、留出2窗仅未支持后缀越界，但其余许多在真实支持点也越界，不把问题全部归因于mask。[边界归因](F6_BOUNDARY_ATTRIBUTION_ACTUAL.json)。

当前结构`u_new=u_base+tanh(head)`限制残差幅度，不限制绝对开度；训练支持点约56.28%在2mm、29.99%在42mm附近，边界偏移值得下一轮独立研究。小头、prefix池化、状态和标签的具体因果贡献尚未分离；没有证据宣称增加因果状态或改成有界头必然成功。

[100逐窗](F6_HEAD_STEP0100_ACTUAL.json) · [250逐窗](F6_HEAD_STEP0250_ACTUAL.json) · [固定156终态](F6_HEAD_PAIRED156_TERMINAL_ACTUAL.json)。两个端点均未通过F6机制门，不事后改变门槛。

## 八次真实端到端与冷进程检查

DIAG00/06/12/18覆盖四阶段，两个独立冷进程，各请求base＋prefix＋head，**24 START/COMPLETE**。每个合成输出非jaw逐位等于该次真实base；原SLA普通infer没有融合prefix或改图。两次冷进程SLA数值并非逐位相同：baseXYZ峰差0.0230–0.0415mm，旋转峰差≤0.00448°；头部输出jaw最大跨进程差在DIAG06为0.27385mm。与历史cache的XYZ峰差≤0.09171mm、prefix特征也有差异。它们作为真实数值诊断保留，不宣称严格冷数值等价，也不因此伪造新的训练失败门。

同次请求结构隔离与跨进程数值重复性是不同结论。[汇总](F6_SCOPE_TERMINAL_ACTUAL.json) · [冷进程1](F6_END_TO_END_COLD01_ACTUAL.json) · [冷进程2](F6_END_TO_END_COLD02_ACTUAL.json)。本轮缓存评价和端到端检查均不是自主抓取回合。

## GQ-N1实际物理读取与STOP

仅批准一张`GQ-F6-G40-READAPI-STOP-01`。新driver/API与observer执行前经过固定CPU绑定。前两次服务入口分别在bootstrap范围分派、缺cases父目录处技术退出，**均0子卡/0积分**；独立日志、子注册缺失和进程终态证明确认后关闭租约，保留原Journal INTENT，修复后另建冷版本，未重复未知物理启动。

真正单卡经新独占World锁/租约执行：**1启动/6203实际积分**，5703初始化＋500原标准运动，6204尝试注入原43mm坏包。独立原始文件复核12408 API pre/post与step事件的kind/call/线程/时钟逐项对应；故障前内部双指参考23.000mm，实测22.916/23.022mm，速度−14.278/−14.302mm/s。API值是实际内部slew参考，不是用实测指位代替。

坏包没有成为新命令，真实消费序号仍147；fault前后q/v/ctrl、内部参考及时间完全不变。**STOP后0积分、0控制写入、0新安装**。planner/controller/solver/sim全部正常退出，父子租约CLOSED。旧4启动21112tick保留，累计5启动27315tick。

只通过G40新增读取API＋坏包STOP；whole-reference expiry、重规划、Governor、接触/臂底盘耦合及WBC直接selected reference仍未取得本次资格。原G40默认、WBC与物理阈值未修改。

[独立原始复核](GQ/F6_N1_INDEPENDENT_READBACK_ACTUAL.json) · [单卡终态](GQ/F6_N1_NATIVE_TERMINAL_ACTUAL.json) · [入口技术1](GQ/F6_N1_ENTRY01_FAILURE_ACTUAL.json) · [入口技术2](GQ/F6_N1_ENTRY02_FAILURE_ACTUAL.json)。

实际运行closure SHA为`9e7d448e7c98f52d1242e29eef281dcfcb6a96cdaa1950dce524c52a4d5fb14f`；spec中的4be01fae是准备基础提交，实际bootstrap冷修复由本提交的`f6_gq_n1_entry_repair.py`及现场源码封存复现，不把4be标签当作整个现场closure的Git逐文件身份。

## 实际账本与后继

|账本|本轮完成后快照|
|---|---:|
|新正式累计|1500（本轮头部250，旧1250保留）|
|新工程累计 / 历史单列|40 / 26|
|F6组件START / COMPLETE|853 / 853，900内余47|
|全局offline尝试 / 确认|1407 / 1406，旧缺完成1保留|
|GQ累计实际启动 / tick|5 / 27315|
|本轮学生任务 / 新示范|0 / 0|

853＝672缓存＋156正式头评价＋1技术头重算＋24端到端组件；不把组件数说成独立模型任务或物理回合。47余额不是新增科研设计的自动许可。Hopper作业F/Exit0，Core评价服务success/MainPID0，GPU计算进程为空；Vanda暂停。旧F4/F5/BALANCE结论与R4/base/Control资产保留。

后继先推进不新增物理/模型/优化更新的G40 Governor实际内部参考回放、STOP/whole-reference expiry/重规划完整入口准备及具体独立范围登记。F6-B与有界头修订训练不自动启动；新接触/Teacher/Student实际样本仍需相应范围。优先补齐执行资格再取得真实闭环，避免阴性端点盲目长训。
