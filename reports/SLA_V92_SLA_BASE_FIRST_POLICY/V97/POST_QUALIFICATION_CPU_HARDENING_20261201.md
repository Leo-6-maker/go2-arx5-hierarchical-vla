# V9.7 原生资格暂停后的独立CPU准备实绩

日期2026-12-01 SGT；承接`d916592a`首张D9技术失败及后继申请。当前申请仍`NOT_GRANTED`，未出现新的科学确认。本轮没有新World、积分、渲染、模型、优化器或PBS。现场已复查旧D9两个服务MainPID均0；真实资格服务inactive，旧入场拒绝服务failed，均不是在途工作。

## 1. 任务状态与本轮进展

上一轮是有实际进展的回合：真实S→T→S、一个genuine纠正、原生技术失败结算及CPU修复。本轮继续推进可独立执行的CPU工作，没有把等待确认当作活跃服务器作业，也没有重开旧World。

原首卡仍只执行6453tick/2组合/6组件，所需S→T→S→T与每卡8纠正门未通过；两F2、两臂正式训练和四自然卡仍未启动。原第一F1失败、全部消费及原生阴性记录不改。新独立F1后继申请及其DATA05重分配条件沿用原提交，不在本轮扩大范围或自动授权。

## 2. 精确输入隔离核验

已逐一核对原360个Actor包SHA及Actor ID，按真实角色保留282 TRAIN/78其他。以prompt、数组名字/dtype/shape和原始bytes分别计算当前state、双RGB、完整Actor和包含上一真实消费宽度的Actor hash。

| 比较 | 精确重复数 |
|---|---:|
| 282 TRAIN vs 78保护：state | 0 |
| 282 TRAIN vs 78保护：body+wrist RGB对 | 0 |
| 282 TRAIN vs 78保护：完整Actor | 0 |
| 282 TRAIN vs 78保护：完整Actor＋真实previous width | 0 |
| 唯一真实D9纠正 vs 78保护：以上四种各项 | 均0 |

补充元数据核验：旧360包只有**一种prompt**，D9实际prompt与之相同。因此这次prompt参与hash没有掩盖跨指令的原始state/RGB重复。RGB对是body与wrist一起比较，不是逐个相机任一相同即剔除。

按原提案state或RGB对精确重复剔除，旧TRAIN应排除0窗，八个phase/family组仍各有至少6窗，可维持拟定48旧样本分配。没有重新分配任何原评价角色，没有拟合或新建stats，也没有借此称整场景独立或D9数据已准入。

机读：`EXACT_INPUT_OVERLAP_CPU_ACTUAL.json`；原始成员hash清单留Core私有归档。

## 3. 外部消费同步的17类负例

使用已执行Student前缀的真实metadata/ACK构造错误输入，以下17类均被拒绝，且教师阶段、夹爪时钟、消费时刻和四组滤波向量保持进入函数前的状态：

- 不完整P10、9 ACK、少一interval、错误终点、ACK缺口、非接收器真实knot。
- 未暂停、正在运行、暂停时刻过期、未完整H40。
- 上一宽度不匹配、上一宽度NaN、实际发出宽度NaN。
- 教师旧commit时刻不衔接、存在未消费Teacher preview。
- accepted位置NaN、accepted四元数全零。

发现并修复了**上层交接结构检查**的NaN比较漏洞：`abs(NaN)>tol`不能作为不一致检测。现在明确要求previous/emitted宽度有限；没有改变原宽度、速度或物理安全阈值。同步函数还在改变Teacher任何向量前检查派生速度/加速度全部有限，避免拒绝之前先污染上层状态。

真实有效的6203→6453边界仍通过，教师phase/handoff/grip时钟保留、不提交虚假Teacher消费。代码只进入新的CPU目录；未热改实际运行的CODE_D9_03或底层WBC/L1。

机读：`EXTERNAL_PREFIX_17_NEGATIVE_CPU_ACTUAL.json`。这些是CPU协议负例，不是17张原生卡、模型前向或实际STOP资格。

## 4. 同状态修复正例复核

对上述最新同步器和边界检查，重新复演原时钟异常：旧已执行Teacher程序最大绝对差仍1.11e-15，原异常可复现；新同步候选在同一6453真实状态通过原完整H40/G7。原回放结果不覆盖，新增`D9_EXTERNAL_CLOCK_REPLAY_R2_ACTUAL.json`绑定最新源码SHA。

这只排除了当前已知单点的入口／数值错误，不证明真实双向交接会成功，不消除native资格，也不允许恢复余卡。真实资格后继仍需原已提交的具体样本用途确认。

## 5. 当前未完成

- 新鲜F1实际S→T→S→T及修复后滤波接续资格。
- 两张F2纠正及每卡至少8 genuine、总30–72真实Teacher P10的数据门。
- 新D9冻结Control/prefix缓存、H200两臂工程资格、J/M各250、100/250评价与自然四卡。
- R0视觉不确定性／停止时延的原生资格、后续A_FAST/A_GATE及RECAP门。

完整目标保持未完成。工程额度无限不构成这个新增后继的分配；本轮不重复提问，保留原待确认申请。
