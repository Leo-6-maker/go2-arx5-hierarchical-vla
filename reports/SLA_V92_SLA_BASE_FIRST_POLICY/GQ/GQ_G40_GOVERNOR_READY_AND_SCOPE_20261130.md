# G40 Governor实际参考准备与独立单卡范围

N1已经通过新API和坏包STOP；下一步优先将原Governor从假设内部参考接到真实因果状态，不继续消耗阴性F6-A端点的训练额度。

## 已完成，零新增积分/模型/优化更新

1. 对N1实际最后20个25tick命令区间，用直接API初态复算原G40每2ms内部slew参考，**500步误差全部0**；Governor对这些原20mm/s合法目标保持完整H40不变。[真实API回放](F6_GOVERNOR_ACTUAL_API_REPLAY_ACTUAL.json)。另40个极端目标只是同实际初态下的CPU假设，不算物理执行。
2. 因果快照reader只接受暂停边界最新完整post记录，严格检查版本/成功/flags/actualstep/nativeclock/消费序号/expiry/工作域；**501个实际有效快照通过，15种部分/过期/旧序号/未来步/故障等输入拒绝**。
3. 预定20查询波形CPU检查：前10个2mm目标、后10个原WORKING_OPEN目标，G40每次仅消费1个25tick atom，查询时从真实API重建参考。全部完整H40/首缝/原工作域通过。CPU预测第10次内部参考22mm，第20次42mm；这些数值不是新的物理结果。

这里关闭的是本次N1归档中的内部参考可用性问题。没有把N1场景初态拼接到旧SLA任务图像，也没有给F6越界目标做clip。任务无关的纯开闭目标仅用于接口资格，不能当Teacher抓持技能。

## 独立待分配范围

[机器可读请求](GQ_G40_GOVERNOR_FIRST_NATIVE_REQUEST.json)：**1张无接触MuJoCo卡、最多6204tick、零模型前向与训练**，沿用N1实际driver/observer/WBC、原物理阈值；5703初始化＋20次真实查询×25tick，6204尝试原坏包。每个查询完整原门前编译raw目标为可行参考，实际安装/ACK、消费和下一API实测均须记录。失败即关闭，不自动重试。

它是新的参考生成科学样本，N1用户批准明确不包含Governor，故本次只登记请求；不会将不限工程次数/GPU共享许可转作新增物理授权。取得明确单卡分配之后，还须通过完整真实服务bootstrap/typed-scope/clock/source/pinned-path CPU入口，以及新的现场独占租约，才会启动。

## 尚未解决的保护范围

本卡不故意越过whole-reference expiry；所有25tick请求仍由原完整窗口新鲜度门约束。原receiver的过期动作是HOLD，driver合法夹爪命令过期保持内部目标；两者不能冒充整机积分STOP。真正运动中whole-reference TTL故障需要独立的同步停止契约、完整入口工程资格及独立物理范围，继续并行准备，未凭N1或本请求宣称通过。

通过本卡也不自动准入接触、手臂/底盘耦合、Teacher六任务或Student闭环。它将提供真实跨query参考消费与slew证据，使后继物理保护和任务回归有可复用的因果基础。原A_FAST/A_GATE、WBC/L1、数据身份及所有失败保持。
