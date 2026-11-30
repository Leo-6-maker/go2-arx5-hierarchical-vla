# 首张G40 Governor实际API无接触卡通过

用户已批准061e178d登记的`GQ-G40-GOVERNOR-API-01`。现役PR #531/单owner；执行基础提交`f8a62a206e2d350123277350b5c4332f333c1bb9`，现场精确closure SHA `a0990580fca78ae805975946126d6f7c680b23328dda81d940ad5295c6dbbd9b`。没有新GPU模型前向、优化更新、Teacher/Student任务或训练示范。

## 真正执行结果

新独占World租约，现役registry/Journal一次派发`wm02-V92-G40-GOVERNOR-NATIVE-01`，实际**1启动/6203积分**，上限6204。5703原初始化＋20查询×25tick；6204尝试原43mm坏包。71.84秒墙钟，服务success/MainPID0、全部子进程退出0、父子租约CLOSED。

- 前10查询的raw目标2mm，后10查询为原WORKING_OPEN。每查询在真实暂停边界读取最新完整API、核验实际步/时钟/前耗序号/flags/expiry；用实际内部双指slew参考和上一真实消费命令编译完整H40，原门后安装，真实消费1个25tick atom，再重新查询。
- **20真实安装ACK、20实际消费atom、12408同线程API pre/post记录**，逐一与实际step时钟对应。独立复算每2ms内部参考，最大误差`3.469446951953614e-18`m。
- 双指最大实际行程**19.4798/19.4802mm**；故障前实测速度**39.9858/39.9963mm/s**。原0.5mm运动阈值检查整段最大位移，因为波形返回开放端；故障前仍要求真实速度≥1mm/s。该无接触新波形不是旧N1净终点位移比较，CPU阶段已明确。
- 坏包未接受为新命令，序号仍147；fault前后q/v/ctrl、native时间和内部参考不变，**0后续积分/0新ctrl写入/0新安装**。
- 原N1合格driver/observer哈希完全相同；G40、机械范围/工作域、8N motor cap、PD400/3、250mm/s实际速度STOP与原全身/接触/限位保护不变。WBC/L1未改。

[原始单卡终态](GQ_GOVERNOR_FIRST_NATIVE_TERMINAL_ACTUAL.json) · [独立raw API/ACK/消费/STOP回读](GQ_GOVERNOR_FIRST_NATIVE_INDEPENDENT_ACTUAL.json)。原终态继承的`QUALIFIED_INVALID_PACKET_ONLY`及复合字段是旧N1审计标签；详细新Governor20审计和独立报告明确只增加本张无接触参考生成资格，不宣称全部Governor/TTL/接触资格。

## 资格与可用任务的边界

这是第一份以真实内部参考输入、真实跨查询安装/消费和物理运动确认的G40 Governor证据。它解决了原先只能在假设参考上算CPU合法性的缺口；生成参考与raw目标始终分开记录，raw EEF前九通道不改。

这些是任务无关开闭目标，首点相对raw目标可有约38mm的预期限速延迟；没有证明这一延迟对抓取意图可接受，更不能修复F6的错误开闭方向或绝对开度越界。F6-A仍阴性，不因本卡通过晋级，不启动F6-B或新SFT。

**whole-reference TTL真正整机STOP、接触、臂/底盘耦合、Teacher完整任务回归及Student闭环仍未通过本卡。** 正常全部请求均在原25tick完整新鲜度窗内，不能把未到期运行或receiver HOLD当作运动中过期停止。后继首先准备TTL同步停止的独立工程/科学范围，然后在具备相应资格后推进接触与原任务回归。

## 完整分母

旧GQ5启动27315tick＋本卡1启动6203tick＝**累计6启动33518tick**。本卡没有技术中断或重试。原两次N1服务入口0积分负结果保留。formal累计1500、engineering40/历史26、offline1407/1406（旧缺完成1）均不变；本卡模型调用/更新/新增TRAIN为0。

CPU准备前两版及修复都在未注册、无真实物理启动的目录保存：全服务bootstrap范围、真实consume返回结构、回到开放端点的运动判据在CPU实际body夹具复演中核验后才使用新版。夹具内的ACK/积分是显式stub，不算真实控制证据；真实证据来自上述唯一原生卡。
