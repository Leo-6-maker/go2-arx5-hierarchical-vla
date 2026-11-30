# V9.7 实际CPU准备与待批准科学条件包

2026-12-01 SGT；父执行提交6edd35ed；同一#531 owner。**本次没有新增神经网络调用、参数更新、World、物理积分、渲染或PBS。** 原Goal仍blocked，旧V96余卡暂停；不冒称已切换Goal或批准V97。

## 1. 结论

1. 同状态Teacher候选生成具有实际可行性证据：六个精确原生状态／真实观测join，原Teacher六个完整H40通过原门。**零实际消费纠正标签**，仍需新鲜连续World的真实双向交接资格。
2. 已有视觉几何risk还不适合实控。三次历史碰撞前都能出现shadow警告，但误报高、末段仍漏报、误差界和真实停止提前量未验证。不能用这些CPU结果解除原危险探索暂停。
3. F9动作数学原点稳定性和七方向latent梯度已通过合成fixture；**没有运行真实head网络、优化器或H200资格**。下一科学比较应在同数据上仅改变非jaw残差开关。

## 2. R0实际分母与限制

`R0_CPU_ACTUAL.json`：8自然回合580查询、20Teacher回合静态Oracle。原完整compile_link的预消费P10＋当时实际EEF跟踪offset构成shadow预测，不回写参考；真值只在预测生成后作评价。

| 指标 | 实测 |
|---|---:|
| 当前视觉蓝色候选集可得 | 497/580 |
| UNKNOWN | 83/580 |
| 候选集最近真值误差：中位/P95/最大 | 7.540/32.406/53.177 mm |
| 未验证20mm余量：TP/FP/TN/FN | 2/151/343/1 |
| 三个旧碰撞的首次报警提前量 | 2.888/7.282/9.612 s |

最近真值的候选只用于**事后候选集覆盖**，部署阶段没有GT来选它，不能宣称视觉定位P95达到此精度。大量FP与旧F7碰撞最后P10的FN说明不能只汇报“3/3有早警”。目标运动估计、动态跟踪残差界、视觉可靠误差界和实控停止延迟均未取得资格。

已验证腕部capsule与TCP同刚体；机器人几何／仿真相机标定可使用。机身rig矩阵最大绝对差0.000691826（矩阵含旋转与平移，不当作纯mm误差），腕相机2.331e-15。新增底座／关节／历史状态仅做来源审核，未加入Actor；selectedpolicy身份未因此导出。Teacher20只有几何Oracle，不冒充20条新视觉预测对照。

## 3. D9候选实际结果

`D9_CPU_ACTUAL.json`：V96 DATA01(F1-G03)、DATA11(F2-G02)各query16/24/40，总6点。二进制journal长度帧→原parse_state；包SHA与对应INPUT_META一致，真实EEF观测和完整10×25tick ACK／previous command join通过。

实际记录包括qpos/qvel/ctrl与接触；重建使用原状态读取和mj_forward，禁止积分。原Teacher源SHA `6396fad5ca8732f101a464a1c34c51bc4f7cf24317b0a11e41a3b51294365695`，六个候选fullH40通过；**candidate_executed=false、real_supervised_P10_labels=0**。

完整WBC/MPCselectedpolicy与步态／滤波历史恢复未证明，不teleport／重启旧World。新live handoff尚NOT_RUN。状态机合成验证覆盖Student→Teacher纠正来源、Teacher continuation分离、近场sticky Teacher、STOP终态、旧World/未批准范围拒绝；这不是native资格。

新D9协议要求在远场多次真实Student→Teacher访问，不能把一次Teacher接管后所有续段都叫student-visited correction。拟每卡至少8个真实Student前态纠正；不足则保留数据而不训练。

## 4. F9合成数学实际

`F9_SYNTHETIC_MATH_CPU_ACTUAL.json`：CPU JAX float64、合成2×40×7 latent；零残差loss=0、原点gradient有限、M七方向非零、J运动导数严格0；两组初始预测和jaw梯度一致，masked NaN目标不污染loss。合成M/J loss均0.6446336535025172。

这是SE(3)径向tanh／小角度稳定展开／物理loss的fixture。`real_head_initializations=0`、`real_head_network_calls=0`、`optimizer_updates=0`，不能替代真实736024参数头的训练或恢复资格。

## 5. 固定提案与实际资源

已使用真实Teacher spec/result验证源为TRAIN/M_FREE/原成功，固定新F2-G01（排除G00/G02与critic留出后首个合格既有成功）。REGISTRY固定七身份、旧未启TRAIN槽映射、互不重叠seed；保留六critic heldout和三G00。新源／reset只是新鲜World配置来源，不重演已停止World。

拟申请：D9三＋F9自然四，共7启动／249921tick／600组合／1800经验组件；F9-J/M各250；固定离线900。正式500从独立条件M1储备2000明确划拨，基础7000→7500、条件未分配2000→1500，合计9000不增；不侵占REC_HEAD或B_M0/C0。固定5700→6600。**这些只是提案，actual科学分配仍false。**

现场只读检查：Core旧V96单元inactive/MainPID0，旧租约CLOSED；MemAvailable约43.66GiB，HDD可用约411.72GiB。两张GPU仍有他人IsaacLab任务，未干预；共用授权保留，但本次未用GPU。Hopper epoch1796057874.219744，本账号qselect返回0、live列表空；scratch可用27408203776字节（25.53GiB），未提交PBS。共享容量不冒称个人项目余额。训练入口仍须在获批后重核资源／余额。

原累计formal2500/7000、fixed2364START/2362COMPLETE of5700、8自然190265tick/580组合/1350组件均不增加。Vanda暂停。没有删除历史数据或建立第二调度器。

## 6. 交付与仍未完成

- PLAN、RUNBOOK和机读REGISTRY为待批准条件包；CPU源码及三个实际JSON可复核。
- Core私有源绑定、原始状态/RGB/物理证据留在现场，公开只汇总身份/hash。
- 仍未完成：真实连续World双向交接、真实纠正标签、冻结Control/prefix新缓存、真实head/H200资格、两臂正式训练／恢复、匹配评价及四卡原生结果。
- 下个实际效果动作必须以一次明确的V97科学范围批准为前提。附件末尾明确新分配尚未批准；不将长期工程或GPU共享权限偷换为这次新科学权限。
