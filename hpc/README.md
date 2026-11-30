# HPC 包装器索引

`hpc/` 保存历史、阶段绑定的 PBS 与远端运行包装器。当前 SLA 的作业入口还包括执行分支中的 `scripts/sla/*submit.py`，不能把本目录当作当前全部作业清单。

## 当前范围在哪里

[实际 V9.6 授权](https://github.com/Leo-6-maker/go2-arx5-hierarchical-vla/blob/04ca26332828760d484fe406162338fd8267236e/reports/SLA_V92_SLA_BASE_FIRST_POLICY/V96_USER_ALLOCATION_ACTUAL.json) 定义当前允许的角色与预算，[PR #531](https://github.com/Leo-6-maker/go2-arx5-hierarchical-vla/pull/531) 和实际回执记录执行。这里不复制 GPU 占用、队列或资源开关，避免把旧机器状态当今天的事实。

已有授权范围内的执行继续由原 owner 管理；仓库整理不提交 PBS、不启动模型／仿真，也不接管已存在任务。

## 历史目录

- [pbs/](pbs/)：Stage22、Stage28–40 等历史 PBS 模板。
- [stage30_p0_import_origin.sh](stage30_p0_import_origin.sh)：Stage30 导入和来源包装器。
- [stage40_corelab_ct3_runtime.sh](stage40_corelab_ct3_runtime.sh)：当时 Corelab runtime 准备与 hold 包装器。

各入口绑定自己的阶段 SHA、gate、制品根和实际运行输入。站点路径、GPU、缓存与调度约定不能在 Vanda／Hopper／Core 之间直接互换。

## 历史资源门

整理前本页的 `PI_GATE_STATE_0071`、Hopper／Vanda HOLD 和全部实验计数为 0，属于 [原阶段历史快照](https://github.com/Leo-6-maker/go2-arx5-hierarchical-vla/blob/a718abb5a18a299e116326af59ead3ccb1db4e9a/hpc/README.md)，不是当前 V9.6 的实时状态或新增执行要求。

原包装器和历史 gate 不改写。机器本地输入按原交付身份使用，凭据、权重、私有数据、WBC 资产和原始大日志不因导航整理新增到仓库。

[代码地图](../docs/CODE_MAP.md) · [仓库工作流](../docs/REPOSITORY_WORKFLOW.md) · [当前状态](../CURRENT_SCIENCE_STATUS.md)
