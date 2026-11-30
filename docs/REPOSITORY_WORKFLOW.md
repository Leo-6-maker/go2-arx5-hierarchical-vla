# 仓库工作流 · 2026-11-30

`main` 是整合与发布入口。当前计划和执行栈通过独立分支及 PR 保持来源清晰；日常维护使用普通分支与 PR，保留并发提交及原实验身份。

## 一次改动怎样完成

1. 读取 [START_HERE](../START_HERE.md)、[当前状态](../CURRENT_SCIENCE_STATUS.md) 和 [AGENTS](../AGENTS.md)，确认改的是导航、科学定义还是运行实现。
2. 记录当前 base SHA，在独立管理 checkout／worktree 或 Git tree 上准备有限改动。
3. 选择直接覆盖所改内容的验证。文档修改核对路径、链接和来源时点；代码修改验证具体接口风险。无需为导航改动启动整个训练或仿真栈。
4. 发布前复核 base／head 和并发变化，通过普通提交和 PR 交付；远端结果回读，未知写入结果先查实际状态再重试。
5. 合并与运行端采用分别处理。实验执行继续使用其完整固定 source SHA／bundle 与原角色回执。

## 当前分支关系

- `main`：整合基线；本次导航整理从 `a718abb5` 开始。
- `docs/sla-v9-base-multisource-goal-20261129`：[PR #530](https://github.com/Leo-6-maker/go2-arx5-hierarchical-vla/pull/530)，V9.6 固定计划为 `1b8072ae`；其 base 是 V7 执行分支。
- `experiment/sla-v9-base-multisource`：[PR #531](https://github.com/Leo-6-maker/go2-arx5-hierarchical-vla/pull/531)，当前执行审计入口；其 base 是计划分支。
- 本次独立文档 PR 以 `main` 为 base；不把上述实验栈合入 main，也不重定向正在运行的 checkout。

各分支的文件可能不同；固定文件引用使用 commit URL，实时进展用 PR／分支 URL 并标明会变化。不要仅凭较大的版本号或文件名中的 `CURRENT` 推断最新状态。

## 科学记录和运行边界

原成功、失败、STOP、UNKNOWN、缺完成调用和全部消耗保持可追溯。新的批准记录可以允许后继角色，但不能把旧阴性、旧关闭角色或已发生的失败改写成通过。当前科学与安全合同从具体固定协议和实际授权读取，导航页不另造规则。

保持原 #531 单一执行 owner、封存 source bundle、既有 Journal／租约与运行路径。维护分支不在活跃胶囊内拉取、切换、热修改或接管作业。对现有已批准工作的读取不需要因整理再次申请逐卡批准。

## 分支和制品的保存

采用普通 feature／docs PR；不强推、不改写历史，不因“过期”字样批量删除分支、权重、数据或报告。原文件位置可能是封存 manifest 和外部回执的引用。

2026-10-28 的六分支退役 helper、其 `--apply` 示例和候选集合属于 [当时的工作流记录](https://github.com/Leo-6-maker/go2-arx5-hierarchical-vla/blob/a718abb5a18a299e116326af59ead3ccb1db4e9a/docs/REPOSITORY_WORKFLOW.md)。它们不是今天的分支删除指令；新的具体退役范围需根据当前依赖单独判断。本次整理仅建索引，未执行该 helper。

## 验证如何报告

区分本地静态核验、GitHub 文件回读、CI 运行与科学资格。`.github/workflows/cpu.yml` 配置在 push／PR 时触发 CPU 检查；具体结果读取对应新 commit 的 run，未完成则写 pending／not run，不能以 PR 可合并替代测试。

科学和操作历史继续分别从 [Issue #11](https://github.com/Leo-6-maker/go2-arx5-hierarchical-vla/issues/11) 与 [Issue #47](https://github.com/Leo-6-maker/go2-arx5-hierarchical-vla/issues/47) 追溯；新报告保持简明，引用固定原件，避免把长日志重复写入首页。

[仓库指南](REPOSITORY_GUIDE.md) · [整理记录](maintenance/2026-11-30/REPOSITORY_NAVIGATION.md) · [旧工作流全文](https://github.com/Leo-6-maker/go2-arx5-hierarchical-vla/blob/a718abb5a18a299e116326af59ead3ccb1db4e9a/docs/REPOSITORY_WORKFLOW.md)
