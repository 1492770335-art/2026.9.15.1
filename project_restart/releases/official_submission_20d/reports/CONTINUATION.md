# 仅赛题数据重建进度

已完成20天数据和60个原始日数组的全量核验。五个原版16天组件（BookNet、压力、价差、多尺度GRU、动态因子网络）已训练完成，权重与日志在 results/source_rebuild/。这些只是组合中的组件，不能当作最终提交或最终分数。

K16 的原版三种子、九成员路由已完成训练，仍只用日期0–15；已完成20天原始官方评测，混合口径0.37404827313683253，后4天样本外0.2930804112967629。执行的是原发布 `reproduce_restart_k16.py`，训练轮数、优化器、顺序及损失保持原配方。增加了轮末检查点，保存模型、优化器、CPU/CUDA RNG 和损失。恢复与连续训练逐参数一致的工具测试通过。此前无轮末保存的会话已中断，重跑后的第一轮已实际保存。运行日志见 local_runs/source_rebuild/k16_16d.log。

外部数据被用户明确禁止。已跟踪 FI-2010、LOBSTER 及事件链和条件等待层的间接派生路径。domestic_only_policy.py 对外部训练入口明确报错，对待移除的推理修正使用无增量路径，并阻断对应文件和网络访问。该策略不等于整条链已审查通过：相关历史参考缓存还必须重建，不能以旧预测或旧拟合参数填充。

当前优先级：完成K16全量逐行一致性及前缀/未来扰动复核，然后自动启动原版归一化专家训练；继续重建前向滚动参考；把被移除的外部阶段历史引用改接至合规父模型；重训其下游；再完成最终流式适配。尚无本轮最终验证分数、20天最终分数或正式zip。

可恢复命令（仓库根目录）：

```powershell
& './project_restart/releases/official_submission_20d/.venv/Scripts/python.exe' -u project_restart/releases/official_submission_20d/src/rebuild_existing.py --repo . --run-dir local_runs/source_rebuild --data 'C:/Users/asus/Desktop/比赛/project_restart/original/project/data/public.parquet' --stage k16
```

不要同时启动第二个相同训练进程。先检查当前日志与进程，已有会话运行则继续观察。原最佳分支85e4de7和main均须保持不动，只推送release/official-submission-20d。

最新里程碑：K16全20天逐行及行为检查通过，最大绝对差8.046627044677734e-5；归一化输入全20天训练/推理一致性与因果前缀检查通过。归一化专家已实际开始训练，日志local_runs/source_rebuild/normalized_16d.log，状态results/normalized_core_training.json。不要重复启动；已有进程继续运行。
