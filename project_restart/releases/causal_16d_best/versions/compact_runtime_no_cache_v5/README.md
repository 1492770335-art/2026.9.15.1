# 简化组合模型：运行时内存状态版 v5

本版以正式 v4 为基线，在 Y3 读出后增加三个因果价格状态交互项。四日验证日期为 16–19，未四舍五入合并分数为 `0.35562110273135217`。v4 分数为 `0.3544976987809534`，提升 `0.0011234039503988`。

新增项使用当前日已观察状态和预测状态：`relative_feature_3 * 5` 步价格均值、`relative_feature_4 * 当前价格变动符号`、`relative_feature_2 * 5` 步价格均值。所有历史状态只保存在进程内。

## 训练

```bash
./train.sh /path/to/public.parquet ./training_output
```

训练只读取原始 parquet。基础专家顺序训练，日期 8–15 的滚动预测在内存中完成。读出拟合只保留正规方程统计量，不写入 `day_*`、`side_*`、`rolling_*` 或其他预测缓存。脚本训练完成后把生成的读出和基础权重物化到本地 `commit/model`。本版正式权重也已包含在 GitHub 的 `commit/model` 中，拉取仓库后即可直接推理。

这里的“重新训练”会从原始数据重训事件和盘口专家，并重新拟合 v5 因果读出。`Model_0.pth`、`Model_1.pth`、`Model_2.pth` 是 v4 基线中已经冻结的组合专家权重，训练脚本会用它们生成滚动教师并保持与正式 v5 包一致。

## 评测

```bash
python project/project/script/evaluate.py \
  --data project/project/data/public.parquet \
  --commit_dir project_restart/releases/causal_16d_best/versions/compact_runtime_no_cache_v5/commit \
  --date 16 17 18 19 --device cuda:0
```

## 验证与速度

相关系数为 `0.49589425025004086 / 0.3797152492786681 / 0.28505535579548713`。官方逐帧完整回放耗时为日期 16 `156.5340` 秒、17 `162.9072` 秒、18 `161.5261` 秒、19 `162.2960` 秒，最大值 `162.9072` 秒，低于 180 秒限制。测速不使用任何预测缓存。

无缓存审计：

```bash
python audit_no_cache.py --data project/project/data/public.parquet \
  --commit commit --output cache_free_audit.json
```
