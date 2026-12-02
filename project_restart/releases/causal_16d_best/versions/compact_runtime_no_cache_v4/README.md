# 简化组合模型：运行时内存状态版 v4

本版以正式 v3 为基线，在 Y3 读出后增加三个因果价格状态交互项。四日验证日期为 16–19，未四舍五入合并分数为 `0.3544976987809534`。v3 分数为 `0.3534766218853269`，提升 `0.0010210768956265`。

新增项使用当前日已观察状态和预测状态：`relative_feature_9 * 20` 步价格均值、`relative_feature_2 * 5` 步价格均值、`relative_feature_13 * 当前价格变动符号`。所有历史状态只保存在进程内。

## 训练

```bash
./train.sh /path/to/public.parquet ./training_output
```

训练只读取原始 parquet。基础专家顺序训练，日期 8–15 的滚动预测在内存中完成。读出拟合只保留正规方程统计量，不写入 `day_*`、`side_*`、`rolling_*` 或其他预测缓存。完整训练已验证生成与提交权重一致的新增系数。

## 评测

```bash
python project/project/script/evaluate.py \
  --data project/project/data/public.parquet \
  --commit_dir project_restart/releases/causal_16d_best/versions/compact_runtime_no_cache_v4/commit \
  --date 16 17 18 19 --device cuda:0
```

## 验证与速度

相关系数为 `0.49589425025004086 / 0.3797152492786681 / 0.2828085478946896`。官方逐帧完整回放耗时为日期 16 `152.6021` 秒、17 `157.4879` 秒、18 `158.3311` 秒、19 `157.7289` 秒，最大值 `158.3311` 秒，低于 180 秒限制。测速不使用任何预测缓存。

无缓存审计：

```bash
python audit_no_cache.py --data project/project/data/public.parquet \
  --commit commit --output cache_free_audit.json
```
