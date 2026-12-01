# 简化组合模型：运行时内存状态版 v3

本版以正式 v2 为基线，在最终 Y3 读出后加入三个因果价格状态交互项，并将原有短期读出缩放为 `1.5`。四日验证使用日期 16–19，未四舍五入合并分数为 `0.3534766218853269`。正式 v2 分数为 `0.3522461721597652`，增益为 `0.0012304497255617`。

验证相关系数为 `0.49589425025004086 / 0.3797152492786681 / 0.2807663941034366`。新增项只使用当前日已经观察到的价格历史和当前预测状态：相对读出第 0 项乘 20 步价格均值、相对读出第 0 项乘当前价格变动，以及市场读出第 0 项乘 60 步价格均值。状态保存在 `PartialCurve` 进程内，不读取预测缓存或外部数据。

## 训练

从版本目录执行：

```bash
./train.sh /path/to/public.parquet ./training_output
```

训练入口只读取原始 parquet。事件专家和盘口专家按顺序训练，日期 8–15 的滚动预测在内存中生成。`fit_partial_curve.py` 只保留正规方程统计量，从日期 8–15 的原始滚动结果拟合三个新增读出系数，并将它们与已打包的全量基础读出写入 `training_output/model/partial_curve.npz`。训练过程不写入 `side_*`、`rolling_*`、`day_*.npy` 或其他派生缓存。

训练源代码、配置和基础模型文件随本目录提供。原始数据和训练输出不纳入 Git。训练报告写入输出目录，记录帧数、设备、拟合时间和读出参数。

## 评测

```bash
python project/project/script/evaluate.py \
  --data project/project/data/public.parquet \
  --commit_dir project_restart/releases/causal_16d_best/versions/compact_runtime_no_cache_v3/commit \
  --date 16 17 18 19 --device cuda:0
```

`commit/` 只接收当前时刻的 `50 x 100` 原始行情帧，所有历史状态在进程内维护。提交推理不读取 parquet、训练输出、预测文件或外部参数目录。

## 验证和速度

四日逐帧验证使用单个 GPU 顺序运行。日期 16、17、18、19 的耗时分别为 `148.2639`、`153.4430`、`154.1925`、`156.0196` 秒，平均 `152.9800` 秒，最大 `156.0196` 秒，低于赛题单日 180 秒限制。未四舍五入分数、逐日相关系数和计时分别记录在 `validation.json` 和 `inference_timing.json`。

无缓存审计入口：

```bash
python audit_no_cache.py \
  --data project/project/data/public.parquet \
  --commit commit --output cache_free_audit.json
```
