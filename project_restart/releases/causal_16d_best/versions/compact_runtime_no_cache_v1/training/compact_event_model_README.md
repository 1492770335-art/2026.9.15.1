# 比赛数据轻量组合

本实验保留原组合中训练得到的报价事件 GRU，为它增加按市场、个股分开的预测校正；第二个版本再接入盘口截面注意力专家。两个版本都是独立候选。整日推理每步只读取当天新到的 50×100 行情，三个预测头共享一次计算。模型输出与大型组合存在差异。

编码器沿用原竞赛数据版本的训练实现。事件 GRU 使用自上次报价变化以来的时间、个股与市场收益，以及 5、20、60、240 步的历史信号。注意力专家整合当帧股票之间的关系，并在训练中辅助预测未来盘口变化。校正层使用已发出的预测和截至当前时刻已经观察到的收益，比较不同时间发出、指向同一到期时刻的预测，并加入跨股偏差。其系数来自滚动训练日的预测误差。

在项目根目录运行下面的命令。下例使用本地前 16 天比赛数据训练运行目录，包含原组合训练源和比赛数据缓存。
```bash
export PYTHONPATH="$PWD/.deps/tree_models:$PYTHONPATH"
run=artifacts/original_combination_competition_v1/competition_priors
sources="$run/artifacts/project_restart_generalization"
cache=artifacts/joint_transformer/cache
python -m compact_event_model.prepare_encoders --run-dir "$run"
python -m compact_event_model.fit --cache "$cache" --expert "$sources/quote_event_gru_v1" --interface project/script/base.py --output artifacts/compact_event_model_v1/commit
python -m compact_event_model.fit --cache "$cache" --expert "$sources/quote_event_gru_v1" --phase "$sources/phase_future_book_v1" --interface project/script/base.py --output artifacts/compact_event_phase_v1/commit
python project/script/evaluate.py --commit_dir artifacts/compact_event_phase_v1/commit --data project/data/public.parquet --date 16 17 18 19 --device cuda:0
```

`prepare_encoders` 使用原工程已配置的训练源和比赛缓存，缺少权重时按原配方拟合，权重已存在时重载。前 8 天拟合股票关系，日期 8–15 的滚动预测用于拟合校正系数，日期 16–19 仅用于验证。依赖原工程的部分集中在编码器训练。提交包只依赖 NumPy、PyTorch 和主办方接口。

每个实验目录中的 `timing_16.json` 至 `timing_19.json` 记录在独占 GPU 上使用正式评测器逐日运行的时间和采样显存。另一次独立重载的 `validation.json` 记录后四天全部 936,250 行的合并相关系数，并比较事件专家、仅个股和期限校正、完整校正。仅个股和期限校正对照采用独立拟合的同规格读出及原专家批量输出。比赛提交在每个时刻均以单帧实时计算。

## 本地验证

### 从原始 parquet 的内存训练

`raw_memory.py` 从 `public.parquet` 读取单日 `f000..f099` 与 `y0..y2`，在当前进程中保留数组。训练环境没有 parquet 引擎时，它通过一次性标准输出把单日数组传回训练进程，仍不会创建 `day_*`、`side_*`、`rolling_*` 或折内预测文件。`retrain_memory.py` 按顺序训练事件 GRU 和盘口专家，并记录单 GPU 训练时间。

```bash
export PYTHONPATH="$PWD/.deps/tree_models:$PWD"
python -m compact_event_model.retrain_memory \
  --run-dir artifacts/original_combination_competition_v1/competition_priors \
  --parquet project/data/public.parquet \
  --verify-cache artifacts/joint_transformer/cache \
  --output artifacts/compact_memory_retrain_20261130
```

本轮运行记录在 `artifacts/compact_memory_retrain_20261130/training_timing.json`。事件 GRU 用时 80.98 秒，盘口专家用时 80.15 秒，合计 162.15 秒。原始 parquet 与历史缓存只做了输入逐元素核对，训练预测没有读取缓存。

`in_memory_y3.py` 将日期 8–15 的三个阶段逐帧回放保存在内存字典中，并按 8–11 到 12–13、8–13 到 14–15 两个切分拟合阶段增量强度。其报告 `y3_timing_selection.json` 是阶段增量诊断，不替代完整组合的原始特征读出拟合。最终提交包的四日复核记录在 `inference_timing.json`，运行顺序为日期 16、17、18、19。

截至本轮的两次独立加载，后四天训练外完整验证如下。官方编号 date 16、17、18、19，顺序为第 17–20 个交易日。四日合并分数按全部 936,250 行重新计算。测速机器为 RTX 3050 Ti Laptop，四天分别独占测速。

| 模型 | Y1 | Y2 | Y3 | 四日合并分 | 日期 16–19 单日耗时（秒） |
| --- | ---: | ---: | ---: | ---: | --- |
| 事件 GRU 单专家 | 0.46764 | 0.35603 | 0.24097 | 0.32082 | 作为对照读出 |
| 事件 GRU 加期限、当前盘口及跨股校正 | 0.46885 | 0.35709 | 0.25027 | 0.32603 | 22.03 / 20.49 / 22.41 / 21.92 |
| 再加入截面注意力专家 | 0.47518 | 0.36267 | 0.26268 | 0.33518 | 35.92 / 35.33 / 35.78 / 34.85 |

对照实验只用个股和期限校正的分数为 0.32686，固定历史收益相关矩阵生成的附加同伴特征在该单专家对照上略降 0.00083。注意力专家同时引入另一套多尺度输入、截面交互和训练期辅助任务，因此提高的 0.00915 是整个分支的效果。注意力候选各日得分为 0.3746、0.2891、0.3246、0.3405。所有速度均为官方接口实测，显存取整卡采样峰值。大型组合在相同切分的批量回放得分是 0.372815。赛机 RTX 5090 由主办方测量。

## 在 180 秒内保留原组合的信号

对日期 8–15 的滚动预测做了两个向前切分。第一次用 8–11 拟合校正、在 12–13 比较，第二次用 8–13 拟合、在 14–15 比较。筛选按日隔一步采样，每个时刻评估 50 股。候选来自原组合的六个专家。每次增加一支或两支，并比较不同教师权重；教师是仅用比赛数据重建的末级滚动预测。推理时模型只读取当前帧和日内先前收到的数据。四个最终验证日独立用官方接口逐帧评估，包含所有时间步。

选中的两支是盘口压力网络和多尺度 GRU，校正目标取真实标签与教师预测各 50%。两次训练期验证的合并分数从 0.35877 升至 0.37200。进一步加入原组合开盘阶段的原始和归一化市场 GRU、截面 TCN 与 LRU 后，训练期分数为 0.37941。开盘专家的前八个训练字段来自相应日期之前拟合的折内权重；第一版部署使用每个分支的第一组权重。三种子对照使用相同校正系数，并在推理时平均各分支的三组参数所给出的预测。

在项目根目录运行下面的命令可重新选择分支并导出权重。训练与打包沿用上文的比赛数据和目录。
```bash
sel=artifacts/compact_expert_selection
pressure=artifacts/compact_pressure_bars_v1/commit
opening=2026.9.15.1/project_restart/releases/causal_16d/weights/opening_expert_v1/commit_opening_expert
python -m compact_event_model.select_experts --run-dir "$run" --output "$sel"
python -m compact_event_model.pack_pressure_bars --phase-commit artifacts/compact_event_phase_v1/commit --selection "$sel" --experts "$sources" --output "$pressure"
python -m compact_event_model.select_opening --run-dir "$run" --output "$sel"
python -m compact_event_model.pack_opening --opening "$opening" --parent "$pressure" --selection "$sel" --output artifacts/compact_opening_pressure_v1/commit
python -m compact_event_model.pack_opening --opening "$opening" --parent "$pressure" --selection "$sel" --output artifacts/compact_opening_pressure_3seed_v1/commit --seeds 3
```

盘口压力与多尺度 GRU 版独立重载后四日 936,250 行的分数为 0.33876175，三个相关系数为 0.47793、0.36632、0.26656。日期 16–19 的整日顺序推理分别为 65.37、64.35、62.48、58.98 秒。

单种子开盘专家版的四日合并分为 0.34575923，Y1、Y2、Y3 的相关系数分别为 0.48957、0.37567、0.27029。四天单独启动评测并计入权重加载后，用时依次为 110.57、111.28、110.28、107.32 秒，采样显存峰值 957 MiB。

三种子开盘专家版为 **0.34711848**，三目标相关系数为 **0.49019、0.37689、0.27202**。下表均使用主办方逐帧接口，本机 RTX 3050 Ti Laptop 独占计时，耗时含加载。290 个训练日内行情帧覆盖两次日初始化，在相同窗口上比较开盘专家的 CUDA Graph 与逐次执行结果，116,000 个分量的最大绝对差为 0。

| 验证日期 | 当日综合分 | 单日耗时（秒） | 采样峰值显存（MiB） |
| --- | ---: | ---: | ---: |
| 16 | 0.38921 | 105.19 | 1092 |
| 17 | 0.30206 | 101.92 | 1093 |
| 18 | 0.32943 | 106.76 | 1093 |
| 19 | 0.35698 | 105.90 | 1093 |

同一验证切分上，原组合独立重载、按日批量回放得分为 0.37281496。与三种子开盘专家版的加权差距为 0.02570，其中 Y3 贡献 0.01780（约 69%）。原组合单日完整逐帧耗时与赛机上的正式结果需要分别核实。

用主办方评测器逐日计时前，先让本机其他 GPU 作业退出。以下命令顺序运行四个交易日，再由各日的样本数、和、平方和、交叉乘积计算四天合并相关系数。

```bash
candidate=artifacts/compact_opening_pressure_3seed_v1
timer=.publish-original-combination-public/project_restart/releases/causal_16d_best/versions/original_combination_competition_v1/check_daily_runtime.py
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 POLARS_MAX_THREADS=2
for day in 16 17 18 19; do
  python compact_event_model/time_score.py --timer "$timer" --data project/data/public.parquet \
    --evaluator project/script/evaluate.py --commit "$candidate/commit" --date "$day" \
    --output "$candidate/timing_${day}.json" --limit 180 || break
done
python -m compact_event_model.score_reload --timing-dir "$candidate" --output "$candidate/validation.json"
```

## Y3 的训练期筛选

前三组对照均固定事件 GRU、截面注意力、盘口压力、多尺度 GRU 和开盘专家，验证日期为 12–13、14–15，对应的校正层分别只用日期 8–11、8–13 拟合。Y1、Y2 沿用原预测。各模型以真实 Y3 相关系数比较；进入四天整日实测的候选须在两个向前切分都有提高。

- 加入隐藏维度 128 和 64 的两支个股 GRU 后，训练期合并 Y3 从 0.314487 变为 0.314323。比较过去 5、20、40、60 步发出的长周期预测与此后已经发生的价格变化，将合并 Y3 提至 0.315101，但第二个切分综合分下降 0.000049。
- 个股校正使用事件、盘口和开盘专家的当帧信号，将它们分成个股、市场和两组股票组合信号。组合来自前 8 天 20 步收益的协方差。对每只股票拟合向零收缩的系数。在尝试的四个收缩强度中，32 使两个训练期切分的 Y3 从 0.304583、0.326692 提到 0.304732、0.326995。
- 对称树实验使用同一批专家输出、当前行情、当日已经观察到的历史和组合信号。拟合目标为原组合滚动预测与真实标签的加权值减去已有 Y3 读出，教师占 80%。训练在每个交易日隔七步抽样并轮换起始位置。部署端从树的分裂阈值和叶值生成 NumPy 查表器。

```bash
run=artifacts/original_combination_competition_v1/competition_priors
sel=artifacts/compact_y3_selection
parent=artifacts/compact_opening_pressure_3seed_v1/commit
python -m compact_event_model.select_y3 --run-dir "$run" --output "$sel"
python -m compact_event_model.select_stock_response --run-dir "$run" --output "$sel"
python -m compact_event_model.pack_stock_response --parent "$parent" --selection "$sel" --target artifacts/compact_stock_response_v1/commit
PYTHONPATH="$PWD/.deps/tree_models:$PWD" python -m compact_event_model.fit_y3_trees --run-dir "$run" --output artifacts/compact_y3_tree_selection
python -m compact_event_model.pack_stock_response --parent "$parent" --selection artifacts/compact_y3_tree_selection --target artifacts/compact_y3_trees_v1/commit --trees
```

个股校正独立逐日重载后的合并分为 0.34727338，Y3 为 0.27233436，其余两项目标与三种子开盘对照一致。含加载最慢 107.50 秒，峰值 1,101 MiB。对称树的三个候选残差权重中，只有 0.25 在两个训练期验证切分上都提高了 Y3，分别从 0.312295、0.327738 提升到 0.314110、0.327986。导出后用每个切分的 3,000 条样例核对查表预测与 CatBoost 输出。

仅加入对称树的版本在后四天合并的 936,250 行上得分 **0.34836970**。Y1、Y2、Y3 的相关系数为 0.490189、0.376895、0.274527。四天中 Y1 和 Y2 的六组评分统计量逐项与三种子开盘版本相同。下表为该版本按主办方接口顺序推理的记录，含权重加载时间。本机整卡采样显存峰值为 1,101 MiB。

| 日期 | 综合分 | 较三种子开盘版提升 | 单日耗时（秒） |
| --- | ---: | ---: | ---: |
| 16 | 0.38960 | 0.00039 | 108.33 |
| 17 | 0.30470 | 0.00263 | 110.75 |
| 18 | 0.33065 | 0.00121 | 110.19 |
| 19 | 0.35774 | 0.00076 | 111.30 |

使用日期 8–15 内的滚动预测做 Y3 来源诊断。逐帧把每个模型的 50 股预测分为共同均值和个股偏差，只替换其中一项，再计算与标签的相关系数。此项对照只在训练期使用原组合的滚动预测。

| 训练期验证日 | 三种子开盘架构的单种子折内对照 | 仅替换为原组合市场均值 | 仅替换为原组合个股偏差 | 原组合滚动 Y3 |
| --- | ---: | ---: | ---: | ---: |
| 12–13 | 0.30458 | 0.31925 | 0.31501 | 0.32989 |
| 14–15 | 0.32669 | 0.30360 | 0.33593 | 0.31301 |

```bash
python -m compact_event_model.audit_y3_gap --run-dir "$run" --output "$sel/teacher_gap.json"
PYTHONPATH="$PWD/.deps/tree_models:$PWD" python -m compact_event_model.fit_y3_trees --run-dir "$run" --output artifacts/compact_y3_relative_tree_selection --relative-against artifacts/compact_y3_tree_selection/tree_selection.json
```

只训练当帧个股偏差的树在日期 14–15 得到 0.32892 至 0.33076 的 Y3，超过全残差树的 0.32799；在日期 12–13，各强度最高为 0.31296，低于全残差树的 0.31411。依据预设的双切分标准，保留已完成四日检验的全残差树。将其提交包解压到临时目录并独立重载，在训练期两日各回放 157 帧，Y1、Y2 的 31,400 个值与前版逐值一致；跨日清空后，第二天全部 23,550 个输出与独立冷启动逐值一致。

## 合并同帧推理与期限结构实验

事件 GRU、截面注意力、对称盘口网络与多尺度 GRU 的输入由当帧及当日历史构造。四个专家的输入一次传到设备，神经网络共用一张 CUDA Graph。开盘专家仍有自己的归一化和波动率状态，与上述专家的输出合并后一次返回 CPU 计算校正项。CUDA Graph 只记录运算顺序。不同交易日继续独立初始化历史。以训练期日期 4、5 的真实行情各回放 278 帧，对比前版与新执行方式，83,400 个输出的最大绝对差为 0。

期限结构实验从原比赛组合载入 CurveNet。它读取 4、16、64、256 步盘口均值、最近一帧的变化与收益波动，给出 13 个期限的预测。训练期包含八个滚动预测日，核对逐帧特征在历史窗口填满前后的值，并与已有专家归档的 5、20、60 步预测比较。在 12–13 和 14–15 两个切分上，由股票相对市场的偏差生成的 Y3 校正未提高两折分数。两个切分共同支持对 Y1、Y2 使用市场均值校正，Y3 沿用前版。

```bash
run=artifacts/original_combination_competition_v1/competition_priors
parent=artifacts/compact_y3_trees_v1/commit
selection=artifacts/compact_term_curve_selection
PYTHONPATH="$PWD/.deps/tree_models:$PWD" python -m compact_event_model.fit_term_curve --run "$run" --tree-dir artifacts/compact_y3_tree_selection --output "$selection"
python -m compact_event_model.pack_joint_graph --parent "$parent" --dest artifacts/compact_joint_graph_v1/commit
python -m compact_event_model.pack_joint_graph --parent "$parent" --dest artifacts/compact_joint_curve_v1/commit --selection "$selection" --curve "$run/artifacts/project_restart_generalization/term_structure_net_v1/net_16.pth"
```

后四日共 936,250 行，每个交易日单独重载，两版交替安排先后，机器均为独占 RTX 3050 Ti Laptop。以下耗时计入权重加载。

| 版本 | 四日综合分 | 日期 16 / 17 / 18 / 19 耗时（秒） | 整卡采样峰值（MiB） |
| --- | ---: | --- | ---: |
| 原三种子开盘模型加 Y3 树 | 0.3483696967 | 108.33 / 110.75 / 110.19 / 111.30 | 1101 |
| 同一权重，合并 GPU 调用 | 0.3483696967 | 61.53 / 64.62 / 65.27 / 65.76 | 1118 |
| 合并调用并加入期限结构专家 | 0.3483096924 | 66.10 / 65.91 / 69.08 / 69.17 | 1120 |

保留第二行作为本机达标版本。四个交易日各自的三目标评分统计量均与第一行逐项相同。解压提交包后，日期 4、5 各 278 帧的输出与父版本逐值相同，跨日重置后第二天的 41,700 个值也与冷启动相同。期限结构版在后四天略微提高 Y1，Y2 的回落使综合分下降 0.0000600。正式赛机速度由主办方测定。

## 恢复买卖盘双边专家和开盘历史校正

买卖盘专家分别估计买价与卖价变动的方向和幅度，再组合成对三个期限的预测。开盘分支复用已有八个当帧输出，恢复原始模型按市场和个股分别处理的校正，并维护 1、4、16、64、256 步的日内历史均值。在日期 12–13 和 14–15 两个向前切分中，联合接入这两组信号对 Y1、Y3 均有提升，综合分分别提高 0.001064 和 0.002258。保留 Y2 原读出。

```bash
sel=artifacts/compact_stage_mix_fold_selection
out=artifacts/compact_calibrated_side_v1
PYTHONPATH="$PWD/.deps/tree_models:$PWD" python -m compact_event_model.fit_stage_mix --run "$run" --tree-dir artifacts/compact_y3_tree_selection --output "$sel"
python -m compact_event_model.pack_stage_mix --parent artifacts/compact_joint_graph_v1/commit --selection "$sel" --opening "$opening" --side "$sources/bid_ask_side_network_v1/net_16.pth" --dest "$out/commit"
```

后四日比赛接口共 936,250 行，单日独占 RTX 3050 Ti Laptop，逐日重载。四日合并分由 0.34836970 提高到 **0.34970085**，Y1、Y2、Y3 分别为 0.494978、0.376895、0.275274。Y2 的逐日评分统计量与前版逐项相同。整卡采样显存峰值为 949 MiB。

| 日期 | 综合分 | 较前版 | 含加载耗时（秒） |
| --- | ---: | ---: | ---: |
| 16 | 0.390527 | +0.000929 | 76.14 |
| 17 | 0.309033 | +0.004338 | 78.32 |
| 18 | 0.334103 | +0.003458 | 75.85 |
| 19 | 0.353654 | −0.004083 | 78.21 |

## 买卖盘方向概率和条件幅度

双边专家为买卖两侧、四个期限分别估计上移、持平、下移的概率和各方向的变动幅度。在训练日，用这些输出构造尾部和持平时的预期幅度、活动概率及预测标准差，再计算买卖两侧的差异与共同部分。个股偏差和市场均值分别拟合。部署复用双边专家的当帧前向运算。两个训练期切分中，此校正均提高了三个目标的相关系数。

```bash
law=artifacts/compact_side_law_selection
PYTHONPATH="$PWD/.deps/tree_models:$PWD" python -m compact_event_model.fit_side_law --run "$run" --tree-dir artifacts/compact_y3_tree_selection --stage-dir "$sel" --output "$law"
python -m compact_event_model.pack_stage_mix --parent artifacts/compact_joint_graph_v1/commit --selection "$sel" --opening "$opening" --side "$sources/bid_ask_side_network_v1/net_16.pth" --law-selection "$law" --dest artifacts/compact_side_law_v1/commit
```

日期 16–19 四日合并分为 **0.35093336**，Y1、Y2、Y3 分别为 0.495657、0.378299、0.276624。四日得分分别为 0.391651、0.310112、0.336644、0.354230。对应含加载耗时为 69.69、70.86、72.97、72.13 秒，整卡采样峰值为 951 MiB。与上一版的两次独立测速存在运行波动，耗时差不能单独归因于算法。

下面的命令重现本地逐帧测速和独立加载检查。运行前使 GPU 空闲，每个进程只跑一个交易日。将 `out` 与 `parent` 设为要比较的模型目录。计时程序记录加载时间、逐帧计算时间、采样显存、完成帧数和比赛相关系数的累加量。

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 POLARS_MAX_THREADS=2 PYTHONDONTWRITEBYTECODE=1
out=artifacts/compact_side_law_v1
parent=artifacts/compact_calibrated_side_v1
timer=.publish-original-combination-public/project_restart/releases/causal_16d_best/versions/original_combination_competition_v1/check_daily_runtime.py
for day in 16 17 18 19; do
  python compact_event_model/time_score.py --timer "$timer" --data project/data/public.parquet --evaluator project/script/evaluate.py --commit "$out/commit" --date "$day" --output "$out/timing_${day}.json" || exit 1
done
python -m compact_event_model.score_reload --timing-dir "$out" --output "$out/validation.json"
python -m zipfile -c "$out/commit.zip" "$out/commit"
python -m compact_event_model.verify_joint --candidate "$out/commit.zip" --parent "$parent/commit.zip" --evaluator project/script/evaluate.py --cache artifacts/joint_transformer/cache --output "$out/isolated_check.json"
```

## 盘口和压力专家的辅助预测

两个现有编码器各预测 22 个字段在随后 1–5、6–20、21–60 步内的变化。用已知的当前值和第一段预测得到近端水平，以较远两段和前一段的预测差表示变化。只在训练期用真实标签及原组合滚动预测拟合读出。部署时从 CUDA Graph 中取已算出的两组辅助预测。

```bash
pathsel=artifacts/compact_book_path_selection
PYTHONPATH="$PWD/.deps/tree_models:$PWD" python -m compact_event_model.fit_book_path --run "$run" --tree-dir artifacts/compact_y3_tree_selection --stage-dir "$sel" --law-selection "$law" --output "$pathsel"
python -m compact_event_model.pack_stage_mix --parent artifacts/compact_joint_graph_v1/commit --selection "$sel" --opening "$opening" --side "$sources/bid_ask_side_network_v1/net_16.pth" --law-selection "$law" --book-selection "$pathsel" --dest artifacts/compact_book_path_v1/commit
```

两次训练期切分共同支持 Y1、Y2。后四天实测 Y1 提高 0.000252，Y2 下降 0.000077。Y3 的六个评分统计量在四天分别与前版逐项相等。合并分数 **0.35096071**，相对前版增加 0.00002735。按日期 16–19 顺序，含加载用时为 66.67、66.03、67.67、67.38 秒，整卡采样峰值为 951 MiB。得分变化很小，单次运行的耗时差包含本机运行波动。

## 跨股票的历史信号与 Y3

用最初 8 个训练日的行情拟合股票组合。每一帧，把 50 只股票的盘口变化、实际收益和已发出的专家预测投影到市场组合及股票收益协方差的主成分上。读出同时使用当前值、最近 16 帧均值和更早 80 帧均值。每只接收股票的 Y3 有独立的回归系数。测试日逐帧更新滚动和，每日清空。训练期两个向前切分共同选出市场与前四个主成分的组合，Y3 相关系数分别提高 0.000693 和 0.000950。

```bash
port=artifacts/compact_portfolio_lags_selection
PYTHONPATH="$PWD/.deps/tree_models:$PWD" python -m compact_event_model.fit_portfolio_lags --run "$run" --tree-dir artifacts/compact_y3_tree_selection --stage-dir "$sel" --law-selection "$law" --output "$port"
python -m compact_event_model.pack_stage_mix --parent artifacts/compact_joint_graph_v1/commit --selection "$sel" --opening "$opening" --side "$sources/bid_ask_side_network_v1/net_16.pth" --law-selection "$law" --book-selection "$pathsel" --portfolio-selection "$port" --dest artifacts/compact_portfolio_lags_v1/commit
```

完整四日中，跨股历史读出使 Y3 从 0.27662440 变为 0.27653745，综合分从 0.35096071 变为 0.35091724。日期 16、18 上升，日期 17、19 回落。Y1、Y2 四天各自的评分统计量均与父版本逐项相等。本机最慢日含加载 70.70 秒，整卡采样峰值 923 MiB。保留盘口辅助预测版。

## 原组合 Y3 分阶段归因

在训练期日期 12–13、14–15 上取原组合相邻阶段预测的差，分别把整个差、个股相对均值的差、市场均值差加入对应折的轻量基线。116 个输出中有 93 个同时具备父阶段记录和四日滚动预测。按两折较小增益排序，首位是股票对预测价差校正的个股部分，Y3 分别提高 0.000862、0.000676；第二位是原组合不同阶段使预测接近的股票对改变顺序的信号，提高 0.000593、0.000496。这两项存在共同来源。该比较只用于训练期定位，提交包中的预测必须由当帧及已收到的历史生成。

```bash
PYTHONPATH="$PWD/.deps/tree_models:$PWD" python -m compact_event_model.audit_stage_transfers --run "$run" --tree-dir artifacts/compact_y3_tree_selection --stage-dir "$sel" --law-selection "$law" --metadata artifacts --output artifacts/compact_stage_transfer_audit/stages.json
PYTHONPATH="$PWD/.deps/tree_models:$PWD" python -m compact_event_model.fit_pair_margins --run "$run" --tree-dir artifacts/compact_y3_tree_selection --stage-dir "$sel" --law-selection "$law" --output artifacts/compact_pair_margins_selection
```

用轻量模型自己的事件 GRU、开盘、买卖盘和校正后的当帧预测构造近似并列的股票对，比较排序翻转、近端确认与最终确认。两个训练期切分选择直接模仿原组合该层的个股校正，验证 Y3 仅增加 0.0000133、0.0000185。后四日实际合并分为 **0.3509607687**，比盘口辅助预测版高 0.000000059。Y1、Y2 评分统计量逐项相同，含加载最慢 73.30 秒。原组合阶段的归因增益没有随此近似读出转移到轻量版，速度优先时保留 67.67 秒的父版本。

## 六尺度时序蒸馏对照

将当前帧、前 1–4、5–16、17–64、65–256、257–1024 帧分别编码为六个向量。每只股票共享时间编码器，用截面注意力读取其余股票，再分别输出市场和个股的三段收益预测。在截止日 12、14 两次独立从头训练，只使用截止日之前的比赛数据，每个训练日剔除未来 60 步不完整的样本。前六天以标签训练，随后各日以原组合向前滚动预测和真实标签按 75% 和 25% 训练。

两个训练期验证切分上，单模型 Y3 分别为 0.27026、0.26571。在轻量基线上替换 25% 的市场分量，第一折从 0.31689 升至 0.31841，第二折从 0.33173 降至 0.32814。全部候选混合方式均未同时提高两折，止于训练期筛选。

```bash
PYTHONPATH="$PWD/.deps/tree_models:$PWD" python -m compact_event_model.fit_temporal_student --run "$run" --tree-dir artifacts/compact_y3_tree_selection --stage-dir "$sel" --law-selection "$law" --output artifacts/compact_temporal_student_selection
```

## 向轻量模型迁移原组合的到期反馈与活动周期

使用比赛数据重训目录内的向前滚动预测，在日期 8–15 每七帧采一个时刻，保留全体 50 股。按截止日 12、14、16 重新拟合基线。最后四日全量验证继续使用原始行情、逐日加载和比赛预测接口。训练期在两个切分上单独替换原组合的市场预测，Y3 从 0.31689、0.33173 变为 0.32680、0.30755。只替换个股偏差则分别提高到 0.32608、0.33836。因此先检验能稳定修正个股差异的机制。

* **到期反馈。** 借鉴完整组合按 96 帧分块的做法。只统计截至当前已经走完的 0–5、5–20、20–60 步价格变动，与此前事件、开盘和双边专家发出的预测相比较，再校正当前个股 Y3。两个训练切分分别提高 0.000364、0.000317。后四日合并分 0.35100092，Y3 为 0.27670481；Y1、Y2 的逐日评分统计量均与父版本相同。含加载用时 65.00、66.68、68.17、67.21 秒，整卡采样峰值 926 MiB。
* **跨股结算误差。** 复用完整组合的比赛内价格换算、缺失行情模板和分段规则。将 20 帧前发出的预测与已走完的价格变化比较，经过三个指数滤波器，用只在此前训练日拟合的股票间系数把误差传给其他股票。与仅用价格、仅用预测、错置接收股票三个对照比较。单独选出的强度在两个训练期切分分别提高 Y3 0.000513、0.000270。
* **20 步盘口活动周期。** 用原训练源在对应截止日重拟合市场和个股两组周期系数。截止日 16 的两组系数与比赛数据原组合归档一致。按真实相位和错开五帧的对照筛选，三个目标均选择原相位校正；Y3 使用原方法从 Y2 折算的近端分量。在开盘、滚动窗口填满及日内分段处，增量实现与原始整段计算最大差值为 1.84×10⁻⁹。

```bash
export PYTHONPATH="$PWD/.deps/tree_models:$PWD"
folds=artifacts/compact_y3_fold_predictions
python -m compact_event_model.prepare_y3_folds --run "$run" --tree-dir artifacts/compact_y3_tree_selection --stage-dir "$sel" --law-selection "$law" --output "$folds"
for method in matured_skill peer_settlement book_cycle; do
  python -m "compact_event_model.fit_${method}" --run "$run" --folds "$folds" --output "artifacts/compact_${method}_selection"
done
python -m compact_event_model.pack_matured_skill --parent artifacts/compact_book_path_v1/commit --selection artifacts/compact_matured_skill_selection --dest artifacts/compact_matured_skill_v1/commit
python -m compact_event_model.pack_original_readout --method peer_settlement --parent artifacts/compact_book_path_v1/commit --selection artifacts/compact_peer_settlement_selection --dest artifacts/compact_peer_settlement_v1/commit
python -m compact_event_model.pack_original_readout --method book_cycle --parent artifacts/compact_side_law_v1/commit --selection artifacts/compact_book_cycle_selection --dest artifacts/compact_book_cycle_v1/commit
python -m compact_event_model.mix_original_readouts --artifacts artifacts --folds "$folds" --cache "$run/artifacts/joint_transformer/cache" --output artifacts/compact_original_readouts_v1
```

各项校正独立通过比赛接口完成后四天逐帧回放。时间含模型重载，GPU 为独占 RTX 3050 Ti Laptop。到期反馈和跨股误差的比较基线为盘口辅助预测版 0.35096071；活动周期对三个目标均生效，其前向筛选和提交采用双边概率版 0.35093336。

| 单独迁入的方法 | 四日合并分 | Y3 相关系数 | 日期 16 / 17 / 18 / 19（秒） | 显存采样峰值（MiB） |
| --- | ---: | ---: | --- | ---: |
| 预测到期反馈 | 0.35100092 | 0.276705 | 65.00 / 66.68 / 68.17 / 67.21 | 926 |
| 跨股 20 步结算误差 | 0.35096567 | 0.276634 | 69.74 / 72.06 / 67.81 / 68.79 | 932 |
| 20 步盘口活动周期 | 0.35108356 | 0.276698 | 66.51 / 68.59 / 64.91 / 66.06 | 924 |

活动周期相对其父版本在四天均提高综合分，逐日增益约为 0.000241、0.000161、0.000043、0.000091。逐一剔除一个交易日，剩余三日的合并增益在 0.000107 至 0.000173 之间。

按两次训练期切分中较小的综合分增益选组合，八个开关组合中三项同时启用的增益分别为 0.000650、0.000543。完整逐帧验证为 **0.3511334982**，Y1、Y2、Y3 为 0.49589425、0.37851890、0.27679795。四日得分和含加载时间如下。

| 验证日期 | 评分行数 | 综合分 | 本机秒数 |
| --- | ---: | ---: | ---: |
| 16 | 234050 | 0.39202821 | 70.84 |
| 17 | 234050 | 0.31021854 | 64.59 |
| 18 | 234050 | 0.33653786 | 70.71 |
| 19 | 234100 | 0.35458068 | 69.58 |

各日启动时 GPU 计算进程列表均为空，整卡采样峰值最大 926 MiB。最长的日期 19 完成了 4,682 帧，与公开 20 日中最大的帧数相同。原完整组合在同一切分的批量回放分数为 0.37281496，两者仍有 0.02168146 的差距。
