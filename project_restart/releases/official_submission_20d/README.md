# 正式提交适配与全量评测：源码重建进行中

状态：**SOURCE_REBUILD_IN_PROGRESS**。上游没有发布训练参数，现从源码重建现有训练链。本目录尚不是可提交的模型包，尚无 `commit.zip`。

**规则更新：用户确认比赛禁止外部数据。** 历史最佳链含 FI-2010 和 LOBSTER 派生信号，其0.3751934855622663仅保留为不合规历史参考，不能作为最终提交基准分数。正在移除外部组件，并重新拟合受影响的全部下游参数。已训练的原始 BookNet、压力、价差和多尺度基础组件仅使用赛题数据，可以保留。

基准为 `release/causal-16d-best` 的 `85e4de7cae6de76265c1965a65405910f8367a46`，模型名为 `settled_pair_rank_teacher_v1`。所有新增文件只位于 `release/official-submission-20d`。未训练新的预测模型、增加校正层或替换最佳版本。原模型源码和历史分支完整保留。

## 已核实与未核实的成绩

新增实际里程碑：已重建的原版K16九成员基础组件（并非最终最佳组合）完成全部20天原始官方评测，4,681,350行，Y1=0.5128013276155893，Y2=0.42593099090132275，Y3=0.2874174206866357，综合分=0.37404827313683253（四位0.3740）。它只用前16天训练，这个20天分数混合了训练内与样本外数据。后4天单独分数为0.2930804112967629（0.2931）。见 [实际评测记录](reports/K16_MEASURED_RESULTS.md)。这些成绩没有覆盖或替代最终最佳组合的待评测字段。

| 范围 | 状态 | Y1 | Y2 | Y3 | 未舍入综合分 |
|---|---|---:|---:|---:|---:|
| 前16天训练、后4天验证 | 上游 README 历史记录，本机尚未复现 | 0.50231571 | 0.39387384 | 0.31313639 | 0.3751934855622663 |
| 16天模型评测全部20天 | 未运行 | 未知 | 未知 | 未知 | 未知 |
| 20天重训模型评测全部20天 | 未训练、未运行，未来属于训练内成绩 | 未知 | 未知 | 未知 | 未知 |
| 官方隐藏测试 | 未取得 | 未知 | 未知 | 未知 | 未知 |

历史分数按四位小数表示为 0.3752，但本目录没有把它当成本机官方 Evaluator 的输出。历史相关系数只公开了表中八位小数，不能从这些截断值反推更多位数。后四天已被反复用于模型选择，不能当作新的独立盲测。

## 审查结果

- 公开数据 SHA-256 与 GitHub LFS OID 完全一致，共20天、4,681,350行、93,627个时点。每时点50只股票且代码顺序完整，特征和标签全量检查均有限。
- 已检查仓库全部12个历史提交、两个分支和 LFS 清单。核查时无标签、GitHub Release 或 Actions 产物。最佳发布源码目录内及其历史路径没有 `.pth/.pt/.npz/.npy` 参数文件；旧实验中的权重不能替代本版权重。
- 对上游1,005个 Python 源文件建立了 AST、SHA-256 与读取位置清单。最新模块的静态导入闭包为776个模块，包含训练代码导入，不能直接当作部署模块数。静态清单不是动态因果性通过证明。
- 推理链显式使用 FI-2010 与 LOBSTER 派生先验；用户确认比赛禁止外部数据。相关组件必须移除并重训下游，不能宣称只做等价接口改动。
- 原始 Evaluator 从 `project.tar.gz` 读取后按原始字节保存到 `src/official_original/evaluate.py`，SHA-256 为 `26f7a967b202b4bf9b51d8b160d3b42de116d96082530624638e16067beae6b0`。Git 在 Windows 检出的另一份文件只有 CRLF 差异，评测工具使用原始字节版本。

详细证据见 [审查摘要](reports/AUDIT_SUMMARY.md)、[复现报告](reports/REPRODUCIBILITY_REPORT.md) 和 [机器可读清单](results/repository_preflight.json)。

## 运行审查与工具测试

以下命令均在仓库根目录执行。`DATA`、`ARCHIVE` 应替换成实际位置；工具和提交模型不会把本机绝对路径写进模型加载逻辑。

```powershell
$release = 'project_restart/releases/official_submission_20d'
python -m pip install -r "$release/requirements.txt"
python "$release/src/audit_repository.py" --repo . --data DATA --archive ARCHIVE
python -m unittest discover -s "$release/tests" -v
python "$release/src/probe_best_release.py" --repo . --run-dir local_runs/five_tick_field_curve_v1
```

`probe_best_release.py` 只尝试导入并检查参数，不启动训练；失败时返回非零退出码。上游还需要 SciPy、scikit-learn、LightGBM 等训练栈依赖，其历史环境见原发布 README，不能把当前工具环境当作已经复现的训练环境。

## 权重恢复后的执行顺序

也可以从源码重建。用户已明确要求继续这条路线。`src/rebuild_existing.py` 把已发布源码按字节复制到隔离运行目录，核验公开数据哈希后，生成全部20天日缓存；训练仍使用原训练入口固定的前16天。现阶段没有修改网络、超参数或融合策略。运行中的具体结果见 [源码重建记录](reports/SOURCE_REBUILD.md)。

```powershell
python "$release/src/rebuild_existing.py" --repo . --run-dir local_runs/source_rebuild --data DATA --stage cache
python "$release/src/rebuild_existing.py" --repo . --run-dir local_runs/source_rebuild --data DATA --stage backbone
```

`backbone` 调用原发布 `train_release.py backbone`，只重训已存在的 BookNet 组件。它不会自动代表整条最佳链已恢复；遇到缺失前置参数时须继续按依赖重建，不能跳过。部分早期产物的完整编排正在梳理。

先从原训练者恢复上游 `src/artifacts/project_restart_generalization/`、需要的其他模型目录、`local_runs/five_tick_field_curve_v1/artifacts/` 和训练期 `rolling/`，附训练日期、数据和文件哈希。中间验证预测只可用于核验；正式推理必须从可见特征重新计算，不能加载预计算测试预测。

目前不能提供已验证的完整从零训练命令：上游 README 明确说明其两个基础训练命令仅产生两个组件，完整链还需要此前阶段产物。直接把那些命令标为“一键复现最佳模型”会误导使用者。恢复产物或补齐可从零执行的依赖有序训练入口后，再完成下列步骤：

1. 在 `commit/` 实现并验证现有模型的官方接口，将参数统一到三份 state_dict。
2. 固定16天训练模型，复现后四天，再执行全部20天评测和逐行一致性检查。
3. 完成前缀、未来扰动、删除标签、日重置、跨日污染、参数来源及独立环境测试。
4. 移除外部组件并完成仅使用赛题数据的来源审查后，按冻结结构/超参数/融合方案重训全部20天，记录真实训练日期。
5. 对最终模型评测全部20天，明确标注训练内成绩，再生成提交包。

官方评测工具用法（完整模型可用后）：

```powershell
python "$release/src/official_evaluate.py" --official "$release/src/official_original/evaluate.py" --expected-evaluator-sha256 26f7a967b202b4bf9b51d8b160d3b42de116d96082530624638e16067beae6b0 --commit "$release/commit" --data DATA --output "$release/results/model16_full20" --prediction-dir local_runs/official20_predictions/model16 --device cuda:0 --train-dates 0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15
```

后四天验证增加 `--dates 16 17 18 19` 并使用独立的输出和预测目录。最终20天模型将 `--train-dates` 扩展至0–19，使用独立目录，复核后才把真实结果保存至 `results/final_score.json`。

工具直接执行未修改的 `Evaluator.evaluate()`，保留其四舍五入输出；观察器记录实际流式预测，之后按同样的充分统计量计算未舍入、逐日和合并分数。合并分数不是日均分。计时包含观察器开销，输出文件明确给出定义。资源采样覆盖加载与官方评测阶段，每20ms采样一次 RSS；显存使用 PyTorch allocator 峰值，不能等同于整张显卡的占用。

```powershell
python "$release/tests/check_model.py" --commit "$release/commit" --official "$release/src/official_original/evaluate.py" --data DATA --output "$release/results/behavioral_checks.json" --device cuda:0
python "$release/src/package_submission.py" --release "$release"
```

行为测试要求各目标提供独立的 `predict_batch()` 参考路径。它不会自动证明文件系统隔离、外部数据许可或权重来源，这些审查仍需单独完成。打包器会拒绝缺少权重、只有 LFS 指针、没有真实20天分数、未通过完整正确性审查或参数哈希不一致的目录。不会生成占位权重或虚假的正式压缩包。

## Git LFS 与发布

本目录的 `.gitattributes` 已为最终三份权重和 `commit.zip` 设置 LFS，并保护原始 Evaluator 的字节格式。实际模型产物缺失，所以当前没有新增 LFS 模型对象可上传。后续发布必须在干净检出中执行 `git lfs pull` 并逐文件核对 SHA-256，不能只确认 GitHub 有指针文件。
