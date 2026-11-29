# 复现审查

历史分数来源：最佳版 README 报告前16天训练、后4天936,250行验证，Score=0.3751934855622663。当前未在本机复现。仓库检查未发现比该记录更高且具备完整可复现产物的正式版本；这不等于已经验证该分数。

缺失文件的源码依据：

- `versions/settled_pair_rank_teacher_v1/runtime.py::replay_stage()` 读取各层 `OUT/weights.npz`；最新版本共35个 LAYERS。
- `.../src/experiment_dense_pair_rank_utility_graph_v1.py::design()` 读取 `output/net_{end}.pt`，最终模型需要16天参数。
- `versions/five_tick_field_curve_v1/base/predictor.py::load_net()` 读取各神经组件 `net_16.pth`；初始化还读取树模型 `tree_*.txt`、`coef.npy`、`model.npz`、配置结果和早期官方模型权重。
- `versions/five_tick_field_curve_v1/refinement.py` 读取10组 readout 权重。
- `versions/settled_pair_rank_teacher_v1/prepare_base.py` 明确要求此前训练和滚动预测已完成，否则抛 `FileNotFoundError`。

这不是仅缺少可随时重建的缓存：用于预测的已拟合参数本身缺失。补齐日张量缓存不会恢复这些参数。

环境：原发布 README 推荐 Linux/Python3.9/PyTorch2.5.1，官方参考 Python3.11；本机 Python3.13/PyTorch2.14.1+cu126/CUDA 可用。当前不能宣称跨环境数值复现。工具依赖与训练依赖分别记录，当前工具测试不构成最佳模型独立环境验收。

可立即复核的数据和 Evaluator 证据见 `results/repository_preflight.json`。实际导入探测见 `results/import_probe.json`。未提供虚假的完整训练成功命令或重新训练日期。参数恢复后，先16天复现，再固定训练配方重训20天。
