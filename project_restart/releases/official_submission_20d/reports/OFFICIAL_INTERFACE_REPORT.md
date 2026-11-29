# 官方接口与 Evaluator

赛题要求继承 `BaseModel`，构造接收 config，`reset()` 清空跨日状态，`predict(x[50,100])` 返回单目标 `[50,1]`。Evaluator 逐日排序 time/code、依次调用三个模型，配置分别为 `Model_0/1/2.json`，参数由 `torch.load(...,weights_only=True)` 加载后传给 `load_state_dict()`。

最佳发布目录提供研究训练和按日批量回放代码，没有对应官方规范的可加载三模型 commit。上游 `Predictor.predict(features)` 接收整段会话，`SessionRefinement` 接收上游预测；这两个类不能直接以配置中类名替换成官方提交。

原始 Evaluator SHA-256：`26f7a967b202b4bf9b51d8b160d3b42de116d96082530624638e16067beae6b0`。使用题目 tar.gz 原始字节，没有修改文件。Windows Git 检出的 CRLF 副本与它规范化换行后完全相同。本目录为该原始文件设置 `-text` 防止发布时再次转换。

`src/official_evaluate.py` 在加载后观察实际模型调用，没有替换官方计算循环或评分方法。保留官方四位小数结果，另外按实际输出复算未舍入值并要求两者一致。测试包含从全新临时目录运行的合成夹具，不能代表最佳模型已通过官方评测。

加载、shape、finite、reset、跨日行为对最佳模型尚未验证。正式接口适配和包内依赖整合被缺失参数阻塞。不得用空模型、占位权重或旧模型冒充已完成适配。
