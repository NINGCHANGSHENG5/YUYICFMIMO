# 去蜂窝下行语义通信：功率分配基线

在项目根目录运行（需要 NumPy 和 SciPy）：

```powershell
python -B -m semantic_downlink.experiments.run_baselines
python -B -m semantic_downlink.experiments.run_baselines --include-greedy
```

第一条命令运行平均分配和按大尺度信道强度（`BETAA`）比例分配；第二条加入不需要训练的语义贪心分配，写入单独目录，不覆盖第一轮结果。新代码和结果都在 `semantic_downlink`，只读复用 `LZCCODE` 的场景生成器、查表坐标和两份 `.mat` 文件。

- `simulation/downlink_model.py`：仿真模型。`assess_allocation` 接受任意非负的 AP × 用户功率份额矩阵，每行和不超过 1。输出每个用户的 SINR、可达比特频谱效率、估计相似度、选中的符号数和语义频谱效率。
- `algorithms/baselines.py`：平均分配和按信道强度分配。后续语义感知算法和 TD3 实现也放在 `algorithms/`。
- `algorithms/semantic_greedy.py`：从按信道强度分配出发，每轮尝试将同一个 AP 的一部分功率转给另一位用户。优先增加达标人数，其次提高总语义频谱效率，再比较到相似度门槛的差距。不接受让已有可判定用户变成未知的调整。
- `experiments/run_baselines.py`：第一轮基线实验的运行入口。
- `results/pilot_baselines/data1_check.json`：已有 `data1.mat` 场景的逐用户结果。
- `results/pilot_baselines/pilot_summary.json`：200 个新场景（种子 `3001–3200`）的汇总，保留为预实验，不作为后续最终测试集。两种方法在每档功率共用相同场景；改变的只有每 AP 下行功率，导频发射功率固定为 0.2 W。
- `results/pilot_baselines/pilot_scenarios.jsonl`：各场景、功率档和方案的逐用户结果。相似度是把统计下行 SINR 代入论文的 AWGN 表估算得到的，不是实际解码，也不包含导频和双工开销。
- `results/pilot_semantic_greedy/`：同一批预实验场景上的三方案对比，含汇总和逐用户结果。

达到相似度门槛后，在可行符号数中最大化 `相似度 / 每词符号数`；表内未达标的用户语义效率计 0。SINR 超出表格范围记为未知，不当作语义失败。由语义表计算的方案均值仅在两个方法都完整可查的共同场景上统计，同时给出全样本达标率上下界：把未知分别当作全失败和全成功。这个区间反映查表缺失的不确定性，不是统计置信区间。

## 普通语义 TD3 基线

训练另外需要 PyTorch（可在 CPU 运行，不需要 Gym 或 TensorFlow）。在项目根目录运行：

```powershell
foreach ($seed in 11, 22, 33) {
    python -B -m semantic_downlink.experiments.train_td3 --seed $seed
}
python -B -m semantic_downlink.experiments.summarize_td3
```

- `simulation/td3_environment.py`：在固定模拟场景中从平均功率初始化，允许 3 次试算。策略每次直接输出新的功率分配，按 AP 用 softmax 保证份额非负、总和为 1。这里的步数是算法内部试算，并不是三个无线传输时刻。
- `algorithms/td3.py`：双评价网络、目标动作平滑、延迟更新策略，以及经验回放。用于对照的普通 TD3 不包含“基于强信道分配的残差”或“距门槛的奖励塑形”。
- `experiments/train_td3.py`：默认每个训练种子执行 24,000 步；训练、验证、测试分别使用 2,000、200、500 个不同场景，另与早期预实验场景分开。只按验证集选权重，最后在同一批测试场景上与三条规则对照。每 AP 固定 0.2 W。
- `results/td3_baseline/seed_*`：`best_actor.pt` 是验证集选中的策略权重；`training_log.jsonl` 记录阶段性验证结果；`train_summary.json` 和 `test_scenarios.jsonl` 存测试结果。为防止覆盖，每次运行需使用新的种子目录或 `--output-dir`。
- `results/td3_baseline/comparison_summary.json`：三次训练的共同测试对比，同时给出全场景保守下界和所有方法、所有种子均可查表的共同子集。若共同子集很小，不应把它当作主要结论。

普通 TD3 的训练奖励是最后一次分配的总归一化语义频谱效率。查表范围外的用户在该奖励中按零贡献处理，仅作为保守下界，测试仍将其标记为未知。测得的决策耗时是本机 CPU 上的算法耗时，不是网络传输时延。TD3 参考 [Fujimoto 等人的论文](https://proceedings.mlr.press/v80/fujimoto18a.html)。
