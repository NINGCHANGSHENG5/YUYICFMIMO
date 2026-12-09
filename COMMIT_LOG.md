# 提交记录

本文件记录 `D:\DHY\YUYICFMIMO` 仓库的提交历史。仓库于 2026-12-09 初始化，默认分支 `main`。

## 仓库概况

| 项目 | 内容 |
|---|---|
| 仓库路径 | `D:\DHY\YUYICFMIMO` |
| 远程仓库 | `https://github.com/NINGCHANGSHENG5/YUYICFMIMO`（公开） |
| 默认分支 | `main` |
| 已跟踪文件 | 52 个 |
| 仓库体积 | 约 12.46 MB |

---

## Commit 1 — 初始提交

| 字段 | 内容 |
|---|---|
| 提交哈希 | `e16edcd2d97daee40a814913f9ffe491f4718b40` |
| 短哈希 | `e16edcd` |
| 提交时间 | 2026-12-09 16:48:43 +0800 |
| 作者 | NINGCHANGSHENG5 `<ningchangsheng5@gmail.com>` |
| 变更文件 | 52 个（新增 52，修改 0，删除 0） |

**提交说明**

> 初始提交：去蜂窝下行语义通信功率分配项目

这是仓库的首次提交，把项目现有全部内容纳入版本管理，作为后续开发的基线。内容包括强化学习算法实现、语义通信下行仿真、预实验与 TD3 基线的实验结果，以及参考论文。

### 文件清单

**根目录（2 个）**

- `.gitignore` — 提交时新建，排除 Python 缓存、虚拟环境、编辑器与系统临时文件
- `Resource_Allocation_for_Text_Semantic_Communications.pdf` — 参考论文

**`LZCCODE/`（22 个）— 强化学习算法与场景生成**

| 文件 | 作用 |
|---|---|
| `main.py` | 训练主入口 |
| `environment.py` | 强化学习环境封装 |
| `ddpg.py` / `actor.py` / `critic.py` | DDPG 算法实现 |
| `td3.py` / `td3_actor.py` / `td3_critic.py` | TD3 算法实现 |
| `ppo.py` / `ppo_actor.py` / `ppo_critic.py` | PPO 算法实现 |
| `sac.py` / `sac_actor.py` / `sac_critic.py` | SAC 算法实现 |
| `buffer.py` | 经验回放缓冲 |
| `generate_downlink_scenario.py` | 下行场景生成 |
| `compare_downlink.py` | 方案对比脚本 |
| `plot_lambda.py` / `plot_rate_cdf.py` | 绘图脚本 |
| `dataset/data1.mat`、`dataset/sem_table.mat` | 场景数据与语义相似度查表 |
| `results/downlink_data1_comparison.json` | 历史对比结果 |

**`semantic_downlink/`（28 个）— 语义通信下行仿真与实验**

- `README.md` — 项目说明与运行方式
- `simulation/downlink_model.py` — 下行仿真模型，输出 SINR、可达频谱效率、相似度、语义频谱效率
- `simulation/td3_environment.py` — TD3 训练环境
- `algorithms/baselines.py` — 平均分配、按信道强度分配基线
- `algorithms/semantic_greedy.py` — 语义贪心分配
- `algorithms/td3.py` — TD3 算法
- `experiments/run_baselines.py` — 基线实验入口
- `experiments/train_td3.py` — TD3 训练入口
- `experiments/summarize_td3.py` — 结果汇总
- `results/pilot_baselines/` — 预实验基线结果（汇总 JSON + 逐场景 JSONL）
- `results/pilot_semantic_greedy/` — 预实验三方案对比结果
- `results/td3_baseline/` — TD3 基线，种子 11/22/33 各含训练日志、测试逐场景结果、模型权重 `best_actor.pt`

### 统计

按文件类型：

| 类型 | 数量 |
|---|---|
| `.py` | 27 |
| `.json` | 9 |
| `.jsonl` | 8 |
| `.pt` | 3 |
| `.mat` | 2 |
| `.pdf` | 1 |
| `.md` | 1 |
| `.gitignore` | 1 |

按目录：`semantic_downlink/` 28 个，`LZCCODE/` 22 个，根目录 2 个。

---

## Commit 2 — 添加提交记录

| 字段 | 内容 |
|---|---|
| 提交说明 | 文档：新增提交记录 COMMIT_LOG.md |
| 变更文件 | 1 个（新增） |

补充本文件，用于记录仓库的提交历史。

---

## 推送记录

| 字段 | 内容 |
|---|---|
| 首次推送时间 | 2026-12-09 17:09 +0800 |
| 远程地址 | `https://github.com/NINGCHANGSHENG5/YUYICFMIMO.git` |
| 推送分支 | `main → origin/main`（已建立跟踪关系） |
| 推送内容 | 2 个提交，52 个文件，约 12.46 MB |
| 结果 | 成功，远程 HEAD 与本地一致（`3795a611eb7cf0e589915344bfc9a58ef006c577`） |

## 后续建议

1. **远程备份**：已完成，仓库已推送至 GitHub 公开仓库。日常改动走 `git add -A` → `git commit` → `git push` 即可。当前机器访问 `github.com` 需要本地代理（`127.0.0.1:7890`）处于运行状态，否则推送会因网络不通失败。
2. **大文件**：`results/` 下 12MB 的结果数据（`.jsonl` 逐场景记录、`.pt` 权重）已一并提交。若后续推送远程且结果文件持续增长，建议改用 Git LFS 管理 `.pt` 与超过 5MB 的 `.jsonl`。
3. **忽略规则**：`.gitignore` 已排除 `__pycache__/`、`*.pyc`、`.venv/` 等，如需新增规则直接编辑该文件。
4. **提交身份**：当前使用全局配置 `NINGCHANGSHENG5 <ningchangsheng5@gmail.com>`。若需更换，可在仓库内执行 `git config user.name "..."` 与 `git config user.email "..."`，已产生的历史提交可用 `git commit --amend --author="姓名 <邮箱>"` 修改。

---

*本记录由 WorkBuddy 于 2026-12-09 生成。*
