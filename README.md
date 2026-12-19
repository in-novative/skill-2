# Skill-2

研究给定 Skill 后如何提高 Agent 的首次任务执行成功率。测试时每个任务仅运行一条连续轨迹，不采用错误后恢复、重试或候选择优。

## 当前状态

**从 [X203 实验手册](pilot/X203实验手册.md) 开始。** 手册覆盖环境选择、模型下载、冻结模型基线、LoRA 训练、单次执行评测与配对比较。

现有实验为固定五动作空间的合成预实验。本地用官方分词器和随机初始化的小模型检查了运行流程，尚未在沐曦 X203 上测试完整预训练模型。SOPBench 公开轨迹用于离线诊断，不能当作新测得的严格首次成功率。

## 代码

| 文件 | 用途 |
|---|---|
| `first_attempt_demo.py` | 检查首次成功率的合成判分示例 |
| `pilot/fetch_sop.py` | 下载固定版本的 SOPBench 评测来源和轨迹 |
| `pilot/analyze.py` | 离线汇总公开轨迹并生成分析表 |
| `pilot/audit_prerequisites.py` | 扫描开发集中的工具前置条件和认证记录 |
| `pilot/prepare_review.py` | 生成分层复核样本，并按回合查看公开轨迹 |
| `pilot/build_triplets.py` | 验证合成三值决策样本及合法动作标注 |
| `pilot/decision_sets.py` | 验证部分可观测流程中的多路径监督标签 |
| `pilot/check_metax_env.py` | 不下载模型地盘点 MetaX 服务器环境，可选测试小矩阵反向传播 |
| `pilot/x203.sh` | 在 Linux 服务器分阶段配置环境、下载模型、训练和评测 |
| `pilot/qwen_snapshot.py` | 下载指定提交的 Qwen3.5-4B 或 2B，核验分片 |
| `pilot/permit_tasks.py`、`pilot/test_permit.py` | 合成取证工作流、离线训练标签、单次轨迹模拟及测试 |
| `pilot/run_permit.py` | 两种冻结提示、三种 LoRA 监督目标与单次评测 |
| `pilot/compare_permit.py` | 配对比较、错转对和对转错统计、按规则重采样 |

## 本地复现

合成环境自检只需要 Python 标准库。推荐 Python 3.10 或更高版本。

```bash
python pilot/test_permit.py
python pilot/permit_tasks.py
```

以下离线分析首次运行需要联网获取固定提交中的 SOPBench 数据。

```bash
python -X utf8 pilot/fetch_sop.py qwen3.5-4b qwen3.5-2b
python -X utf8 pilot/analyze.py
python -X utf8 pilot/audit_prerequisites.py
python -X utf8 pilot/prepare_review.py
python -X utf8 pilot/build_triplets.py
python -X utf8 pilot/decision_sets.py
python -X utf8 first_attempt_demo.py
```

以上程序使用 Python 标准库。运行时间、输出和模型可用性取决于实际环境。环境检查器默认只做系统盘点。X203 算子测试需在分配到 GPU、且已安装兼容 PyTorch 的服务器环境中运行。

## 数据与许可证

原始 SOPBench 轨迹不存入 Git。运行 `fetch_sop.py` 可重新下载。上游仓库提交号为 `8790ed7406acbd22270f90bd1c4038de3fc5db8f`。SOPBench 数据采用 CC BY 4.0，代码采用 MIT。请引用其论文并遵守上游许可。相关许可证与数据说明保存在 `pilot/source/`。

```bibtex
@inproceedings{li2026sopbench,
  title     = {SOPBench: Evaluating Language Agents at Following Standard Operating Procedures and Constraints},
  author    = {Li, Zekun and Huang, Shinda and Wang, Jiangtian and Zhang, Nathan and Antoniades, Antonis and Hua, Wenyue and Zhu, Kaijie and Zeng, Sirui and Wang, Chi and Wang, William Yang and Yan, Xifeng},
  booktitle = {Proceedings of the 2026 Conference on Empirical Methods in Natural Language Processing},
  year      = {2026}
}
```

## 研究材料

- `文献对照表.md` 汇总相关工作和与本课题的关系。
- `研究建议.md` 比较候选研究方向。
- `pilot/单卡研究方案.md` 记录当前方法假设与实验设计。
- `pilot/受限查询诊断.md` 说明轨迹筛查过程、局限及复核样本。
- `pilot/X203启动指南.md` 说明本地开发、GitHub 同步和服务器运行流程。

本仓库的研究假设仍待实验检验。公开轨迹中的统计和原生评分不应表述为新方法效果。
