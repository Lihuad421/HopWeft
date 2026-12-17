# HopWeft

**多跳检索里，两篇看似相关的文档，能不能接上同一条证据链？**

An explainable CPU reranker for two-document evidence retrieval. It scores every pair in a short candidate list, points to the sentence that connects them, and accounts for the margin over the runner-up. No API key or LLM is required.

![HopWeft compares a lexical decoy with a pair linked by a sentence in Lark Pier](evidence.svg)

## 先跑一个例子

码头的介绍里写了设计师的名字。另一篇文章写了她的家乡和河流。题目里没有设计师的名字，按关键词检索却很容易找出一篇同名河流的介绍。

```bash
git clone https://github.com/Lihuad421/HopWeft.git
cd HopWeft
python -m pip install .
python -m hopweft
python -m unittest -v
```

Python 3.11+。推理只依赖 NumPy，预训练的 19 个系数随代码提供。

| 输出字段 | 内置样例的读法 |
| --- | --- |
| `selected` | `Lark Pier` 和 `Mina Dove` 两篇文档 |
| `witnesses` | 码头介绍中的第 0 句提到了 Mina Dove |
| `without_link_terms` | 关掉连接项后，选择变成 `Lark Pier` 和 `Lark River` |
| `margin` | 获选组合比次优组合高约 6.13 分 |
| `contributions` | 逐项分差之和等于总分差，负值表示该特征支持次优组合 |

这里给出的是**检索依据**。同名人物、掩饰关系的代词和跨句别名都可能造成误判。没有找到字面连接时，`witnesses` 允许为空。

## 在 RAG 中使用

把初检得到的 2 到 64 篇文档传入，每篇需要唯一标题和分好句的正文。也可以把相同结构保存成 JSON，外层字段为 `question` 和 `passages`，使用 `python -m hopweft case.json` 运行。

```python
from hopweft import Passage, rank

docs = [
    Passage("North Mill", ("The mill was designed by Rue Allen.",)),
    Passage("Rue Allen", ("Rue Allen was born in Kirkwall.",)),
    Passage("Mill District", ("The mill district has a new design.",)),
]
trace = rank("Where was the designer of North Mill born?", docs)
context = [p for p in docs if p.title in trace["selected"]]
print(trace["selected"], trace["witnesses"])
```

The downstream reader can keep the selected passages and cite the returned zero-based sentence indices. The margin measures a score difference and has no probability calibration.

## 如何连接两篇文档

1. **列出所有组合。** 标题排序后枚举无序对，消除输入顺序对并列结果的影响。10 篇候选产生 45 对。局部特征包含候选集内的 BM25、标题命中、相邻词组、两篇对查询词的互补覆盖等。
2. **找到有方向的提及。** 若 A 的某句出现 B 的完整标题词序列，则建立 A → B。去掉标题末尾括号以匹配常见消歧标题。多句命中时，保留覆盖问题词权重最高的那句。
3. **衡量连接的具体程度。** 一条边的权重为 `1 / sqrt(outdegree(A) × indegree(B))`。将它与起点覆盖度、终点未被问题直接命名的程度、见证句提供的额外词等交互。双向边按特征分别取最大值，另记是否互指。
4. **对整组候选训练。** 每题独立归一化。令 `s = Xw`，最小化平均 `logsumexp(s) − s[gold]` 加 L2 正则。用分段归约计算梯度，允许每道题有不同数量的文档。训练脚本检查训练和开发题 ID 无交集。

[推理与解释](hopweft.py) · [数据适配与损失函数](benchmark.py) · [数值梯度、乱序和泄漏检查](test_hopweft.py)

## HotpotQA distractor 实测

使用固定版本第一个训练分片的前 12,000 题训练，在完整开发集的 7,405 题上评测。指标是**两篇支持文档都找对**的题目比例，以及正确文档数除以 2 后的平均值。题型只用于分组统计。所有模型都看相同的候选文档，未读取答案列。

| 方法 | 两篇全对 | 桥接题 · 5,918 | 比较题 · 1,487 | 文档召回 |
| --- | ---: | ---: | ---: | ---: |
| BM25 前两篇 | 35.92% | 36.31% | 34.36% | 65.43% |
| 11 个文本特征，重新训练 | 65.35% | 58.43% | **92.87%** | 80.77% |
| 文本特征 + 单个提及标记，重新训练 | 78.74% | 77.15% | 85.07% | 88.11% |
| HopWeft | **84.29%** | **82.17%** | 92.74% | **91.30%** |

完整模型选对 6,242 题。与简单提及模型相比，579 题由错变对，168 题由对变错，净增 **5.55 个百分点**。按题做 2,000 次配对 bootstrap，95% 区间约为 +4.82 至 +6.27 个百分点。比较题上纯文本模型稍好。表中的消融均重新训练，区别于单题输出中把连接项直接置零的诊断。

```bash
python -m pip install ".[benchmark]"
python benchmark.py --workers 2 --output rerun.json
python -m hopweft --model rerun.json
```

首次复现实验会下载约 193 MB 的 Parquet 文件并校验 SHA-256。可用 `--cache PATH` 指向已下载的目录，或用 `--train 300 --dev 100` 快速检查流程。[原始汇总与系数](results.json) 含两组对照、回退题 ID 和区间。参考运行使用 Python 3.12、NumPy 2.5.5、SciPy 1.18.1 和 PyArrow 26.0.1。

## 边界与来源

- 这是已给候选集上的两篇文档重排。初检漏召回、三跳以上的任务、最终答案生成都不在指标里。候选对数随文档数平方增长。
- 模型在英文材料上训练。分词支持基础汉字切分，中文效果尚未验证。文档共享和题目模板可能降低按题重采样所反映的不确定性。
- 实现将有向提及的稀缺度、见证句定位、与次优组合的分差核算放进同一套重排器。多跳段落检索和桥接推理已有相关研究，见 [Multi-Hop Paragraph Retrieval](https://aclanthology.org/P19-1222/) 和 [Simple yet Effective Bridge Reasoning](https://aclanthology.org/D19-5806/)。
- 数据来自 Yang 等人的 [HotpotQA](https://hotpotqa.github.io/)（[EMNLP 2018](https://aclanthology.org/D18-1259/)，CC BY-SA 4.0），通过 [固定版本镜像](https://huggingface.co/datasets/hotpotqa/hotpot_qa/tree/1908d6afbbead072334abe2965f91bd2709910ab/distractor) 获取。仓库不附原文。
- 代码采用 [MIT](LICENSE) 许可。开发过程中使用了 AI 辅助编程，训练、评测与离线测试均可本地重跑。
