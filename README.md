# HCCF 课程复现 · ReChorus 2.0

本项目在 ReChorus 的 GeneralModel、BaseReader 和 BaseRunner 上实现 HCCF，采用全量排序与 ReChorus 的五个同类模型对比，包括 BPRMF、LightGCN、BUIR、NeuMF 和 DirectAU。训练结果和可视化生成命令见下文。下方分隔线之后保留 ReChorus 原始说明。

[查看主实验、消融结果与分析](docs/HCCF-results.md) ｜ [查看 SemHCCF 创新模型、消融与超参敏感性报告](docs/semhccf_experiment_report.md)

## 复现实验

在仓库根目录运行。测试环境为 Linux、Python 3.12、PyTorch 2.7.1+cu118、Tesla T10 16 GiB。服务器已有 `ml26_torch` 环境，PyYAML 装在仓库的 `.course_deps` 目录，启动脚本会自动加载该目录。新机器可在独立 Python 环境中安装依赖。

```bash
# 仅新环境需要安装。按实际 GPU 驱动选择适合的 PyTorch 版本。
python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cu118
python -m pip install -r requirements-course.txt

# 数据准备与正式对比
python scripts/prepare_ml1m.py
bash scripts/run_course.sh --models HCCF BPRMF LightGCN BUIR NeuMF DirectAU
# 在 Grocery 上分别关闭对比损失、关闭超图及对比损失、减少超边、调整损失权重
bash scripts/run_course.sh --datasets grocery --models noSSL noHyper hyper64 ssl01
# 独立重算测试指标、配对用户重采样和生成离线报告
PYTHONPATH=.course_deps python scripts/verify_results.py --expect 16 --replay
python scripts/paired_users.py
python scripts/report.py
```

- 服务器可直接执行 `source ~/miniforge3/bin/activate ml26_torch` 后使用上述数据准备及后续命令。需要重跑时指定新的 `--out log/course/repeat`，验证、重采样和报告脚本也传入同一目录。只补一个种子时可给训练脚本增加 `--seed 1`。相同配置和路径下已完成的实验会跳过，中断且未写入 result.json 的运行从头训练。修改源代码后请换输出目录。
- 每次实验保存在 `log/course/runs/<dataset>/<model>/seed0/`。config.json 记录参数、GPU 及数据哈希，epochs.csv 记录训练损失、用时与验证指标，best.pt 是验证集最佳权重，top20.tsv 是逐用户推荐及分数，result.json 记录验证和测试指标。运行后根目录含 summary.csv、paired-0.csv、report-0.html。模型权重及生成数据不加入 Git。
- CPU 回归测试可用 `PYTHONPATH=src:.course_deps python -m unittest discover -s tests -v`。使用上游 `main.py` 单独运行 HCCF 时，从 src 执行 `PYTHONPATH=../.course_deps python main.py --model_name HCCF --path ../data --dataset Grocery_and_Gourmet_Food`。六模型比较请使用课程脚本，避免混用上游基线的采样评测。

## 数据与评测

| 数据集 | 训练交互 | 验证交互 | 测试交互 | 测试用户 |
|---|---:|---:|---:|---:|
| Amazon Grocery | 121,892 | 14,681 | 14,681 | 14,681 |
| MovieLens-1M | 568,761 | 2,562 | 2,874 | 226 |

Grocery 沿用仓库的三份 CSV，忽略采样候选列。MovieLens 原始压缩包来自 [GroupLens](https://grouplens.org/datasets/movielens/1m/)，脚本按照仓库 MovieLens-1M.ipynb 的 Top-K 流程处理。将评分至少为 4 的记录作为正例，保留正例数至少为 5 的用户及物品，按 UTC+8 的自然日跨度在 80% 和 90% 处分割，移除在训练集未出现的用户和物品。输出仅包含排序所需字段及 ID 映射。天数比例与交互条数比例不同。

所有模型使用相同的训练正例和独立于模型随机数的采样器。HCCF、BPRMF、LightGCN 和 NeuMF 为每个正例均匀采一个该用户在训练中未交互的负例。BUIR 与 DirectAU 仅使用正例，保留各自的训练目标。验证和测试按用户对全部真实物品排序，排除 ID 0 与训练已见物品，测试时不另屏蔽验证项。HR 衡量是否至少命中一次，Recall 除以该用户的正例数，NDCG 使用二值相关性和截断理想排序折损，最终按用户等权平均。Grocery 每个用户只有一个测试正例，HR 和 Recall 等值。两个数据集的数值不宜直接横向比较。

## 模型和实验设计

- 嵌入维度 32，batch size 4096，Adam 学习率 0.001，随机种子 0。每轮验证，用 NDCG@20 最优的权重评测测试集。最多 100 轮，连续 10 轮未提升则停止。课程脚本在选定权重后才计算测试指标。
- HCCF 结合归一化二部图与参数化超图，用 BPR 和逐层 InfoNCE 联合训练。每层的局部图分支停止对比梯度，采样节点取批内去重用户和正例物品。超边 128，传播 2 层，保留率 0.5，温度 0.1，显式平方 L2 系数 1e-6。Grocery 用对比权重 0.2，MovieLens-1M 用 0.5。取值参考[作者 PyTorch 配置](https://github.com/akaxlh/HCCF#how-to-run-the-code)，其中作者的 MovieLens 配置针对 10M，本项目将它迁移到 1M。数据、划分和模型选择依据课程任务，不能视作原论文数值复刻。
- BPRMF 和 LightGCN 使用框架现有实现，Adam weight decay 1e-6，LightGCN 采用框架默认的 3 层传播。课程 Runner 直接调用两者的全部向量，统一屏蔽和排序规则。
- BUIR 用动量 0.995，每次更新在线网络后更新目标网络。DirectAU 使用 gamma 0.3，通过矩阵乘法计算同一批次内非对角向量对的均匀性损失。NeuMF 的 MF 与 MLP 两个分支各有 32 维嵌入，隐藏层宽 64，dropout 0.2。三者的 Adam weight decay 均为 1e-6。统一名义维度不代表参数量相等。
- 新增基线的适配代码位于 `src/course_baselines.py`。BUIR 的两个打分项合并为拼接向量的内积，NeuMF 在评测时预计算第一层的用户项和物品项，保留后续非线性计算。验证脚本用前 16 个测试用户和全部真实物品核对优化前后的得分。完整推荐列表的指标另行独立复算。
- 消融中 noSSL 只移除对比损失，noHyper 同时关闭超图与对比损失。要区分超图本身的影响，应比较 noSSL 与 noHyper。hyper64 与 ssl01 各自只改变完整模型的一个参数。分组均为独立实验，按预设配置呈现。
- paired-0.csv 按测试用户成对重采样 5,000 次，报告 HCCF 减去各基线的差值与 95% 百分位区间。区间以本次训练权重为条件，不包含训练随机性。训练任务可能共用 GPU，用时仅作运行记录。

论文参考 [Xia et al., Hypergraph Contrastive Collaborative Filtering, SIGIR 2022](https://arxiv.org/abs/2204.12200)。框架参考 [ReChorus](https://github.com/THUwangcy/ReChorus)。

---

![logo](./docs/_static/logo2.0.png)
---

![PyPI - Python Version](https://img.shields.io/badge/pyhton-3.10-blue) 
[![License](https://img.shields.io/badge/License-MIT-blue.svg)](./LICENSE)
![GitHub repo size](https://img.shields.io/github/repo-size/THUwangcy/ReChorus) 
[![arXiv](https://img.shields.io/badge/arXiv-ReChorus-%23B21B1B)](https://arxiv.org/abs/2405.18058)


ReChorus2.0 is a modular and task-flexible PyTorch library for recommendation, especially for research purpose. It aims to provide researchers a flexible framework to implement various recommendation tasks, compare different algorithms, and adapt to diverse and highly-customized data inputs. We hope ReChorus2.0 can serve as a more convinient and user-friendly tool for researchers, so as to form a "Chorus" of recommendation tasks and algorithms.

The previous version of ReChorus can be found at [ReChorus1.0](https://github.com/THUwangcy/ReChorus/tree/ReChorus1.0)

## What's New in ReChorus2.0:

- **New Tasks**: Newly supporting the context-aware top-k recommendation and CTR prediction task. Newly supporting the Impression-based re-ranking task.
- **New Models**: Adding Context-aware Recommenders and Impression-based Re-ranking Models. Listed below.
- **New dataset format**: Supporting various contextual feature input. Customizing candidate item lists in training and evaluation. Supporting variable length positive and negative samples.
- **Task Flexible**: Each model can serve for different tasks, and task switching is conveniently achieved by altering *model mode*.
  

This framework is especially suitable for researchers to choose or implement desired experimental settings, and compare algorithms under the same setting. The characteristics of our framework can be summarized as follows:

- **Modular**: primary functions modularized into distinct components: runner, model, and reader, facilitating code comprehension and integration of new features.
  
- **Swift**: concentrate on your model design ***in a single file*** and implement new models quickly.

- **Efficient**: multi-thread batch preparation, special implementations for the evaluation, and around 90% GPU utilization during training for deep models.

- **Flexible**: implement new readers or runners for different datasets and experimental settings, and each model can be assigned with specific helpers.

## Structure

Generally, ReChorus decomposes the whole process into three modules:

- [Reader](https://github.com/THUwangcy/ReChorus/tree/master/src/helpers/BaseReader.py): read dataset into DataFrame and append necessary information to each instance
- [Runner](https://github.com/THUwangcy/ReChorus/tree/master/src/helpers/BaseRunner.py): control the training process and model evaluation, including evaluation metrics.
- [Model](https://github.com/THUwangcy/ReChorus/tree/master/src/models/BaseModel.py): define how to generate output (predicted labels or ranking scores) and prepare batches.

![logo](./docs/_static/module_new.png)

## Requirements & Getting Started
See in the doc for [Requirements & Getting Started](https://github.com/THUwangcy/ReChorus/tree/master/docs/Getting_Started.md).

## Tasks & Settings

The tasks & settings are listed below

<table>
<tr><th> Tasks </th><th> Runner </th><th> Metrics </th><th> Loss Functions</th><th> Reader </th><th> BaseModel </th><th> Models</th><th> Model Modes </th></tr>
<tr><td rowspan="3"> Top-k Recommendation </td><td rowspan="3"> BaseRunner </td><td rowspan="3"> HitRate NDCG </td><td rowspan="3"> BPR </td><td> BaseReader </td><td> BaseModel.GeneralModel </td><td> general </td><td> '' </td></tr>
<tr><td> SeqReader </td><td> BaseModel.SequentialModel </td><td> sequential </td><td> '' </td></tr>
<tr><td> ContextReader </td><td> BaseContextModel.ContextModel </td><td> context </td><td> 'TopK' </td></tr>
<tr><td> CTR Prediction </td><td> CTRRunner </td><td> AUC Logloss </td><td> BPR, BCE </td><td> ContextReader </td><td> BaseContextModel.ContextCTRModel </td><td> context </td><td> 'CTR' </td></tr>
<tr><td rowspan="4"> Impression-based Ranking </td><td rowspan="4"> ImpressionRunner </td><td rowspan="4"> HitRate NDCG MAP </td><td rowspan="4"> List-level BPR, Listnet loss, Softmax cross entropy loss, Attention rank </td><td> ImpressionReader </td><td> BaseImpressionModel.ImpressionModel </td><td> general </td><td> 'Impression' </td></tr>
<tr><td> ImpressionSeqReader </td><td> BaseImpressionModel.ImpressionSeqModel </td><td> sequential </td><td> 'Impression' </td></tr>
<tr><td> ImpressionReader </td><td> BaseRerankerModel.RerankModel </td><td> reranker </td><td> 'General' </td></tr>
<tr><td> ImpressionSeqReader </td><td> BaseRerankerModel.RerankSeqModel </td><td> reranker </td><td> 'Sequential' </td></tr>
</table>


## Arguments
See in the doc for [Main Arguments](https://github.com/THUwangcy/ReChorus/tree/master/docs/Main_Arguments.md).

## Models
See in the doc for [Supported Models](https://github.com/THUwangcy/ReChorus/tree/master/docs/Supported_Models.md).

Experimental results and corresponding configurations are shown in [Demo Script Results](https://github.com/THUwangcy/ReChorus/tree/master/docs/demo_scripts_results/README.md).


## Citation

**If you find ReChorus is helpful to your research, please cite either of the following papers. Thanks!**

```
@inproceedings{li2024rechorus2,
  title={ReChorus2. 0: A Modular and Task-Flexible Recommendation Library},
  author={Li, Jiayu and Li, Hanyu and He, Zhiyu and Ma, Weizhi and Sun, Peijie and Zhang, Min and Ma, Shaoping},
  booktitle={Proceedings of the 18th ACM Conference on Recommender Systems},
  pages={454--464},
  year={2024}
}
```
```
@inproceedings{wang2020make,
  title={Make it a chorus: knowledge-and time-aware item modeling for sequential recommendation},
  author={Wang, Chenyang and Zhang, Min and Ma, Weizhi and Liu, Yiqun and Ma, Shaoping},
  booktitle={Proceedings of the 43rd International ACM SIGIR Conference on Research and Development in Information Retrieval},
  pages={109--118},
  year={2020}
}
```
```
@article{王晨阳2021rechorus,
  title={ReChorus: 一个综合, 高效, 易扩展的轻量级推荐算法框架},
  author={王晨阳 and 任一 and 马为之 and 张敏 and 刘奕群 and 马少平},
  journal={软件学报},
  volume={33},
  number={4},
  pages={0--0},
  year={2021}
}
```

This is also our public implementation for the following papers (codes and datasets to reproduce the results can be found at corresponding branch):


- *Chenyang Wang, Min Zhang, Weizhi Ma, Yiqun Liu, and Shaoping Ma. [Make It a Chorus: Knowledge- and Time-aware Item Modeling for Sequential Recommendation](http://www.thuir.cn/group/~mzhang/publications/SIGIR2020Wangcy.pdf). In SIGIR'20.*

```bash
git clone -b SIGIR20 https://github.com/THUwangcy/ReChorus.git
```

- *Chenyang Wang, Weizhi Ma, Min Zhang, Chong Chen, Yiqun Liu, and Shaoping Ma. [Towards Dynamic User Intention: Temporal Evolutionary Effects of Item Relations in Sequential Recommendation](https://chenchongthu.github.io/files/TOIS-KDA-wcy.pdf). In TOIS'21.*

```bash
git clone -b TOIS21 https://github.com/THUwangcy/ReChorus.git
```

- *Chenyang Wang, Weizhi Ma, Chong, Chen, Min Zhang, Yiqun Liu, and Shaoping Ma. [Sequential Recommendation with Multiple Contrast Signals](https://dl.acm.org/doi/pdf/10.1145/3522673). In TOIS'22.*

```bash
git clone -b TOIS22 https://github.com/THUwangcy/ReChorus.git
```

- *Chenyang Wang, Zhefan Wang, Yankai Liu, Yang Ge, Weizhi Ma, Min Zhang, Yiqun Liu, Junlan Feng, Chao Deng, and Shaoping Ma. [Target Interest Distillation for Multi-Interest Recommendation](). In CIKM'22.*

```bash
git clone -b CIKM22 https://github.com/THUwangcy/ReChorus.git
```

## Contact

**ReChorus 1.0**: Chenyang Wang (THUwangcy@gmail.com)

**ReChorus 2.0**: Jiayu Li (lijiayu997@gmail.com), Hanyu Li (l-hy12@outlook.com)

<!-- MARKDOWN LINKS & IMAGES -->

<!-- https://www.markdownguide.org/basic-syntax/#reference-style-links -->

[contributors-shield]: https://img.shields.io/github/contributors/othneildrew/Best-README-Template.svg?style=flat-square
[contributors-url]: https://github.com/othneildrew/Best-README-Template/graphs/contributors
[forks-shield]: https://img.shields.io/github/forks/othneildrew/Best-README-Template.svg?style=flat-square
[forks-url]: https://github.com/othneildrew/Best-README-Template/network/members
[stars-shield]: https://img.shields.io/github/stars/othneildrew/Best-README-Template.svg?style=flat-square
[stars-url]: https://github.com/othneildrew/Best-README-Template/stargazers
[issues-shield]: https://img.shields.io/github/issues/othneildrew/Best-README-Template.svg?style=flat-square
[issues-url]: https://github.com/othneildrew/Best-README-Template/issues
[license-shield]: https://img.shields.io/github/license/othneildrew/Best-README-Template.svg?style=flat-square
[license-url]: https://github.com/othneildrew/Best-README-Template/blob/master/LICENSE.txt
[linkedin-shield]: https://img.shields.io/badge/-LinkedIn-black.svg?style=flat-square&logo=linkedin&colorB=555
[linkedin-url]: https://linkedin.com/in/othneildrew
[product-screenshot]: images/screenshot.png
