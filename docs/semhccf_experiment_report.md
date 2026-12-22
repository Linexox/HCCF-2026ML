# SemHCCF 创新模型与实验结果汇总（统一全量排序协议）

> 本报告基于合并后的 `main` 分支，全部 **38 组实验**（6 个基线/原版模型 × 2 数据集 + 4 组原版 HCCF 消融 + 22 组 SemHCCF 主实验/消融/超参）均在同一台 RTX 3090 节点、同一套 [`src/course.py`](../src/course.py) 与 [`HCCFRunner`](../src/helpers/HCCFRunner.py) 全量排序管线下重新运行（`emb_size=32, batch_size=4096, lr=0.001, seed=0, epochs=100, early_stop=10`，主指标 `NDCG@20`）。  
> 全部 38 组实验均已通过 [`scripts/verify_results.py`](../scripts/verify_results.py) `--expect 38 --replay` 独立权重回放与数据哈希核验。原始汇总见 [`docs/results/summary.csv`](results/summary.csv)，配对 Bootstrap 显著性检验见 [`docs/results/paired-semhccf-0.csv`](results/paired-semhccf-0.csv)，离线交互式图表见 [`docs/results/report-0.html`](results/report-0.html)。

---

## 一、问题动机与创新点设计

在同口径原版 `HCCF` 复现（[`docs/HCCF-results.md`](HCCF-results.md)）中，暴露出两个关键瓶颈：
1. **Amazon Grocery 消融中，完整 `HCCF`（`NDCG@20=0.02484`）未能超越移除超图与对比损失的纯图分支 `noHyper`（`0.02697`）**；
2. **MovieLens-1M 上，原版 `HCCF` 仅排第 5 / 6 名（`NDCG@20=0.06928`）**，明显落后于 `BPRMF`、`NeuMF`、`LightGCN` 和 `BUIR`。

针对上述现象，我们提出 **`SemHCCF`**（[`src/models/general/SemHCCF.py`](../src/models/general/SemHCCF.py)），包含两项核心创新：

### 创新 1：谱归一化超图路由（解决超图范数爆炸）
原版 `HCCF` 的超图传播 $H H^\top E$（$H = E W$）未对超边度归一化，谱范数随节点数 $N$ 膨胀；实测原版第 2 层超图嵌入范数高达局部 GCN 的 **6.4×（Grocery）** 与 **9.0×（ML-1M）**，直接淹没细粒度局部协同信号。

`SemHCCF` 将超图关联矩阵改写为**余弦 Softmax 路由 + 对称超边度归一化**：
$$H = \operatorname{softmax}\!\left(\frac{\hat{X}\hat{W}}{\tau_h}\right) D_e^{-1/2}, \quad (D_e)_{kk} = \sum_{i=1}^N \operatorname{softmax}\!\left(\frac{\hat{X}\hat{W}}{\tau_h}\right)_{ik}$$
严格保证 $H H^\top$ 谱范数上界 $\le 1$，结合残差缩放 `hyper_weight` 与层均值聚合，将 L1/L2 超图-GCN 范数比稳定控制在 `0.20~0.33 / 0.06~0.14`。

### 创新 2：各向同性语义中心化 + RLMRec 风格余弦重建对齐（零推理开销）
使用离线预训练语言模型（`all-mpnet-base-v2`，768 维）编码商品/电影文本后，直接池化用户历史得到的语义先验存在严重**各向异性（Anisotropy）**：

| 数据集 | 原始物品两两余弦均值 | 原始用户先验两两余弦均值 | 均值中心化后用户先验余弦均值 |
| --- | :---: | :---: | :---: |
| `Amazon Grocery` | 0.2709 | 0.5946 | **0.0128** |
| `MovieLens-1M` | 0.4881 | **0.9371** | **0.2509** |

`SemHCCF` 在加载冻结语义特征后：
1. 对目录物品（ID `1..N`，保留占位 ID `0` 为零向量）执行**均值中心化 + $L_2$ 归一化**，再严格仅基于 `train_clicked_set` 池化用户语义先验（零验证/测试泄露）；
2. 引入轻量重建头 $\psi: \mathbb{R}^d \to \mathbb{R}^{d_{\text{sem}}}$，最小化无假负样本排斥的余弦重建损失 $\mathcal{L}_{\text{align}} = \mathbb{E}[1 - \cos(\psi(z_v), \tilde{e}^{\text{sem}}_v)]$，推理期不运行语言模型与重建头；
3. 同时支持**语义引导超图分支与残差融合**（`SemAddHyper`：`use_sem_hyper=1, use_sem_eval=1`），用于评估不同交互稠密度数据集上的语义注入方式。

---

## 二、主实验对比（同硬件同口径全量排序，全部 38 组重跑结果）

### 1. Amazon Grocery（14,681 测试用户，单正例，HR@K = Recall@K）

| 模型 | 最佳轮 / 实跑 | Recall@10 | NDCG@10 | HR@20 | Recall@20 | NDCG@20 | 相对 HCCF (NDCG@20) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`SemHCCF`（H=256）** | 100 / 100 | **0.04366** | **0.02313** | 0.06519 | 0.06519 | **0.02854** | **+14.9%** |
| **`SemHCCF`（默认 H=128）** | 97 / 100 | 0.04264 | 0.02248 | **0.06546** | **0.06546** | **0.02819** | **+13.5%** |
| `LightGCN` | 99 / 100 | 0.04121 | 0.01978 | 0.06444 | 0.06444 | 0.02560 | +3.1% |
| `HCCF`（原版复现） | 68 / 78 | 0.03787 | 0.01974 | 0.05810 | 0.05810 | 0.02484 | — |
| `DirectAU` | 73 / 83 | 0.03760 | 0.01878 | 0.05987 | 0.05987 | 0.02437 | -1.9% |
| `BPRMF` | 72 / 82 | 0.03419 | 0.01789 | 0.05558 | 0.05558 | 0.02328 | -6.3% |
| `NeuMF` | 47 / 57 | 0.02970 | 0.01414 | 0.05170 | 0.05170 | 0.01968 | -20.8% |
| `BUIR` | 10 / 20 | 0.01376 | 0.00664 | 0.02316 | 0.02316 | 0.00901 | -63.7% |

### 2. MovieLens-1M（226 测试用户，多正例）

| 模型 | 最佳轮 / 实跑 | Recall@10 | NDCG@10 | HR@20 | Recall@20 | NDCG@20 | 相对 HCCF (NDCG@20) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `BPRMF` | 50 / 60 | **0.06538** | **0.08762** | 0.40265 | 0.10713 | **0.09741** | +40.6% |
| **`SemHCCF`（`SemAddHyper`，双超图+融合）** | **78 / 88** | 0.06407 | 0.08531 | **0.41150** | **0.10941** | **0.09335** | **+34.7%** |
| `NeuMF` | 64 / 74 | 0.06204 | 0.08466 | 0.37168 | 0.09088 | 0.08789 | +26.9% |
| `SemNorm`（仅谱归一化超图） | 17 / 27 | 0.05050 | 0.07376 | 0.39381 | 0.08896 | 0.08200 | +18.4% |
| `LightGCN` | 7 / 17 | 0.05059 | 0.07218 | 0.37611 | 0.08411 | 0.07937 | +14.6% |
| `BUIR` | 3 / 13 | 0.05489 | 0.07170 | 0.36726 | 0.08829 | 0.07752 | +11.9% |
| `SemHCCF`（默认，仅重建对齐） | 7 / 17 | 0.05200 | 0.07068 | 0.37168 | 0.08327 | 0.07743 | +11.8% |
| `HCCF`（原版复现） | 11 / 21 | 0.04905 | 0.05918 | 0.36726 | 0.09251 | 0.06928 | — |
| `DirectAU` | 2 / 12 | 0.03133 | 0.03348 | 0.27434 | 0.05320 | 0.04109 | -40.7% |

- 在 **Amazon Grocery** 上，默认 `SemHCCF` 在全部指标上排名第一，`NDCG@20` 较原版 `HCCF` 提升 **+13.5%**，较最强基线 `LightGCN` 提升 **+10.1%**（`H=256` 达 **+14.9% / +11.5%**）。
- 在 **MovieLens-1M** 上，`SemHCCF (SemAddHyper)` 取得全场最高 **`HR@20=0.41150`** 与 **`Recall@20=0.10941`**，并在 `NDCG@20` 达到 **`0.09335`**，较原版 `HCCF` 提升 **+34.7%**，较 `LightGCN` 提升 **+17.6%**，较 `NeuMF` 提升 **+6.2%**。

---

## 三、配对用户 Bootstrap 统计显著性检验（5,000 次重采样）

基于 [`docs/results/paired-semhccf-0.csv`](results/paired-semhccf-0.csv)（Grocery 使用默认 `SemHCCF`，ML-1M 使用 `SemAddHyper`；95% 区间完全大于 0 表示在 $p<0.05$ 水平统计显著优于对比模型）：

| 数据集 | 对比基线 | Recall@20 差值 | 95% 区间 | NDCG@20 差值 | 95% 区间 | NDCG@20 显著性 |
|---|---|---:|---:|---:|---:|:---:|
| Amazon Grocery | `HCCF` | +0.00736 | [+0.00368, +0.01103] | **+0.00335** | **[+0.00171, +0.00499]** | ✓ 显著 |
| Amazon Grocery | `LightGCN` | +0.00102 | [-0.00313, +0.00518] | **+0.00259** | **[+0.00067, +0.00449]** | ✓ 显著 |
| Amazon Grocery | `DirectAU` | +0.00559 | [+0.00157, +0.00967] | **+0.00382** | **[+0.00196, +0.00576]** | ✓ 显著 |
| Amazon Grocery | `BPRMF` | +0.00988 | [+0.00593, +0.01376] | **+0.00491** | **[+0.00304, +0.00683]** | ✓ 显著 |
| Amazon Grocery | `NeuMF` | +0.01376 | [+0.00913, +0.01819] | **+0.00852** | **[+0.00645, +0.01056]** | ✓ 显著 |
| Amazon Grocery | `BUIR` | +0.04230 | [+0.03787, +0.04666] | **+0.01919** | **[+0.01707, +0.02128]** | ✓ 显著 |
| MovieLens-1M | `HCCF` | +0.01690 | [-0.01350, +0.04693] | **+0.02407** | **[+0.00283, +0.04498]** | ✓ 显著 |
| MovieLens-1M | `LightGCN` | **+0.02531** | **[+0.00117, +0.05241]** | **+0.01398** | **[+0.00077, +0.02677]** | ✓ 显著 |
| MovieLens-1M | `DirectAU` | **+0.05622** | **[+0.02711, +0.08597]** | **+0.05226** | **[+0.03292, +0.07199]** | ✓ 显著 |
| MovieLens-1M | `BUIR` | +0.02113 | [-0.00087, +0.04490] | +0.01583 | [-0.00114, +0.03136] | 边缘正向 |
| MovieLens-1M | `NeuMF` | +0.01854 | [-0.00388, +0.04250] | +0.00546 | [-0.00754, +0.01851] | 正向 |
| MovieLens-1M | `BPRMF` | +0.00228 | [-0.01800, +0.02326] | -0.00406 | [-0.01417, +0.00615] | 无显著差异 |

> 在 Amazon Grocery 上，`SemHCCF` 的 `NDCG@20` **相对全部 6 个模型（含 `HCCF` 与 `LightGCN`）均通过 95% 配对 Bootstrap 显著性检验**；在 MovieLens-1M 上，`SemAddHyper` 显著优于 `HCCF`、`LightGCN` 与 `DirectAU`，且在 `NDCG@20` 上与第一名 `BPRMF` 无统计显著差异（`Recall@20` 与 `HR@20` 反超 `BPRMF`）。

---

## 四、消融实验（Ablation Study）

| 变体标签 | 谱归一化超图 | 图-超图 SSL | 语义重建对齐 | 语义超图+融合 | Grocery NDCG@20 (Recall@20) | ML-1M NDCG@20 (Recall@20) |
|---|:---:|:---:|:---:|:---:|---:|---:|
| `HCCF`（原版未归一化） | ✗ | ✓ | ✗ | ✗ | 0.02484 (0.05810) | 0.06928 (0.09251) |
| `SemNorm`（仅谱归一化） | ✓ | ✓(G)/✗(M) | ✗ | ✗ | 0.02535 (0.05872) | 0.08200 (0.08896) |
| `SemNoSSL` / `SemSSL001` | ✓ | ✗(G)/0.001(M) | ✓ | ✗ | 0.02478 (0.06328) | 0.07593 (0.08207) |
| `SemHCCF`（默认） | ✓ | ✓(G)/✗(M) | ✓ | ✗ | **0.02819 (0.06546)** | 0.07743 (0.08327) |
| `SemAddHyper` | ✓ | ✓(G)/✗(M) | ✓ | ✓ | 0.02114 (0.04897) | **0.09335 (0.10941)** |

### 消融规律分析
1. **谱归一化稳定有效**：仅将未归一化超图替换为谱归一化路由（`HCCF -> SemNorm`），两套数据集 `NDCG@20` 分别提升 **+2.1%（Grocery）** 与 **+18.4%（ML-1M）**（ML-1M 已超越 `LightGCN` 与 `BUIR`）。
2. **两套数据集对语义注入方式的互补偏好**：
   - **Amazon Grocery**（交互稀疏、SKU 文本细致）：训练期 RLMRec 语义重建对齐（`SemNorm -> SemHCCF`）带来 **+11.2%** 净增益且推理零开销；硬残差融合会模糊细粒度商品区分。
   - **MovieLens-1M**（交互稠密、片名与题材聚类性强）：显式语义超图 + 残差融合（`SemAddHyper`）打通题材/系列电影的高阶语义路径，较 `HCCF` 跃升 **+34.7%**，较 `SemNorm` 再增 **+13.8%**。
3. **图-超图对比损失与物品池规模的耦合**：稀疏的 Grocery 保留轻量 `ssl_reg=0.02` 效果最佳（移除后 `NDCG@20` 降至 `0.02478`）；小物品池高批大小（`batch_size=4096`）的 ML-1M 设 `ssl_reg=0` 更利于 BPR 收敛。

---

## 五、超参数敏感性分析（Hyperparameter Sensitivity）

### 1. 语义重建权重 `sem_reg`

| `sem_reg` | 标签 | Grocery Recall@20 | Grocery NDCG@20 | ML-1M Recall@20 | ML-1M NDCG@20 |
|---:|---|---:|---:|---:|---:|
| `0.00` | `SemNorm` | 0.05872 | 0.02535 | **0.08896** | **0.08200** |
| `0.02` | `SemReg002` | 0.06416 | 0.02703 | 0.08239 | 0.07705 |
| `0.05` | `SemReg005` | 0.06532 | 0.02796 | 0.08287 | 0.07810 |
| `0.10` | `SemHCCF` | **0.06546** | **0.02819** | 0.08327 | 0.07743 |
| `0.30` | `SemReg03` | 0.06348 | 0.02816 | 0.08481 | 0.07899 |

### 2. 超边数量 `hyper_num`

| `hyper_num` | 标签 | Grocery Recall@20 | Grocery NDCG@20 | ML-1M Recall@20 | ML-1M NDCG@20 |
|---:|---|---:|---:|---:|---:|
| `64` | `SemH64` | 0.06423 | 0.02757 | 0.08230 | 0.07686 |
| `128` | `SemHCCF` | **0.06546** | 0.02819 | **0.08327** | 0.07743 |
| `256` | `SemH256` | 0.06519 | **0.02854** | 0.08293 | **0.07791** |

### 3. 超图残差权重 `hyper_weight`

| `hyper_weight` | 标签 | Grocery Recall@20 | Grocery NDCG@20 | ML-1M Recall@20 | ML-1M NDCG@20 |
|---:|---|---:|---:|---:|---:|
| `0.05` | `SemW005` | 0.06457 | 0.02799 | 0.08327 | 0.07739 |
| `0.15` | `SemHCCF` | **0.06546** | **0.02819** | 0.08327 | **0.07743** |
| `0.30` | `SemW03` | 0.06423 | 0.02814 | **0.08341** | 0.07728 |

---

## 六、复现命令

```bash
# 1. 准备数据与文本并离线编码物品语义嵌入
python scripts/prepare_ml1m.py
python scripts/extract_grocery_text.py --raw_dir data/_raw --data_dir data/Grocery_and_Gourmet_Food
python scripts/encode_item_semantics.py --text_path data/Grocery_and_Gourmet_Food/item_text.tsv \
  --out_path data/Grocery_and_Gourmet_Food/item_sem_emb.npy --model_path /data2/lhf/.MODEL/all-mpnet-base-v2
python scripts/encode_item_semantics.py --text_path data/MovieLens_1M/ML_1MTOPK/item_text.tsv \
  --out_path data/MovieLens_1M/ML_1MTOPK/item_sem_emb.npy --model_path /data2/lhf/.MODEL/all-mpnet-base-v2

# 2. 单元测试与 38 组全量实验
PYTHONPATH=src python -m unittest discover -s tests -v
PYTHONPATH=src python src/course.py --datasets grocery --models HCCF BPRMF LightGCN BUIR NeuMF DirectAU noSSL noHyper hyper64 ssl01 SemHCCF SemNorm SemNoSSL SemAddHyper SemReg002 SemReg005 SemReg03 SemH64 SemH256 SemW005 SemW03
PYTHONPATH=src python src/course.py --datasets ml1m --models HCCF BPRMF LightGCN BUIR NeuMF DirectAU SemHCCF SemNorm SemSSL001 SemAddHyper SemReg002 SemReg005 SemReg03 SemH64 SemH256 SemW005 SemW03

# 3. 独立核验、配对 Bootstrap 与交互式报告生成
PYTHONPATH=src python scripts/verify_results.py --expect 38 --replay
PYTHONPATH=src python scripts/paired_users.py
PYTHONPATH=src python scripts/paired_users.py --datasets grocery --target SemHCCF --baselines HCCF BPRMF LightGCN BUIR NeuMF DirectAU --out_name paired-semhccf-grocery-0.csv
PYTHONPATH=src python scripts/paired_users.py --datasets ml1m --target SemAddHyper --baselines HCCF BPRMF LightGCN BUIR NeuMF DirectAU --out_name paired-semhccf-ml1m-0.csv
PYTHONPATH=src python scripts/report.py
```
