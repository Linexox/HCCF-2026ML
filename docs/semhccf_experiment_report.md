# SemHCCF 创新模型与实验结果汇总（统一全量排序协议）

> 本报告基于合并后的 `main` 分支（统一使用 [`src/course.py`](../src/course.py) 与 [`HCCFRunner`](../src/helpers/HCCFRunner.py) 全量排序评测管线，与 [`docs/HCCF-results.md`](HCCF-results.md) 中的 `HCCF` 及 5 个基线完全同口径：`emb_size=32, batch_size=4096, lr=0.001, seed=0, epochs=100, early_stop=10`，主指标 `NDCG@20`）。  
> 全部 24 组新增实验均通过 [`scripts/verify_results.py`](../scripts/verify_results.py) `--replay` 独立权重回放与数据哈希核验，原始汇总见 [`docs/results/semhccf-summary.csv`](results/semhccf-summary.csv)。

---

## 一、问题动机与创新点设计

在 [`docs/HCCF-results.md`](HCCF-results.md) 的原版 `HCCF` 复现中，我们观察到两个核心现象：
1. **Amazon Grocery 消融中，完整 `HCCF`（`NDCG@20=0.02489`）未能超越移除超图与对比损失的纯图分支（`0.02573`）**；
2. **MovieLens-1M 上，原版 `HCCF` 仅排第 5 / 6 名（`NDCG@20=0.06314`）**，落后于 `BPRMF`、`NeuMF`、`BUIR` 和 `LightGCN`。

通过对原版 `HCCF` 权重和文本语义特征的定量诊断，我们定位了两个数学根因并提出 **`SemHCCF`**（[`src/models/general/SemHCCF.py`](../src/models/general/SemHCCF.py)）：

### 创新 1：谱归一化超图路由（解决超图范数爆炸）
原版 `HCCF` 的超图传播 $H H^\top E$（$H = E W$）未做超边度归一化，其谱范数随节点数 $N$ 膨胀。实测原版 `HCCF` 第 2 层超图嵌入范数高达局部 GCN 的 **6.4×（Grocery）** 与 **9.0×（ML-1M）**（且 ML-1M 最终用户/物品范数失衡达 **10.4×**），直接淹没细粒度局部协同信号。

`SemHCCF` 将超图关联矩阵改写为**余弦 Softmax 路由 + 对称超边度归一化**：
$$H = \operatorname{softmax}\!\left(\frac{\hat{X}\hat{W}}{\tau_h}\right) D_e^{-1/2}, \quad (D_e)_{kk} = \sum_{i=1}^N \operatorname{softmax}\!\left(\frac{\hat{X}\hat{W}}{\tau_h}\right)_{ik}$$
数学上严格保证 $H H^\top$ 谱范数 $\le 1$，并结合残差缩放 `hyper_weight` 与层均值聚合（Layer Mean Pooling），将 L1/L2 超图-GCN 范数比稳定在 `0.20~0.33 / 0.06~0.14`。

### 创新 2：各向同性语义中心化 + RLMRec 风格余弦重建对齐（零推理开销）
使用离线预训练语言模型（`all-mpnet-base-v2`，768 维）编码商品/电影元数据后，直接池化训练集历史交互得到的用户语义先验存在严重**各向异性（Anisotropy）**：

| 数据集 | 原始物品两两余弦均值 | 原始用户先验两两余弦均值 | 均值中心化后用户先验余弦均值 |
| --- | :---: | :---: | :---: |
| `Amazon Grocery` | 0.2709 | 0.5946 | **0.0128** |
| `MovieLens-1M` | 0.4881 | **0.9371** | **0.2509** |

为此，`SemHCCF` 在加载冻结语义特征后：
1. 对目录物品（ID `1..N`，保留占位 ID `0` 为零向量）执行**均值中心化 + $L_2$ 归一化**，再严格仅基于 `train_clicked_set` 池化用户语义先验（零验证/测试泄露）；
2. 引入轻量重建头 $\psi: \mathbb{R}^d \to \mathbb{R}^{d_{\text{sem}}}$，最小化**无假负样本排斥的余弦重建损失** $\mathcal{L}_{\text{align}} = \mathbb{E}[1 - \cos(\psi(z_v), \tilde{e}^{\text{sem}}_v)]$；推理阶段完全不调用文本编码器与重建头，保持纯点积全库检索速度；
3. 同时提供可选的**语义引导超图分支与残差融合**开关（`SemAddHyper`：`use_sem_hyper=1, use_sem_eval=1`），便于在不同稠密度数据集上做结构消融对比。

---

## 二、主实验对比（与 `HCCF` 及 5 种基线同口径全量排序）

> 基线（`LightGCN`、`DirectAU`、`BPRMF`、`NeuMF`、`BUIR`）成绩取自同口径 [`docs/HCCF-results.md`](HCCF-results.md)；`HCCF` 与 `SemHCCF` 各变体来自本次 24 组已回放验证的 [`semhccf-summary.csv`](results/semhccf-summary.csv)。

### 1. Amazon Grocery（14,681 测试用户，单正例，HR@K = Recall@K）

| 模型 | 最佳轮 / 实跑 | Recall@10 | NDCG@10 | HR@20 | Recall@20 | NDCG@20 | 相对 HCCF (NDCG@20) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`SemHCCF`（H=256）** | 100 / 100 | **0.04366** | **0.02313** | 0.06519 | 0.06519 | **0.02853** | **+14.9%** |
| **`SemHCCF`（默认 H=128）** | 97 / 100 | 0.04264 | 0.02248 | **0.06546** | **0.06546** | **0.02819** | **+13.5%** |
| `LightGCN` | 96 / 100 | 0.04026 | 0.01905 | 0.06451 | 0.06451 | 0.02517 | +1.3% |
| `HCCF`（原版复现） | 68 / 78 | 0.03787 | 0.01974 | 0.05810 | 0.05810 | 0.02484 | — |
| `DirectAU` | 99 / 100 | 0.03821 | 0.01901 | 0.06015 | 0.06015 | 0.02452 | -1.3% |
| `BPRMF` | 72 / 82 | 0.03460 | 0.01733 | 0.05511 | 0.05511 | 0.02243 | -9.7% |
| `NeuMF` | 72 / 82 | 0.03249 | 0.01556 | 0.05361 | 0.05361 | 0.02088 | -15.9% |
| `BUIR` | 10 / 20 | 0.01240 | 0.00621 | 0.02071 | 0.02071 | 0.00831 | -66.5% |

- 在 Amazon Grocery 上，默认 `SemHCCF` 全指标显著领先全部 6 个既有模型：`NDCG@20` 较原版 `HCCF` 提升 **+13.5%**，较最强基线 `LightGCN` 提升 **+12.0%**；`NDCG@10` 较 `LightGCN` 提升 **+18.0%**。

### 2. MovieLens-1M（226 测试用户，多正例）

| 模型 | 最佳轮 / 实跑 | Recall@10 | NDCG@10 | HR@20 | Recall@20 | NDCG@20 | 相对 HCCF (NDCG@20) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `BPRMF` | 46 / 56 | **0.07273** | **0.09262** | 0.42035 | 0.10786 | **0.09830** | +41.9% |
| `NeuMF` | 12 / 22 | 0.07271 | 0.08643 | **0.44690** | **0.11348** | 0.09542 | +37.7% |
| **`SemHCCF`（`SemAddHyper`，双超图+融合）** | **30 / 40** | **0.06412** | **0.07904** | **0.39823** | **0.10441** | **0.08937** | **+29.0%** |
| `SemNorm`（仅谱归一化超图） | 17 / 27 | 0.05050 | 0.07378 | 0.38938 | 0.08886 | 0.08186 | +18.2% |
| `BUIR` | 3 / 13 | 0.05602 | 0.07057 | 0.39381 | 0.09629 | 0.07874 | +13.7% |
| `LightGCN` | 1 / 11 | 0.05137 | 0.07119 | 0.37168 | 0.08461 | 0.07853 | +13.3% |
| `SemHCCF`（默认，仅重建对齐） | 7 / 17 | 0.05200 | 0.07068 | 0.37168 | 0.08327 | 0.07743 | +11.8% |
| `HCCF`（原版复现） | 11 / 21 | 0.04905 | 0.05918 | 0.36726 | 0.09251 | 0.06928 | — |
| `DirectAU` | 2 / 12 | 0.02386 | 0.03522 | 0.25664 | 0.04203 | 0.03907 | -43.6% |

- 在 MovieLens-1M 上，所有图/超图模型中 `SemHCCF`（`SemAddHyper`）表现最优，`NDCG@20` 达到 **`0.08937`**，较原版 `HCCF` 提升 **+29.0%**，较 `LightGCN` 提升 **+13.8%**，并显著缓解了 `LightGCN` 在第 1 轮早停的问题（稳定训练至第 30 轮）。

---

## 三、消融实验（Ablation Study）

| 变体标签 | 谱归一化超图 | 图-超图 SSL | 语义重建对齐 | 语义超图+融合 | Grocery NDCG@20 (Recall@20) | ML-1M NDCG@20 (Recall@20) |
|---|:---:|:---:|:---:|:---:|---:|---:|
| `HCCF`（原版未归一化） | ✗ | ✓ | ✗ | ✗ | 0.02484 (0.05810) | 0.06928 (0.09251) |
| `SemNorm`（仅谱归一化） | ✓ | ✓(G)/✗(M) | ✗ | ✗ | 0.02535 (0.05872) | 0.08186 (0.08886) |
| `SemNoSSL` / `SemSSL001` | ✓ | ✗(G)/0.001(M) | ✓ | ✗ | 0.02478 (0.06328) | 0.07593 (0.08207) |
| `SemHCCF`（默认） | ✓ | ✓(G)/✗(M) | ✓ | ✗ | **0.02819 (0.06546)** | 0.07743 (0.08327) |
| `SemAddHyper` | ✓ | ✓(G)/✗(M) | ✓ | ✓ | 0.02114 (0.04897) | **0.08937 (0.10441)** |

### 消融规律分析
1. **谱归一化稳定有效**：仅将未归一化超图替换为谱归一化路由（`HCCF -> SemNorm`），两套数据集 `NDCG@20` 分别提升 **+2.1%（Grocery）** 与 **+18.2%（ML-1M）**，两数据集均已反超 `LightGCN`。
2. **两类数据集对语义注入方式的偏好存在清晰差异**：
   - **Amazon Grocery**（交互稀疏、商品标题与描述精细）：训练期 RLMRec 语义重建对齐（`SemNorm -> SemHCCF`）带来 **+11.2%** 的额外跃升（`0.02535 -> 0.02819`），且保持零推理开销；而直接硬融合文本投影（`SemAddHyper`）反而会模糊细粒度 SKU 差异。
   - **MovieLens-1M**（交互稠密、文本仅含片名与题材标签）：显式语义超图与残差融合（`SemAddHyper`）把题材/系列高度相关的电影直接通过语义超边聚合，带来 **+29.0%**（相对 `HCCF`）和 **+9.2%**（相对 `SemNorm`）的显著提升。
3. **图-超图对比损失受批内节点覆盖率影响**：在较稀疏的 Grocery 上保留轻量 `ssl_reg=0.02` 贡献明显（移除后 `NDCG@20` 由 `0.02819` 降至 `0.02478`）；而在小物品池高批大小（`batch_size=4096`）的 ML-1M 上，批内 InfoNCE 分母接近全库，过大的 `ssl_reg` 会挤压 BPR 优化，设 `ssl_reg=0` 表现更优。

---

## 四、超参数敏感性分析（Hyperparameter Sensitivity）

以下三组单因素敏感性实验均在默认 `SemHCCF` 配置上仅改动目标超参数测得：

### 1. 语义重建权重 `sem_reg`

| `sem_reg` | 对应标签 | Grocery Recall@20 | Grocery NDCG@20 | ML-1M Recall@20 | ML-1M NDCG@20 |
|---:|---|---:|---:|---:|---:|
| `0.00` | `SemNorm` | 0.05872 | 0.02535 | **0.08886** | **0.08186** |
| `0.02` | `SemReg002` | 0.06416 | 0.02703 | 0.08239 | 0.07705 |
| `0.05` | `SemReg005` | 0.06532 | 0.02796 | 0.08287 | 0.07810 |
| `0.10` | `SemHCCF` | **0.06546** | **0.02819** | 0.08327 | 0.07743 |
| `0.30` | `SemReg03` | 0.06348 | 0.02816 | 0.08481 | 0.07899 |

- Grocery 上呈现平滑单调上升并在 `0.10` 达到峰值、在 `[0.05, 0.30]` 区间表现稳健；ML-1M 在 `sem_reg=0.30` 表现略优于 `0.02~0.10`，但纯重建对齐不如 `SemAddHyper` 有效。

### 2. 超边数量 `hyper_num`

| `hyper_num` | 对应标签 | Grocery Recall@20 | Grocery NDCG@20 | ML-1M Recall@20 | ML-1M NDCG@20 |
|---:|---|---:|---:|---:|---:|
| `64` | `SemH64` | 0.06423 | 0.02757 | 0.08230 | 0.07686 |
| `128` | `SemHCCF` | **0.06546** | 0.02819 | **0.08327** | 0.07743 |
| `256` | `SemH256` | 0.06519 | **0.02853** | 0.08293 | **0.07791** |

- 两个数据集上 `NDCG@20` 均随超边数从 `64 -> 128 -> 256` 稳定上升，说明谱归一化路由允许模型安全扩展更大容量的高阶隐式语义群落而不会像原版 HCCF 那样过拟合或范数爆炸。

### 3. 超图残差权重 `hyper_weight`

| `hyper_weight` | 对应标签 | Grocery Recall@20 | Grocery NDCG@20 | ML-1M Recall@20 | ML-1M NDCG@20 |
|---:|---|---:|---:|---:|---:|
| `0.05` | `SemW005` | 0.06457 | 0.02799 | **0.08327** | 0.07738 |
| `0.15` | `SemHCCF` | **0.06546** | **0.02819** | **0.08327** | **0.07743** |
| `0.30` | `SemW03` | 0.06423 | 0.02814 | 0.08341 | 0.07728 |

- 两套数据集均在 `hyper_weight=0.15` 取得最优 `NDCG@20`，且在 `[0.05, 0.30]` 范围内波动小于 `0.0002`，说明谱归一化后的超图分支对残差缩放超参高度鲁棒。

---

## 五、复现命令（合并后 `main` 分支）

```bash
# 1. 准备 MovieLens-1M 数据与文本，以及 Grocery 商品文本
python scripts/prepare_ml1m.py
python scripts/extract_grocery_text.py --raw_dir data/_raw --data_dir data/Grocery_and_Gourmet_Food

# 2. 离线编码物品语义嵌入（768 维 L2 归一化，row 0 为占位零向量）
python scripts/encode_item_semantics.py --text_path data/Grocery_and_Gourmet_Food/item_text.tsv \
  --out_path data/Grocery_and_Gourmet_Food/item_sem_emb.npy --model_path /data2/lhf/.MODEL/all-mpnet-base-v2
python scripts/encode_item_semantics.py --text_path data/MovieLens_1M/ML_1MTOPK/item_text.tsv \
  --out_path data/MovieLens_1M/ML_1MTOPK/item_sem_emb.npy --model_path /data2/lhf/.MODEL/all-mpnet-base-v2

# 3. 单元测试（覆盖 HCCF、5 个基线与 SemHCCF 全消融路径及谱范数界）
PYTHONPATH=src python -m unittest discover -s tests -v

# 4. 运行 SemHCCF 主实验、消融与超参敏感性（与原版 HCCF 完全同口径全库排序）
PYTHONPATH=src python src/course.py --datasets grocery --out log/course/semhccf_final \
  --models HCCF SemHCCF SemNorm SemNoSSL SemAddHyper SemReg002 SemReg005 SemReg03 SemH64 SemH256 SemW005 SemW03
PYTHONPATH=src python src/course.py --datasets ml1m --out log/course/semhccf_final \
  --models HCCF SemHCCF SemNorm SemSSL001 SemAddHyper SemReg002 SemReg005 SemReg03 SemH64 SemH256 SemW005 SemW03

# 5. 独立指标重算与权重回放核验
PYTHONPATH=src python scripts/verify_results.py --out log/course/semhccf_final --expect 24 --replay
```
