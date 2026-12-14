# SynKGR: Synergizing Large Language Models and Monte Carlo Tree Search for Knowledge Graph Reasoning

SynKGR 是一个面向长尾稀疏知识图谱补全的**离线增强与零 LLM 在线推理**框架，包含三个顺序阶段：

1. **阶段一（结构感知三元组判别器）**：离线编码实体文本描述并训练 RotatE 结构嵌入，通过复空间结构前缀适配（KoPA）与 LoRA 微调统一接口的二元三元组判别器（支持 RotatE / KG-BERT / Qwen2.5-1.5B / Alpaca-7B 等多尺度后端）。
2. **阶段二（基于关系基数门控的多视角 MCTS 离线搜索）**：严格基于训练集统计识别稀疏实体，在软定义域/值域类型约束与双向关系基数门控下，通过带访问衰减上下文模拟策略的 MCTS 动态组合 KGE 评分、图拓扑邻域与语义相似度三类过滤器，在固定判别预算内发掘高置信辅助边。
3. **阶段三（语义残差图编码与自适应损失截断）**：在增强图上采用单端离线文本初始化与门控残差连接的自适应 `CompGCN-ComplEx` 骨干，利用真值—辅助解耦软置信交叉熵与基于干净样本统计量的自适应损失截断抑制残余噪声；测试阶段导出静态嵌入矩阵，实现零语言模型在线推理。

---

## 目录结构

```text
SynKGR/
├── data/                              # 数据集与文本编码工具
│   ├── CoDEx-S/                       # CoDEx-S 基准（2,034 实体，42 关系）
│   ├── FB15k-237N/                    # FB15k-237N 基准（14,541 实体，237 关系）
│   ├── PrimeKG/                       # PrimeKG 生物医学基准（KG-FIT 官方划分，10,344 实体，11 关系）
│   ├── prepare_primekg.py             # PrimeKG 数据格式转换脚本
│   └── run_embedding.py               # 离线实体文本描述向量编码脚本
├── openke/                            # OpenKE 基础框架（阶段一 RotatE 预训练）
├── kg-bert/                           # KG-BERT 判别器对照实验脚本
├── LLM_Discriminator/                 # 阶段一：结构前缀 + LoRA 判别器
│   ├── train_kge.py / test_kge.py     # Stage-1 RotatE 训练与评测
│   ├── build_llm_data.py              # 严格基于训练集的判别器微调数据构造
│   ├── kopa.py / process_kge.py       # KoPA 结构前缀适配器与嵌入加载
│   ├── finetune.py                    # DDP + LoRA 判别器微调
│   ├── discriminator.py               # 批量三元组判别器推理接口
│   └── test_with_discriminator.py     # 判别器二分类评测（Acc / AUC / F1）
├── MCTS/                              # 阶段二：多视角级联过滤 MCTS 与后筛选
│   ├── preprocess.py                  # 稀疏实体与双向基数门控查询预处理
│   ├── train_stats.py                 # 训练集统计（软定义域/值域、基数映射）
│   ├── filters.py / node.py           # KGE / 图邻域 / 语义三类过滤器与树节点
│   ├── rollout_policy.py              # 访问衰减上下文模拟策略
│   ├── mcts_tree.py / runner.py       # MCTS 搜索主循环与多卡分布式运行器
│   ├── base_discriminator.py          # 判别器统一抽象接口
│   ├── discriminator_factory.py       # 多尺度判别器构造工厂
│   ├── filter_auxiliary_triples.py    # 辅助三元组置信度与类型/基数后筛选
│   ├── filter_report.py               # 过滤链后验密度与基数诊断统计
│   └── checkpoint.py / kg_data_loader.py / model_calls.py / prompts.py / utils.py / setup_logger.py
├── loss_restraint_KGE_model/          # 阶段三：门控残差自适应 CompGCN-ComplEx
│   ├── run.py / cli.py                # 训练、评估与检查点恢复入口
│   ├── dataset.py                     # 图结构、辅助边与离线语义加载
│   ├── compgcn_conv.py / model.py     # 关系感知自适应图卷积与 ComplEx 解码器
│   ├── losses.py                      # 解耦软置信交叉熵 + 自适应截断 + N3 正则
│   ├── trainer.py / evaluator.py      # AMP 训练循环、动态日志与 Filtered Ranking 评测
│   └── viz/                           # 截断动态可视化脚本
├── scripts/                           # 四阶段一键复现与论文插图脚本
│   ├── 01_prepare_stage1.sh           # 实体文本编码 + Stage-1 RotatE 预训练
│   ├── 02_finetune_discriminator.sh   # 构造微调集 + LoRA 微调 + 评测
│   ├── 03_run_mcts_and_filter.sh      # 稀疏预处理 + 多卡基数门控 MCTS（直接按基数容量导出）
│   ├── 04_train_eval_stage3.sh        # Stage-3 双通道自适应截断训练与测试评估
│   ├── eval_hake_degree_bins.py       # HAKE 强外部基线官方协议复现与度数分层评测
│   └── plots/                         # 论文第 3 章 9 幅实验图可复现绘图脚本（generate_all.py + fig04..12）
├── pyproject.toml                     # Python 依赖定义（uv）
└── uv.lock
```

---

## 环境配置

- **系统与硬件**：Linux，Python `3.10`（见 `.python-version`），CUDA `12.4`，`g++`（用于编译 OpenKE C++ 扩展）。
- **依赖安装**（推荐使用 [uv](https://docs.astral.sh/uv/)）：

```bash
git clone https://github.com/morethan987/SynKGR.git
cd SynKGR
uv sync
```

- **编译 OpenKE C++ 扩展**：

```bash
cd openke && bash make.sh && cd ..
```

---

## 外部预训练模型准备

运行完整三阶段流水线需预先准备文本编码器与轻量判别器底模（放置于 `models/`，该目录已加入 `.gitignore`）：

```bash
# 1. 离线实体描述编码器（BGE-large-en-v1.5）
uvx hf download BAAI/bge-large-en-v1.5 --local-dir models/bge-large-en-v1.5

# 2. 轻量本地判别器底模（Qwen2.5-1.5B-Instruct，用于 FB15k-237N / PrimeKG / CoDEx-S-1.5B）
uvx hf download Qwen/Qwen2.5-1.5B-Instruct --local-dir models/qwen2.5-1.5b-instruct

# 3. （可选）CoDEx-S 7B 判别器底模（Alpaca-7B）
# uvx hf download wxjiao/alpaca-7b --revision refs/pr/1 --exclude "*.bin" --local-dir models/alpaca-7b
```

---

## 基准数据集

三个公开基准的划分文件均已内置在 `data/` 下（所有划分均严格保持原始基准不变）：

| 数据集 | 领域 | 实体数 | 关系数 | 训练集 | 验证集 | 测试集 | 稀疏度数阈值 ($P_{80}$) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **CoDEx-S** | 通用百科 | 2,034 | 42 | 32,888 | 1,827 | 1,828 | $\le 30$ |
| **FB15k-237N** | 通用百科 | 14,541 | 237 | 87,282 | 7,041 | 8,226 | $\le 15$ |
| **PrimeKG** | 生物医学 | 10,344 | 11 | 100,000 | 3,000 | 3,000 | $\le 22$ |

---

## 端到端运行流程

以 `PrimeKG` 为例（将首参替换为 `CoDEx-S` 或 `FB15k-237N` 即可切换数据集）：

```bash
# 阶段 1a：离线编码 BGE 实体语义向量 + 训练 OpenKE RotatE (d=256)
GPU=0 bash scripts/01_prepare_stage1.sh PrimeKG models/bge-large-en-v1.5

# 阶段 1b：构造训练集零泄露 KoPA 数据 + DDP LoRA 微调 + 评测判别器
GPUS=0,1 bash scripts/02_finetune_discriminator.sh PrimeKG models/qwen2.5-1.5b-instruct

# 阶段 2：稀疏实体预处理 + 多卡关系基数门控 MCTS（直接按基数容量 K_max=5 导出，无独立后过滤）
GPUS=0,1,2 bash scripts/03_run_mcts_and_filter.sh PrimeKG models/qwen2.5-1.5b-instruct

# 阶段 3：双通道自适应截断 + 门控残差 CompGCN-ComplEx 训练与测试评测（Filtered Ranking）
GPU=0 SEED=41504 bash scripts/04_train_eval_stage3.sh \
  PrimeKG \
  MCTS/output/primekg/mcts_qwen15b_gated/aux_card_k5.txt \
  MCTS/output/primekg/mcts_qwen15b_gated/aux_card_k5_conf.json \
  loss_restraint_KGE_model/output/primekg/synkgr \
  synkgr
```

### 各数据集论文核心超参数参考

- **阶段二基数容量直接导出**（全数据集统一 `--cardinality_threshold 1.5 --max_cardinality_cap 5`，不设跨数据集人工置信度阈值）：
  - `CoDEx-S`：`--budget_per_entity 200`
  - `FB15k-237N`：`--budget_per_entity 64`
  - `PrimeKG`：`--budget_per_entity 64`
- **阶段三 `loss_restraint_KGE_model/run.py`**（全数据集统一 `--dual_truncation --graph_gate_mode both --adaptive_warmup_epochs 20 --adaptive_sigma 1.0`）：
  - `CoDEx-S`：`--embed_dim 400 --batch_size 256 --lr 7e-4 --n3_reg 0.02 --aux_loss_weight 0.25 --max_epochs 300`
  - `FB15k-237N`：`--embed_dim 600 --batch_size 1024 --lr 8e-4 --n3_reg 0.025 --aux_loss_weight 0.125 --max_epochs 180`
  - `PrimeKG`：`--embed_dim 600 --batch_size 1024 --lr 8e-4 --n3_reg 0.01 --aux_loss_weight 0.125 --max_epochs 180`

### 仅加载已训练检查点进行评估

```bash
MODE=test GPU=0 bash scripts/04_train_eval_stage3.sh \
  PrimeKG "" "" \
  loss_restraint_KGE_model/output/primekg/synkgr \
  synkgr
```

---

## 主要实验结果（统一 Qwen2.5-1.5B 判别器，3 随机种子均值）

| 数据集 | 离线语义骨干（3 种子均值） | **SynKGR（3 种子均值）** | Hits@1 | Hits@10 | 在线单查询延迟（RTX 4090D） |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **CoDEx-S** | `0.472` | **`0.482`** | `0.385` | `0.669` | `0.0009 ms` |
| **FB15k-237N** | `0.393` | **`0.394`** | `0.303` | `0.573` | `0.0010 ms` |
| **PrimeKG** | `0.6970` | **`0.7005`** | `0.6227` | `0.8467` | `0.0009 ms` |
