# ReAct HotPotQA 复现项目

这是一个课程级 ReAct HotPotQA 复现工程，用于复现论文 **REACT: Synergizing Reasoning and Acting in Language Models** 中 HotPotQA 相关实验流程。

本项目使用本地 `llama-swap` 提供的 OpenAI-compatible API 调用本地模型，并在 HotPotQA 上比较多种方法的 Exact Match (EM) 表现。

## 当前功能

- 使用 `uv` 管理 Python 项目和依赖。
- 通过本地 `llama-swap` 调用 OpenAI-compatible API。
- 支持 HotPotQA 数据下载、处理和 JSONL 保存。
- 实现 Direct / Standard baseline。
- 实现 Chain-of-Thought (CoT) baseline。
- 实现基于每条样本自身 `context` 的 BM25 检索器。
- 实现 Act-only agent，支持 `Search`、`Lookup`、`Finish`。
- 实现 ReAct agent loop，支持 `Search`、`Lookup`、`Finish`。
- 实现 CoT-SC、CoT-SC -> ReAct、ReAct -> CoT-SC。
- 实现 Exact Match 评估和 JSONL 结果保存。
- 提供结果汇总、案例抽取、自一致性曲线和方法柱状图绘制脚本。

## 项目结构

```text
react-hotpotqa/
+-- pyproject.toml
+-- uv.lock
+-- README.md
+-- .gitignore
+-- src/
|   +-- config.py
|   +-- llm_client.py
|   +-- dataset.py
|   +-- prompts.py
|   +-- evaluate.py
|   +-- retriever.py
|   +-- act_agent.py
|   +-- react_agent.py
|   +-- self_consistency.py
|   +-- utils.py
+-- scripts/
|   +-- test_llm.py
|   +-- prepare_hotpotqa.py
|   +-- test_retriever.py
|   +-- run_baseline.py
|   +-- run_act.py
|   +-- run_react.py
|   +-- run_cot_sc.py
|   +-- run_cot_sc_to_react.py
|   +-- run_react_to_cot_sc.py
|   +-- summarize_results.py
|   +-- select_cases.py
|   +-- plot_sc_curve.py
|   +-- plot_methods_bar.py
+-- data/
+-- outputs/
+-- logs/
```

`data/`、`outputs/` 和 `logs/` 是运行时目录。数据集、实验结果和日志默认不会提交到 git，只保留 `.gitkeep` 占位文件。

## 环境要求

- Python `>=3.11`
- `uv`
- 本地 `llama-swap` 服务

Windows 安装 `uv`：

```powershell
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

安装项目依赖：

```powershell
uv sync
```

## 本地模型配置

默认配置位于 `src/config.py`。

```text
BASE_URL   = http://127.0.0.1:8857/v1
MODEL_NAME = qwen2.5-vl-3b-128k
API key    = EMPTY
```

`llama-swap` UI：

```text
http://127.0.0.1:8857/ui/#/activity
```

测试模型联通：

```powershell
uv run scripts/test_llm.py
```

如果脚本能打印模型回复，并且 `llama-swap` UI 中出现请求记录，说明本地模型 API 已经联通。

## 双后端推理

当前项目的推理部分支持两种 backend：

- `openai`：调用本地 `llama-swap` 提供的 OpenAI-compatible API。
- `hf`：直接使用 `transformers + torch` 在本机 GPU 上推理。

现在各个 prompting 脚本默认使用 `openai` backend，也就是继续走本地 `llama-swap` 路线。如果希望切换到本机 HF 推理，只需要显式传入：

```powershell
--backend hf
```

### HF backend 推荐参数

如果本机是类似 RTX 4060 8GB 这样的显卡，建议：

- 增加 `--load-in-4bit`
- 将 `--max-tokens` 或 `--max-new-tokens` 控制在 `512` 或 `1024`

如果显存比较充足，也可以不使用 4bit，直接使用默认的 `fp16/bf16` 自动推理配置。

### HF backend smoke test

HF base Direct：

```powershell
uv run scripts/run_baseline.py --method direct --backend hf --model-name-or-path models/Qwen2.5-3B-Instruct --input data/hotpotqa_dev_100.jsonl --output outputs/direct_hf_test_5.jsonl --limit 5 --load-in-4bit
```

HF base ReAct：

```powershell
uv run scripts/run_react.py --backend hf --model-name-or-path models/Qwen2.5-3B-Instruct --input data/hotpotqa_dev_100.jsonl --output outputs/react_hf_test_5.jsonl --limit 5 --max-steps 15 --topk 3 --load-in-4bit
```

HF LoRA ReAct：

```powershell
uv run scripts/run_react.py --backend hf --model-name-or-path models/Qwen2.5-3B-Instruct --adapter-dir outputs/lora_react_100 --input data/hotpotqa_dev_100.jsonl --output outputs/react_hf_lora_test_5.jsonl --limit 5 --max-steps 15 --topk 3 --load-in-4bit
```

## 数据准备

准备 100 条 validation 样本：

```powershell
uv run scripts/prepare_hotpotqa.py --split validation --limit 100 --output data/hotpotqa_dev_100.jsonl
```

准备 500 条 validation 样本：

```powershell
uv run scripts/prepare_hotpotqa.py --split validation --limit 500 --output data/hotpotqa_dev_500.jsonl
```

准备完整 validation split：

```powershell
uv run scripts/prepare_hotpotqa.py --split validation --limit -1 --output data/hotpotqa_dev_full.jsonl
```

每条 JSONL 样本保留：

- `id`
- `question`
- `answer`
- `context`
- `supporting_facts`

## Direct 和 CoT Baseline

运行 Direct / Standard：

```powershell
uv run scripts/run_baseline.py --method direct --backend hf --model-name-or-path models/Qwen2.5-3B-Instruct --input data/hotpotqa_dev_100.jsonl --output outputs/direct_results_100.jsonl --limit 100
```

运行 CoT：

```powershell
uv run scripts/run_baseline.py --method cot --backend hf --model-name-or-path models/Qwen2.5-3B-Instruct --input data/hotpotqa_dev_100.jsonl --output outputs/cot_results_100.jsonl --limit 100
```

`run_baseline.py` 会读取 JSONL 数据、构造 prompt、调用本地模型、提取短答案、计算 EM，并保存 JSONL 结果。

## BM25 检索器

测试检索器：

```powershell
uv run scripts/test_retriever.py --input data/hotpotqa_dev_100.jsonl --index 0
```

检索器基于单条 HotPotQA 样本自身的 `context` 构建本地文档集合。`Search[query]` 会返回相关 wiki paragraph，`Lookup[string]` 会在当前页面句子中继续查找匹配内容。

## Act 和 ReAct

运行 Act-only：

```powershell
uv run scripts/run_act.py --backend hf --model-name-or-path models/Qwen2.5-3B-Instruct --input data/hotpotqa_dev_100.jsonl --output outputs/act_results_100.jsonl --limit 100 --max-steps 7 --topk 3
```

运行 ReAct：

```powershell
uv run scripts/run_react.py --backend hf --model-name-or-path models/Qwen2.5-3B-Instruct --input data/hotpotqa_dev_100.jsonl --output outputs/react_results_100.jsonl --limit 100 --max-steps 7 --topk 3
```

Act 和 ReAct 均支持以下动作：

- `Search[entity]`
- `Lookup[string]`
- `Finish[answer]`

## Self-Consistency 实验

运行 CoT-SC：

```powershell
uv run scripts/run_cot_sc.py --input data/hotpotqa_dev_full.jsonl --output outputs/cot_sc_k3.jsonl --num-samples 3 --temperature 0.7 --limit -1
```

运行 CoT-SC -> ReAct：

```powershell
uv run scripts/run_cot_sc_to_react.py --input data/hotpotqa_dev_full.jsonl --output outputs/cot_sc_to_react_k3.jsonl --num-samples 3 --temperature 0.7 --react-temperature 0.0 --limit -1
```

运行 ReAct -> CoT-SC：

```powershell
uv run scripts/run_react_to_cot_sc.py --input data/hotpotqa_dev_full.jsonl --output outputs/react_to_cot_sc_k3.jsonl --num-samples 3 --temperature 0.7 --react-temperature 0.0 --limit -1
```

Self-Consistency 脚本默认支持断点续跑：

- 已经成功写入输出 JSONL 的样本会自动跳过。
- 每个输出文件旁边会生成并复用 cache，例如 `outputs/cot_sc_k3.cache.jsonl`。
- 只有显式传入 `--overwrite` 时，才会删除旧结果和 cache 从头运行。

## 结果汇总

汇总多个结果文件：

```powershell
uv run scripts/summarize_results.py --files outputs/direct_results_100.jsonl outputs/cot_results_100.jsonl outputs/act_results_100.jsonl outputs/react_results_100.jsonl --output-csv outputs/summary_100.csv --output-md outputs/summary_100.md
```

抽取适合 PPT 展示的案例：

```powershell
uv run scripts/select_cases.py --direct outputs/direct_results_100.jsonl --cot outputs/cot_results_100.jsonl --act outputs/act_results_100.jsonl --react outputs/react_results_100.jsonl --output outputs/cases_for_ppt.md
```

## 绘图

绘制四种方法的 EM 柱状图：

```powershell
uv run scripts/plot_methods_bar.py --standard outputs/direct_results_full.jsonl --cot outputs/cot_results_full.jsonl --act outputs/act_results_full.jsonl --react outputs/react_results_full.jsonl --model-name "Qwen2.5-3B" --dataset "HotPotQA" --output outputs/qwen25_3b_hotpotqa_bar.png
```

绘制 Self-Consistency 曲线：

```powershell
uv run scripts/plot_sc_curve.py --files outputs/cot_sc_k1.jsonl outputs/cot_sc_k3.jsonl outputs/cot_sc_k5.jsonl outputs/cot_sc_k10.jsonl --baseline-files outputs/cot_results_full.jsonl outputs/react_results_full.jsonl --output outputs/sc_curve_hotpotqa.png
```

## 推荐完整流程

```powershell
uv run scripts/prepare_hotpotqa.py --split validation --limit -1 --output data/hotpotqa_dev_full.jsonl
uv run scripts/run_baseline.py --method direct --input data/hotpotqa_dev_full.jsonl --output outputs/direct_results_full.jsonl --limit -1
uv run scripts/run_baseline.py --method cot --input data/hotpotqa_dev_full.jsonl --output outputs/cot_results_full.jsonl --limit -1
uv run scripts/run_act.py --input data/hotpotqa_dev_full.jsonl --output outputs/act_results_full.jsonl --limit -1 --max-steps 7 --topk 3
uv run scripts/run_react.py --input data/hotpotqa_dev_full.jsonl --output outputs/react_results_full.jsonl --limit -1 --max-steps 7 --topk 3
uv run scripts/summarize_results.py --files outputs/direct_results_full.jsonl outputs/cot_results_full.jsonl outputs/act_results_full.jsonl outputs/react_results_full.jsonl --output-csv outputs/summary_full.csv --output-md outputs/summary_full.md
```

## LoRA/QLoRA 微调实验

本项目额外提供 Figure 3 风格的 fine-tuning 课程级复现。这里的 fine-tuning 不是重新训练大模型，也不是全参微调，而是使用 LoRA/QLoRA 对 Qwen2.5-3B 进行 SFT，让模型学习不同方法的输出格式。

需要注意：

- 原论文使用 PaLM-8B、PaLM-62B 和 PaLM-540B。
- 本项目使用 Qwen2.5-3B 作为课程级复现底座。
- 原论文使用 3000 条由 ReAct 等方法生成且答案正确的轨迹进行微调。
- 本项目不使用 validation 结果作为训练集，避免数据泄漏。
- 本项目使用 HotPotQA train split 的 `supporting_facts` 构造 silver trajectories。
- 目标是复现“小模型经过轨迹格式 SFT 后 ReAct 趋势更好”的思想，不保证数值与论文一致。

### 1. 准备 HotPotQA train 数据

```powershell
uv run scripts/prepare_hotpotqa_train.py --limit 3000 --output data/hotpotqa_train_3000.jsonl
```

`limit=-1` 表示导出完整 train split。

### 2. 构造四种 SFT 数据

```powershell
uv run scripts/build_sft_data.py --input data/hotpotqa_train_3000.jsonl --method standard --output data/sft_standard_3000.jsonl
uv run scripts/build_sft_data.py --input data/hotpotqa_train_3000.jsonl --method cot --output data/sft_cot_3000.jsonl
uv run scripts/build_sft_data.py --input data/hotpotqa_train_3000.jsonl --method act --output data/sft_act_3000.jsonl
uv run scripts/build_sft_data.py --input data/hotpotqa_train_3000.jsonl --method react --output data/sft_react_3000.jsonl
```

四种数据格式：

- `standard`：输入 question，输出 `Final Answer: <gold_answer>`。
- `cot`：输入 question，输出由 supporting facts 模板化构造的 reasoning 和 `Final Answer`。
- `act`：输入 question，输出 `Action / Observation / Finish` 轨迹，不包含 Thought。
- `react`：输入 question，输出 `Thought / Action / Observation / Finish` 轨迹。

### 3. 训练四个 LoRA adapter

推荐使用纯文本模型 `Qwen/Qwen2.5-3B-Instruct`。HotPotQA 是纯文本任务，即使 prompting 阶段使用的是 Qwen2.5-VL，本微调实验也更适合使用 text-only Qwen2.5-3B-Instruct。

```powershell
uv run scripts/train_sft_lora.py --model-name-or-path Qwen/Qwen2.5-3B-Instruct --train-file data/sft_standard_3000.jsonl --output-dir outputs/lora_standard_3000 --num-train-epochs 1
uv run scripts/train_sft_lora.py --model-name-or-path Qwen/Qwen2.5-3B-Instruct --train-file data/sft_cot_3000.jsonl --output-dir outputs/lora_cot_3000 --num-train-epochs 1
uv run scripts/train_sft_lora.py --model-name-or-path Qwen/Qwen2.5-3B-Instruct --train-file data/sft_act_3000.jsonl --output-dir outputs/lora_act_3000 --num-train-epochs 1
uv run scripts/train_sft_lora.py --model-name-or-path Qwen/Qwen2.5-3B-Instruct --train-file data/sft_react_3000.jsonl --output-dir outputs/lora_react_3000 --num-train-epochs 1
```

如果希望使用 QLoRA：

```powershell
uv run scripts/train_sft_lora.py --model-name-or-path Qwen/Qwen2.5-3B-Instruct --train-file data/sft_react_3000.jsonl --output-dir outputs/lora_react_3000 --num-train-epochs 1 --qlora true
```

显存不足时建议：

- 先用 `--limit 300` 构造小规模 smoke test。
- 开启 `--qlora true`。
- 将 `--max-seq-length` 降到 `2048`。
- 使用 `--per-device-train-batch-size 1`。
- 将 `--gradient-accumulation-steps` 提高到 `16`。

### 4. 评估 LoRA adapter

微调后评估先采用“直接生成完整输出格式”的方式。`standard/cot` 直接生成答案，`act/react` 直接生成完整轨迹，然后从 `Finish[answer]` 或 `Final Answer:` 中抽取最终答案；这里暂不强制工具闭环。

```powershell
uv run scripts/eval_sft_model.py --model-name-or-path Qwen/Qwen2.5-3B-Instruct --adapter-dir outputs/lora_standard_3000 --method standard --input data/hotpotqa_dev_full.jsonl --output outputs/sft_standard_results_full.jsonl --limit -1
uv run scripts/eval_sft_model.py --model-name-or-path Qwen/Qwen2.5-3B-Instruct --adapter-dir outputs/lora_cot_3000 --method cot --input data/hotpotqa_dev_full.jsonl --output outputs/sft_cot_results_full.jsonl --limit -1
uv run scripts/eval_sft_model.py --model-name-or-path Qwen/Qwen2.5-3B-Instruct --adapter-dir outputs/lora_act_3000 --method act --input data/hotpotqa_dev_full.jsonl --output outputs/sft_act_results_full.jsonl --limit -1
uv run scripts/eval_sft_model.py --model-name-or-path Qwen/Qwen2.5-3B-Instruct --adapter-dir outputs/lora_react_3000 --method react --input data/hotpotqa_dev_full.jsonl --output outputs/sft_react_results_full.jsonl --limit -1
```

### 5. 绘制 Figure 3 风格图

```powershell
uv run scripts/plot_prompt_vs_finetune.py --prompt-standard outputs/direct_results_full.jsonl --prompt-cot outputs/cot_results_full.jsonl --prompt-act outputs/act_results_full.jsonl --prompt-react outputs/react_results_full.jsonl --sft-standard outputs/sft_standard_results_full.jsonl --sft-cot outputs/sft_cot_results_full.jsonl --sft-act outputs/sft_act_results_full.jsonl --sft-react outputs/sft_react_results_full.jsonl --output outputs/figure3_reproduction.png
```

## 说明

本项目用于课程复现和实验分析，不追求完全复刻原论文中 PaLM-540B 的数值。

HotPotQA 数据通过 Hugging Face `datasets` 下载。生成的数据、模型输出和实验结果默认不会提交到仓库。
