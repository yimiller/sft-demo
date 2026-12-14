# SFT 训练记录：ModelScope + ms-swift

用 ms-swift 4.6.2 的 SFT，在 ModelScope Notebook 免费 GPU 上对 Qwen2.5-0.5B-Instruct 做一次中文指令微调（LoRA + fp16）。

## 输入配置

- **模型**：`Qwen/Qwen2.5-0.5B-Instruct` + LoRA（rank 8，alpha 32，`all-linear`）
- **数据集**：`AI-ModelScope/alpaca-gpt4-data-zh`，取 500 条，`split_dataset_ratio 0.2` → **400 训练 / 100 评估**
  - 原始字段：`instruction` / `input` / `output`；ms-swift Alpaca 预处理将 `instruction` 与 `input` 拼接为 user 内容，`output` 作为 assistant 回复
  - `max_length 1024` + `truncation_strategy delete`；500 条文本最长 442 token，未触发截断
- **SFT 超参**：
  - `swift sft`
  - `torch_dtype float16`（`fp16 true`），不使用 bf16
  - `per_device_train_batch_size 2`、`gradient_accumulation_steps 8`
  - `max_steps 50`、`max_length 1024`
  - `learning_rate 1e-5`
  - `per_device_eval_batch_size 4`
  - `eval_steps 50`、`save_steps 25`
  - `seed 42`

## 环境

- ModelScope Notebook 免费 GPU：NVIDIA **A10 24GB**，8 vCPU / 32GB
- `torch 2.13.0+cu130`，`ms-swift 4.6.2`
- 单次会话上限 **≤ 4 小时**
- 云电脑仅做编排与代码准备，实际训练在 Notebook 完成
- SFT 训练 **0 魔粒**（魔粒只用于 API-Inference 与 AIGC 训练）

## 运行命令

`run_sft_train.sh` 的核心 `swift sft` 命令（不含任何密钥）：

```bash
swift sft \
  --model Qwen/Qwen2.5-0.5B-Instruct \
  --tuner_type lora \
  --lora_rank 8 \
  --lora_alpha 32 \
  --target_modules all-linear \
  --dataset 'AI-ModelScope/alpaca-gpt4-data-zh#500' \
  --split_dataset_ratio 0.2 \
  --torch_dtype float16 \
  --fp16 true \
  --per_device_train_batch_size 2 \
  --gradient_accumulation_steps 8 \
  --max_steps 50 \
  --max_length 1024 \
  --learning_rate 1e-5 \
  --per_device_eval_batch_size 4 \
  --eval_strategy steps \
  --eval_steps 50 \
  --save_strategy steps \
  --save_steps 25 \
  --save_total_limit 2 \
  --logging_steps 1 \
  --logging_dir output/sft-train/tensorboard \
  --report_to tensorboard \
  --output_dir output/sft-train \
  --no_add_version \
  --seed 42
```

Notebook 使用方式见 sft_demo.ipynb。

## 输出

| 指标 | 值 |
| --- | --- |
| `train_runtime` | 104.2 s（1m44s，2.085 s/it） |
| `train_loss`（全程均值） | 1.7179 |
| 末步 loss | 1.874 |
| 末步 token_acc | 0.573 |
| eval（100 条）loss | 1.759 |
| eval token_acc | 0.577 |
| checkpoint | `checkpoint-50`（LoRA adapter） |

## 观察

- loss 在 **1.4–2.0** 之间波动，50 步训练未收敛。
- 400 条训练样本 + 50 步仅作 SFT 机制演示，**不代表实际微调效果或性能上限**。

## 文件说明

- `sft_curve.png`：loss / learning_rate 双面板曲线（1800×675）
- `logging.jsonl`：逐 step 指标（50 个 train step + eval + train_runtime，共 53 行）
- `sft_demo.ipynb`：完整 Notebook 流程（环境检查、依赖安装、smoke、后台训练、日志与曲线）
