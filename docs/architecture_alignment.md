# SPURS-SaProt 架构对齐说明

本次改造按 5 个一级目录、9 个二级目录和 20 个关键文件落地：

- `configs/`: `model_config.yaml`、`train_config.yaml`，用于统一模型与训练参数。
- `data/`: 保留 `raw/` 只读，`scripts/` 负责 ETL，`bin/foldseek` 作为外部依赖入口，`processed/` 双轨产物，`splits/` 固定划分，`docs/` 记录流程。
- `src/`: `data/`(dataset+collator)、`models/`(adapter+mpnn+mlp+主模型)、`utils/`(loss/metrics/logger)、`trainer.py`。
- `scripts/`: `train.py` 和 `infer.py` 为用户入口。
- `outputs/`: `checkpoints/` 与 `logs/` 存放训练产物。

## 代码来源功能映射

- SaProt 对齐点：`src/models/saprot_adapter.py` 对应 SaProt 的序列表征接口（字符级 fallback，保留与 HF 模型接入位点）。
- 原版 SPURS 对齐点：`src/models/org_transfer_model.py` 与 `spurs/models/stability/org_transfer_model.py` 同职责（结构特征抽取）；`src/models/mlp.py` 与 `spurs/models/stability/mlp.py` 同职责（回归头）；`src/trainer.py` 对齐原仓训练循环核心流程。
