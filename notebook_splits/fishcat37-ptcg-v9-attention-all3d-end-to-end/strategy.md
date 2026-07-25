# PTCG v9 Attention All3D：官方对局 → Top20 过滤 → 训练 → submission.tar.gz

> Extracted from `fishcat37__ptcg-v9-attention-all3d-end-to-end.ipynb`. Notebook outputs and executable code are excluded.

<!-- notebook cell 1 -->

# PTCG v9 Attention All3D：官方对局 → Top20 过滤 → 训练 → submission.tar.gz

            这是一个线性、可重跑的 Kaggle Notebook。它会：

            1. 从 Kaggle 挂载的官方每日对局数据中自动发现 ZIP 或数字命名的 episode JSON；
            2. 导入 `fishcat37/ptcg-v8-daily-top20`，按每日 replay `agent_index` 对齐后的精确队名过滤行为克隆样本；
            3. 生成带 `bc-static-v3` 特征契约的 Parquet，训练 v9 Board Self-Attention + Option Cross-Attention 模型；
            4. 将 `main.py`、`bc_agent.py`、`model.pt`、`deck.csv` 和官方 `cg` 绑定打包为最终 `submission.tar.gz`。

            Kaggle 默认执行完整流程（2026-07-05 至 2026-07-15，8 epochs）。本地执行默认是 smoke；可设置 `PTCG_NOTEBOOK_MODE=full` 扩大范围。

<!-- notebook cell 3 -->

## T4×2 运行环境校验

            正式运行必须检测到两张 Tesla T4。硬件不符合时立即停止，避免在错误 GPU 上开始长流程。

<!-- notebook cell 6 -->

## 写入运行时源码

            Notebook 将 v9 的特征、模型、Parquet 读取和训练入口写入 `/kaggle/working/v9_all3d_runtime`，不依赖仓库 import。`cg` 运行库从 Kaggle 输入数据复制到同一目录，训练与最终提交使用同一份静态特征表。

<!-- notebook cell 8 -->

## 1. 官方对局转换与特征契约校验

<!-- notebook cell 10 -->

## 2. 训练 v9 attention behavioral-cloning policy

<!-- notebook cell 12 -->

## 3. 构建并验证 submission.tar.gz

<!-- notebook cell 14 -->

## 4. 真实 episode agent smoke test

<!-- notebook cell 16 -->

## 交付物
