# ForestCoT 多任务文本监督

同一采样点构造两个独立任务，共享 Qwen3.5、语言 LoRA 与历史投影：

| 任务 | 监督答案示例 | 在线使用 |
|---|---|---|
| `stage` | 右杯、中杯各已倒水一次，当前空闲。 | 可选，生成简短阶段描述 |
| `progress` | `p=0.6334` | 默认，只生成进度文本 |

提示词集中定义在 `data.py`。进度任务的输入中没有真实或生成的阶段描述；阶段任务不输入 PT。
两者的答案都不写入 Forest。继续使用当前三视角（缺失补黑）、此前主视角历史、5 FPS、
原时空编码、事件切分/合并和 token 预算。原分箱模型入口不变；本入口不创建进度回归头。

## 数据与配置

`ForestCoTDataset` 复用原 `M3Dataset`，只新增阶段标签读取。默认依据缓存
`summary.source.source_annotation` 找同名 `.supervision.json`，也可在配置中用
`supervision_files` 与 `sample_files` 逐视频显式配对。按 **原始0基帧号、两端包含的区间**
读取阶段文本，不用5 FPS样本序号。PT仍来自原缓存，并逐点核对 supervision 引用的原 PT。
不覆盖原标注、PT、图像或历史缓存。此版使用未增强的原始缓存，避免将重放帧号误当原帧号。

倒水任务已有28条原始缓存可复用。下面命令仅做CPU标签核对并生成新配置，不启动缓存计算或训练。
它沿用既有原视频划分，拒绝跨集合重复视频；生成 `train.config.json`、`validation.config.json`
和 `preparation.json`。输出目录必须是新目录。

```bash
python -m mem_lite.cot.prepare \
  --cache-root /cache/cvpzhr/datasets/forest-five-anomaly-5fps-static-jitter-seed42-20261109/base \
  --supervision-dir /cache/cvpzhr/datasets/failure_recover/pour-water-into-three-cups-with-repeated-pouring/videos/main_view/annotation \
  --model-path /path/to/Qwen3.5-4B \
  --output-dir /cache/cvpzhr/setup/forest-cot-pour
```

基础配置位于 `mem_lite/configs/forest_cot_train.json`。`batch_size` 按原采样点计数，
每批实际有 **2倍文本序列**；不能直接套用旧分箱头的显存和吞吐估计。默认batch仅为开发起点，
正式训练前仍需对真实4B模型做GPU预检。训练命令仅供后续明确启动时使用：

```bash
python -m mem_lite.train_stage3 --config /cache/cvpzhr/setup/forest-cot-pour/train.config.json
```

## 损失与检查点

每条回答先按自身有效 token 数求平均（含EOS），每个原采样点：

`loss_i = 0.5 * mean_CE(stage_i) + 0.5 * mean_CE(progress_i)`。

再按真实样本数平均，梯度累积、尾批及DDP使用相同分母。问题、图像、历史、助手前缀和padding
均不计算loss。文本按因果下一token对齐。进度标签固定四位小数；评估仍用原始未舍入PT。
语言LoRA和历史投影可训练，视觉及原生词表头冻结，不新增token或扩充词表。
只在答案位置计算词表logits，减少图像/历史位置的无效词表开销。

训练日志记录总loss、`stage_ce`、`progress_ce`。总loss是两个分项的等权平均，不是旧分箱CE。
检查点格式 `mem-lite-forest-multitask-text-v1`，保存LoRA、历史投影、优化器状态及提示词/输出协议。
不会把旧Forest分箱检查点误当文本模型继续训练。

## 在线推理

```python
from mem_lite.runtime import load_checkpoint
from mem_lite.cot.runtime import StreamingTextPredictor

model, processor, config = load_checkpoint('/outputs/forest-cot/last.pt')
runner = StreamingTextPredictor(model, processor, config['history_source'],
                                config['max_sequence_length'], config.get('generation'))
result = runner(images, original_frame_index, episode_id, task_prompt)
progress = result['progress']['pt']   # 解析失败或未结束为None，不补前值

# 若同一帧需要两项结果，在一次调用中请求；只更新一次记忆，各自独立生成。
# result = runner(images, original_frame_index, episode_id, task_prompt,
#                 tasks=('stage', 'progress'))
```

每帧的原生解码cache仅用于该次文本生成，随后丢弃；不同任务、不同帧不会共享文本解码状态。
跨帧记忆仍是原有Forest，读取此前历史再更新当前主视角。切换视频/任务重置；同视频重播调用reset。
训练与生成共用图像处理、历史插入和原生MRoPE。生成不补尾部padding，保留左padding和有效历史mask。

```bash
python -m mem_lite.cot.evaluate \
  --checkpoint /outputs/forest-cot/last.pt \
  --data-config /cache/cvpzhr/setup/forest-cot-pour/validation.config.json \
  --output-dir /outputs/forest-cot/validation --online
```

省略 `--online` 使用缓存历史；`--progress-only` 不生成阶段描述。评估始终将两项
teacher-forced CE 与自主生成结果分开报告。生成式MAE/RMSE只对有效进度计算，另列解析失败数，
全失败时误差为null。阶段精确匹配仅衡量模板一致性，不代表语义理解能力。

本地检查使用真实微型Qwen权重，覆盖原帧对齐、1:1损失、梯度范围、提示词隔离、
缓存解码与无cache前向、缓存/在线历史、换视频重置及检查点重载。不代表4B任务准确率或GPU吞吐。
