"""每帧更新一次 Forest；两类任务使用同一份此前历史、分别独立生成。"""

import torch

from mem_lite.cot.data import ForestCoTCollator, TASKS, parse_progress
from mem_lite.runtime import StreamingProgressPredictor, to_device

DEFAULT_GENERATION = {"stage": 96, "progress": 16}


@torch.no_grad()
def predict_tasks(model, collator, sample, tasks=("progress",), generation=None):
    if not tasks or len(set(tasks)) != len(tasks) or any(task not in TASKS for task in tasks):
        raise ValueError("tasks 只接受不重复的 stage / progress")
    limits = DEFAULT_GENERATION if generation is None else generation
    device = next(model.parameters()).device
    results = {}
    for task in tasks:
        batch = to_device(collator.inference([sample], task), device)
        if batch["input_ids"].shape[1] + limits[task] > collator.max_sequence_length:
            raise ValueError("输入长度未给文本生成保留足够空间")
        result = model.generate(batch, collator.processor.tokenizer, limits[task])
        text, finished = result["texts"][0].strip(), result["finished"][0]
        results[task] = {"text": text, "finished": finished}
        if task == "progress":
            results[task]["pt"] = parse_progress(text) if finished else None
    return results


class StreamingTextPredictor(StreamingProgressPredictor):
    def __init__(self, model, processor, history_source, max_sequence_length=8192, generation=None):
        super().__init__(model, processor, history_source, max_sequence_length)
        self.collator = ForestCoTCollator(processor, self.stream.encoder.hidden_size,
                                          max_sequence_length, self.stream.memory.token_budget)
        self.generation = generation

    @torch.no_grad()
    def __call__(self, images, frame_index, episode_id, task_prompt, tasks=("progress",)):
        sample = self.observe(images, frame_index, episode_id, task_prompt)
        results = predict_tasks(self.model, self.collator, sample, tasks, self.generation)
        history = sample["history_tokens"]
        return {**results, "history_length": 0 if history is None else len(history)}
