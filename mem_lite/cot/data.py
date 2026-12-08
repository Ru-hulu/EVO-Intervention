"""原始帧号对齐的阶段标签，以及相互独立的阶段/进度提示词。"""

from bisect import bisect_right
import hashlib
import json
import math
from pathlib import Path
import re

import torch
from torch.nn import functional as F

from mem_lite.datasets.m3_dataset import M3Dataset
from mem_lite.datasets.m3_inputs import M3Collator

TASKS = ("stage", "progress")
PROMPTS = {
    "stage": "根据当前观测与已有历史信息，用一句简短中文描述已经完成的操作及当前阶段。只输出阶段描述，不输出进度数值。",
    "progress": "根据当前观测与已有历史信息，预测任务完成进度。只输出 p=0.0000 格式的数值，范围为0到1，保留四位小数，不输出阶段描述。",
}
OUTPUT_CONTRACT = "forest-multitask-stage-progress-v1"


def progress_text(value):
    if not math.isfinite(value) or not 0 <= value <= 1:
        raise ValueError("PT 必须是 [0,1] 的有限值")
    return f"p={value:.4f}"


def parse_progress(text):
    # 不夹紧越界数值，不用上一帧补解析失败；严格匹配训练输出格式。
    if not re.fullmatch(r"p=(?:0\.\d{4}|1\.0000)", text.strip()):
        return None
    return float(text.strip()[2:])


class ForestCoTDataset(M3Dataset):
    def __init__(self, sample_files, history_dim=None, load_history=True, supervision_files=None):
        super().__init__(sample_files, history_dim, load_history)
        if supervision_files is not None and len(supervision_files) != len(self.episodes):
            raise ValueError("supervision_files 必须与 sample_files 逐视频对应")
        self.stage_texts = []
        signature = hashlib.sha256(self.signature.encode())
        labels_by_episode = []
        for index, (_, summary) in enumerate(self.episodes):
            if summary.get("augmentation"):
                raise ValueError("阶段标签按原始帧对齐；请使用未增强的 base 缓存")
            source = summary.get("source", {})
            if supervision_files is None:
                annotation = source.get("source_annotation")
                if not annotation:
                    raise ValueError("缓存未记录 source_annotation，请显式提供 supervision_files")
                path = Path(annotation).with_suffix(".supervision.json")
            else:
                path = Path(supervision_files[index])
            raw = path.read_bytes()
            labels = json.loads(raw)
            if (labels["schema_version"] != "pour-stage-supervision-v1"
                    or labels["frame_index_base"] != 0 or labels["frame_interval"] != "inclusive"):
                raise ValueError("需要以原始0基帧号、闭区间标注的倒水 supervision.json")
            if Path(summary["episode_id"]).name != labels["episode"]:
                raise ValueError("supervision.json 与缓存的视频编号不一致")
            ends, texts, next_frame = [], [], 0
            for stage in labels["stages"]:
                start, end = stage["source_start_frame"], stage["source_end_frame"]
                if start != next_frame or end < start or not stage["text"].strip():
                    raise ValueError("阶段区间必须连续、不重叠且有监督文本")
                ends.append(end)
                texts.append(stage["text"].strip())
                next_frame = end + 1
            if next_frame != labels["total_frames"]:
                raise ValueError("阶段标签未覆盖完整原始视频")
            progress_raw = (path.parent / labels["source_progress"]).read_bytes()
            if hashlib.sha256(progress_raw).hexdigest() != labels["source_progress_sha256"]:
                raise ValueError("原 PT 文件已变化，请先核对 supervision.json 的来源")
            progress = {row["frame_index"]: row["pt"] for row in json.loads(progress_raw)["frames"]}
            labels_by_episode.append((ends, texts, progress))
            signature.update(raw)
            signature.update(progress_raw)
        for episode, sample, _ in self.samples:
            frame = sample["frame_index"]
            ends, texts, progress = labels_by_episode[episode]
            if not isinstance(frame, int) or frame not in progress or not 0 <= frame <= ends[-1]:
                raise ValueError("样本必须使用原始视频帧号，不能使用采样序号或增强后的时间轴")
            if not math.isfinite(sample["pt"]) or abs(sample["pt"] - progress[frame]) > 1e-7:
                raise ValueError("缓存 PT 与 supervision 引用的原始 PT 不一致，不能静默覆盖")
            self.stage_texts.append(texts[bisect_right(ends, frame - 1)])
        self.signature = signature.hexdigest()

    def __getitem__(self, index):
        return {**super().__getitem__(index), "target_stage": self.stage_texts[index]}


class ForestCoTCollator(M3Collator):
    def __init__(self, processor, history_dim, max_sequence_length=8192, history_capacity=1008):
        # 文本生成的最后一列必须是有效 token；训练和生成均不补尾部空槽。
        super().__init__(processor, history_dim, max_sequence_length, history_capacity, pad_to_multiple=1)

    def instruction(self, sample):
        return PROMPTS[sample["prediction_task"]]

    def inference(self, samples, task="progress"):
        if task not in TASKS:
            raise ValueError(f"未知文本任务：{task}")
        return super().__call__([{**sample, "prediction_task": task} for sample in samples])

    def __call__(self, samples):
        # 每个原始采样点贡献两项损失；两任务不共享答案前缀。
        rows = [{**sample, "prediction_task": task} for task in TASKS for sample in samples]
        batch = super().__call__(rows)
        tokenizer = self.processor.tokenizer
        sequences, labels, types, masks = [], [], [], []
        for row, sample in enumerate(rows):
            answer = (sample["target_stage"] if sample["prediction_task"] == "stage"
                      else progress_text(sample["target_pt"]))
            target = tokenizer.encode(answer, add_special_tokens=False) + [tokenizer.eos_token_id]
            target = batch["input_ids"].new_tensor(target)
            keep = batch["attention_mask"][row].bool()
            prompt = batch["input_ids"][row][keep]
            sequences.append(torch.cat((prompt, target)))
            labels.append(torch.cat((torch.full_like(prompt, -100), target)))
            types.append(F.pad(batch["mm_token_type_ids"][row][keep], (0, len(target))))
            masks.append(F.pad(batch["history_mask"][row][keep], (0, len(target))))
        width = max(map(len, sequences))
        if width > self.max_sequence_length:
            raise ValueError("ForestCoT 输入和答案超过 max_sequence_length，不能截断监督或历史")
        for key, values, padding in (("input_ids", sequences, tokenizer.pad_token_id),
                                     ("labels", labels, -100), ("mm_token_type_ids", types, 0),
                                     ("history_mask", masks, False)):
            batch[key] = torch.stack([F.pad(value, (width - len(value), 0), value=padding) for value in values])
        batch["attention_mask"] = torch.stack([
            F.pad(torch.ones_like(value), (width - len(value), 0)) for value in sequences
        ])
        batch["task_ids"] = torch.tensor([TASKS.index(row["prediction_task"]) for row in rows])
        result = {"inputs": batch}
        if "sampling_audit" in samples[0]:
            # Count original draws once, before expanding into the two text tasks.
            result["sampling_audit"] = torch.tensor([s["sampling_audit"] for s in samples]).sum(0)
        return result
