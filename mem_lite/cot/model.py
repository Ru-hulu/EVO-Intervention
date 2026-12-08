"""两项独立文本 CE；复用冻结词表头，不引入额外进度回归头。"""

import torch
from torch.nn import functional as F

from mem_lite.models.m3_predictor import ForestBackbone

CHECKPOINT_FORMAT = "mem-lite-forest-multitask-text-v1"


def multitask_loss(token_losses, labels, task_ids):
    """先对每条回答的有效 token 取平均，再按原始样本等权、两任务1:1。"""
    valid = labels[:, 1:] != -100
    counts = valid.sum(-1)
    if not counts.gt(0).all():
        raise ValueError("每条任务回答都必须有可监督 token")
    rows = valid.nonzero()[:, 0]
    per_answer = token_losses.new_zeros(len(labels)).scatter_add(0, rows, token_losses) / counts
    stage, progress = per_answer[task_ids == 0], per_answer[task_ids == 1]
    if len(stage) != len(progress) or len(stage) * 2 != len(labels) or not len(stage):
        raise ValueError("每个原始采样点必须同时包含阶段任务和进度任务")
    loss_sum = (stage.sum() + progress.sum()) * 0.5
    return {"loss": loss_sum / len(stage), "loss_sum": loss_sum, "num_samples": len(stage),
            "stage_loss_sum": stage.sum().detach(), "progress_loss_sum": progress.sum().detach()}


class ForestCoTModel(ForestBackbone):
    checkpoint_format = CHECKPOINT_FORMAT
    checkpoint_modules = ("history_projection",)

    def forward(self, batch):
        with self.precision_context():
            hidden = self.qwen.model(**self.multimodal_inputs(batch), use_cache=False,
                                     return_dict=True).last_hidden_state
            labels = batch["labels"]
            valid = labels[:, 1:] != -100
            # 只在回答位置计算词表 logits，避免为全部图像/历史 tokens 分配大词表张量。
            logits = self.qwen.lm_head(hidden[:, :-1][valid]).float()
            losses = F.cross_entropy(logits, labels[:, 1:][valid], reduction="none")
            return multitask_loss(losses, labels, batch["task_ids"])

    @torch.no_grad()
    def generate(self, batch, tokenizer, max_new_tokens=96):
        if "labels" in batch:
            raise ValueError("生成必须使用 collator.inference 构造的无答案输入")
        with self.precision_context():
            inputs = self.multimodal_inputs(batch)
            # generate 根据完整 input_ids + 模态标记重建原生 MRoPE 并维护解码位置。
            # 只在本次回答内部使用原生解码 cache，跨帧记忆仍完全由 Forest 提供。
            inputs.pop("position_ids")
            self.qwen.model.rope_deltas = None
            ids = self.qwen.generate(
                input_ids=batch["input_ids"], **inputs, mm_token_type_ids=batch["mm_token_type_ids"],
                do_sample=False, num_beams=1, use_cache=True, max_new_tokens=max_new_tokens,
                eos_token_id=tokenizer.eos_token_id, pad_token_id=tokenizer.pad_token_id,
            )
        generated = ids[:, batch["input_ids"].shape[1]:]
        return {"texts": tokenizer.batch_decode(generated, skip_special_tokens=True),
                "token_ids": generated,
                "finished": generated.eq(tokenizer.eos_token_id).any(-1).tolist()}
