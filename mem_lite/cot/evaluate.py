"""分开报告 teacher-forced CE 与自主生成的进度误差/阶段文本匹配。"""

import argparse
import json
import math
from pathlib import Path

import torch

from mem_lite.cot.data import ForestCoTCollator, ForestCoTDataset, TASKS
from mem_lite.cot.model import CHECKPOINT_FORMAT
from mem_lite.cot.runtime import StreamingTextPredictor, predict_tasks
from mem_lite.runtime import load_checkpoint, to_device


def prediction_metrics(records):
    errors = [row["progress"]["pt"] - row["target_pt"] for row in records
              if row["progress"]["pt"] is not None]
    stage_rows = [row for row in records if "stage" in row]
    return {
        "num_samples": len(records), "num_valid_progress": len(errors),
        "progress_parse_failures": len(records) - len(errors),
        "mae_pp": 100 * sum(map(abs, errors)) / len(errors) if errors else None,
        "rmse_pp": 100 * math.sqrt(sum(e * e for e in errors) / len(errors)) if errors else None,
        "error_denominator": "valid generated progress only; failures reported separately",
        "stage_exact_match": (sum(row["stage"]["finished"] and row["stage"]["text"] == row["target_stage"]
                                  for row in stage_rows) / len(stage_rows)) if stage_rows else None,
        "stage_unfinished": sum(not row["stage"]["finished"] for row in stage_rows),
    }


@torch.no_grad()
def evaluate(model, processor, dataset, max_sequence_length=8192, online=False,
             tasks=TASKS, generation=None):
    if "progress" not in tasks:
        raise ValueError("进度评估至少需要 progress 任务")
    model.eval()
    device = next(model.parameters()).device
    collator = ForestCoTCollator(processor, dataset.history_dim, max_sequence_length, dataset.history_capacity)
    runner = (StreamingTextPredictor(model, processor, dataset.history_source, max_sequence_length, generation)
              if online else None)
    totals = {"loss": 0.0, "stage_ce": 0.0, "progress_ce": 0.0}
    records = []
    for sample in dataset:
        if runner is not None:
            # 同一份历史用于 loss 和生成，只调用一次 step，不能因两个任务重复写入当前帧。
            observed = runner.observe(sample["images"], sample["frame_index"], sample["episode_id"], sample["task_prompt"])
            sample = {**sample, **observed}
        result = model(to_device(collator([sample])["inputs"], device))
        totals["loss"] += result["loss_sum"].item()
        totals["stage_ce"] += result["stage_loss_sum"].item()
        totals["progress_ce"] += result["progress_loss_sum"].item()
        generated = predict_tasks(model, collator, sample, tasks, generation)
        records.append({"episode_id": sample["episode_id"], "frame_index": sample["frame_index"],
                        "target_pt": sample["target_pt"], "target_stage": sample["target_stage"], **generated})
    metrics = {**prediction_metrics(records), "mode": "online" if online else "cached",
               "teacher_forced": {key: value / len(dataset) for key, value in totals.items()}}
    return metrics, records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--sample-files", nargs="+")
    parser.add_argument("--supervision-files", nargs="+")
    parser.add_argument("--data-config", help="prepare 生成的 validation.config.json")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--model-path")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--online", action="store_true")
    parser.add_argument("--progress-only", action="store_true", help="生成时只请求进度；验证CE仍包含两项")
    args = parser.parse_args()
    if args.data_config:
        if args.sample_files or args.supervision_files:
            parser.error("--data-config 与显式文件列表不能混用")
        data = json.loads(Path(args.data_config).read_text())
        args.sample_files, args.supervision_files = data["sample_files"], data["supervision_files"]
    if not args.sample_files:
        parser.error("需要 --data-config 或 --sample-files")
    model, processor, config = load_checkpoint(args.checkpoint, args.device, args.model_path)
    if model.checkpoint_format != CHECKPOINT_FORMAT:
        parser.error("需要 ForestCoT 多任务文本检查点")
    dataset = ForestCoTDataset(args.sample_files, config["model"]["history_dim"], not args.online,
                               args.supervision_files)
    if dataset.history_source != config["history_source"] or dataset.history_capacity != config["history_capacity"]:
        raise ValueError("验证缓存的记忆配置与检查点不一致")
    metrics, records = evaluate(model, processor, dataset, config["max_sequence_length"], args.online,
                                ("progress",) if args.progress_only else TASKS, config.get("generation"))
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=False)
    (output / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2) + "\n")
    (output / "predictions.jsonl").write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in records))
    print(json.dumps(metrics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
