"""只读既有倒水缓存/标签，生成独立的训练与验证配置；不构建缓存、不训练。"""

import argparse
import json
from pathlib import Path

from mem_lite.cot.data import ForestCoTDataset


def prepare(cache_root, supervision_dir, model_path, output_dir):
    labels = {path.name.removesuffix(".supervision.json"): path.resolve()
              for path in Path(supervision_dir).glob("*.supervision.json")}
    if not labels:
        raise ValueError("没有找到独立的 supervision.json")
    splits = {name: {"sample_files": [], "supervision_files": []} for name in ("train", "validation")}
    seen = set()
    for summary_path in sorted(Path(cache_root).rglob("summary.json")):
        summary = json.loads(summary_path.read_text())
        source = summary.get("source", {})
        if source.get("task") != "pour-water-into-three-cups-with-repeated-pouring" or summary.get("augmentation"):
            continue
        video = Path(summary["episode_id"]).name
        if video not in labels:
            raise ValueError(f"{video} 缺少阶段监督，不能静默丢弃")
        if video in seen:
            raise ValueError(f"源视频重复或跨集合：{video}")
        seen.add(video)
        split = source["split"]
        if split not in splits:
            raise ValueError(f"未知原始划分：{split}")
        splits[split]["sample_files"].append(str(summary_path.parent.resolve()))
        splits[split]["supervision_files"].append(str(labels[video]))
    if seen != set(labels):
        raise ValueError(f"监督视频缺少原始缓存：{sorted(set(labels) - seen)}")
    datasets = {split: ForestCoTDataset(**values, load_history=False) for split, values in splits.items()}
    train, validation = datasets["train"], datasets["validation"]
    if train.history_source != validation.history_source:
        raise ValueError("训练和验证的历史来源不一致")
    if train.history_source.get("sample_fps") != 5:
        raise ValueError("倒水多任务入口沿用5 FPS原始缓存")
    config = json.loads((Path(__file__).parents[1] / "configs/forest_cot_train.json").read_text())
    output = Path(output_dir).resolve()
    config.update(**splits["train"], model_path=str(Path(model_path).resolve()), output_dir=str(output / "training"))
    report = {"training_started": False, "sampling": train.history_source,
              "split_policy": "reuse existing original-video splits; no augmentation",
              "counts": {split: {"videos": len(dataset.episodes), "samples": len(dataset),
                                  "text_targets": 2 * len(dataset), "data_signature": dataset.signature}
                         for split, dataset in datasets.items()}}
    output.mkdir(parents=True, exist_ok=False)
    for name, value in (("train.config.json", config), ("validation.config.json", splits["validation"]),
                        ("preparation.json", report)):
        (output / name).write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-root", required=True, help="未增强的 base 缓存根目录")
    parser.add_argument("--supervision-dir", required=True)
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--output-dir", required=True)
    print(json.dumps(prepare(**vars(parser.parse_args())), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
