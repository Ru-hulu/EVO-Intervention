"""微型真实 Qwen：多任务监督、解码位置、缓存/在线一致性；不启动训练入口。"""

import hashlib
import json
from pathlib import Path
import shutil
from unittest.mock import patch

import pytest
import torch
from torch.nn import functional as F

from mem_lite.cot.data import ForestCoTCollator, ForestCoTDataset, OUTPUT_CONTRACT, PROMPTS, parse_progress
from mem_lite.cot.evaluate import evaluate, prediction_metrics
from mem_lite.cot.model import ForestCoTModel, multitask_loss
from mem_lite.cot.runtime import StreamingTextPredictor, predict_tasks
from mem_lite.datasets.m3_dataset import M3Dataset
from mem_lite.datasets.prepare_stream import build_episode
from mem_lite.runtime import load_checkpoint
from mem_lite.tests.test_m3_data import prepared as prepared
from mem_lite.tests.test_m3_predictor import collator as collator
from mem_lite.tests.test_m3_predictor import sample
from mem_lite.tests.test_stream_pipeline import make_stream, observations, origin as origin
from mem_lite.train_stage3 import configure_history, normalize_gradients, save_checkpoint


@pytest.fixture
def text_collator(collator):
    return ForestCoTCollator(collator.processor, history_dim=16, history_capacity=128)


@pytest.fixture
def text_model(checkpoint):
    return ForestCoTModel(checkpoint[0], history_dim=16, dtype=torch.float32, lora_rank=2,
                          lora_alpha=4, lora_dropout=0, gradient_checkpointing=False).eval()


def text_sample(history=None, target_pt=0.6334, target_stage="右杯、中杯各已倒水一次，当前空闲。"):
    return {**sample(history), "target_pt": target_pt, "target_stage": target_stage}


def add_supervision(directory):
    summary_path = directory / "summary.json"
    summary = json.loads(summary_path.read_text())
    summary["episode_id"] = "episode"
    summary["source"] = {"source_annotation": str(directory / "episode.json")}
    summary_path.write_text(json.dumps(summary))
    rows = [json.loads(line) for line in (directory / "samples.jsonl").read_text().splitlines()]
    raw = json.dumps({"frames": [{"frame_index": row["frame_index"], "pt": row["pt"]} for row in rows]}).encode()
    (directory / "episode.progress.json").write_bytes(raw)
    value = {"schema_version": "pour-stage-supervision-v1", "episode": "episode",
             "frame_index_base": 0, "frame_interval": "inclusive", "total_frames": rows[-1]["frame_index"] + 1,
             "source_progress": "episode.progress.json", "source_progress_sha256": hashlib.sha256(raw).hexdigest(),
             "stages": [{"source_start_frame": 0, "source_end_frame": 3, "text": "开始给右杯倒水。"},
                        {"source_start_frame": 4, "source_end_frame": rows[-1]["frame_index"],
                         "text": "右杯已倒水一次，当前空闲。"}]}
    path = directory / "episode.supervision.json"
    path.write_text(json.dumps(value))
    return path


def test_sidecar_aligns_original_inclusive_frames_and_preserves_pt(prepared):
    path = add_supervision(prepared)
    before = {p: p.read_bytes() for p in prepared.iterdir() if p.is_file()}
    dataset = ForestCoTDataset([prepared])
    assert [dataset[i]["target_stage"] for i in range(4)] == ["开始给右杯倒水。"] * 2 + ["右杯已倒水一次，当前空闲。"] * 2
    assert [dataset[i]["target_pt"] for i in range(4)] == [0, 0.6, 0.1, 1]
    assert all(p.read_bytes() == raw for p, raw in before.items())
    labels = json.loads(path.read_text())
    labels["stages"][1]["text"] = "修订后的阶段描述。"
    path.write_text(json.dumps(labels))
    assert ForestCoTDataset([prepared]).signature != dataset.signature
    labels["stages"][1]["source_start_frame"] = 3
    path.write_text(json.dumps(labels))
    with pytest.raises(ValueError, match="重叠"):
        ForestCoTDataset([prepared])


def test_sidecar_rejects_mismatched_pt_and_augmented_timeline(prepared):
    add_supervision(prepared)
    path = prepared / "samples.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    rows[1]["pt"] = 0.4
    path.write_text("\n".join(json.dumps(row) for row in rows))
    with pytest.raises(ValueError, match="缓存 PT"):
        ForestCoTDataset([prepared])
    summary_path = prepared / "summary.json"
    summary = json.loads(summary_path.read_text())
    summary["augmentation"] = {"version": "static-jitter"}
    summary_path.write_text(json.dumps(summary))
    with pytest.raises(ValueError, match="未增强"):
        ForestCoTDataset([prepared])


def test_preparation_reuses_video_split_and_only_writes_new_configs(prepared, tmp_path):
    from mem_lite.cot.prepare import prepare

    cache, labels = tmp_path / "base", tmp_path / "annotations"
    labels.mkdir()
    for split in ("train", "validation"):
        video = "episode_" + split
        directory = cache / split / video
        shutil.copytree(prepared, directory)
        label_path = add_supervision(directory)
        value = json.loads(label_path.read_text())
        value.update(episode=video, source_progress=video + ".progress.json")
        (labels / (video + ".supervision.json")).write_text(json.dumps(value))
        shutil.copyfile(directory / "episode.progress.json", labels / value["source_progress"])
        summary = json.loads((directory / "summary.json").read_text())
        summary["episode_id"] = video
        summary["history_source"]["sample_fps"] = 5
        summary["source"].update(split=split, task="pour-water-into-three-cups-with-repeated-pouring")
        (directory / "summary.json").write_text(json.dumps(summary))
    output = tmp_path / "configs"
    report = prepare(cache, labels, "/models/qwen", output)
    assert not report["training_started"]
    assert report["counts"]["train"]["samples"] == 4
    train = json.loads((output / "train.config.json").read_text())
    validation = json.loads((output / "validation.config.json").read_text())
    assert train["prediction_mode"] == "multitask_text"
    assert train["sample_files"] != validation["sample_files"]
    with pytest.raises(FileExistsError):
        prepare(cache, labels, "/models/qwen", output)


def test_training_prefixes_match_inference_and_all_nonanswer_tokens_are_masked(text_collator):
    samples = [text_sample(torch.randn(5, 16)), text_sample(target_stage="当前空闲。", target_pt=0)]
    batch = text_collator(samples)["inputs"]
    assert batch["task_ids"].tolist() == [0, 0, 1, 1]
    assert batch["history_valid_mask"].sum(-1).tolist() == [5, 0, 5, 0]
    assert batch["labels"][batch["history_mask"]].eq(-100).all()
    assert batch["labels"][batch["mm_token_type_ids"] == 1].eq(-100).all()
    assert batch["labels"][~batch["attention_mask"].bool()].eq(-100).all()
    for task_index, task in enumerate(("stage", "progress")):
        for i, item in enumerate(samples):
            row = task_index * len(samples) + i
            inference = text_collator.inference([item], task)
            prefix = batch["attention_mask"][row].bool() & batch["labels"][row].eq(-100)
            torch.testing.assert_close(batch["input_ids"][row][prefix], inference["input_ids"][0])
            expected = item["target_stage"] if task == "stage" else f"p={item['target_pt']:.4f}"
            actual = text_collator.processor.tokenizer.decode(batch["labels"][row][~batch["labels"][row].eq(-100)],
                                                               skip_special_tokens=True)
            assert actual == expected
            changed = text_collator.inference([{**item, "target_stage": "不能泄漏", "target_pt": 0.99}], task)
            for key in inference:
                torch.testing.assert_close(changed[key], inference[key])
    assert not torch.equal(text_collator.inference(samples, "stage")["input_ids"],
                           text_collator.inference(samples, "progress")["input_ids"])


def test_text_tasks_preserve_draw_dropout_and_count_each_draw_once(text_collator):
    from mem_lite.datasets.training_draws import DrawDataset

    class Dataset:
        signature, history_dim, history_capacity, history_source = "test", 16, 128, {}

        def __getitem__(self, index):
            return text_sample(torch.ones(5, 16), target_pt=index / 2)

    draws = DrawDataset(Dataset())
    batch = text_collator([draws[(0, True, True)], draws[(1, False, False)]])
    assert batch["sampling_audit"].tolist() == [2, 1, 1, 1]
    assert batch["inputs"]["task_ids"].tolist() == [0, 0, 1, 1]
    assert batch["inputs"]["history_valid_mask"].sum(-1).tolist() == [0, 5, 0, 5]


def test_equal_task_weight_is_independent_of_answer_length_and_partial_batches():
    # 两个采样点，阶段回答长度分别为1和3，进度长度为2；各自token平均后等权。
    labels = torch.tensor([[-100, 1, -100, -100], [-100, 1, 1, 1],
                           [-100, 1, 1, -100], [-100, 1, 1, -100]])
    losses = torch.tensor([2., 4., 4., 4., 6., 6., 8., 8.], requires_grad=True)
    result = multitask_loss(losses, labels, torch.tensor([0, 0, 1, 1]))
    assert result["stage_loss_sum"] == 6 and result["progress_loss_sum"] == 14
    assert result["loss"] == 5 and result["loss_sum"] == 10 and result["num_samples"] == 2
    result["loss"].backward()
    torch.testing.assert_close(losses.grad, torch.tensor([.25, 1/12, 1/12, 1/12, .125, .125, .125, .125]))
    parameter = torch.nn.Parameter(torch.tensor(1.0))
    # 模拟不等长微批对loss_sum反传，再按全局真实样本数归一化。
    for n, value in ((2, 3.), (1, 7.)):
        (n * parameter * value).backward()
    normalize_gradients([parameter], 3, world_size=1)
    assert parameter.grad == pytest.approx(13 / 3)


def test_lm_loss_shift_and_trainable_scope(text_model, text_collator):
    history = torch.randn(5, 16, requires_grad=True)
    batch = text_collator([text_sample(history), text_sample()])["inputs"]
    result = text_model(batch)
    with torch.no_grad():
        hidden = text_model.qwen.model(**text_model.multimodal_inputs(batch), use_cache=False).last_hidden_state
        logits = text_model.qwen.lm_head(hidden[:, :-1]).float()
        ce = F.cross_entropy(logits.flatten(0, 1), batch["labels"][:, 1:].flatten(), reduction="none").view(4, -1)
        means = ce.sum(-1) / batch["labels"][:, 1:].ne(-100).sum(-1)
        torch.testing.assert_close(result["loss"], (means[:2].mean() + means[2:].mean()) / 2)
    text_model.train()
    text_model.qwen.model.language_model.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False})
    text_model(batch)["loss"].backward()
    trainable = {name: p for name, p in text_model.named_parameters() if p.requires_grad}
    assert all(name.startswith("history_projection.") or "lora_" in name for name in trainable)
    assert all(p.grad is not None and p.grad.isfinite().all() for p in trainable.values())
    assert text_model.history_projection.weight.grad.abs().sum() > 0
    assert history.grad is None and not hasattr(text_model, "progress_head")
    assert all(p.grad is None for p in text_model.qwen.model.visual.parameters())


def test_bf16_training_and_generation_share_precision(checkpoint, text_collator):
    model = ForestCoTModel(checkpoint[0], history_dim=16, dtype=torch.bfloat16, lora_rank=2,
                          lora_alpha=4, lora_dropout=0, gradient_checkpointing=False)
    item = text_sample(torch.randn(5, 16))
    batch = text_collator([item])["inputs"]
    train = model(batch)
    model.eval()
    with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16):
        evaluation = model(batch)
    torch.testing.assert_close(train["loss"], evaluation["loss"], atol=0, rtol=0)
    assert train["loss"].dtype == torch.float32
    train["loss"].backward()
    assert model.history_projection.weight.grad.isfinite().all()
    inputs = text_collator.inference([item])
    first = model.generate(inputs, text_collator.processor.tokenizer, 2)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        second = model.generate(inputs, text_collator.processor.tokenizer, 2)
    torch.testing.assert_close(first["token_ids"], second["token_ids"], atol=0, rtol=0)


@pytest.mark.parametrize("task", ["stage", "progress"])
def test_cached_decoding_matches_full_causal_forward_and_has_no_cross_call_state(text_model, text_collator, task):
    batch = text_collator.inference([text_sample(torch.randn(5, 16)), text_sample()], task)
    captured = []
    def capture(module, args, result):
        captured.append(result.logits[:, -1].detach().clone())

    handle = text_model.qwen.register_forward_hook(capture)
    try:
        result = text_model.generate(batch, text_collator.processor.tokenizer, 3)
    finally:
        handle.remove()
    # 将生成前缀逐token拼回输入，检查缓存解码每一步的logits是否与无cache前向一致。
    for i, logits in enumerate(captured):
        prefix = result["token_ids"][:, :i]
        full = {**batch, "input_ids": torch.cat((batch["input_ids"], prefix), dim=1)}
        for key in ("attention_mask", "mm_token_type_ids", "history_mask"):
            full[key] = F.pad(batch[key], (0, i), value=1 if key == "attention_mask" else 0)
        with torch.no_grad():
            hidden = text_model.qwen.model(**text_model.multimodal_inputs(full), use_cache=False).last_hidden_state
            expected = text_model.qwen.lm_head(hidden[:, -1]).float()
        torch.testing.assert_close(logits, expected, atol=2e-6, rtol=2e-5)
    repeated = text_model.generate(batch, text_collator.processor.tokenizer, 3)
    torch.testing.assert_close(repeated["token_ids"], result["token_ids"], atol=0, rtol=0)


@pytest.mark.parametrize("text,expected", [("p=0.6334", .6334), ("p=1.0000", 1.), ("p=0.0000", 0.),
                                          ("p=1.1000", None), ("0.63", None), ("p=0.63", None),
                                          ("阶段：空闲。p=0.6334", None), ("p=nan", None)])
def test_progress_parser_does_not_hide_invalid_outputs(text, expected):
    assert parse_progress(text) == expected


def test_metrics_keep_failures_separate():
    metrics = prediction_metrics([{"progress": {"pt": .4}, "target_pt": .3},
                                  {"progress": {"pt": None}, "target_pt": .8}])
    assert metrics["progress_parse_failures"] == 1
    assert metrics["mae_pp"] == pytest.approx(10)
    assert prediction_metrics([{"progress": {"pt": None}, "target_pt": .3}])["mae_pp"] is None


def test_cached_online_tasks_reset_and_checkpoint_roundtrip(checkpoint, collator, origin, tmp_path):
    model = ForestCoTModel(checkpoint[0], dtype=torch.float32, lora_rank=2, lora_alpha=4,
                          lora_dropout=0, gradient_checkpointing=False).eval()
    processor = collator.processor
    directory = tmp_path / "episode"
    build_episode(observations(), make_stream(model.qwen.model.visual, processor, origin), directory,
                  "给三个杯子倒水", "episode", origin)
    add_supervision(directory)
    dataset = ForestCoTDataset([directory])
    batcher = ForestCoTCollator(processor, dataset.history_dim, history_capacity=dataset.history_capacity)
    config = json.loads((Path(__file__).parents[1] / "configs/forest_cot_train.json").read_text())
    config.update(model_path=str(checkpoint[0]), max_pixels=4096, output_contract=OUTPUT_CONTRACT, text_prompts=PROMPTS)
    config["model"].update(lora_rank=2, lora_alpha=4, lora_dropout=0, gradient_checkpointing=False)
    configure_history(config, dataset)
    processor.save_pretrained(checkpoint[0])
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if "lora_B" in name:
                parameter.fill_(0.01)
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad])
    with patch("mem_lite.train_stage3.torch.cuda.get_rng_state", return_value=torch.tensor([0], dtype=torch.uint8)):
        save_checkpoint(model, optimizer, config, tmp_path, 0, 0, 0)
    saved = torch.load(tmp_path / "last.pt", weights_only=True)
    assert set(saved["model"]) == {"m3_lora", "history_projection"}
    restored, restored_processor, _ = load_checkpoint(tmp_path / "last.pt", "cpu")
    with torch.no_grad():
        inputs = batcher([dataset[0], dataset[-1]])["inputs"]
        torch.testing.assert_close(restored(inputs)["loss"], model(inputs)["loss"], atol=0, rtol=0)
    runner = StreamingTextPredictor(restored, restored_processor, origin, generation={"stage": 2, "progress": 2})
    online_dataset = M3Dataset([directory], load_history=False)
    for i in range(len(dataset)):
        item, online = dataset[i], online_dataset[i]
        expected = predict_tasks(restored, batcher, item, ("stage", "progress"), {"stage": 2, "progress": 2})
        with patch.object(runner.stream, "step", wraps=runner.stream.step) as step:
            actual = runner(online["images"], online["frame_index"], online["episode_id"], online["task_prompt"],
                            tasks=("stage", "progress"))
        assert step.call_count == 1
        assert actual["history_length"] == (0 if item["history_tokens"] is None else len(item["history_tokens"]))
        assert {k: actual[k] for k in expected} == expected
    item = dataset[0]
    reset = runner(item["images"], 0, "new-episode", item["task_prompt"])
    assert reset["history_length"] == 0 and "stage" not in reset
    reset = runner(item["images"], 0, "new-episode", "new task")
    assert reset["history_length"] == 0
    # 评估CE与生成指标使用同一历史；online模式不读取任何快照文件。
    cached, cached_records = evaluate(restored, restored_processor, dataset, generation={"stage": 2, "progress": 2})
    for path in (directory / "history").glob("*.pt"):
        path.unlink()
    online, online_records = evaluate(restored, restored_processor,
                                      ForestCoTDataset([directory], load_history=False), online=True,
                                      generation={"stage": 2, "progress": 2})
    assert cached_records == online_records
    assert cached["teacher_forced"] == online["teacher_forced"]
    assert cached["num_samples"] == online["num_samples"] == len(dataset)
