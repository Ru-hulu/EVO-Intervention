<div align="center">

# POMDP-Bench: Evaluating Progress Estimation in Partially Observable Robot Tasks

[![Project Page](https://img.shields.io/badge/Project%20Page-POMDP--Bench-2d5856?style=for-the-badge)](https://ru-hulu.github.io/EVO-Intervention/)
[![Dataset](https://img.shields.io/badge/Dataset-Hugging%20Face-f59e0b?style=for-the-badge)](https://huggingface.co/datasets/MINT-SJTU/ProPriMem/tree/main)
[![Paper](https://img.shields.io/badge/Paper-Coming%20Soon-6e7d7b?style=for-the-badge)](https://ru-hulu.github.io/EVO-Intervention/)

**[Project Page](https://ru-hulu.github.io/EVO-Intervention/)** &nbsp;·&nbsp; **[Hugging Face Dataset](https://huggingface.co/datasets/MINT-SJTU/ProPriMem/tree/main)**

<br/>

<a href="https://ru-hulu.github.io/EVO-Intervention/">
  <img src="https://ru-hulu.github.io/EVO-Intervention/assets/figures/Bench_Overview_web.png" alt="POMDP-Bench Overview" width="96%"/>
</a>

</div>

## Overview

Most progress reward models (PRMs) are evaluated on Markovian tasks where a single frame reveals task progress. **POMDP-Bench** introduces **2,209 trajectories across 53 history-dependent tasks** (2.11M timesteps with fine-grained stage-conditioned progress labels) and evaluates **7 PRMs across 9 metrics**.

Visit the **[Project Page](https://ru-hulu.github.io/EVO-Intervention/)** for synchronized video-curve teasers, interactive task explorers, the full 53-task inventory, interactive leaderboards, and diagnostic findings.

## Four Benchmark Suites

| Suite | Tasks | Trajectories | Focus |
|---|---:|---:|---|
| **Count** | 15 | 732 | Counting repeated actions with visually resetting frames |
| **State** | 11 | 449 | Inferring hidden states when objects return to similar poses |
| **Order** | 16 | 657 | Tracking predefined subtask execution sequences |
| **Deviation** | 11 | 371 | Detecting stalls, redundant actions, failures, and recovery |
| **Total** | **53** | **2,209** | **Sim (LIBERO) + Real-World Manipulation** |

## Repository Structure

- `evo_intervention/` — Core codebase for progress modeling and intervention workflows
- `mem_lite/` — Lightweight memory modules and visual-token experiments
- `procvlm_training/`, `robobrain_training/`, `robometer_training/`, `qwen_training/` — Training and evaluation pipelines for baseline and memory-augmented PRMs
- `experiments/` — Experiment runners, configurations, and evaluation scripts
- `scripts/` — Data processing and utility scripts
- `gh-pages` branch — Static source for the [POMDP-Bench Project Page](https://ru-hulu.github.io/EVO-Intervention/)
