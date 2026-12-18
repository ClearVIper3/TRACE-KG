#!/usr/bin/env bash
# 一键重跑 TRACE-KG 全部实验、图表、汇总与单元测试
set -euo pipefail
cd "$(dirname "$0")/.."
python3 experiments/run_main.py
python3 experiments/run_guard.py
python3 experiments/run_fewshot.py
python3 experiments/run_rag.py
python3 experiments/run_factcheck.py
python3 experiments/run_ablation.py
python3 experiments/run_cases.py
python3 experiments/make_figures.py
python3 experiments/build_summary.py
python3 -m unittest discover -s tests -v
echo "[done] 全部实验、图表与测试已完成。"
