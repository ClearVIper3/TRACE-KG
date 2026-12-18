#!/usr/bin/env bash
# 启动 TRACE-KG Web 系统
set -euo pipefail
cd "$(dirname "$0")/.."
python3 -m uvicorn server.app:app --host 127.0.0.1 --port 8000
