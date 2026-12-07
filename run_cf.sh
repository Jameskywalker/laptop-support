#!/usr/bin/env bash
# FibreSeek 3 连续碳纤维（X-CCF）笔记本支架全流程一键复现脚本
# 用法: STAND_VARIANT=desk40 ./run_cf.sh
set -euo pipefail
cd "$(dirname "$0")"
PY=.venv/bin/python
export STAND_VARIANT=${STAND_VARIANT:-desk40}

echo "=== 1. 连续纤维抽线与光栅化自检 ==="
$PY -u cf_fiber.py --selftest

echo "=== 2. 3D 正交各向异性 GPU 有限元与屈曲自检 ==="
$PY -u cf_fea.py --selftest

echo "=== 3. 二维各向异性连续纤维拓扑优化（支撑 / 面板 / 后横梁）==="
$PY -u cf_topopt.py --all

echo "=== 4. 连续纤维参数化 CAD + 装配体 + Aura Mask + 全套 3D FEA 复核 ==="
$PY -u cf_cad.py --verify

echo "=== 5. 生成交互式 3D 预览网页 web/cf_preview.html ==="
$PY -u cf_web.py
