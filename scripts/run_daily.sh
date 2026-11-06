#!/bin/bash
# Daily PEAD pipeline wrapper for cron / launchd.
# Runs after the US close. Safe to run multiple times (idempotent, lock-protected).
cd "$(dirname "$0")/.." || exit 1
mkdir -p logs
./.venv/bin/python run.py daily >> logs/daily_pipeline.log 2>&1
