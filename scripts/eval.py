#!/usr/bin/env python
"""Offline evaluation of the state-analysis Agent.

Uses the seeded SQLite data as pseudo ground truth (``student_state`` rows whose
``model_name == 'seed'``): samples windows per state, asks the Agent to analyse
each one, and reports JSON validity, evidence-ref correctness, agreement and
fallback rate.

    python scripts/seed_demo.py --days 4 --reset
    python scripts/eval.py --samples 12
"""

from __future__ import annotations

import argparse
import json
import random
import os
import sqlite3
import tempfile
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from learning_agent.config import load_config  # noqa: E402
from learning_agent.graph.build import LearningAgent  # noqa: E402
from learning_agent.memory.dao import LearningDAO  # noqa: E402


def sample_windows(dao: LearningDAO, student: str, per_state: int, seed: int) -> list[dict]:
    rows = [
        row
        for row in dao.fetch_student_states(student)
        if row.get("model_name") == "seed" and row.get("window_start")
    ]
    grouped: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        grouped[row["learning_state"]].append(row)

    rng = random.Random(seed)
    picked: list[dict] = []
    for state, items in sorted(grouped.items()):
        rng.shuffle(items)
        picked.extend(items[:per_state])
    return picked


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--samples", type=int, default=3, help="每个状态抽取的窗口数")
    parser.add_argument("--student", default=None)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--out", default="data/demo/eval_report.json")
    args = parser.parse_args()

    os.environ["LEARNING_AGENT_DEMO"] = "1"
    config = load_config()
    student = args.student or config.app.student_id
    source_db = config.resolve_path(config.memory.sqlite_path)
    source = LearningDAO(source_db)
    samples = sample_windows(source, student, args.samples, args.seed)
    workspace = tempfile.TemporaryDirectory()
    work_db = Path(workspace.name) / "evidence.db"
    dao = LearningDAO(work_db)
    # Never copy labels, generated states, reports or events into the evaluation graph.
    with sqlite3.connect(work_db) as conn:
        conn.execute("ATTACH DATABASE ? AS demo", (str(source_db),))
        conn.execute("INSERT INTO visual_evidence SELECT * FROM demo.visual_evidence WHERE student_id=?", (student,))
    config.memory.sqlite_path = str(work_db)
    agent = LearningAgent(config, dao=dao, enable_semantic=False, student_id=student)
    if not samples:
        print("没有可用的标注窗口，先运行 scripts/seed_demo.py")
        return 1

    results = []
    latencies = []
    for index, row in enumerate(samples, 1):
        started = time.time()
        output = agent.analyze(
            window_start=row["window_start"],
            window_end=row["window_end"],
            trigger_type="eval", student_id=student, persist=False,
        )
        latency = time.time() - started
        latencies.append(latency)

        analysis = output.get("analysis") or {}
        predicted = analysis.get("learning_state")
        expected = row["learning_state"]
        status = output.get("validation_status")
        try:
            first_json = isinstance(json.loads(output.get("first_raw", "")), dict)
        except (TypeError, ValueError):
            first_json = False
        refs = analysis.get("evidence_refs") or []

        results.append(
            {
                "index": index,
                "window_start": row["window_start"],
                "expected": expected,
                "predicted": predicted,
                "match": predicted == expected,
                "validation_status": status,
                "first_json_object": first_json if status != "deterministic" else None,
                "final_exact_refs": bool(refs) and all(ref in output.get("allowed_refs", []) for ref in refs)
                if status != "deterministic" else None,
                "fallback": status == "fallback",
                "confidence": analysis.get("learning_state_confidence"),
                "latency_s": round(latency, 2),
            }
        )
        print(
            f"[{index:02d}/{len(samples)}] {row['window_start']} "
            f"expected={expected:<10} predicted={str(predicted):<10} "
            f"status={status:<12} {latency:5.1f}s"
        )

    total = len(results)
    workspace.cleanup()
    model = [item for item in results if item["validation_status"] != "deterministic"]

    def rate(key):
        return round(sum(row[key] for row in model) / len(model), 4) if model else None

    summary = {
        "samples": total,
        "model_samples": len(model),
        "rule_samples": total - len(model),
        "model_first_json_object_rate": rate("first_json_object"),
        "model_final_exact_ref_rate": rate("final_exact_refs"),
        "model_agreement": rate("match"),
        "model_fallback_rate": rate("fallback"),
        "rag_enabled": False,
        "agreement": round(sum(r["match"] for r in results) / total, 3),
        "fallback_rate": round(sum(r["fallback"] for r in results) / total, 3),
        "mean_latency_s": round(statistics.mean(latencies), 2),
        "per_state": {
            state: {
                "count": len(items),
                "agreement": round(sum(i["match"] for i in items) / len(items), 3),
            }
            for state, items in _group(results).items()
        },
    }

    out_path = Path(args.out)
    if not out_path.is_absolute():
        out_path = config.resolve_path(str(out_path))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps({"summary": summary, "results": results}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print("\n=== 汇总 ===")
    for key, value in summary.items():
        if key != "per_state":
            print(f"{key:22s} {value}")
    print("per_state:")
    for state, item in summary["per_state"].items():
        print(f"  {state:<10} n={item['count']:<3} agreement={item['agreement']}")
    print(f"\n报告已写入 {out_path}")
    return 0


def _group(results: list[dict]) -> dict[str, list[dict]]:
    grouped: dict[str, list[dict]] = defaultdict(list)
    for item in results:
        grouped[item["expected"]].append(item)
    return grouped


if __name__ == "__main__":
    raise SystemExit(main())
