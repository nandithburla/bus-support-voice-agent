"""Phone every scenario in evals/calls.yaml and check what the agent really did."""

import asyncio
import json
import time
from pathlib import Path
from statistics import median, quantiles

import yaml

from .caller import CallResult, TestCaller, _post
from .config import Settings
from .db import Database

SCENARIOS = Path("evals/calls.yaml")
OUTPUT = Path("recordings")


def _payouts(db: Database, call_id: str) -> str:
    with db._connect() as conn:
        rows = conn.execute(
            "SELECT kind, amount FROM payouts WHERE call_id = %s", [call_id]
        ).fetchall()
    return ", ".join(f"{row['kind']} {row['amount'] // 100}" for row in rows) or "none"


def judge(scenario: dict, payout: str, handoff: bool, transcript: list) -> list[str]:
    problems = []
    said = " ".join(text for who, text in transcript if who == "agent").lower()
    problems += [f"never said '{x}'" for x in scenario.get("says", []) if x.lower() not in said]
    if "tool" in said:
        problems.append("used internal wording")
    if payout != scenario["payout"]:
        problems.append(f"paid {payout}, expected {scenario['payout']}")
    if "handoff" in scenario and handoff != scenario["handoff"]:
        problems.append("was handed over" if handoff else "was not handed over")
    return problems


def _finished(db: Database, call_id: str) -> None:
    """The server saves the call just after the line closes."""
    for _ in range(50):
        with db._connect() as conn:
            row = conn.execute("SELECT ended_at FROM calls WHERE id = %s", [call_id]).fetchone()
        if row and row["ended_at"]:
            return
        time.sleep(0.1)


def run_all(url: str, only: list[str], settings: Settings, speak) -> int:
    db = Database(settings.database_url)
    scenarios = yaml.safe_load(SCENARIOS.read_text("utf-8"))
    results, waits, failed = [], [], 0
    for scenario in scenarios:
        if only and scenario["name"] not in only:
            continue
        _post(f"{url}/demo/reset", {})
        caller = TestCaller(url, scenario["phone"], scenario["lines"], speak)
        problems: list[str] = []
        try:
            result: CallResult = asyncio.run(
                asyncio.wait_for(caller.call(OUTPUT / f"{scenario['name']}.wav"), 180)
            )
        except TimeoutError:
            result, problems = caller.result, ["the call never ended"]
        _finished(db, result.call_id)
        payout = _payouts(db, result.call_id)
        handoff = db.handoff(result.call_id) is not None
        problems += judge(scenario, payout, handoff, result.transcript)
        failed += bool(problems)
        waits += result.waits
        verdict = "FAIL" if problems else "PASS"
        print(f"{verdict}  {scenario['name']:<24}{'; '.join(problems)}", flush=True)
        results.append(
            {
                "name": scenario["name"],
                "about": scenario["about"],
                "passed": not problems,
                "problems": problems,
                "paid": payout,
                "handed_over": handoff,
                "waits": [round(wait, 2) for wait in result.waits],
                "transcript": [f"{who}: {text}" for who, text in result.transcript],
            }
        )
    summary = {
        "model": settings.llm_model,
        "passed": len(results) - failed,
        "calls": len(results),
        "answers": len(waits),
        "median_wait_seconds": round(median(waits), 2) if waits else None,
        "p95_wait_seconds": round(quantiles(waits, n=20)[-1], 2) if len(waits) > 1 else None,
    }
    OUTPUT.mkdir(exist_ok=True)
    report = json.dumps({"summary": summary, "calls": results}, indent=2, ensure_ascii=False)
    (OUTPUT / "report.json").write_text(report + "\n", "utf-8")
    print(json.dumps(summary, indent=2))
    return 1 if failed else 0
