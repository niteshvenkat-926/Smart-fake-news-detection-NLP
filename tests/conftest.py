"""Pytest configuration and automated test report generator for reports/test_report.txt."""

from __future__ import annotations

from datetime import datetime, timezone

from config import TEST_REPORT_PATH


def pytest_terminal_summary(terminalreporter, exitstatus, config) -> None:
    """Write a structured test execution summary to reports/test_report.txt."""
    passed = terminalreporter.stats.get("passed", [])
    failed = terminalreporter.stats.get("failed", [])
    errors = terminalreporter.stats.get("error", [])
    skipped = terminalreporter.stats.get("skipped", [])

    total = len(passed) + len(failed) + len(errors) + len(skipped)
    timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")

    lines = [
        "=" * 72,
        "SMART FAKE NEWS DETECTION — AUTOMATED TEST EXECUTION REPORT",
        "=" * 72,
        f"Generated At      : {timestamp}",
        f"Exit Status       : {exitstatus} ({'SUCCESS' if exitstatus == 0 else 'FAILURE'})",
        f"Total Tests Run   : {total}",
        f"Total Passed      : {len(passed)}",
        f"Total Failed      : {len(failed) + len(errors)}",
        f"Total Skipped     : {len(skipped)}",
        "-" * 72,
        "",
        "PASSED TEST CASES:",
    ]

    if passed:
        for rep in passed:
            lines.append(f"  [PASS] {rep.nodeid} ({rep.duration:.3f}s)")
    else:
        lines.append("  None")

    lines.extend(["", "FAILED / ERROR TEST DETAILS:"])
    all_failures = list(failed) + list(errors)
    if all_failures:
        for rep in all_failures:
            lines.append(f"  [FAIL] {rep.nodeid}")
            lines.append(str(rep.longreprtext))
            lines.append("-" * 40)
    else:
        lines.append("  None — all executed tests passed.")

    if skipped:
        lines.extend(["", "SKIPPED TEST CASES:"])
        for rep in skipped:
            lines.append(f"  [SKIP] {rep.nodeid}")

    lines.append("=" * 72)

    TEST_REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    TEST_REPORT_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")
