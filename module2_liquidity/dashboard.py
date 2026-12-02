"""Loopback-only project dashboard with allowlisted offline checks."""
from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
from collections import Counter
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parent
UI_FILE = ROOT / "dashboard" / "index.html"
V3 = ROOT / "data" / "processed" / "v3"
EVAL_FILE = ROOT / "outputs" / "v3" / "eval_2026.json"

CHECKS = {
    "panel": ("Panel invariants", "test_build_panel_v3.py"),
    "evaluation": ("Evaluation helpers", "test_eval_2026.py"),
    "analyst": ("Fact-grounded analyst", "test_t8_fact_grounded_analyst.py"),
}


def _read_json(path: Path):
    if not path.is_file():
        raise FileNotFoundError(f"Required artifact not found: {path.relative_to(ROOT)}")
    return json.loads(path.read_text(encoding="utf-8"))


def _read_csv(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        raise FileNotFoundError(f"Required artifact not found: {path.relative_to(ROOT)}")
    with path.open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def validate_artifacts() -> dict:
    checks = []

    def check(name: str, ok: bool, detail: str) -> None:
        checks.append({"name": name, "ok": bool(ok), "detail": detail})

    required = [
        V3 / "date_status.csv",
        V3 / "master_stocks.csv",
        V3 / "unmatched_rows.csv",
        V3 / "daily_panel.csv",
        V3 / "data_quality.json",
        EVAL_FILE,
        ROOT / "SECURITY_REPORT.md",
        ROOT / "repair_rows.py",
        ROOT / "config_gates.py",
        ROOT / "eval_2026.py",
    ]
    absent = [str(path.relative_to(ROOT)) for path in required if not path.is_file()]
    check("Required artifacts", not absent, ", ".join(absent) if absent else "All present")
    if absent:
        return {"ok": False, "checks": checks, "warnings": []}

    master = _read_csv(V3 / "master_stocks.csv")
    panel = _read_csv(V3 / "daily_panel.csv")
    quality = _read_json(V3 / "data_quality.json")
    evaluation = _read_json(EVAL_FILE)
    master_tickers = {row["mnemo"].strip().upper() for row in master}
    panel_tickers = {row["ticker"].strip().upper() for row in panel}
    panel_dates = {row["date"] for row in panel}
    check(
        "Closed-set master",
        len(master) == 75 and len(master_tickers) == 75,
        f"{len(master_tickers)} unique equities",
    )
    check(
        "Panel universe",
        panel_tickers.issubset(master_tickers),
        f"{len(panel_tickers)} tickers; subset of master",
    )
    expected_dates = int(quality["gate_pass_after_repair"]["dates"])
    check(
        "Gate-filtered panel",
        len(panel_dates) == expected_dates,
        f"{len(panel_dates)} panel dates / {expected_dates} gate-passing dates",
    )
    train_gap = int(evaluation["protocol"]["train_to_calib_embargo_sessions"])
    calib_gap = int(evaluation["protocol"]["calib_to_test_embargo_sessions"])
    min_gap = int(evaluation["protocol"]["embargo_minimum_sessions"])
    check(
        "Evaluation embargo",
        train_gap >= min_gap and calib_gap >= min_gap,
        f"train/calib={train_gap}, calib/test={calib_gap}, minimum={min_gap}",
    )
    analyst_source = (ROOT / "llm_analyst.py").read_text(encoding="utf-8")
    check(
        "No analyst tool loop",
        "run_tool_loop" not in analyst_source,
        "Direct Python facts; no run_tool_loop reference",
    )
    warnings = [
        "Golden OCR acceptance remains blocked; do not rerun its exhausted test.",
        "The 2026 fused evaluation is unavailable with the current gate-passing sample.",
        "T7 and T9 are not implemented in this workspace revision.",
    ]
    return {
        "ok": all(item["ok"] for item in checks),
        "checks": checks,
        "warnings": warnings,
        "counts": {
            "master_equities": len(master_tickers),
            "panel_rows": len(panel),
            "panel_dates": len(panel_dates),
            "full_sessions": int(quality["n_full_sessions"]),
            "gate_pass_dates": expected_dates,
        },
    }


def dashboard_payload() -> dict:
    statuses = _read_csv(V3 / "date_status.csv")
    master = _read_csv(V3 / "master_stocks.csv")
    unmatched = _read_csv(V3 / "unmatched_rows.csv")
    quality = _read_json(V3 / "data_quality.json")
    evaluation = _read_json(EVAL_FILE)
    blocker_path = ROOT / "BLOCKERS.md"
    blockers = [
        line.strip().lstrip("- ").strip()
        for line in blocker_path.read_text(encoding="utf-8").splitlines()
        if line.strip().startswith("- **")
    ] if blocker_path.is_file() else []
    security_path = ROOT / "SECURITY_REPORT.md"
    security_text = security_path.read_text(encoding="utf-8") if security_path.is_file() else ""
    reason_counts = Counter(
        code
        for row in quality.get("remaining_failing_dates", [])
        for code in row.get("reason_codes", [])
    )
    unmatched_counts = Counter(row.get("reason", "unknown") for row in unmatched)
    return {
        "statuses": dict(Counter(row["status"] for row in statuses)),
        "dates": statuses,
        "master": master,
        "quality": quality,
        "gate_reason_counts": dict(reason_counts),
        "unmatched_reason_counts": dict(unmatched_counts),
        "evaluation": evaluation,
        "blockers": blockers,
        "security": {
            "working_tree_scan": "clean" if "No hardcoded secret values exist" in security_text else "review report",
            "historical_match_documented": "historical hardcoded OpenRouter key" in security_text,
            "secret_values_exposed": False,
        },
        "work": [
            {"id": "T0", "name": "Security scan", "status": "complete"},
            {"id": "T1", "name": "Date classification", "status": "complete"},
            {"id": "T2", "name": "75-equity master", "status": "complete"},
            {"id": "T3", "name": "Closed-set identity repair", "status": "complete"},
            {"id": "T4", "name": "OCR numeric repair", "status": "blocked"},
            {"id": "T5", "name": "Quality-gated panel", "status": "complete"},
            {"id": "T6", "name": "Leakage-aware evaluation", "status": "limited"},
            {"id": "T7", "name": "Deterministic Layer 2", "status": "not_started"},
            {"id": "T8", "name": "No-agent analyst", "status": "complete"},
            {"id": "T9", "name": "Generated report", "status": "not_started"},
        ],
    }


def run_offline_check(name: str) -> dict:
    if name == "artifacts":
        return validate_artifacts()
    if name not in CHECKS:
        raise ValueError("Unknown check; allowed: artifacts, panel, evaluation, analyst")
    label, pattern = CHECKS[name]
    command = [
        sys.executable,
        "-m",
        "unittest",
        "discover",
        "-s",
        "tests",
        "-p",
        pattern,
    ]
    result = subprocess.run(
        command,
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    return {
        "name": label,
        "ok": result.returncode == 0,
        "returncode": result.returncode,
        "output": (result.stdout + result.stderr)[-12000:],
    }


class DashboardHandler(BaseHTTPRequestHandler):
    server_version = "ResearchDashboard/1.0"

    def _send(self, status: int, body: bytes, content_type: str) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _send_json(self, status: int, value: dict) -> None:
        body = json.dumps(value, ensure_ascii=False).encode("utf-8")
        self._send(status, body, "application/json; charset=utf-8")

    def _loopback_only(self) -> bool:
        if self.client_address[0] not in {"127.0.0.1", "::1"}:
            self._send_json(403, {"error": "Loopback access only"})
            return False
        return True

    def do_GET(self) -> None:
        if not self._loopback_only():
            return
        route = urlparse(self.path).path
        try:
            if route in {"/", "/index.html"}:
                self._send(200, UI_FILE.read_bytes(), "text/html; charset=utf-8")
            elif route == "/api/dashboard":
                self._send_json(200, dashboard_payload())
            elif route == "/api/checks":
                self._send_json(
                    200,
                    {
                        "checks": [
                            {"id": "artifacts", "name": "Artifact integrity"},
                            *[
                                {"id": key, "name": value[0]}
                                for key, value in CHECKS.items()
                            ],
                        ],
                        "golden_test": "blocked; intentionally excluded",
                    },
                )
            else:
                self._send_json(404, {"error": "Not found"})
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            self._send_json(500, {"error": str(exc)})

    def do_POST(self) -> None:
        if not self._loopback_only():
            return
        if urlparse(self.path).path != "/api/run-check":
            self._send_json(404, {"error": "Not found"})
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if length < 1 or length > 1024:
                raise ValueError("Request body must be between 1 and 1024 bytes")
            payload = json.loads(self.rfile.read(length))
            result = run_offline_check(str(payload.get("check", "")))
            self._send_json(200 if result.get("ok") else 422, result)
        except (ValueError, json.JSONDecodeError) as exc:
            self._send_json(400, {"error": str(exc)})
        except subprocess.TimeoutExpired:
            self._send_json(504, {"error": "Offline test timed out"})
        except OSError as exc:
            self._send_json(500, {"error": str(exc)})

    def log_message(self, fmt: str, *args) -> None:
        print("[dashboard] " + fmt % args)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the offline BVMT project dashboard")
    parser.add_argument("--host", default="127.0.0.1", choices=["127.0.0.1"])
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--check", action="store_true", help="Validate local artifacts without starting a server")
    args = parser.parse_args()
    if args.check:
        result = validate_artifacts()
        print(json.dumps(result, indent=2, ensure_ascii=False))
        raise SystemExit(0 if result["ok"] else 1)
    if not UI_FILE.is_file():
        raise FileNotFoundError(f"Dashboard UI not found: {UI_FILE}")
    server = ThreadingHTTPServer((args.host, args.port), DashboardHandler)
    print(f"Offline dashboard ready at http://{args.host}:{args.port}/ (Ctrl+C to stop)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping dashboard")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
