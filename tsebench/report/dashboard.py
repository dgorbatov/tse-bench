"""Dead-simple live dashboard for the leaderboard.

Serves an auto-refreshing HTML page rendered from results/leaderboard.json plus
each model's run_record.json. Stdlib only (no Flask) so it runs anywhere the
scoring image runs. Bind 0.0.0.0:<port> and expose the port on the pod; RunPod
proxies it at https://<podId>-<port>.proxy.runpod.net.

    python -m tsebench.report.dashboard --results results --outputs outputs --port 8080
"""
from __future__ import annotations

import argparse
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

_PAGE = """<!doctype html><html><head><meta charset="utf-8">
<meta http-equiv="refresh" content="10">
<title>TSE-Bench</title>
<style>
 body{{font-family:-apple-system,system-ui,sans-serif;margin:2rem;background:#0d1117;color:#e6edf3}}
 h1{{margin:0 0 .25rem}} .sub{{color:#8b949e;margin-bottom:1.5rem}}
 table{{border-collapse:collapse;width:100%;max-width:960px}}
 th,td{{padding:.55rem .8rem;text-align:right;border-bottom:1px solid #30363d}}
 th:first-child,td:first-child{{text-align:left}}
 thead th{{color:#8b949e;font-weight:600;border-bottom:2px solid #30363d}}
 tr:first-child td{{font-weight:700}} .best{{color:#3fb950}}
 code{{color:#8b949e}} .foot{{margin-top:1.5rem;color:#8b949e;font-size:.85rem}}
</style></head><body>
<h1>TSE-Bench &mdash; Target Speaker Extraction</h1>
<div class="sub">{subtitle}</div>
{table}
<div class="foot">Auto-refreshes every 10s. {status}</div>
</body></html>"""

_COLS = [("model", "Model"), ("n_scored", "N"), ("si_sdri", "SI-SDRi ▲"),
         ("si_sdr", "SI-SDR"), ("sdri", "SDRi"), ("pesq", "PESQ"),
         ("estoi", "ESTOI"), ("spk_cos", "Spk-cos")]


def _render(results_dir: Path, outputs_dir: Path) -> str:
    lb = results_dir / "leaderboard.json"
    if not lb.is_file():
        return _PAGE.format(subtitle="waiting for first results…", table="",
                            status="No leaderboard.json yet.")
    board = json.loads(lb.read_text())
    head = "".join(f"<th>{label}</th>" for _, label in _COLS)
    rows = ""
    for i, r in enumerate(board):
        cells = ""
        for key, _ in _COLS:
            v = r.get(key)
            v = "—" if v is None else (v if isinstance(v, str) else f"{v:g}")
            cls = ' class="best"' if key == "si_sdri" and i == 0 else ""
            cells += f"<td{cls}>{v}</td>"
        rows += f"<tr>{cells}</tr>"
    table = f"<table><thead><tr>{head}</tr></thead><tbody>{rows}</tbody></table>"

    notes = []
    for d in sorted(outputs_dir.glob("*")):
        rr = d / "run_record.json"
        if rr.is_file():
            rec = json.loads(rr.read_text())
            notes.append(f"{rec.get('model')}: {rec.get('n_utterances')} utt, "
                         f"{rec.get('wall_seconds')}s on {rec.get('device')}")
    status = " · ".join(notes) if notes else ""
    return _PAGE.format(subtitle="Libri2Mix-style mini test set · ranked by SI-SDRi (dB)",
                        table=table, status=status)


def _render_logs(logs_dir: Path) -> str:
    """Plain-text tail of every bootstrap log — debuggable over the HTTP proxy
    without SSH."""
    if not logs_dir.is_dir():
        return "no logs/ dir yet"
    out = []
    for lg in sorted(logs_dir.glob("*.log")):
        try:
            tail = lg.read_text(errors="replace").splitlines()[-120:]
        except Exception as e:
            tail = [f"<unreadable: {e}>"]
        out.append(f"===== {lg.name} (last {len(tail)} lines) =====")
        out.extend(tail)
        out.append("")
    return "\n".join(out) or "logs empty"


class Handler(BaseHTTPRequestHandler):
    results_dir = Path("results")
    outputs_dir = Path("outputs")
    logs_dir = Path("logs")

    def do_GET(self):  # noqa: N802
        route = self.path.rstrip("/")
        if route == "/health":
            self._send("ok", "text/plain")
        elif route == "/logs":
            self._send(_render_logs(self.logs_dir), "text/plain")
        elif route in ("", "/"):
            self._send(_render(self.results_dir, self.outputs_dir), "text/html")
        else:
            self.send_error(404)

    def _send(self, text: str, ctype: str) -> None:
        body = text.encode()
        self.send_response(200)
        self.send_header("Content-Type", f"{ctype}; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *a):  # silence
        pass


def main() -> None:
    ap = argparse.ArgumentParser(description="Serve the live leaderboard.")
    ap.add_argument("--results", type=Path, default=Path("results"))
    ap.add_argument("--outputs", type=Path, default=Path("outputs"))
    ap.add_argument("--logs", type=Path, default=Path("logs"))
    ap.add_argument("--port", type=int, default=8080)
    args = ap.parse_args()
    Handler.results_dir = args.results
    Handler.outputs_dir = args.outputs
    Handler.logs_dir = args.logs
    srv = ThreadingHTTPServer(("0.0.0.0", args.port), Handler)
    print(f"[dashboard] serving on 0.0.0.0:{args.port} (results={args.results})", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
