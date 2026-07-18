"""Dead-simple live dashboard for the leaderboard + audio clips.

Serves an auto-refreshing HTML page rendered from results/leaderboard.json plus
each model's run_record.json, AND a "Listen" section with <audio> players for a
few example utterances (mixture / enrollment / target / each model's estimate).
Audio is streamed through /audio, transcoded to WAV on the fly (so flac
enrollments play in every browser). Stdlib only (soundfile imported lazily, only
for transcoding).

    python -m tsebench.report.dashboard --results results --outputs outputs \
        --logs logs --manifest data/manifests/mini.jsonl --port 8080

RunPod proxies the port at https://<podId>-<port>.proxy.runpod.net.
"""
from __future__ import annotations

import argparse
import json
import os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, quote, unquote, urlparse

from tsebench.data.manifest import read_manifest

_PAGE = """<!doctype html><html><head><meta charset="utf-8">
<meta http-equiv="refresh" content="15">
<title>TSE-Bench</title>
<style>
 body{{font-family:-apple-system,system-ui,sans-serif;margin:2rem;background:#0d1117;color:#e6edf3}}
 h1{{margin:0 0 .25rem}} h2{{margin:2rem 0 .5rem;font-size:1.1rem}}
 .sub{{color:#8b949e;margin-bottom:1.5rem}}
 table{{border-collapse:collapse;width:100%;max-width:1100px}}
 th,td{{padding:.5rem .7rem;text-align:right;border-bottom:1px solid #30363d;vertical-align:middle}}
 th:first-child,td:first-child{{text-align:left}}
 thead th{{color:#8b949e;font-weight:600;border-bottom:2px solid #30363d}}
 .lb tr:first-child td{{font-weight:700}} .best{{color:#3fb950}}
 audio{{width:150px;height:32px}} .muted{{color:#6e7681}}
 code{{color:#8b949e}} .foot{{margin-top:1.5rem;color:#8b949e;font-size:.85rem}}
</style></head><body>
<h1>TSE-Bench &mdash; Target Speaker Extraction</h1>
<div class="sub">{subtitle}</div>
<h2>Leaderboard</h2>
{table}
<h2>Listen</h2>
<div class="sub" style="margin:.2rem 0 1rem">Mixture &rarr; (enrollment cue) &rarr; each model's extraction, vs the clean target.</div>
{clips}
<div class="foot">Auto-refreshes every 15s. {status}</div>
</body></html>"""

_COLS = [("model", "Model"), ("n_scored", "N"), ("si_sdri", "SI-SDRi ▲"),
         ("si_sdr", "SI-SDR"), ("sdri", "SDRi"), ("pesq", "PESQ"),
         ("estoi", "ESTOI"), ("spk_cos", "Spk-cos")]


def _model_dirs(outputs_dir: Path) -> list[Path]:
    return [d for d in sorted(outputs_dir.glob("*")) if (d / "wav").is_dir()]


def _render_table(results_dir: Path) -> str:
    lb = results_dir / "leaderboard.json"
    if not lb.is_file():
        return '<div class="muted">waiting for first results…</div>'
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
    return f'<table class="lb"><thead><tr>{head}</tr></thead><tbody>{rows}</tbody></table>'


def _audio(path: str | None) -> str:
    if not path or not os.path.isfile(path):
        return '<span class="muted">—</span>'
    return (f'<audio controls preload="none">'
            f'<source src="/audio?p={quote(path)}" type="audio/wav"></audio>')


def _render_clips(outputs_dir: Path, manifest_path: Path | None, n: int) -> str:
    if not manifest_path or not manifest_path.is_file():
        return '<div class="muted">no manifest configured; clips unavailable.</div>'
    models = [d.name for d in _model_dirs(outputs_dir)]
    entries = []
    for e in read_manifest(manifest_path):
        entries.append(e)
        if len(entries) >= n:
            break
    if not entries:
        return '<div class="muted">test set not built yet…</div>'

    head = "".join(f"<th>{h}</th>" for h in
                   ["Utt", "Mixture", "Enrollment", "Target"] + models)
    rows = ""
    for e in entries:
        cells = (f"<td><code>{e.utt_id}</code></td>"
                 f"<td>{_audio(e.mixture)}</td>"
                 f"<td>{_audio(e.enrollment)}</td>"
                 f"<td>{_audio(e.target)}</td>")
        for m in models:
            cells += f"<td>{_audio(str(outputs_dir / m / 'wav' / (e.utt_id + '.wav')))}</td>"
        rows += f"<tr>{cells}</tr>"
    note = "" if models else '<div class="muted" style="margin-top:.5rem">(model columns appear as each finishes)</div>'
    return f"<table><thead><tr>{head}</tr></thead><tbody>{rows}</tbody></table>{note}"


def _render(results_dir: Path, outputs_dir: Path, manifest_path: Path | None, n_clips: int) -> str:
    notes = []
    for d in _model_dirs(outputs_dir):
        rr = d / "run_record.json"
        if rr.is_file():
            rec = json.loads(rr.read_text())
            notes.append(f"{rec.get('model')}: {rec.get('n_utterances')} utt, "
                         f"{rec.get('wall_seconds')}s on {rec.get('device')}")
    return _PAGE.format(
        subtitle="Libri2Mix-style mini test set · ranked by SI-SDRi (dB)",
        table=_render_table(results_dir),
        clips=_render_clips(outputs_dir, manifest_path, n_clips),
        status=" · ".join(notes))


def _render_logs(logs_dir: Path) -> str:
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


def _audio_allowed(path: str, manifest_path: Path | None, outputs_dir: Path) -> bool:
    """Only serve files that are a model estimate or referenced by the manifest."""
    p = os.path.abspath(path)
    if not os.path.isfile(p):
        return False
    out_abs = os.path.abspath(str(outputs_dir))
    try:
        if os.path.commonpath([p, out_abs]) == out_abs:
            return True
    except ValueError:
        pass
    if manifest_path and manifest_path.is_file():
        for i, e in enumerate(read_manifest(manifest_path)):
            if p in (os.path.abspath(e.mixture), os.path.abspath(e.enrollment),
                     os.path.abspath(e.target)):
                return True
            if i > 2000:
                break
    return False


def _wav_bytes(path: str) -> bytes:
    """Transcode any soundfile-readable audio to 16-bit WAV bytes."""
    import io

    import soundfile as sf

    data, sr = sf.read(path, dtype="float32")
    buf = io.BytesIO()
    sf.write(buf, data, sr, format="WAV", subtype="PCM_16")
    return buf.getvalue()


class Handler(BaseHTTPRequestHandler):
    results_dir = Path("results")
    outputs_dir = Path("outputs")
    logs_dir = Path("logs")
    manifest_path: Path | None = None
    n_clips = 6

    def do_GET(self):  # noqa: N802
        parsed = urlparse(self.path)
        route = parsed.path.rstrip("/")
        if route == "/health":
            self._send("ok", "text/plain")
        elif route == "/logs":
            self._send(_render_logs(self.logs_dir), "text/plain")
        elif route == "/audio":
            self._serve_audio(parse_qs(parsed.query).get("p", [None])[0])
        elif route in ("", "/"):
            self._send(_render(self.results_dir, self.outputs_dir,
                               self.manifest_path, self.n_clips), "text/html")
        else:
            self.send_error(404)

    def _serve_audio(self, raw_path: str | None) -> None:
        if not raw_path:
            self.send_error(400)
            return
        path = unquote(raw_path)
        if not _audio_allowed(path, self.manifest_path, self.outputs_dir):
            self.send_error(403)
            return
        try:
            body = _wav_bytes(path)
        except Exception:
            try:  # fall back to raw bytes for real .wav files
                body = Path(path).read_bytes()
            except Exception:
                self.send_error(500)
                return
        self.send_response(200)
        self.send_header("Content-Type", "audio/wav")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Accept-Ranges", "none")
        self.end_headers()
        self.wfile.write(body)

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
    ap = argparse.ArgumentParser(description="Serve the live leaderboard + clips.")
    ap.add_argument("--results", type=Path, default=Path("results"))
    ap.add_argument("--outputs", type=Path, default=Path("outputs"))
    ap.add_argument("--logs", type=Path, default=Path("logs"))
    ap.add_argument("--manifest", type=Path, default=None)
    ap.add_argument("--clips", type=int, default=6, help="number of example utterances")
    ap.add_argument("--port", type=int, default=8080)
    args = ap.parse_args()
    Handler.results_dir = args.results
    Handler.outputs_dir = args.outputs
    Handler.logs_dir = args.logs
    Handler.manifest_path = args.manifest
    Handler.n_clips = args.clips
    srv = ThreadingHTTPServer(("0.0.0.0", args.port), Handler)
    print(f"[dashboard] serving on 0.0.0.0:{args.port} (clips from {args.manifest})", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
