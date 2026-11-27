"""Stdlib HTTP ONNX inference service (MLP only). Deps: stdlib + numpy + onnxruntime."""
import json
import logging
import math
import os
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
import onnxruntime as ort

CLASSES = ["Benign", "DDoS", "DoS", "Recon", "Web", "BruteForce", "Spoofing", "Mirai"]  # mirrors fliot.data.CLASSES
F = 39
MAX_ROWS = 1024
MAX_BODY = 2 * 1024 * 1024
F32_MAX = 3.0e38  # keeps float32 cast finite
log = logging.getLogger("inference")


def validate_payload(body: bytes) -> np.ndarray:
    try:
        obj = json.loads(body)
    except (ValueError, RecursionError) as e:  # UnicodeDecodeError is a ValueError
        raise ValueError("body is not valid JSON") from e
    if not isinstance(obj, dict) or "features" not in obj:
        raise ValueError("body must be an object with key 'features'")
    rows = obj["features"]
    if not isinstance(rows, list) or not 1 <= len(rows) <= MAX_ROWS:
        raise ValueError(f"'features' must be a list of 1..{MAX_ROWS} rows")
    for r in rows:
        if not isinstance(r, list) or len(r) != F:
            raise ValueError(f"each row must be a list of {F} numbers")
        for v in r:
            if isinstance(v, bool) or not isinstance(v, (int, float)):
                raise ValueError("values must be numbers")
            if abs(v) > F32_MAX or not math.isfinite(v):  # abs first: isfinite overflows on huge ints
                raise ValueError("values must be finite")
    return np.array(rows, dtype=np.float64)


def make_server(model_path, scaler_path, host="0.0.0.0", port=8000) -> ThreadingHTTPServer:
    sess = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
    with open(scaler_path) as f:
        sc = json.load(f)
    mean, scale = np.asarray(sc["mean"], np.float64), np.asarray(sc["scale"], np.float64)
    if mean.shape != (F,) or scale.shape != (F,):
        raise ValueError(f"scaler must have {F} entries")

    class Handler(BaseHTTPRequestHandler):
        timeout = 10  # drop stalled/slow-loris connections

        def _send(self, code, obj):
            data = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def _route(self, method):
            allowed = {"/health": "GET", "/predict": "POST"}.get(self.path)
            if allowed is None:
                return self._send(404, {"error": "not found"})
            if method != allowed:
                return self._send(405, {"error": "method not allowed"})
            if method == "GET":
                return self._send(200, {"status": "ok"})
            try:
                n = int(self.headers.get("Content-Length", ""))
                if n < 0:
                    raise ValueError
            except ValueError:
                return self._send(400, {"error": "missing or invalid Content-Length"})
            if n > MAX_BODY:
                self.close_connection = True  # body left unread
                return self._send(413, {"error": "body too large"})
            try:
                x = validate_payload(self.rfile.read(n))
            except ValueError as e:
                return self._send(400, {"error": str(e)})
            try:
                t0 = time.perf_counter()
                xs = ((x - mean) / scale).astype(np.float32)
                if not np.isfinite(xs).all():
                    return self._send(400, {"error": "scaled values not finite"})
                logits = sess.run(["logits"], {"x": xs})[0]
                labels = [CLASSES[i] for i in logits.argmax(1)]
                self._send(200, {"labels": labels, "latency_ms": (time.perf_counter() - t0) * 1e3})
            except Exception:
                log.exception("inference failed")
                self._send(500, {"error": "internal error"})

        def do_GET(self): self._route("GET")
        def do_POST(self): self._route("POST")
        def do_PUT(self): self._route("PUT")
        def do_DELETE(self): self._route("DELETE")
        def do_PATCH(self): self._route("PATCH")

        def log_message(self, fmt, *args):
            log.info("%s %s", self.address_string(), fmt % args)

    return ThreadingHTTPServer((host, port), Handler)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    make_server(os.environ["MODEL_PATH"], os.environ["SCALER_PATH"],
                os.environ.get("HOST", "0.0.0.0"), int(os.environ.get("PORT", "8000"))).serve_forever()
