import http.client
import importlib.util
import json
import threading
from pathlib import Path

import pytest

from fliot.data import CLASSES
from fliot.models import build_model
from fliot.onnx_bench import export_onnx

_spec = importlib.util.spec_from_file_location(
    "inference_app", Path(__file__).parents[1] / "deploy" / "inference" / "app.py")
app = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(app)
validate_payload = app.validate_payload


def req(srv, method, path, body=b"", headers=None):
    c = http.client.HTTPConnection("127.0.0.1", srv.server_address[1], timeout=10)
    c.request(method, path, body=body, headers=headers or {})
    r = c.getresponse()
    r.body = r.read()
    c.close()
    return r


@pytest.fixture
def running_server(tmp_path):
    export_onnx(build_model("mlp"), "mlp", tmp_path / "m.onnx")
    (tmp_path / "s.json").write_text(json.dumps({"mean": [0.0] * 39, "scale": [1.0] * 39}))
    srv = app.make_server(tmp_path / "m.onnx", tmp_path / "s.json", "127.0.0.1", 0)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    yield srv
    srv.shutdown()
    srv.server_close()
    t.join(5)


def test_classes_mirror():
    assert app.CLASSES == CLASSES


@pytest.mark.parametrize("body", [
    b"not json", b'{"x":1}', b'{"features":[[1,2]]}',
    json.dumps({"features": [[float("nan")] * 39]}).encode(),
    json.dumps({"features": [[float("inf")] * 39]}).encode(),
    json.dumps({"features": [["a"] * 39]}).encode(),
    json.dumps({"features": [[True] * 39]}).encode(),
    json.dumps({"features": [[1e39] * 39]}).encode(),
    json.dumps({"features": [[10**400] * 39]}).encode(),
    b'{"features":[[' + b"1e999," * 38 + b'1e999]]}',
    json.dumps({"features": [[0.0] * 39] * 1025}).encode(), b'{"features":[]}', b"\xff\xfe"])
def test_bad_payload_rejected(body):
    with pytest.raises(ValueError):
        validate_payload(body)


def test_good_payload():
    assert validate_payload(json.dumps({"features": [[0.0] * 39] * 3}).encode()).shape == (3, 39)


def test_server_returns_400_and_stays_up(running_server):
    assert req(running_server, "POST", "/predict", b"junk").status == 400
    assert req(running_server, "GET", "/health").status == 200


def test_predict_ok(running_server):
    r = req(running_server, "POST", "/predict", json.dumps({"features": [[0.5] * 39] * 2}).encode())
    out = json.loads(r.body)
    assert r.status == 200 and len(out["labels"]) == 2
    assert set(out["labels"]) <= set(CLASSES) and out["latency_ms"] >= 0


def test_routing_and_limits(running_server):
    assert req(running_server, "GET", "/nope").status == 404
    assert req(running_server, "GET", "/predict").status == 405
    assert req(running_server, "POST", "/health").status == 405
    assert req(running_server, "POST", "/predict", b"", {"Content-Length": "3000000"}).status == 413
    c = http.client.HTTPConnection("127.0.0.1", running_server.server_address[1], timeout=10)
    c.putrequest("POST", "/predict")
    c.endheaders()  # no Content-Length
    assert c.getresponse().status == 400
    assert req(running_server, "GET", "/health").status == 200


def test_huge_int_returns_400(running_server):
    r = req(running_server, "POST", "/predict", json.dumps({"features": [[10**400] * 39]}).encode())
    assert r.status == 400
    assert req(running_server, "GET", "/health").status == 200


CRLF = bytes([13, 10])


def test_stalled_connection_times_out(running_server, monkeypatch):
    import socket
    import time
    s = socket.create_connection(("127.0.0.1", running_server.server_address[1]))
    s.sendall(b"POST /predict HTTP/1.1" + CRLF + b"Content-Length: 1000" + CRLF + CRLF + b"{")
    assert req(running_server, "GET", "/health").status == 200  # others still served
    s.settimeout(15)
    t0 = time.time()
    assert s.recv(10) == b""  # server closed the stalled connection
    assert time.time() - t0 < 13
    s.close()
