# -*- coding: utf-8 -*-
# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Multimodal capability probe regression tests.

The probe must decide capability by HOW the endpoint responds, not by whether it
responds within the timeout. This is what lets multimodal benchmarks run on slow
machines: a real MM model with a cold vision encoder can take far longer than the
probe timeout to produce its first token, so a generation timeout must read as
SUPPORTED (accepted the image payload), while a fast HTTP 4xx (text-only model
rejecting the payload) must read as UNSUPPORTED. An endpoint failure (5xx, a transport
error) is INCONCLUSIVE: the multimodal pillars run and record the failure as a harness error.
"""

import json
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from gbench import cli, smoke
from gbench.runners.eval_suites import mrcr
from gbench.utils.endpoint import (
    EndpointError,
    list_served_models,
    probe_multimodal,
    probe_multimodal_support,
    resolve_served_model,
    verify_endpoint_functional,
)


def _serve(handler):
    srv = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, srv.server_address[1]


def _make_handler(status, delay=0.0, body=None):
    payload = json.dumps(body or {"choices": [{"message": {"content": "x"}}]}).encode()

    class _H(BaseHTTPRequestHandler):
        def do_POST(self):  # noqa: N802
            if delay:
                time.sleep(delay)
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, *a):  # silence the test server
            pass

    return _H


def test_slow_accept_is_supported():
    """A real MM model that accepts the payload but is slow to generate (cold
    vision load) must NOT be falsely skipped: a generation timeout => supported."""
    srv, port = _serve(_make_handler(200, delay=5.0))
    try:
        # timeout (2s) < server stall (5s): times out mid-generation.
        assert probe_multimodal_support(f"http://127.0.0.1:{port}/v1", "slow-mm", timeout=2) is True
    finally:
        srv.shutdown()


def test_connect_timeout_is_inconclusive(monkeypatch):
    """A host that never accepts the connection (a firewall dropping packets, a wrong address)
    was sent no image, so its timeout is not the slow-generation timeout above. No server can
    drop a loopback SYN portably, so socket.create_connection stands in for one."""
    def _drop(*_args, **_kwargs):
        raise TimeoutError("timed out")

    monkeypatch.setattr("socket.create_connection", _drop)
    probe = probe_multimodal("http://127.0.0.1:9/v1", "dead", timeout=2)
    assert probe.verdict == "inconclusive"
    assert "timed out" in probe.reason


def test_fast_reject_is_unsupported():
    """A text-only model rejects an image payload fast with an HTTP 4xx."""
    srv, port = _serve(_make_handler(400, body={"error": "no image support"}))
    try:
        assert probe_multimodal_support(f"http://127.0.0.1:{port}/v1", "text-only", timeout=2) is False
    finally:
        srv.shutdown()


def test_server_error_is_inconclusive_and_the_mm_pillars_still_run():
    """A 5xx is a server failure, not a capability signal. It must not read as 'no vision'
    (the multimodal pillars would be skipped silently with exit 0): the probe is inconclusive,
    the pillars run, and their failure is recorded as a harness error."""
    srv, port = _serve(_make_handler(500, body={"error": "boom"}))
    try:
        probe = probe_multimodal(f"http://127.0.0.1:{port}/v1", "broken", timeout=2)
        assert probe.verdict == "inconclusive" and "500" in probe.reason
        assert probe_multimodal_support(f"http://127.0.0.1:{port}/v1", "broken", timeout=2) is True
    finally:
        srv.shutdown()


def test_ok_is_supported():
    """A fast HTTP 200 is unambiguously supported."""
    srv, port = _serve(_make_handler(200))
    try:
        assert probe_multimodal_support(f"http://127.0.0.1:{port}/v1", "fast-mm", timeout=2) is True
    finally:
        srv.shutdown()


def test_unreachable_is_inconclusive_not_unsupported():
    """A connection failure is an endpoint failure, not a capability verdict."""
    probe = probe_multimodal("http://127.0.0.1:1/v1", "dead", timeout=2)
    assert probe.verdict == "inconclusive"
    assert probe_multimodal_support("http://127.0.0.1:1/v1", "dead", timeout=2) is True


def _make_models_handler(listing):
    payload = json.dumps(listing).encode()

    class _H(BaseHTTPRequestHandler):
        def do_GET(self):  # noqa: N802
            found = self.path == "/v1/models"
            self.send_response(200 if found else 404)
            self.send_header("Content-Length", str(len(payload) if found else 0))
            self.end_headers()
            if found:
                self.wfile.write(payload)

        def log_message(self, *a):  # silence the test server
            pass

    return _H


def _bridge_probe_count(url):
    """What check_endpoint_bridge runs inside the container: it prints the number of models."""
    probe = subprocess.run([sys.executable, "-c", smoke._BRIDGE_PROBE, f"{url}/models"],
                           capture_output=True, text=True, timeout=60)
    assert probe.returncode == 0, probe.stderr
    return int(probe.stdout)


_ENTRIES = [{"id": "org/other"}, {"id": "org/m", "max_model_len": 4096}]


@pytest.mark.parametrize("listing", [{"object": "list", "data": _ENTRIES}, _ENTRIES],
                         ids=["openai_object", "bare_array"])
def test_model_listing_is_read_as_an_object_or_a_bare_array(listing):
    """Some OpenAI-compatible providers answer GET /v1/models with the array itself instead of
    {"data": [...]}. Every reader of the listing accepts both."""
    srv, port = _serve(_make_models_handler(listing))
    url = f"http://127.0.0.1:{port}/v1"
    try:
        served = resolve_served_model(url, ["org/m"])
        assert (served.id, served.max_model_len) == ("org/m", 4096)
        ok, _msg, max_len = verify_endpoint_functional(url, model_id="org/m")
        assert (ok, max_len) == (True, 4096)
        assert cli._served_model_ids(url) == ["org/other", "org/m"]
        check = smoke.check_endpoint_host(url)
        assert check.ok and "org/m" in check.reason
        assert mrcr._get_server_max_model_len(url, "org/m") == 4096
        assert _bridge_probe_count(url) == 2
    finally:
        srv.shutdown()


@pytest.mark.parametrize("listing", [[], [{}], {"data": [{"object": "model"}]}])
def test_host_check_fails_when_no_listed_model_has_an_id(listing):
    srv, port = _serve(_make_models_handler(listing))
    try:
        check = smoke.check_endpoint_host(f"http://127.0.0.1:{port}/v1")
        assert not check.ok and "listed no model" in check.reason
    finally:
        srv.shutdown()


@pytest.mark.parametrize("listing", ["ok", 3, None, {"data": "org/m"}])
def test_unusable_model_listing_is_an_endpoint_error(listing):
    """A listing of any other shape falls under the documented listing-failure path: an
    EndpointError, and the configured id for a remote endpoint."""
    srv, port = _serve(_make_models_handler(listing))
    url = f"http://127.0.0.1:{port}/v1"
    try:
        with pytest.raises(EndpointError, match="could not list the served models"):
            list_served_models(url)
        served = resolve_served_model(url, ["org/m"])
        assert served.id == "org/m" and "listing failed" in served.source
        with pytest.raises(cli.ModelSelectionError, match="could not list the served models"):
            cli._served_model_ids(url)
        assert mrcr._get_server_max_model_len(url, "org/m") is None
        assert _bridge_probe_count(url) == 0
    finally:
        srv.shutdown()
