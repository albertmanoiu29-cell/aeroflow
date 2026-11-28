"""Checks for the 2.3 program features that are not physics: sharing, scripting, libraries, units, portable mode."""

from __future__ import annotations

import urllib.error
import urllib.request
from pathlib import Path

import pytest

from core.share_server import ShareServer


def test_share_server_serves_only_chosen_files(tmp_path: Path) -> None:
    ok = tmp_path / "report.html"
    ok.write_text("<h1>ok</h1>", encoding="utf-8")
    secret = tmp_path / "secret.txt"
    secret.write_text("no", encoding="utf-8")
    s = ShareServer("Test")
    s.set_files([ok])
    s.start(host="127.0.0.1")
    try:
        base = s.local_url()
        assert b"report.html" in urllib.request.urlopen(base, timeout=5).read()
        assert urllib.request.urlopen(base + "report.html", timeout=5).read() == b"<h1>ok</h1>"
        for bad in ("secret.txt", "../secret.txt", "..%2Fsecret.txt"):
            with pytest.raises(urllib.error.HTTPError):
                urllib.request.urlopen(base + bad, timeout=5)
        with pytest.raises(urllib.error.HTTPError):
            urllib.request.urlopen(f"http://127.0.0.1:{s.port}/not-the-token/report.html", timeout=5)
        old = base
        s.new_token()
        with pytest.raises(urllib.error.HTTPError):                 # a new link invalidates the old one
            urllib.request.urlopen(old + "report.html", timeout=5)
    finally:
        s.stop()
    assert not s.running
