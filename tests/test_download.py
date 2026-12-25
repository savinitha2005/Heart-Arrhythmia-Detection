import http.client
import io

import pytest

import download_data


def test_dropped_connection_is_retried(monkeypatch):
    calls = []

    def unreliable(url, timeout):
        calls.append(url)
        if len(calls) < 3:
            raise http.client.RemoteDisconnected("closed")
        return io.BytesIO(b"content")

    monkeypatch.setattr(download_data.urllib.request, "urlopen", unreliable)
    monkeypatch.setattr(download_data.time, "sleep", lambda seconds: None)
    assert download_data.fetch("mitdb", "100.hea") == b"content"
    assert len(calls) == 3


def test_damaged_download_is_not_saved(monkeypatch, tmp_path):
    monkeypatch.setattr(download_data, "fetch", lambda name, file: b"damaged")
    with pytest.raises(SystemExit, match="damaged"):
        download_data.download_file("mitdb", "100.hea", "0" * 64, tmp_path)
    assert not list(tmp_path.iterdir())
