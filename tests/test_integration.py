import os

import pytest
from fastapi.testclient import TestClient

from app.main import create_app


@pytest.mark.skipif(
    os.environ.get("RUN_INTEGRATION") != "1", reason="requires local model weights"
)
@pytest.mark.parametrize("backend", ["postgres", "memory"])
def test_real_pipeline(backend):
    with TestClient(create_app(backend)) as client:
        assert client.get("/health").json() == {
            "status": "ok",
            "articles": 30,
            "index": backend,
        }
        body = client.post(
            "/answer", json={"question": "How long can USPS hold my mail?"}
        ).json()
        assert body["status"] == "answered"
        assert body["sources"][0]["id"] == "hold-length"
        assert "3 to 30 days" in body["answer"]
        body = client.post(
            "/answer", json={"question": "How do I make a chocolate cake?"}
        ).json()
        assert body["status"] == "abstained" and not body["sources"]
        trace = client.post(
            "/answer?explain=true", json={"question": "How do I forward my mail?"}
        ).json()
        assert (
            trace["trace"]["candidates"][0]["id"]
            == trace["sources"][0]["id"]
            == "start"
        )
        assert trace["trace"]["generator_called"] is True
