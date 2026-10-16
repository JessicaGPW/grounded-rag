from fastapi.testclient import TestClient

from grounded_rag.api import app, get_pipeline


def client_for(pipeline) -> TestClient:
    app.dependency_overrides[get_pipeline] = lambda: pipeline
    return TestClient(app)


def test_health_reports_index_and_config(pipeline):
    body = client_for(pipeline).get("/health").json()
    assert body["status"] == "ok"
    assert body["chunks_indexed"] > 0
    assert body["embedder"] == "hash" and body["llm_provider"] == "none"


def test_search_endpoint(pipeline):
    res = client_for(pipeline).post("/search", json={"question": "CORSMiddleware origins", "k": 2})
    assert res.status_code == 200
    results = res.json()["results"]
    assert len(results) == 2 and results[0]["source"] == "cors.md"


def test_ask_endpoint_grounded_and_idk(pipeline):
    c = client_for(pipeline)
    ok = c.post("/ask", json={"question": "background tasks after the response, send an email"}).json()
    assert ok["grounded"] and ok["sources"][0]["source"] == "notes.txt"
    idk = c.post("/ask", json={"question": "What is the capital of Australia?"}).json()
    assert not idk["grounded"] and idk["sources"] == []


def test_ask_validates_input(pipeline):
    assert client_for(pipeline).post("/ask", json={"question": "hi"}).status_code == 422
