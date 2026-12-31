"""The page where a person checks the set-aside questions."""

import json

import pytest
from fastapi.testclient import TestClient

from app.bench import people
from tests.helpers import native_pdf


@pytest.fixture
def client(tmp_path, monkeypatch):
    rows = [{"id": "q1", "question": "Fee?", "slice": "same_language", "document": "d", "answer": "50", "for_people": True,
             "gold": {"page": 1, "span": "Fee 50"}},
            {"id": "q2", "question": "Not set aside", "slice": "same_language", "document": "other"}]
    (tmp_path / "q.jsonl").write_text("\n".join(map(json.dumps, rows)), encoding="utf8")
    (tmp_path / "b.json").write_text('{"q1": [[50, 50, 200, 80]]}', encoding="utf8")
    (tmp_path / "d.pdf").write_bytes(native_pdf(["Fee 50"]))
    monkeypatch.setattr(people, "QUESTIONS", tmp_path / "q.jsonl")
    monkeypatch.setattr(people, "BOXES", tmp_path / "b.json")
    monkeypatch.setattr(people, "CHECKS", tmp_path / "checks.jsonl")
    monkeypatch.setattr(people.man, "DOCS_DIR", tmp_path)
    return TestClient(people.app)


def test_the_evidence_is_marked_on_its_page(client):
    marked = client.get("/page/d/1?question=q1")
    assert marked.status_code == 200 and marked.content != client.get("/page/d/1").content
    assert client.get("/page/d/9").status_code == 404
    assert client.get("/page/other/1").status_code == 404


def test_a_check_is_kept_per_person_and_the_last_one_counts(client):
    assert [q["id"] for q in client.get("/questions").json()] == ["q1"]
    assert client.post("/check", json={"id": "q1", "checker": "A", "verdict": "right"}).status_code == 200
    assert client.post("/check", json={"id": "q1", "checker": "A", "verdict": "fix"}).status_code == 422  # says what is wrong
    client.post("/check", json={"id": "q1", "checker": "A", "verdict": "fix", "note": "पान 3"})
    assert client.get("/questions?checker=A").json()[0]["check"]["note"] == "पान 3"
    assert client.get("/questions?checker=B").json()[0]["check"] is None
    assert client.post("/check", json={"id": "q2", "checker": "A", "verdict": "right"}).status_code == 404
