def test_health(client):
    assert client.get("/health").json()["status"] == "ok"


def test_chat_endpoint(client):
    r = client.post("/v1/chat", json={"session_id": "api1", "message": "hello"})
    assert r.status_code == 200
    assert r.json()["route"] == "smalltalk"


def test_chat_validation_rejects_bad_session_id(client):
    r = client.post("/v1/chat", json={"session_id": "../etc", "message": "hi"})
    assert r.status_code == 422


def test_rag_endpoint(client):
    r = client.post("/v1/rag/answer", json={"question": "How do I redeem my points?"})
    body = r.json()
    assert not body["abstained"]
    assert body["sources"][0]["doc_id"] == "CARD-REWARDS-004"


def test_kore_webhook_requires_secret(client):
    payload = {"session_id": "k1", "message": "hi"}
    assert client.post("/integrations/kore/webhook", json=payload).status_code == 401
    bad = client.post("/integrations/kore/webhook", json=payload, headers={"X-Webhook-Secret": "wrong"})
    assert bad.status_code == 401


def test_kore_webhook_handoff_contract(client):
    r = client.post(
        "/integrations/kore/webhook",
        json={"session_id": "k2", "message": "I need to talk to a human", "user_id": "CUST-1001"},
        headers={"X-Webhook-Secret": "test-secret"},
    )
    body = r.json()
    assert r.status_code == 200
    assert body["handoff"] is True and body["handoff_queue"] == "general"
    assert body["handoff_summary"]
