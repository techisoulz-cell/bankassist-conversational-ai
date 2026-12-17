import pytest
from fastapi.testclient import TestClient

from bankassist.config import Settings
from bankassist.main import create_app
from bankassist.schemas import ChatRequest


@pytest.fixture()
def settings(tmp_path):
    return Settings(audit_log_path=tmp_path / "audit.jsonl", kore_webhook_secret="test-secret")


@pytest.fixture()
def app(settings):
    return create_app(settings)


@pytest.fixture()
def client(app):
    return TestClient(app)


@pytest.fixture()
def say(app):
    """Send a message through the orchestrator as a signed-in customer (CUST-1001) by default."""

    def _say(session_id: str, message: str, customer_id: str | None = "CUST-1001", role: str = "customer"):
        return app.state.orchestrator.handle(
            ChatRequest(session_id=session_id, message=message, customer_id=customer_id, role=role)
        )

    return _say
