from fastapi.testclient import TestClient

from api import ChatRequest, app, build_retrieval_filters
from file_parser import FileParser


def test_history_delete_requires_admin_token():
    client = TestClient(app)

    response = client.delete("/api/history?session_id=default")

    assert response.status_code == 403


def test_history_delete_accepts_admin_cookie(monkeypatch):
    import api

    class DummyHistoryManager:
        def clear_history(self, session_id="default"):
            self.cleared_session_id = session_id

    dummy_history = DummyHistoryManager()
    monkeypatch.setattr(api, "init_services", lambda: (None, None, dummy_history))

    client = TestClient(app)
    client.cookies.set("rag_admin_token", "admin-token")

    response = client.delete("/api/history?session_id=default")

    assert response.status_code == 200


def test_untrusted_chat_context_is_forced_to_public():
    request = ChatRequest(
        question="测试",
        tenant_id="tenant-a",
        user_roles=["admin"],
        user_access_level="confidential",
        include_public=False,
    )

    filters = build_retrieval_filters(request, trusted_security_context=False)

    assert filters["tenant_id"] == "public"
    assert filters["user_roles"] == []
    assert filters["user_access_level"] == "public"
    assert filters["include_public"] is True


def test_trusted_chat_context_preserves_server_approved_fields():
    request = ChatRequest(
        question="测试",
        tenant_id="tenant-a",
        user_roles=["admin"],
        user_access_level="confidential",
        include_public=False,
    )

    filters = build_retrieval_filters(request, trusted_security_context=True)

    assert filters["tenant_id"] == "tenant-a"
    assert filters["user_roles"] == ["admin"]
    assert filters["user_access_level"] == "confidential"
    assert filters["include_public"] is False


def test_md5_reservation_is_atomic_for_duplicates(tmp_path, monkeypatch):
    import config_data as config

    monkeypatch.setattr(config, "md5_path", str(tmp_path / "md5.txt"))
    md5_hex = FileParser.calculate_md5(b"same content")

    assert FileParser.reserve_md5(md5_hex) is True
    assert FileParser.reserve_md5(md5_hex) is False
