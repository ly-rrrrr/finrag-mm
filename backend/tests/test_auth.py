async def test_login_success_and_me(client):
    resp = await client.post("/api/auth/login", data={"username": "admin", "password": "admin-pass"})
    assert resp.status_code == 200
    token = resp.json()["access_token"]

    me = await client.get("/api/auth/me", headers={"Authorization": f"Bearer {token}"})
    assert me.status_code == 200
    assert me.json()["username"] == "admin"
    assert me.json()["is_admin"] is True


async def test_login_wrong_password(client):
    resp = await client.post("/api/auth/login", data={"username": "admin", "password": "nope"})
    assert resp.status_code == 401


async def test_protected_route_requires_token(client):
    assert (await client.get("/api/knowledge-bases")).status_code == 401
    bad = await client.get("/api/knowledge-bases", headers={"Authorization": "Bearer not-a-jwt"})
    assert bad.status_code == 401


async def test_health_reports_degraded_dependencies(client, monkeypatch):
    from app.services import vector_store

    monkeypatch.setattr(vector_store, "healthy", lambda client=None: False)
    resp = await client.get("/api/health")
    assert resp.status_code == 503
    body = resp.json()
    assert body["checks"]["database"] is True
    assert body["checks"]["redis"] is False
    assert body["checks"]["qdrant"] is False
