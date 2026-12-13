import httpx

from app.core.security import hash_password
from app.db.session import get_sync_sessionmaker
from app.main import app
from app.models import User


async def test_kb_crud(auth_client, fake_vector_store):
    created = await auth_client.post("/api/knowledge-bases", json={"name": "年报", "description": "10-K"})
    assert created.status_code == 201
    kb = created.json()
    assert kb["document_count"] == 0

    listed = await auth_client.get("/api/knowledge-bases")
    assert [k["id"] for k in listed.json()] == [kb["id"]]

    patched = await auth_client.patch(f"/api/knowledge-bases/{kb['id']}", json={"name": "银行年报"})
    assert patched.json()["name"] == "银行年报"
    assert patched.json()["description"] == "10-K"

    assert (await auth_client.delete(f"/api/knowledge-bases/{kb['id']}")).status_code == 204
    assert (await auth_client.get(f"/api/knowledge-bases/{kb['id']}")).status_code == 404
    assert ("drop_collection", kb["id"]) in fake_vector_store


async def test_cannot_access_other_users_kb(auth_client, client):
    kb = (await auth_client.post("/api/knowledge-bases", json={"name": "私有"})).json()

    with get_sync_sessionmaker()() as s:
        s.add(User(username="bob", hashed_password=hash_password("bob-pass")))
        s.commit()
    token = (await client.post("/api/auth/login", data={"username": "bob", "password": "bob-pass"})).json()
    headers = {"Authorization": f"Bearer {token['access_token']}"}

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test", headers=headers
    ) as bob:
        assert (await bob.get(f"/api/knowledge-bases/{kb['id']}")).status_code == 404
        assert (await bob.get("/api/knowledge-bases")).json() == []
