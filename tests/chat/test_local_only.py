"""Only this PC's own pages and programs may use HIVI (server._LocalOnly)."""
from __future__ import annotations

import httpx
import personal_memory as pm
import pytest
import server


@pytest.fixture(autouse=True)
def store(tmp_path, monkeypatch):
    monkeypatch.setenv("HIVI_DATA_ROOT", str(tmp_path / "data"))
    pm.set_store(pm.MemoryStore(tmp_path / "data" / "memory" / "memory.db"))


def client(host: str = "127.0.0.1:7860") -> httpx.AsyncClient:
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=server.app), base_url=f"http://{host}")


SIMPLE = {"Content-Type": "text/plain;charset=UTF-8"}   # what a web page can send without asking


async def test_another_website_cannot_add_or_wipe_memories():
    async with client() as c:
        for origin in ("https://evil.example", "null"):
            r = await c.post("/api/memory", content='{"text":"planted"}', headers={**SIMPLE, "Origin": origin})
            assert r.status_code == 403
            r = await c.post("/api/memory/delete-all", content='{"confirm":"DELETE"}',
                             headers={**SIMPLE, "Origin": origin})
            assert r.status_code == 403
        r = await c.post("/api/memory", json={"text": "x"}, headers={"Sec-Fetch-Site": "cross-site"})
        assert r.status_code == 403
    assert pm.store().all() == []


async def test_dns_rebinding_cannot_read_anything():
    async with client("attacker.example:7860") as c:
        assert (await c.get("/api/memory/export")).status_code == 403
        assert (await c.get("/api/chats")).status_code == 403


async def test_hivis_own_page_and_local_programs_still_work():
    async with client() as c:
        r = await c.post("/api/memory", json={"text": "Lives in Chicago"},
                         headers={"Origin": "http://127.0.0.1:7860", "Sec-Fetch-Site": "same-origin"})
        assert r.status_code == 200
        r = await c.post("/api/memory", json={"text": "Prefers tea"})   # curl / tools: no Origin
        assert r.status_code == 200
    async with client("localhost:7860") as c:
        assert (await c.get("/api/memory")).status_code == 200
    assert len(pm.store().all()) == 2


def test_host_names_parse_with_and_without_ports():
    assert server._host_name("127.0.0.1:7860") == "127.0.0.1"
    assert server._host_name("[::1]:7860") == "[::1]"
    assert server._host_name("LOCALHOST") == "localhost"
