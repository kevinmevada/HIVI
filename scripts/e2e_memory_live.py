"""Live multi-session memory test against a running HIVI server and a real model.

Drives the server the way the chat page does (streamed /v1/chat/completions with
X-HIVI-Chat headers, then a PUT of the whole chat) across several sessions:

  phase "learn"   session 1 states facts, an instruction and a project decision;
                  session 2 corrects a fact. Waits for idle consolidation.
  phase "recall"  (run after restarting the server) new chats ask about what was
                  said before; then the model is switched and the chat goes on.

Never point it at your real data: start the server with HIVI_DATA_ROOT set to a
copy. Usage:

    python scripts/e2e_memory_live.py --base http://127.0.0.1:17860 --phase learn
    (restart the server)
    python scripts/e2e_memory_live.py --base http://127.0.0.1:17860 --phase recall --switch-to <model id>
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time

import httpx

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1] / "interfaces" / "hivi-chat"))
from chat_history import visible_reply  # noqa: E402

SYSTEM = "You are HIVI, a helpful assistant running locally on the user's computer."
STATE_FILE = "e2e_memory_state.json"


def chat(client: httpx.Client, chat_id: str, history: list[dict], text: str, model: str) -> tuple[str, dict]:
    history = history + [{"role": "user", "content": text}]
    title = next(m["content"] for m in history if m["role"] == "user")[:80]
    payload = {"model": model, "messages": [{"role": "system", "content": SYSTEM}, *history], "stream": True,
               "stream_options": {"include_usage": True}, "reasoning_effort": "low",
               "chat_template_kwargs": {"enable_thinking": False}, "enable_thinking": False}
    headers = {"X-HIVI-Chat": chat_id, "X-HIVI-Chat-Title": title, "Accept": "text/event-stream"}
    t0 = time.perf_counter()
    out, first = [], None
    with client.stream("POST", "/v1/chat/completions", json=payload, headers=headers, timeout=300) as r:
        r.raise_for_status()
        meta = {k: v for k, v in r.headers.items() if k.lower().startswith("x-hivi-recall")}
        for line in r.iter_lines():
            if not line.startswith("data:") or line.strip() == "data: [DONE]":
                continue
            try:
                d = json.loads(line[5:])
            except ValueError:
                continue
            for ch in d.get("choices") or []:
                piece = (ch.get("delta") or {}).get("content")
                if piece:
                    first = first or time.perf_counter()
                    out.append(piece)
    reply = visible_reply("".join(out))     # what the page shows (gpt-oss: final channel only)
    reply = reply.replace("\u2019", "'").replace("\u2011", "-")   # curly apostrophes, non-breaking hyphens
    meta["ttft_s"] = round((first or time.perf_counter()) - t0, 2)
    meta["total_s"] = round(time.perf_counter() - t0, 2)
    history.append({"role": "assistant", "content": reply})
    client.put(f"/api/chats/{chat_id}", json={"messages": history, "model": model})   # the page's save
    return reply, {"history": history, **meta}


def loaded_model(client: httpx.Client) -> str:
    return client.get("/api/status").json()["model_id"]


def wait_idle_learning(client: httpx.Client, chat_ids: list[str], timeout: float = 240) -> None:
    """Consolidation runs on its own when the server is idle; wait for it to learn."""
    t = time.time()
    while time.time() - t < timeout:
        chats = {c["id"]: c for c in client.get("/api/chats", params={"limit": 200}).json()["chats"]}
        pending = [cid for cid in chat_ids
                   if (chats.get(cid) or {}).get("learned_upto", 0) < (chats.get(cid) or {}).get("message_count", 1)]
        if not pending:
            return
        time.sleep(5)
    print(f"  (learning still pending after {timeout:.0f}s for {pending})")


def check(name: str, ok: bool, detail: str = "") -> bool:
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f" — {detail}" if detail else ""))
    return ok


def phase_learn(client: httpx.Client) -> dict:
    model = loaded_model(client)
    # Whatever home the copied data already holds must be replaced by the move below.
    old_homes = [m["text"] for m in client.get("/api/memory", params={"status": "active"}).json()["memories"]
                 if m.get("slot") == "home" and "denver" not in m["text"].lower()]
    stamp = time.strftime("%H%M%S")
    s1, s2 = f"c_e2e_s1_{stamp}", f"c_e2e_s2_{stamp}"
    h: list[dict] = []
    for msg in ["Hi! Quick context about me: I'm a backend developer and I mostly write Go.",
                "I'm building a budgeting app called Ledgerly. We decided to use Supabase for auth "
                "and Postgres row-level security for multi-tenant data.",
                "From now on, always end your answers with a one-line TL;DR.",
                "I need to send the Ledgerly investor update by Friday."]:
        reply, meta = chat(client, s1, h, msg, model)
        h = meta["history"]
        print(f"s1> {msg}\n   < {reply[:160]!r}  ({meta['total_s']}s)")
    reply, meta = chat(client, s2, [], "I moved last month, I live in Denver now.", model)
    print(f"s2> I moved last month, I live in Denver now.\n   < {reply[:160]!r}")
    print("waiting for idle-time learning…")
    wait_idle_learning(client, [s1, s2])
    mems = client.get("/api/memory", params={"status": "all"}).json()["memories"]
    for m in mems:
        src = (m.get("sources") or [{}])[0].get("chat")
        print(f"  memory: [{m['status']}/{m.get('kind')}/{m['category']}] {m['text']}  "
              f"(conf {m.get('confidence')}, from {src})")
    texts = " | ".join(m["text"].lower() for m in mems if m["status"] == "active")
    ok = True
    ok &= check("learned the project decision", "supabase" in texts or "row-level" in texts)
    ok &= check("project decision stored as a project fact",
                any(m.get("project") and "supabase" in m["text"].lower() for m in mems if m["status"] == "active"))
    ok &= check("no invented instruction", not any("bullet" in m["text"].lower() for m in mems))
    ok &= check("learned the standing instruction", "tl;dr" in texts or "tldr" in texts)
    ok &= check("learned the new home", "denver" in texts)
    tasks = client.get("/api/memory/tasks").json()["tasks"]
    ok &= check("learned the task as prospective memory", any("investor" in t["text"].lower() for t in tasks),
                "; ".join(f"{t['text']} (due {t.get('due_at')})" for t in tasks))
    ok &= check("project facts kept out of the global profile",
                all(m.get("kind") != "project" or m.get("project") for m in mems))
    ok &= check("old home no longer active", not any(h.lower() in texts for h in old_homes),
                f"{len(old_homes)} earlier home fact(s) superseded" if old_homes else "no earlier home in the data")
    st = client.get("/api/chats", params={"limit": 5}).json()["chats"]
    ok &= check("chats saved with real titles", all(c["title"] and c["title"].lower() not in ("hi", "hey")
                                                    for c in st if c["id"] in (s1, s2)),
                "; ".join(c["title"] for c in st if c["id"] in (s1, s2)))
    n1 = len(client.get(f"/api/chats/{s1}").json()["messages"])
    return {"ok": ok, "s1": s1, "s2": s2, "model": model, "s1_messages": n1, "old_homes": old_homes}


def phase_recall(client: httpx.Client, state: dict, switch_to: str | None) -> dict:
    model = loaded_model(client)
    ok = True
    # Restart survival: the earlier chats are all there, in order.
    for cid in (state["s1"], state["s2"]):
        r = client.get(f"/api/chats/{cid}")
        ok &= check(f"chat {cid} survived the restart", r.status_code == 200 and len(r.json()["messages"]) >= 2)
    s3 = f"c_e2e_s3_{time.strftime('%H%M%S')}"
    probes = [("Which auth provider did we pick for my app?", ["supabase"]),
              ("Remind me where I live these days?", ["denver"]),
              ("Give me a tip for structuring a REST handler.", ["tl;dr", "tldr"])]
    h: list[dict] = []
    for q, want in probes:
        reply, meta = chat(client, s3, h, q, model)
        h = meta["history"]
        trace = client.get("/api/memory/trace", params={"chat": s3}).json().get("trace") or {}
        given = [x["text"] for x in (trace.get("memories") or [])] + \
                [x["text"][:60] for x in (trace.get("episodes") or [])]
        print(f"s3> {q}\n   < {reply[:220]!r}\n   recall: {given}  ttft {meta['ttft_s']}s")
        ok &= check(f"answer uses memory: {q}", any(w in reply.lower() for w in want))
    ok &= check("no stale fact injected",
                not any(h.lower() in g.lower() for h in state.get("old_homes", []) for g in given))
    # Metamemory: asked for something never said, HIVI says it doesn't know.
    s4 = f"c_e2e_s4_{time.strftime('%H%M%S')}"
    reply, meta = chat(client, s4, [], "Do you remember what my dog's name is?", model)
    trace = client.get("/api/memory/trace", params={"chat": s4}).json().get("trace") or {}
    print(f"s4> dog's name?\n   < {reply[:220]!r}  abstain={trace.get('abstain')}")
    # On clean data nothing is recalled (abstain); on a re-run the earlier, unanswered
    # ask is itself a true memory. Either way: admit it, invent no name.
    ok &= check("abstains instead of inventing a dog's name",
                bool(trace.get("abstain") or trace.get("episodes")) and bool(re.search(r"don'?t|not sure|no record|haven'?t|didn'?t|not (?:have|know)|"
                                                   r"no (?:information|memory)|can'?t recall", reply.lower())))
    reply, meta = chat(client, s4, meta["history"], "What do I still have to do this week?", model)
    print(f"s4> to do?\n   < {reply[:220]!r}")
    ok &= check("mentions the open task", "investor" in reply.lower())
    ok &= check("never claims a reminder was scheduled",
                not re.search(r"\b(?:i(?:'ve| have)? set (?:a|the|up a) reminder|reminder (?:is )?(?:set|scheduled))\b",
                              reply.lower()))
    if switch_to:
        print(f"switching model to {switch_to}…")
        r = client.post("/api/select", json={"id": switch_to}, timeout=600)
        ok &= check("model switch", r.status_code == 200 and r.json().get("status") == "ready",
                    r.text[:120] if r.status_code != 200 else "")
        model = loaded_model(client)
        before = len(client.get(f"/api/chats/{s3}").json()["messages"])
        reply, meta = chat(client, s3, h, "And which database did we choose for Ledgerly's data?", model)
        print(f"s3 ({model})> which database…\n   < {reply[:220]!r}")
        after = client.get(f"/api/chats/{s3}").json()["messages"]
        ok &= check("chat kept across the model switch", len(after) == before + 2, f"{before} -> {len(after)}")
        ok &= check("new model recalls the project", "postgres" in reply.lower())
        ok &= check("earlier chats untouched by the switch",
                    len(client.get(f"/api/chats/{state['s1']}").json()["messages"]) == state.get("s1_messages", 8))
    # Deletion: a memory forgotten is not recalled again.
    mems = client.get("/api/memory").json()["memories"]
    target = next((m for m in mems if "denver" in m["text"].lower()), None)
    if target:
        client.delete(f"/api/memory/{target['id']}", params={"purge": 1})
        res = client.get("/api/memory/search", params={"q": "where do I live"}).json()
        ok &= check("deleted memory is gone from recall",
                    not any("denver" in x["text"].lower() for x in res["memories"]))
    status = client.get("/api/memory/status").json()
    print("consolidator:", json.dumps(status)[:400])
    return {"ok": ok}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="http://127.0.0.1:17860")
    ap.add_argument("--phase", choices=["learn", "recall"], required=True)
    ap.add_argument("--switch-to")
    ap.add_argument("--state", default=STATE_FILE)
    args = ap.parse_args()
    with httpx.Client(base_url=args.base, timeout=60) as client:
        if args.phase == "learn":
            res = phase_learn(client)
            with open(args.state, "w", encoding="utf-8") as f:
                json.dump(res, f)
        else:
            with open(args.state, encoding="utf-8") as f:
                state = json.load(f)
            res = phase_recall(client, state, args.switch_to)
    print("RESULT:", "PASS" if res["ok"] else "FAIL")
    sys.exit(0 if res["ok"] else 1)


if __name__ == "__main__":
    main()
