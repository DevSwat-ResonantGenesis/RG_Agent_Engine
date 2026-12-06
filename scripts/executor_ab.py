"""Side-by-side: legacy executor loop vs the simple loop, on the same real agent tasks.

Run inside agent_engine_service:  AB_USER_ID=<test user uuid> python scripts/executor_ab.py
Each task gets a fresh agent (gpt-5.4-mini, governed, default tools) per executor; both run in-process
with the same limits. A gpt-5.5 judge grades each final output blind (task + output only).
Prints per-executor success rate, mean score, steps, credits, seconds; writes /tmp/executor_ab.jsonl.
"""
import asyncio, json, os, time, uuid
import httpx

from app.db import async_session
from app.executor import agent_executor
from app.models import AgentDefinition

TASKS = [
    "Summarize the 5 most important AI news stories from the last 24 hours, each with a source link.",
    "Compare the current weather in Tokyo and London right now in a short table.",
    "Compare 3 open-source vector databases (features, license, language) in a table.",
    "Report the latest stable versions of Python, Node.js and Go with their release dates and sources.",
    "Find 5 well-reviewed coffee roasters in Austin, Texas with their websites.",
    "Summarize the Wikipedia article on large language models in 5 bullet points.",
    "Read https://www.python.org/downloads/ and report the latest Python release shown there.",
    "Write a 150-word LinkedIn post about remote-work trends citing 2 real statistics with sources.",
    "List 3 major tech conferences in Europe in 2027 with dates and cities, with sources.",
    "Compare the entry pricing of SendGrid, Mailgun and Postmark for transactional email, with sources.",
    "Save to memory that the user's favorite color is teal, then read it back to confirm it was saved.",
    "List 3 trending Python repositories on GitHub this week with a one-line description each.",
    "Give a short briefing on today's top 3 business headlines with sources.",
    "Find the Louvre's opening hours and standard adult ticket price, with the source.",
    "Summarize https://en.wikipedia.org/wiki/Hash_function in 3 sentences.",
    "Create a 10-item checklist for launching a small online store.",
    "Find 3 recent research papers on retrieval-augmented generation with links.",
    "What time is it right now in Tokyo, New York and London?",
    "Give the capital and population of the 3 largest African countries by area, with sources.",
    "Find the current price of Bitcoin and Ethereum in USD and say where the numbers come from.",
]
OUT = os.getenv("AB_OUT", "/tmp/executor_ab.jsonl")
MODES = os.getenv("AB_MODES", "simple,legacy").split(",")


async def run_one(task: str, mode: str, user_id: str) -> dict:
    os.environ["AGENT_EXECUTOR"] = mode  # read per call by _run_loop_inner
    async with async_session() as db:
        agent = AgentDefinition(name=f"AB {mode} {uuid.uuid4().hex[:6]}", description=task[:200], user_id=user_id,
                                provider="openai", model="gpt-5.4-mini", temperature=0.5, max_tokens=8192,
                                tool_mode="smart", tools=None, mode="governed", status="active")
        db.add(agent)
        await db.commit()
        await db.refresh(agent)
        session = await agent_executor.start_session(agent, task, {}, user_id, db)
        t0 = time.time()
        try:
            await asyncio.wait_for(agent_executor.run_loop(session, agent, db), timeout=900)
        except Exception as e:
            session.status, session.error_message = "failed", f"{type(e).__name__}: {e}"[:300]
        await db.refresh(session)
        return {"task": task, "mode": mode, "status": session.status, "steps": session.loop_count,
                "credits": int((session.context or {}).get("_credits_used_total", 0) or 0),
                "seconds": round(time.time() - t0, 1), "output": (session.final_output or "")[:6000],
                "error": (session.error_message or "")[:300], "agent_id": str(agent.id)}


async def judge(task: str, output: str) -> dict:
    prompt = (f"Grade an AI agent's final deliverable for this task. Today is {time.strftime('%Y-%m-%d')}. You cannot "
              "browse, so don't penalize specific current facts you can't verify unless they're clearly implausible; do "
              "penalize missing parts of the task, missing sources when asked, refusals, and empty or error output.\n\n"
              f"TASK: {task}\n\nDELIVERABLE:\n{output or '(nothing)'}\n\n"
              'JSON only: {"score": 1-10, "success": true|false, "reason": "<one sentence>"}')
    async with httpx.AsyncClient(timeout=180) as c:
        for attempt in range(4):
            r = await c.post("https://api.openai.com/v1/chat/completions",
                             headers={"Authorization": f"Bearer {os.environ['OPENAI_API_KEY']}"},
                             json={"model": "gpt-5.5", "messages": [{"role": "user", "content": prompt}],
                                   "response_format": {"type": "json_object"}, "max_completion_tokens": 2000})
            if r.status_code == 200:
                return json.loads(r.json()["choices"][0]["message"]["content"])
            await asyncio.sleep(2 ** attempt)
    return {"score": 0, "success": False, "reason": "judge failed"}


async def main():
    user_id = os.environ["AB_USER_ID"]
    rows = []
    with open(OUT, "w") as out:
        for task in TASKS:
            for mode in MODES:
                r = await run_one(task, mode, user_id)
                r.update(await judge(task, r["output"] if r["status"] == "completed" else f"[{r['status']}] {r['error']}"))
                rows.append(r)
                out.write(json.dumps(r) + "\n"); out.flush()
                print(f"{mode:6s} {r['status']:16s} score={r['score']:>2} steps={r['steps']:>3} credits={r['credits']:>5} "
                      f"{r['seconds']:>6}s | {task[:60]}", flush=True)
    print("\n=== executor A/B ===")
    for mode in MODES:
        rs = [r for r in rows if r["mode"] == mode]
        n = len(rs)
        print(f"  {mode:6s} success {sum(bool(r.get('success')) for r in rs)}/{n}  mean score {sum(r['score'] for r in rs)/n:.2f}  "
              f"completed {sum(r['status']=='completed' for r in rs)}/{n}  mean steps {sum(r['steps'] for r in rs)/n:.1f}  "
              f"credits total {sum(r['credits'] for r in rs)}  mean time {sum(r['seconds'] for r in rs)/n:.0f}s")


asyncio.run(main())
