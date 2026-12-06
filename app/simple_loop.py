"""The agent run loop: one model, the agent's prompt and tools, native tool calling, sensible limits.

Replaces the legacy executor loop (JSON "actions" through seven gates; 2 of 5 production runs looped
to the 250-iteration cap). Same contract as before, so schedules, triggers, the API, the approve
button and the UI keep working:
  - AgentSession: status running → completed | failed | waiting_approval | cancelled; final_output,
    error_message, loop_count, total_tokens_used, completed_at
  - AgentStep rows: one per tool call (step_type "tool_call") and one for the final answer ("respond")
  - billing: reserve → settle per model call (kind "llm", measured usage), exactly as before
  - approvals: governed agents pause before irreversible actions (step approval_status "pending");
    after approval, the resumed run executes the approved call first.
Limits: steps (MAX_LOOP_ITERATIONS, default 40, per-agent safety_config.max_loops), credits per run
(safety_config.max_credits_per_run, default AGENT_MAX_CREDITS_PER_RUN), wall clock
(SAFETY_TIMEOUT_SECONDS), and repeat detection (the same call 3 times ends the run).
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import time
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from sqlalchemy import select

from . import billing_client
from .config import settings
from .models import AgentStep

logger = logging.getLogger(__name__)

MAX_CREDITS_PER_RUN = int(os.getenv("AGENT_MAX_CREDITS_PER_RUN", "1500"))
MAX_REPEAT_CALLS = 3
TOOL_RESULT_CHARS = int(os.getenv("AGENT_TOOL_RESULT_CHARS", "3500"))   # what one tool result may add to the context
OLD_RESULT_CHARS = 600   # tool results already used in an earlier step shrink to this, so context doesn't snowball
DEFAULT_TOOLS = ["web_search", "news_search", "fetch_url", "read_webpage", "read_many_pages", "wikipedia",
                 "memory_read", "memory_write", "memory_search", "get_current_time", "weather", "send_email",
                 "generate_image", "scrape_page"]
TOOL_ALIASES = {"read_url": "fetch_url", "browse": "fetch_url", "search": "web_search", "remember": "memory_write"}
# Irreversible or public actions: governed agents ask first (unless pre-approved in allowed_actions).
NEEDS_APPROVAL = re.compile(r"delete|kill|git_push|git_merge|github_(commit|create_repo|upload_file|pull_request)|"
                            r"create_rabbit_(post|comment)|twitter_x|linkedin|stop_run|deploy|payment|transfer|"
                            r"present_billing_offer", re.I)
_ALIAS = {"chatgpt": "openai", "gpt": "openai", "google": "gemini", "claude": "anthropic", "gemini": "google"}
_ENV_KEYS = {"groq": "GROQ_API_KEY", "openai": "OPENAI_API_KEY", "anthropic": "ANTHROPIC_API_KEY",
             "google": "GOOGLE_API_KEY", "mistral": "MISTRAL_API_KEY", "cohere": "COHERE_API_KEY"}

RULES = """You are an autonomous agent running on the Resonant Genesis platform. No one is watching this run, so
don't ask questions: make reasonable assumptions and state them in your final answer.
- Use your tools to accomplish the goal. Call tools first; don't narrate plans.
- Be efficient: most tasks finish in under 15 tool calls. Don't repeat a call that already returned a result.
- If a tool fails, try a different approach once; if it still fails, finish with what you have and say what failed.
- Never invent results: only report what tools returned.
- Never use emoji.
- When done, reply WITHOUT calling a tool. That reply is the deliverable the user will read: complete, well
  organized, with sources/links when you used the web."""


def _resolve_model(agent) -> tuple[Optional[str], Optional[str]]:
    """Provider + model from the agent config (same rules as the legacy executor)."""
    provider = (getattr(agent, "provider", None) or "").lower()
    preferred = _ALIAS.get(provider, provider) or None
    model = agent.model or None
    if model and "/" in model:
        prefix, rest = model.split("/", 1)
        prefix = _ALIAS.get(prefix.lower(), prefix.lower())
        if not preferred and prefix in _ENV_KEYS:
            preferred = prefix
        if preferred and preferred != "tokenrouter" and prefix == preferred:
            model = rest
    if preferred and preferred != "tokenrouter" and preferred in _ENV_KEYS and not os.getenv(_ENV_KEYS[preferred]):
        preferred, model = "tokenrouter", None
    return preferred, model


CORE_TOOLS = ["web_search", "fetch_url"]
MAX_SMART_TOOLS = int(os.getenv("AGENT_MAX_SMART_TOOLS", "8"))


async def _tool_defs(agent, goal: str) -> tuple[List[Dict[str, Any]], set]:
    """The tools the model sees (with full schemas, so it calls them correctly).
    Agents with an explicit tool list get exactly that list. 'Smart' agents get the tool classifier's best
    matches for the goal plus web search/fetch (about 8 tools, not all 219: schemas cost tokens on every call)."""
    from .rg_tool_registry.builtin_tools import build_registry
    registry = {t.name: t for t in build_registry().get_all()}
    blocked = set(agent.blocked_actions or [])
    if agent.tools:
        wanted = [TOOL_ALIASES.get(n, n) for n in agent.tools]
    else:
        wanted = []
        try:
            import asyncio
            from .tool_classifier import tool_classifier
            top = await asyncio.wait_for(tool_classifier.predict_top_n(
                goal=goal, n=MAX_SMART_TOOLS + 4, user_id=str(agent.user_id) if agent.user_id else None), timeout=5.0)
            wanted = [t for t, _ in top]
        except Exception as e:
            logger.info("tool classifier unavailable (%s); using the default tool set", type(e).__name__)
        wanted = CORE_TOOLS + [t for t in wanted if t in registry] or DEFAULT_TOOLS
        wanted = list(dict.fromkeys(wanted))[:MAX_SMART_TOOLS] if len(wanted) > 2 else DEFAULT_TOOLS
    names = [n for n in dict.fromkeys(wanted) if n in registry and n not in blocked]
    return [registry[n].to_openai() for n in names], set(names)


def _needs_approval(agent, tool: str) -> bool:
    if (getattr(agent, "mode", None) or "governed") == "unbounded":
        return False
    if tool in set(agent.allowed_actions or []):
        return False
    return bool(NEEDS_APPROVAL.search(tool))


def _limits(agent) -> tuple[int, int]:
    sc = agent.safety_config if isinstance(agent.safety_config, dict) else {}
    loops = sc.get("max_loops") if isinstance(sc.get("max_loops"), int) and sc["max_loops"] >= 1 else settings.MAX_LOOP_ITERATIONS
    credits = sc.get("max_credits_per_run") if isinstance(sc.get("max_credits_per_run"), int) and sc["max_credits_per_run"] > 0 \
        else MAX_CREDITS_PER_RUN
    return min(int(loops), 2000), int(credits)


def _clip(result: Any, limit: int = 8000) -> str:
    s = result if isinstance(result, str) else json.dumps(result, default=str)
    return s if len(s) <= limit else s[:limit] + "…(truncated)"


def _call_key(name: str, args: Dict[str, Any]) -> str:
    return hashlib.sha256(f"{name}:{json.dumps(args, sort_keys=True, default=str)}".encode()).hexdigest()[:16]


async def _finish(session, db, status: str, output: Optional[str] = None, error: Optional[str] = None) -> Dict[str, Any]:
    session.status = status
    if output is not None:
        session.final_output = output
    if error:
        session.error_message = error[:2000]
    session.completed_at = datetime.utcnow()
    await db.commit()
    return {"status": status, **({"output": output} if output is not None else {}), **({"error": error} if error else {})}


async def run(executor, session, agent, db, resume_history: Optional[list] = None) -> Dict[str, Any]:
    goal = (session.current_goal or "").strip()
    if len(goal) < 3:
        return await _finish(session, db, "failed", error="Goal is empty or too short. Please provide a specific task.")
    started = time.time()
    max_steps, max_credits = _limits(agent)
    tools, tool_names = await _tool_defs(agent, goal)
    provider, model = _resolve_model(agent)
    billing_user = executor._billing_user(session)
    user_keys = await executor._fetch_user_byok_keys(str(session.user_id)) if session.user_id else None

    context = {k: v for k, v in (session.context or {}).items() if not str(k).startswith("_")
               and k not in ("is_superuser", "unlimited_credits", "user_role")}
    system = "\n\n".join(p for p in [
        (agent.system_prompt or "").strip(),
        f"YOUR AGENT: {agent.name}" + (f" — {agent.description}" if agent.description else ""),
        RULES,
        f"NOW: {datetime.now(timezone.utc).strftime('%A, %B %d, %Y %H:%M UTC')}",
    ] if p)
    user_msg = f"GOAL:\n{goal}" + (f"\n\nCONTEXT:\n{_clip(context, 3000)}" if context else "")
    messages: List[Dict[str, Any]] = [{"role": "system", "content": system}, {"role": "user", "content": user_msg}]

    # Resuming (after an approval, or continuing a finished run): replay prior tool results as context.
    steps = (await db.execute(select(AgentStep).where(AgentStep.session_id == session.id)
                              .order_by(AgentStep.step_number))).scalars().all()
    prior = [s for s in steps if s.step_type == "tool_call" and s.tool_output is not None]
    if prior or resume_history:
        lines = [f"- {s.tool_name}({_clip(s.tool_input, 300)}) → {_clip(s.tool_output, 600)}" for s in prior[-12:]]
        if not lines and resume_history:
            lines = [f"- {h.get('tool_name') or h.get('action')}: {_clip(h.get('result') or h.get('response') or '', 600)}"
                     for h in resume_history[-12:]]
        messages.append({"role": "user", "content": "WORK ALREADY DONE IN THIS RUN (don't redo it):\n" + "\n".join(lines)})
    # Approved/rejected calls waiting from a paused run: run (or decline) them before thinking again.
    for s in steps:
        if s.required_approval and s.approval_status in ("approved", "rejected") and s.tool_output is None and s.tool_name:
            if s.approval_status == "approved":
                res = await executor._execute_tool(s.tool_name, s.tool_input or {}, session)
                s.tool_output = res if isinstance(res, dict) else {"result": res}
                note = f"The user APPROVED {s.tool_name}; result: {_clip(res, 1500)}"
            else:
                s.tool_output = {"rejected": True}
                note = f"The user REJECTED {s.tool_name}({_clip(s.tool_input, 300)}). Don't try it again; finish another way."
            messages.append({"role": "user", "content": note})
    session.status = "running"
    await db.commit()

    credits_used = int((session.context or {}).get("_credits_used_total", 0) or 0)
    seen: Dict[str, int] = {}
    step_no = max([s.step_number for s in steps] + [0])
    while True:
        await db.refresh(session)
        if session.status in ("cancelled", "paused"):
            return {"status": session.status}
        if session.loop_count >= max_steps:
            return await _finish(session, db, "failed", error=f"Stopped after {max_steps} steps without finishing "
                                 f"(raise safety_config.max_loops if this agent needs more).")
        if time.time() - started > settings.SAFETY_TIMEOUT_SECONDS:
            return await _finish(session, db, "failed", error="Stopped: run time limit reached.")
        if credits_used >= max_credits:
            return await _finish(session, db, "failed", error=f"Stopped: this run reached its {max_credits}-credit budget "
                                 f"(safety_config.max_credits_per_run).")

        hold = None
        if billing_user:
            try:
                hold = await billing_client.reserve(billing_user, 300, "agent_llm", f"{session.id}:{session.loop_count}",
                                                    {"session_id": str(session.id), "step": session.loop_count,
                                                     "agent_id": str(agent.id)})
            except billing_client.InsufficientCredits:
                return await _finish(session, db, "failed", error="Credits exhausted. Top up or change plan to continue.")
            except billing_client.BillingUnavailable:
                return await _finish(session, db, "failed", error="Billing is temporarily unavailable; stopped before spending.")
        try:
            from .executor import _llm_client
            resp = await _llm_client.complete({"messages": messages, "provider": provider, "model": model,
                                               "temperature": agent.temperature if agent.temperature is not None else 0.5,
                                               "max_tokens": min(agent.max_tokens or 8192, 16384),
                                               "tools": tools or None}, user_keys=user_keys)
        except Exception as e:
            if hold:
                await billing_client.release(hold)
            return await _finish(session, db, "failed", error=f"Model call failed: {str(e)[:300]}")
        usage = resp.usage or {}
        if hold:
            settled = await billing_client.settle(hold, usage={
                "kind": "llm", "provider": resp.provider, "model": resp.model,
                "prompt_tokens": usage.get("prompt_tokens", 0), "completion_tokens": usage.get("completion_tokens", 0),
                "cached_tokens": int(usage.get("cached_tokens") or (usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0),
                "key_source": getattr(resp, "key_source", "platform")},
                description=f"Agent step {session.loop_count} ({resp.model})") if usage else \
                await billing_client.settle(hold, credits=300)
            credits_used += int((settled or {}).get("charged", 0))
            session.context = {**(session.context or {}), "_credits_used_total": credits_used}
        session.loop_count = (session.loop_count or 0) + 1
        session.total_tokens_used = (session.total_tokens_used or 0) + int(usage.get("total_tokens", 0) or 0)

        calls = list(resp.tool_calls or [])
        if not calls:
            text = (resp.content or "").strip()
            if not text:
                return await _finish(session, db, "failed", error="The model returned an empty answer.")
            step_no += 1
            db.add(AgentStep(session_id=session.id, step_number=step_no, step_type="respond",
                             output_data={"response": text}, tokens_used=int(usage.get("total_tokens", 0) or 0)))
            return await _finish(session, db, "completed", output=executor._format_final_output(text))

        messages.append({"role": "assistant", "content": resp.content or None, "tool_calls": [
            {"id": c.id, "type": "function", "function": {"name": c.name, "arguments": c.arguments or "{}"}} for c in calls]})
        for c in calls:
            try:
                args = json.loads(c.arguments or "{}")
            except json.JSONDecodeError:
                args = {}
            name = TOOL_ALIASES.get(c.name, c.name)
            step_no += 1
            step = AgentStep(session_id=session.id, step_number=step_no, step_type="tool_call", tool_name=name,
                             tool_input=args, reasoning=(resp.content or None))
            db.add(step)
            key = _call_key(name, args)
            seen[key] = seen.get(key, 0) + 1
            if name not in tool_names:
                result: Any = {"error": f"tool '{name}' is not available to this agent"}
            elif seen[key] >= MAX_REPEAT_CALLS:
                step.tool_output = {"error": "repeated call"}
                await db.commit()
                return await _finish(session, db, "failed", error=f"Stopped: the agent kept repeating {name} with the same input.")
            elif _needs_approval(agent, name):
                step.required_approval = True
                step.approval_status = "pending"
                step.output_data = {"waiting_approval": True, "reason": f"{name} is irreversible or public"}
                session.status = "waiting_approval"
                await db.commit()
                return {"status": "waiting_approval", "step_id": str(step.id)}
            else:
                t0 = time.time()
                result = await executor._execute_tool(name, args, session)
                step.duration_ms = int((time.time() - t0) * 1000)
            step.tool_output = result if isinstance(result, dict) else {"result": result}
            messages.append({"role": "tool", "tool_call_id": c.id, "content": _clip(result, TOOL_RESULT_CHARS)})
        await db.commit()
        # Results from earlier rounds have been read already: keep a short excerpt so every later model call
        # doesn't pay for whole pages again (this roughly halves credits on research tasks).
        last_assistant = max(i for i, m in enumerate(messages) if m.get("role") == "assistant")
        for m in messages[:last_assistant]:
            if m.get("role") == "tool" and len(m.get("content") or "") > OLD_RESULT_CHARS:
                m["content"] = m["content"][:OLD_RESULT_CHARS] + "…(earlier result, shortened)"
