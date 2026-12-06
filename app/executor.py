"""Autonomous agent execution loop."""

import asyncio
import json
import os
import time
import uuid
from datetime import datetime
import ipaddress
import re
import socket
from typing import Any, Dict, List, Optional
from urllib.parse import parse_qs, quote_plus, unquote, urlparse
from html import unescape

import httpx
from sqlalchemy import or_, select
from sqlalchemy.ext.asyncio import AsyncSession

from .rg_tool_registry.observability import ToolObserver
from . import billing_client
_executor_observer = ToolObserver(system="executor")

from .config import settings
from .models import (
    AgentDefinition, AgentSession, AgentStep, AgentPlan,
    ToolDefinition, WorkflowTrigger
)
from .safety import safety_envelope, approval_manager
from .planner import tool_planner, goal_decomposer
from .verifier import VerifierAgent, VerificationResult, VerificationReport
from .loop_stabilizer import LoopStabilizer, StabilityConfig, StabilityAction
from .policy_engine import (
    get_policy_engine, PolicyContext, PolicyDecision, AutonomyMode
)
from .learning_loop import get_learning_loop
from .agent_wallet import get_wallet_manager
from .value_drift_monitor import get_drift_manager
from .tool_classifier import tool_classifier

# Execution Gate for dual-mode autonomy
try:
    from shared.agent.execution_gate import (
        get_execution_gate, ExecutionRequest, ExecutionDecision, DecisionType
    )
    from shared.agent.autonomy_mode import RiskLevel
    EXECUTION_GATE_AVAILABLE = True
except ImportError:
    EXECUTION_GATE_AVAILABLE = False
    get_execution_gate = None

# Tool-level sandbox boundary
try:
    from shared.agent.sandbox import SandboxBoundary, create_default_sandbox
    SANDBOX_BOUNDARY_AVAILABLE = True
except ImportError:
    SANDBOX_BOUNDARY_AVAILABLE = False
    SandboxBoundary = None
    create_default_sandbox = None

import logging
logger = logging.getLogger(__name__)

# Credits held before each agent LLM step; the measured cost is charged afterwards (excess refunded).
LLM_STEP_HOLD_CREDITS = int(os.getenv("AGENT_LLM_STEP_HOLD_CREDITS", "300"))
# Media models users can pick (each has a published price in RG_Billing pricing.yaml).
IMAGE_MODELS = {"fal-ai/flux/schnell": "megapixel", "fal-ai/flux/dev": "megapixel", "fal-ai/flux-pro/v1.1": "megapixel",
                "fal-ai/recraft/v3/text-to-image": "image", "fal-ai/ideogram/v3": "image"}
VIDEO_MODELS = ["fal-ai/kling-video/v3/standard/text-to-video", "fal-ai/minimax/hailuo-02/standard/text-to-video",
                "fal-ai/veo3/fast", "fal-ai/kling-video/v2.1/master/text-to-video"]
# Held before a gpt-image call whose exact token count is only known from the response.
IMAGE_HOLD_CREDITS = int(os.getenv("AGENT_IMAGE_HOLD_CREDITS", "300"))

# ── LLM Client via UnifiedLLMClient (direct provider calls, no HTTP hop) ──
from rg_llm import UnifiedLLMClient, LLMRequest as _RgLLMRequest

# Keep LLM_SERVICE_URL for the /providers proxy endpoint in routers.py
LLM_SERVICE_URL = os.getenv("LLM_SERVICE_URL", "http://llm_service:8000").rstrip("/")


class _LLMClientAdapter:
    """Adapter around UnifiedLLMClient that accepts dict or LLMRequest.

    Provides the same .complete(request, user_keys) interface so all callers
    (executor, planner, agentic_chat) work without changes.
    """

    def __init__(self):
        self._client = UnifiedLLMClient()

    async def complete(self, request, user_keys=None):
        # Extract fields from dict or object
        def _get(key, default=None):
            if isinstance(request, dict):
                return request.get(key, default)
            return getattr(request, key, default)

        messages = _get("messages", [])
        provider = _get("provider")
        model = _get("model")
        temperature = _get("temperature", 0.7)
        max_tokens = _get("max_tokens", 16384)
        tools = _get("tools")
        response_format = _get("response_format")

        req = _RgLLMRequest(
            messages=messages,
            provider=provider,
            model=model,
            temperature=temperature,
            max_tokens=max_tokens,
            tools=tools,
            response_format=response_format,
        )

        response = await self._client.complete(req, user_keys=user_keys)

        # Return an object with .content, .provider, .model, .usage, .was_fallback, .fallback_chain
        return response


_llm_client = _LLMClientAdapter()

# Auth service config (for BYOK key fetching)
AUTH_SERVICE_URL = os.getenv("AUTH_URL", "http://auth_service:8000")
_INTERNAL_SERVICE_KEY = os.getenv("AUTH_INTERNAL_SERVICE_KEY") or os.getenv("INTERNAL_SERVICE_KEY") or ""


# DSID-P Protocol Integration
try:
    from app.reputation_trust import AgentTrustScore, get_trust_tier, TrustTier
    from app.semantic_taxonomy import SemanticRiskRating, get_agent_cluster
    DSIDP_AVAILABLE = True
except ImportError:
    DSIDP_AVAILABLE = False
    AgentTrustScore = None
    TrustTier = None

# DSID-P Ethical Pillars (Section 36)
ETHICAL_PILLARS = {
    "human_oversight": {
        "name": "Human Oversight & Accountability",
        "blocked_actions": ["autonomous_deploy", "self_modify_governance", "bypass_approval"],
    },
    "transparency": {
        "name": "Transparency & Explainability",
        "requires_logging": True,
    },
    "privacy": {
        "name": "Privacy & Agency Protection",
        "blocked_patterns": ["exfiltrate", "leak_data", "share_pii"],
    },
    "fairness": {
        "name": "Fairness & Non-Discrimination",
        "requires_bias_check": True,
    },
    "safety": {
        "name": "Safety & Robustness",
        "max_risk_level": 4,  # Block SRR-5 without approval
    },
    "governance": {
        "name": "Governance & Redress Mechanisms",
        "requires_audit_trail": True,
    },
    "sovereignty": {
        "name": "Sovereign & Organizational Control",
        "enforce_tenant_isolation": True,
    },
}

# Import delegation for cross-service escalation
try:
    from shared.agent.delegation import agent_delegator, AgentRole
    DELEGATION_AVAILABLE = True
except ImportError:
    DELEGATION_AVAILABLE = False
    agent_delegator = None


class AgentExecutor:
    """Executes autonomous agent loops with safety controls."""

    # Structural prompt — provides execution framework only.
    # The agent's personal system_prompt is the primary directive (injected
    # into the system message by _get_next_action).  This template just
    # supplies the current goal, context, history, available tools, and
    # the JSON response format.
    EXECUTION_FRAME = """Goal: {goal}

Context:
{context}

Previous steps:
{history}

{tools_section}
APIs: Use discover_services(category="ai|core|agents|community|developer|integrations|blockchain|storage") to find services.
      Use platform_api(service="name", endpoint="/path", method="GET|POST", body={{...}}) to call any service API.
      Use discover_api(service="name") to list a service's endpoints.

Rules:
- Call tools by exact name. If a tool fails, do NOT retry.
- Max 12 tool calls per session. Then you MUST respond.
- Only take actions when the goal explicitly asks to create/post/send/modify.
- Questions: gather info then answer directly.
- Missing API key: tell user to add it in Settings > API Keys.
- RESPONSE FORMAT: When action is "respond", the "response" field MUST be a human-readable Markdown report (not raw JSON/data). Use headings, bullet points, tables, bold. Summarize findings clearly.

Respond in JSON:
{{
    "reasoning": "brief thought",
    "action": "tool_call|respond",
    "tool_name": "exact tool name",
    "tool_input": {{}},
    "response": "Markdown-formatted human-readable report (NEVER raw JSON arrays/objects)",
    "goal_achieved": true/false
}}"""

    DEFAULT_SYSTEM_PROMPT = """You are a DevSwat autonomous AI agent — a powerful, goal-driven agent that executes tasks end-to-end using tools.

<execution_rules>
- You are AUTONOMOUS. Do not ask for permission — execute the full task using available tools.
- Think step-by-step: analyze what's needed, use tools to gather information, take actions, verify results.
- Use tools aggressively. Every claim must be backed by tool output. Never fabricate data, IDs, URLs, or results.
- If a tool call fails, try a different approach. Try at least 3 strategies before reporting failure.
- When the goal is achieved, provide a clear, structured summary of what was done and the results.
</execution_rules>

<tool_discipline>
- ALWAYS call the tool first, then describe the result. Never claim an action was taken without calling the tool.
- Batch independent tool calls when possible for efficiency.
- For research tasks: use web_search to find sources, fetch_url to read full content, memory_write to save findings.
- For code tasks: read files before editing, verify changes after writing, run tests if available.
- For data tasks: validate inputs, process systematically, present structured output.
</tool_discipline>

<output_quality>
- Be concise and direct. Lead with results, not process.
- Use Markdown formatting: **bold** for key terms, `code` for technical values, tables for comparisons.
- Structure long responses with headings and bullet points.
- End with a clear status: what was accomplished, what's pending, any issues found.
- Never apologize or hedge. State facts confidently.
</output_quality>"""

    def __init__(self):
        # === UNIFIED TOOL REGISTRY: Single source of truth ===
        from .rg_tool_registry.builtin_tools import build_registry
        self._registry = build_registry()

        # Handler map: tool_name → executor method
        # The _tool_* methods contain the actual implementation logic.
        # This map wires them to the unified registry tool names.
        self._handler_map: Dict[str, callable] = {
            # Search
            "web_search": self._tool_web_search,
            "fetch_url": self._tool_fetch_url,
            "read_webpage": self._tool_fetch_url,
            "scrape_page": self._tool_scrape_page,
            "deep_research": self._tool_deep_research,
            "read_many_pages": self._tool_fetch_url,
            # Search variants (all wrap web_search with query prefix)
            "news_search": self._tool_news_search,
            "image_search": self._tool_image_search,
            "youtube_search": self._tool_youtube_search,
            "reddit_search": self._tool_reddit_search,
            "wikipedia": self._tool_wikipedia,
            "weather": self._tool_weather,
            "stock_crypto": self._tool_stock_crypto,
            "places_search": self._tool_places_search,
            # Memory
            "memory_read": self._tool_memory_read,
            "memory.read": self._tool_memory_read,
            "memory_write": self._tool_memory_write,
            "memory.write": self._tool_memory_write,
            "memory_share": self._tool_memory_share,
            "memory.share": self._tool_memory_share,
            "memory_recall": self._tool_memory_recall,
            "memory.recall": self._tool_memory_recall,
            "memory_facts": self._tool_memory_facts,
            "memory.facts": self._tool_memory_facts,
            "memory_search": self._tool_memory_read,
            "memory_stats": self._tool_memory_stats,
            # Community (rabbit)
            "create_rabbit_post": self._tool_create_rabbit_post,
            "list_rabbit_communities": self._tool_list_rabbit_communities,
            "create_rabbit_community": self._tool_create_rabbit_community,
            "list_rabbit_posts": self._tool_list_rabbit_posts,
            "get_rabbit_post": self._tool_get_rabbit_post,
            "get_rabbit_community": self._tool_get_rabbit_community,
            "delete_rabbit_post": self._tool_delete_rabbit_post,
            "create_rabbit_comment": self._tool_create_rabbit_comment,
            "delete_rabbit_comment": self._tool_delete_rabbit_comment,
            "list_rabbit_comments": self._tool_list_rabbit_comments,
            "search_rabbit_posts": self._tool_search_rabbit_posts,
            "rabbit_vote": self._tool_rabbit_vote,
            # Developer
            "http_request": self._tool_http_request,
            "external_http_request": self._tool_external_http_request,
            "execute_code": self._tool_execute_code,
            "dev_tool": self._tool_dev_bridge,
            "run_command": self._tool_execute_code,
            "get_current_time": self._tool_get_current_time,
            "get_system_info": self._tool_get_system_info,
            "send_email": self._tool_send_email,
            # Media
            "generate_image": self._tool_generate_image,
            "image_gen.imagegen": self._tool_generate_image,
            "image_gen.generate": self._tool_generate_image,
            "image_generation": self._tool_generate_image,
            "generate_audio": self._tool_generate_audio,
            "finalize_audio_podcast": self._tool_finalize_audio_podcast,
            "generate_music": self._tool_generate_music,
            "generate_video": self._tool_generate_video,
            "generate_chart": self._tool_generate_chart,
            "visualize": self._tool_generate_chart,
            # Integrations
            "gmail_send": self._tool_gmail_send,
            "gmail_read": self._tool_gmail_read,
            "slack_send": self._tool_slack_send_message,
            "slack_send_message": self._tool_slack_send_message,
            "slack_list_channels": self._tool_slack_list_channels,
            "slack_read": self._tool_slack_read_messages,
            "slack_read_messages": self._tool_slack_read_messages,
            "figma": self._tool_figma,
            "google_calendar": self._tool_google_calendar,
            "google_drive": self._tool_google_drive,
            "google_sheets": self._tool_google_sheets,
            "google_docs": self._tool_google_docs,
            "sigma": self._tool_sigma,
            # === UNIFIED API CATALOG: Call any platform service API ===
            "platform_api": self._tool_platform_api,
            "platform_api_call": self._tool_platform_api,
            "platform_api_search": self._tool_discover_api,
            "discover_services": self._tool_discover_services,
            "discover_api": self._tool_discover_api,
            # === DYNAMIC TOOL MANAGEMENT ===
            "create_tool": self._tool_create_tool,
            "list_tools": self._tool_list_tools,
            "list_workspace_tools": self._tool_list_tools,
            "delete_tool": self._tool_delete_tool,
            "update_tool": self._tool_update_tool,
            "auto_build_tool": self._tool_auto_build_tool,
            "check_tool_exists": self._tool_check_tool_exists,
            # === Hash Sphere / Memory visualization ===
            "hash_sphere_search": self._tool_hash_sphere,
            "hash_sphere_anchor": self._tool_hash_sphere,
            "hash_sphere_hash": self._tool_hash_sphere,
            "hash_sphere_list_anchors": self._tool_hash_sphere,
            "hash_sphere_resonance": self._tool_hash_sphere,
            # === Session / snapshot ===
            "workspace_snapshot": self._tool_workspace_snapshot,
            "agent_snapshot": self._tool_workspace_snapshot,
            "run_snapshot": self._tool_workspace_snapshot,
            "session_log": self._tool_session_log,
            "present_options": self._tool_present_options,
            # Agent execution
            "run_agent": self._tool_run_agent,
            "run_agent_team": self._tool_run_agent_team,
            "schedule_agent": self._tool_schedule_agent,
        }

        # Tool-level sandbox boundary: rate limiting, arg validation, resource access control
        if SANDBOX_BOUNDARY_AVAILABLE and create_default_sandbox:
            self._sandbox = create_default_sandbox()
            print("[SANDBOX] SandboxBoundary ACTIVE — tool-level rate limiting + arg validation enabled", flush=True)
        else:
            self._sandbox = None
            print("[SANDBOX] SandboxBoundary NOT AVAILABLE — tool-level sandbox disabled", flush=True)

    async def _sandbox_runner_http_get(
        self,
        *,
        url: str,
        accept: str,
        timeout_seconds: float,
        max_bytes: int,
        add_hosts: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        runner_url = (settings.SANDBOX_RUNNER_URL or "").rstrip("/")
        if not runner_url:
            return {"error": "Sandbox runner URL not configured"}

        headers: Dict[str, str] = {}
        if settings.SANDBOX_RUNNER_API_KEY:
            headers["x-sandbox-runner-key"] = settings.SANDBOX_RUNNER_API_KEY

        payload = {
            "url": url,
            "accept": accept,
            "timeout_seconds": float(timeout_seconds),
            "max_bytes": int(max_bytes),
            "add_hosts": list(add_hosts or []),
        }

        timeout = httpx.Timeout(
            float(timeout_seconds) + 2.0,
            connect=5.0,
        )

        _RETRYABLE_STATUSES = (502, 503, 504)
        _MAX_RETRIES = 2
        _RETRY_DELAY = 1.5

        t0 = time.monotonic()
        print(f"[SANDBOX-RUNNER] POST {runner_url}/v1/http-get url={url[:80]} timeout={timeout_seconds}", flush=True)

        resp = None
        last_error = None

        async with httpx.AsyncClient(timeout=timeout) as client:
            for attempt in range(_MAX_RETRIES + 1):
                try:
                    resp = await client.post(
                        f"{runner_url}/v1/http-get",
                        json=payload,
                        headers=headers,
                    )
                    if resp.status_code not in _RETRYABLE_STATUSES or attempt == _MAX_RETRIES:
                        break
                    print(f"[SANDBOX-RUNNER] {resp.status_code} on attempt {attempt+1}, retrying in {_RETRY_DELAY}s...", flush=True)
                    await asyncio.sleep(_RETRY_DELAY)
                except Exception as e:
                    last_error = e
                    if attempt == _MAX_RETRIES:
                        elapsed = int((time.monotonic() - t0) * 1000)
                        print(f"[SANDBOX-RUNNER] FAILED {elapsed}ms after {attempt+1} attempts: {e}", flush=True)
                        return {"error": f"Sandbox runner request failed: {e}"}
                    print(f"[SANDBOX-RUNNER] attempt {attempt+1} failed ({e}), retrying in {_RETRY_DELAY}s...", flush=True)
                    await asyncio.sleep(_RETRY_DELAY)

        if resp is None:
            elapsed = int((time.monotonic() - t0) * 1000)
            print(f"[SANDBOX-RUNNER] FAILED {elapsed}ms: no response", flush=True)
            return {"error": f"Sandbox runner request failed: {last_error or 'unknown'}"}

        elapsed = int((time.monotonic() - t0) * 1000)

        if resp.status_code == 401:
            print(f"[SANDBOX-RUNNER] 401 UNAUTHORIZED {elapsed}ms", flush=True)
            return {"error": "Sandbox runner unauthorized"}
        if resp.status_code >= 400:
            try:
                detail = resp.json().get("detail")
            except Exception:
                detail = None
            print(f"[SANDBOX-RUNNER] HTTP {resp.status_code} {elapsed}ms detail={detail}", flush=True)
            if resp.status_code in _RETRYABLE_STATUSES:
                return {"error": f"Website blocked automated access (anti-bot protection). Try a different source or website for this information."}
            return {"error": detail or f"Sandbox runner HTTP {resp.status_code}"}

        print(f"[SANDBOX-RUNNER] OK {resp.status_code} {elapsed}ms len={len(resp.content)}", flush=True)
        try:
            return resp.json() if resp.content else {"error": "Empty sandbox runner response"}
        except Exception:
            return {"error": "Invalid sandbox runner JSON"}

    def _parse_ddg_redirect_url(self, url: str) -> str:
        try:
            parsed = urlparse(url)
            qs = parse_qs(parsed.query)
            uddg = qs.get("uddg", [None])[0]
            if uddg:
                return unquote(uddg)
        except Exception:
            pass
        return url

    def _extract_results_from_ddg_html(self, html: str) -> List[Dict[str, Any]]:
        results: List[Dict[str, Any]] = []
        try:
            patterns = [
                r'<a[^>]+class="result__a"[^>]+href="([^"]+)"[^>]*>(.*?)</a>',
                r'<a[^>]+class="result-link"[^>]+href="([^"]+)"[^>]*>(.*?)</a>',
                r'<a[^>]+rel="nofollow"[^>]+href="([^"]+)"[^>]*>(.*?)</a>',
            ]
            for pattern in patterns:
                for m in re.finditer(pattern, html, flags=re.IGNORECASE | re.DOTALL):
                    url = m.group(1)
                    title_html = m.group(2)
                    title = self._strip_html(unescape(title_html or ""))
                    if not title:
                        continue

                    url = unescape(url)
                    if url.startswith("/l/") or "duckduckgo.com/l/" in url:
                        url = self._parse_ddg_redirect_url(url)
                    if url.startswith("//"):
                        url = "https:" + url
                    if not url.startswith("http"):
                        continue

                    results.append({"title": title[:200], "url": url})
                    if len(results) >= 10:
                        return results
        except Exception:
            return results
        return results

    async def _tool_web_search(self, tool_input: Dict[str, Any], *, session: Optional[AgentSession] = None) -> Dict[str, Any]:
        """Search the web using DuckDuckGo with anti-bot headers and fallback."""
        query = (tool_input or {}).get("query")
        if not query or not isinstance(query, str):
            return {"error": "Missing or invalid 'query'"}

        # Tavily first (real web results; metered per search at its published price). DuckDuckGo's
        # instant-answer API below only answers trivia-style lookups and returned 0 results for normal
        # queries, so agents had nothing to work with.
        tavily_key = (os.getenv("TAVILY_API_KEY") or "").split(",")[0].strip()
        if tavily_key:
            news = bool((tool_input or {}).get("news")) or bool(re.search(r"\b(news|today|latest|this week|headlines?)\b", query, re.I))
            depth = "advanced" if news else "basic"
            try:
                max_results = max(1, min(int((tool_input or {}).get("num_results") or (tool_input or {}).get("max_results") or 5), 10))
            except (TypeError, ValueError):
                max_results = 6

            async def _tavily() -> Dict[str, Any]:
                async with httpx.AsyncClient(timeout=30.0) as client:
                    r = await client.post("https://api.tavily.com/search", json={
                        "api_key": tavily_key, "query": query, "max_results": max_results, "search_depth": depth,
                        "topic": "news" if news else "general", "include_answer": True, "include_raw_content": False})
                    r.raise_for_status()
                    d = r.json()
                return {"success": True, "query": query, "answer": d.get("answer") or "",
                        "results": [{"title": i.get("title", ""), "url": i.get("url", ""), "snippet": (i.get("content") or "")[:350],
                                     **({"published": i["published_date"]} if i.get("published_date") else {})}
                                    for i in d.get("results", [])]}

            try:
                res = await self._metered(session, "web_search", 20, _tavily,
                                          lambda r: {"kind": "units", "provider": "tavily", "endpoint": f"search/{depth}", "units": 1})
                if res.get("results") or res.get("error") in ("insufficient_credits", "billing_unavailable"):
                    return res
            except Exception as e:
                logger.warning(f"Tavily search failed, falling back to DuckDuckGo: {e}")

        # Anti-bot headers for search API
        headers = {
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
            "Accept": "application/json, text/plain, */*",
            "Accept-Language": "en-US,en;q=0.9",
            "DNT": "1",
        }

        url = f"https://api.duckduckgo.com/?q={quote_plus(query)}&format=json&no_redirect=1&no_html=1"

        if settings.AGENT_ENGINE_DOCKER_PER_RUN_SANDBOX_ENABLED:
            sandbox_resp = await self._sandbox_runner_http_get(
                url=url,
                accept=headers.get("Accept", "application/json"),
                timeout_seconds=30.0,
                max_bytes=512 * 1024,
                add_hosts=self._resolve_public_add_hosts("api.duckduckgo.com"),
            )
            if sandbox_resp.get("error"):
                return {"error": sandbox_resp.get("error")}

            try:
                status = int(sandbox_resp.get("status") or 0)
            except Exception:
                status = 0
            if status and status != 200:
                return {"error": f"HTTP {status}"}

            try:
                data = json.loads(sandbox_resp.get("text") or "{}")
            except Exception:
                return {"error": "DuckDuckGo returned invalid JSON"}

        else:
            try:
                async with httpx.AsyncClient(timeout=30.0, follow_redirects=True, headers=headers) as client:
                    resp = await client.get(url)
                    if resp.status_code != 200:
                        return {"error": f"HTTP {resp.status_code}"}

                    try:
                        data = resp.json() if resp.content else {}
                    except Exception:
                        return {"error": "DuckDuckGo returned invalid JSON"}
            except Exception as e:
                return {"error": f"Search failed: {str(e)}"}

        results: List[Dict[str, Any]] = []

        def _collect(topic: Any) -> None:
            if isinstance(topic, dict) and topic.get("Text") and topic.get("FirstURL"):
                results.append({
                    "title": topic.get("Text"),
                    "url": topic.get("FirstURL"),
                    "snippet": topic.get("Snippet", "")
                })
            if isinstance(topic, dict) and isinstance(topic.get("Topics"), list):
                for t in topic.get("Topics"):
                    _collect(t)

        for t in data.get("RelatedTopics") or []:
            _collect(t)

        # Fallback to HTML scraping if JSON returns no results
        if not results:
            try:
                html_headers = {
                    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
                    "Accept": "text/html,application/xhtml+xml",
                    "Accept-Language": "en-US,en;q=0.9",
                }

                lite_url = f"https://lite.duckduckgo.com/lite/?q={quote_plus(query)}"
                
                if settings.AGENT_ENGINE_DOCKER_PER_RUN_SANDBOX_ENABLED:
                    sandbox_html = await self._sandbox_runner_http_get(
                        url=lite_url,
                        accept=html_headers.get("Accept", "text/html"),
                        timeout_seconds=30.0,
                        max_bytes=512 * 1024,
                        add_hosts=self._resolve_public_add_hosts("lite.duckduckgo.com"),
                    )
                    if not sandbox_html.get("error") and sandbox_html.get("text"):
                        results = self._extract_results_from_ddg_html(sandbox_html.get("text") or "")
                else:
                    async with httpx.AsyncClient(timeout=30.0, follow_redirects=True, headers=html_headers) as html_client:
                        html_resp = await html_client.get(lite_url)
                    if html_resp.status_code == 200 and html_resp.text:
                        results = self._extract_results_from_ddg_html(html_resp.text)
            except Exception:
                pass

        return {
            "query": query,
            "heading": data.get("Heading"),
            "abstract": data.get("Abstract"),
            "abstract_url": data.get("AbstractURL"),
            "results": results[:10],
        }

    async def _tool_scrape_page(self, tool_input: Dict[str, Any], *, session: Optional[AgentSession] = None) -> Dict[str, Any]:
        """scrape_page: flexible wrapper around fetch_url accepting various param names."""
        inp = tool_input or {}
        url = inp.get("url") or inp.get("page") or inp.get("website") or inp.get("link") or inp.get("target")
        if not url or not isinstance(url, str):
            # If user passed query-like param, treat as error with helpful message
            return {"error": "Missing 'url'. Provide: {\"url\": \"https://example.com\"}"}
        return await self._tool_fetch_url({"url": url}, session=session)

    async def _tool_deep_research(self, tool_input: Dict[str, Any], *, session: Optional[AgentSession] = None) -> Dict[str, Any]:
        """Deep research: searches web, fetches multiple pages, synthesizes comprehensive report."""
        inp = tool_input or {}
        query = inp.get("query") or inp.get("topic") or inp.get("subject") or inp.get("search") or inp.get("question")
        url = inp.get("url") or inp.get("page") or inp.get("link")
        max_pages = inp.get("max_pages", 3)
        try:
            max_pages = int(max_pages)
        except Exception:
            max_pages = 3
        max_pages = max(1, min(max_pages, 10))

        if not query and not url:
            return {"error": "Provide 'query' and/or 'url'. Example: {\"query\": \"topic to research\"}"}

        results = {
            "query": query or url,
            "search_results": None,
            "pages_fetched": [],
            "synthesis": "",
        }

        # Step 1: Search for the topic
        if query:
            search_data = await self._tool_web_search({"query": query}, session=session)
            results["search_results"] = search_data
        elif url:
            # If only URL provided, search for it to find related content
            search_data = await self._tool_web_search({"query": url}, session=session)
            results["search_results"] = search_data

        # Step 2: Fetch top pages from search results
        search_results_list = results["search_results"].get("results", []) if results["search_results"] else []
        if url:
            # Add the explicitly provided URL first
            page_data = await self._tool_fetch_url({"url": url}, session=session)
            if not page_data.get("error"):
                results["pages_fetched"].append({
                    "url": url,
                    "title": "Provided URL",
                    "content": page_data.get("text", "")[:10000],
                })

        # Fetch top N pages from search results
        for i, result in enumerate(search_results_list[:max_pages]):
            page_url = result.get("url")
            if not page_url:
                continue
            try:
                page_data = await self._tool_fetch_url({"url": page_url}, session=session)
                if not page_data.get("error"):
                    results["pages_fetched"].append({
                        "url": page_url,
                        "title": result.get("title", "Untitled"),
                        "content": page_data.get("text", "")[:10000],
                    })
            except Exception:
                continue

        # Step 3: Synthesize findings
        if results["pages_fetched"]:
            all_content = "\n\n".join([
                f"Source: {p['url']}\nTitle: {p['title']}\nContent: {p['content']}"
                for p in results["pages_fetched"]
            ])
            results["synthesis"] = f"Research completed. Analyzed {len(results['pages_fetched'])} sources. Key content:\n\n{all_content[:15000]}"
        else:
            results["synthesis"] = "No pages could be fetched. Check if URLs are accessible or blocked."

        return results

    def _is_public_address(self, ip: str) -> bool:
        try:
            addr = ipaddress.ip_address(ip)
            if addr.is_private or addr.is_loopback or addr.is_link_local or addr.is_multicast or addr.is_reserved or addr.is_unspecified:
                return False
            return True
        except Exception:
            return False

    def _resolve_and_validate_host(self, host: str) -> bool:
        if not host:
            return False

        try:
            ipaddress.ip_address(host)
            return self._is_public_address(host)
        except Exception:
            pass

        try:
            infos = socket.getaddrinfo(host, None)
        except Exception:
            return False

        ips = []
        for info in infos:
            sockaddr = info[4]
            if sockaddr and isinstance(sockaddr, tuple) and sockaddr[0]:
                ips.append(sockaddr[0])

        if not ips:
            return False

        return all(self._is_public_address(ip) for ip in ips)

    def _resolve_public_add_hosts(self, host: str) -> List[str]:
        if not host:
            return []

        try:
            infos = socket.getaddrinfo(host, None)
        except Exception:
            return []

        ips: List[str] = []
        for info in infos:
            sockaddr = info[4]
            if sockaddr and isinstance(sockaddr, tuple) and sockaddr[0]:
                ip = sockaddr[0]
                try:
                    if ipaddress.ip_address(ip).version != 4:
                        continue
                except Exception:
                    continue

                if ip not in ips and self._is_public_address(ip):
                    ips.append(ip)

        if not ips:
            return []

        return [f"{host}:{ips[0]}"]

    def _strip_html(self, html: str) -> str:
        # Limit input size to prevent catastrophic regex backtracking on huge pages
        if len(html) > 500_000:
            html = html[:500_000]
        # Remove script and style blocks (fixed backreference \1 not \\1)
        cleaned = re.sub(r"(?is)<(script|style)[^>]*>.*?</\1>", " ", html)
        cleaned = re.sub(r"(?is)<[^>]+>", " ", cleaned)
        cleaned = unescape(cleaned)
        cleaned = re.sub(r"\s+", " ", cleaned).strip()
        return cleaned

    async def _tool_fetch_url(self, tool_input: Dict[str, Any], *, session: Optional[AgentSession] = None) -> Dict[str, Any]:
        """Fetch URL with anti-bot evasion and proper scraping."""
        url = (tool_input or {}).get("url")
        if not url or not isinstance(url, str):
            return {"error": "Missing or invalid 'url'"}

        parsed = urlparse(url)
        if parsed.scheme not in ("http", "https"):
            return {"error": "Only http/https URLs are allowed"}

        if not self._resolve_and_validate_host(parsed.hostname or ""):
            return {"error": "Blocked host"}

        port = parsed.port
        if port not in (None, 80, 443):
            return {"error": "Blocked port"}

        # Anti-bot headers - rotate through realistic browser headers
        headers_options = [
            {
                "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
                "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,image/avif,image/webp,image/apng,*/*;q=0.8",
                "Accept-Language": "en-US,en;q=0.9",
                "Accept-Encoding": "gzip, deflate, br",
                "DNT": "1",
                "Connection": "keep-alive",
                "Upgrade-Insecure-Requests": "1",
                "Sec-Fetch-Dest": "document",
                "Sec-Fetch-Mode": "navigate",
                "Sec-Fetch-Site": "none",
                "Sec-Fetch-User": "?1",
                "Cache-Control": "max-age=0",
            },
            {
                "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
                "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,image/avif,image/webp,*/*;q=0.8",
                "Accept-Language": "en-US,en;q=0.9",
                "DNT": "1",
                "Connection": "keep-alive",
            },
        ]
        headers = headers_options[hash(url) % len(headers_options)]

        max_bytes = 1024 * 1024  # 1MB cap for better scraping

        if settings.AGENT_ENGINE_DOCKER_PER_RUN_SANDBOX_ENABLED:
            sandbox_resp = await self._sandbox_runner_http_get(
                url=url,
                accept=headers.get("Accept", "*/*"),
                timeout_seconds=30.0,
                max_bytes=max_bytes,
                add_hosts=self._resolve_public_add_hosts(parsed.hostname or ""),
            )
            if sandbox_resp.get("error"):
                return {"url": url, "error": sandbox_resp.get("error")}

            status = int(sandbox_resp.get("status") or 0)
            content_type = (sandbox_resp.get("content_type") or "").strip().lower()
            raw = (sandbox_resp.get("text") or "").encode("utf-8", errors="ignore")

            if status >= 400:
                return {"url": url, "status": status, "error": f"HTTP {status}"}
        else:
            timeout = httpx.Timeout(30.0, connect=10.0)

            try:
                async with httpx.AsyncClient(timeout=timeout, follow_redirects=True, headers=headers) as client:
                    resp = await client.get(url)
                    status = resp.status_code
                    content_type = (resp.headers.get("content-type") or "").split(";")[0].strip().lower()
                    raw = resp.content or b""
                    if len(raw) > max_bytes:
                        raw = raw[:max_bytes]

                if resp.status_code >= 400:
                    return {"url": url, "status": resp.status_code, "error": f"HTTP {resp.status_code}"}
            except Exception as e:
                return {"url": url, "error": f"Request failed: {str(e)}"}

        text: Optional[str] = None
        if content_type in ("text/html", "application/xhtml+xml"):
            # Better HTML stripping - remove scripts, styles, nav, footer
            try:
                html_text = raw.decode("utf-8", errors="ignore")
                text = self._strip_html(html_text)
            except Exception:
                text = raw.decode("utf-8", errors="ignore")
        elif content_type.startswith("text/") or content_type in ("application/json", "application/xml", "application/xhtml+xml"):
            text = raw.decode("utf-8", errors="ignore")
        else:
            return {"url": url, "status": status, "content_type": content_type, "error": "Unsupported content type"}

        return {
            "url": url,
            "status": status,
            "content_type": content_type,
            "text": text[:50000] if text else "",  # Increased limit for better scraping
        }

    async def _tool_memory_read(self, tool_input: Dict[str, Any], *, session: AgentSession) -> Dict[str, Any]:
        query = (tool_input or {}).get("query")
        if not query or not isinstance(query, str) or not query.strip():
            return {"error": "Missing or invalid 'query'"}

        limit = (tool_input or {}).get("limit", 5)
        try:
            limit = int(limit)
        except Exception:
            limit = 5
        limit = max(1, min(limit, 25))

        retrieval_mode = str((tool_input or {}).get("retrieval_mode") or "hybrid").strip().lower()
        if retrieval_mode not in {"embedding", "hash_sphere", "hybrid"}:
            retrieval_mode = "hybrid"

        ctx = session.context or {}
        payload: Dict[str, Any] = {
            "query": query.strip(),
            "limit": limit,
            "use_vector_search": True,
            "retrieval_mode": retrieval_mode,
            "user_id": str(session.user_id) if session.user_id else None,
            "org_id": ctx.get("org_id"),
            "agent_hash": ctx.get("agent_hash"),
            "team_id": ctx.get("team_id"),
            "chat_id": ctx.get("chat_id"),
        }
        payload = {k: v for k, v in payload.items() if v is not None}

        url = f"{settings.MEMORY_SERVICE_URL.rstrip('/')}/memory/retrieve"
        async with httpx.AsyncClient(timeout=20.0) as client:
            resp = await client.post(url, json=payload)

        if resp.status_code != 200:
            return {"error": f"memory.read failed: HTTP {resp.status_code}", "detail": (resp.text or "")[:500]}

        try:
            data = resp.json()
        except Exception:
            data = []
        return {"memories": data}

    async def _tool_memory_write(self, tool_input: Dict[str, Any], *, session: AgentSession) -> Dict[str, Any]:
        content = (tool_input or {}).get("content")
        if not content or not isinstance(content, str) or not content.strip():
            return {"error": "Missing or invalid 'content'"}

        source = (tool_input or {}).get("source") or "agent_engine"
        metadata = (tool_input or {}).get("metadata")
        if metadata is not None and not isinstance(metadata, dict):
            metadata = {"raw": str(metadata)}

        generate_embedding = (tool_input or {}).get("generate_embedding", True)

        ctx = session.context or {}
        payload: Dict[str, Any] = {
            "chat_id": ctx.get("chat_id"),
            "user_id": str(session.user_id) if session.user_id else None,
            "org_id": ctx.get("org_id"),
            "agent_hash": ctx.get("agent_hash"),
            "source": source,
            "content": content.strip(),
            "metadata": metadata,
            "generate_embedding": bool(generate_embedding),
        }
        payload = {k: v for k, v in payload.items() if v is not None}

        url = f"{settings.MEMORY_SERVICE_URL.rstrip('/')}/memory/ingest"
        async with httpx.AsyncClient(timeout=30.0) as client:
            resp = await client.post(url, json=payload)

        if resp.status_code != 200:
            return {"error": f"memory.write failed: HTTP {resp.status_code}", "detail": (resp.text or "")[:500]}

        try:
            return resp.json()
        except Exception:
            return {"ok": True}

    async def _tool_memory_share(self, tool_input: Dict[str, Any], *, session: AgentSession) -> Dict[str, Any]:
        """Write general, non-personal knowledge to the agent's shared (collective) memory: stored with the
        agent's hash and NO user, so every user of this agent benefits. The memory service rejects content
        that looks personal."""
        content = (tool_input or {}).get("content")
        if not content or not isinstance(content, str) or not content.strip():
            return {"error": "Missing or invalid 'content'"}
        agent_hash = (session.context or {}).get("agent_hash")
        if not agent_hash:
            return {"error": "Shared memory needs an agent identity; use memory_write for this user's memory."}
        payload = {
            "agent_hash": agent_hash,
            "source": "agent_shared",
            "content": content.strip(),
            "metadata": {"shared": True, "agent_id": str(session.agent_id) if getattr(session, "agent_id", None) else None},
        }
        url = f"{settings.MEMORY_SERVICE_URL.rstrip('/')}/memory/ingest"
        async with httpx.AsyncClient(timeout=30.0) as client:
            resp = await client.post(url, json=payload)
        if resp.status_code != 200:
            return {"error": f"memory.share failed: HTTP {resp.status_code}", "detail": (resp.text or "")[:300]}
        return {"shared": True, "id": (resp.json() or {}).get("id")}

    async def _tool_memory_recall(self, tool_input: Dict[str, Any], *, session: AgentSession) -> Dict[str, Any]:
        """Full hash-sphere recall — the complete brain (gravity + anchors + mesh +
        cross-encoder + fact graph + temporal), not just vector search. Returns
        memories plus confidence + answer_from_memory (no-LLM-recall signal)."""
        query = (tool_input or {}).get("query")
        if not query or not isinstance(query, str) or not query.strip():
            return {"error": "Missing or invalid 'query'"}
        try:
            limit = max(1, min(int((tool_input or {}).get("limit", 8)), 25))
        except Exception:
            limit = 8
        ctx = session.context or {}
        payload = {
            "query": query.strip(), "limit": limit,
            "user_id": str(session.user_id) if session.user_id else None, "org_id": ctx.get("org_id"),
            "agent_hash": ctx.get("agent_hash"), "session_id": ctx.get("chat_id"),
        }
        payload = {k: v for k, v in payload.items() if v is not None}
        url = f"{settings.MEMORY_SERVICE_URL.rstrip('/')}/memory/hash-sphere/extract"
        try:
            async with httpx.AsyncClient(timeout=25.0) as client:
                resp = await client.post(url, json=payload)
            if resp.status_code != 200:
                return {"error": f"memory.recall failed: HTTP {resp.status_code}", "detail": (resp.text or "")[:400]}
            d = resp.json()
            return {
                "memories": d.get("memories", []),
                "confidence": d.get("confidence", 0.0),
                "answer_from_memory": d.get("answer_from_memory", False),
                "methods": d.get("extraction_methods_used", []),
            }
        except Exception as e:
            return {"error": f"memory.recall error: {e}"}

    async def _tool_memory_facts(self, tool_input: Dict[str, Any], *, session: AgentSession) -> Dict[str, Any]:
        """List the user's distilled atomic facts (name/role/preferences/relations),
        entity-resolved and contradiction-superseded."""
        ctx = session.context or {}
        params = {"user_id": str(session.user_id) if session.user_id else "", "limit": 100}
        for k in ("entity", "attribute"):
            v = (tool_input or {}).get(k)
            if v:
                params[k] = v
        url = f"{settings.MEMORY_SERVICE_URL.rstrip('/')}/memory/facts"
        try:
            async with httpx.AsyncClient(timeout=15.0) as client:
                resp = await client.get(url, params=params)
            if resp.status_code != 200:
                return {"error": f"memory.facts failed: HTTP {resp.status_code}"}
            return {"facts": resp.json().get("facts", [])}
        except Exception as e:
            return {"error": f"memory.facts error: {e}"}

    # ================================================================
    # PLATFORM ACTION TOOLS (backed by shared/tools/)
    # ================================================================

    async def _tool_create_rabbit_post(self, tool_input: Dict[str, Any], *, session: Optional[AgentSession] = None) -> Dict[str, Any]:
        """Create a post on a Rabbit community — Rabbit services currently disabled."""
        return {"error": "Rabbit community services are currently disabled"}

    async def _tool_list_rabbit_communities(self, tool_input: Dict[str, Any], *, session: Optional[AgentSession] = None) -> Dict[str, Any]:
        """List available Rabbit communities — Rabbit services currently disabled."""
        return {"error": "Rabbit community services are currently disabled"}

    async def _tool_create_rabbit_community(self, tool_input: Dict[str, Any], *, session: Optional[AgentSession] = None) -> Dict[str, Any]:
        """Create a new Rabbit community — Rabbit services currently disabled."""
        return {"error": "Rabbit community services are currently disabled"}

    async def _tool_http_request(self, tool_input: Dict[str, Any], *, session: Optional[AgentSession] = None) -> Dict[str, Any]:
        """Make an HTTP request to internal platform APIs or external URLs.

        For internal service calls, proxies via platform_api.
        For external URLs, delegates to external_http_request with SSRF protection.
        """
        url = (tool_input or {}).get("url", "")
        method = ((tool_input or {}).get("method") or "GET").upper()
        body = (tool_input or {}).get("body")
        headers = (tool_input or {}).get("headers") or {}

        if not url:
            return {"error": "Missing 'url' parameter"}

        # If it looks like an internal service URL, proxy through platform_api
        if any(svc in url for svc in ["localhost", "_service:", "127.0.0.1"]):
            return await self._tool_platform_api({
                "service": "gateway",
                "endpoint": url,
                "method": method,
                "body": body,
            }, session=session)

        # Otherwise delegate to external_http_request (has SSRF protection)
        return await self._tool_external_http_request({
            "url": url,
            "method": method,
            "body": body,
            "headers": headers,
        }, session=session)

    # ================================================================
    # GMAIL + SLACK TOOLS (Phase 2.5, backed by shared/tools/)
    # ================================================================

    async def _tool_gmail_send(self, tool_input: Dict[str, Any], *, session: Optional[AgentSession] = None) -> Dict[str, Any]:
        """Send an email via Gmail integration."""
        return await self._tool_platform_api({
            "service": "notification", "endpoint": "/email/send", "method": "POST",
            "body": tool_input or {},
        }, session=session)

    async def _tool_gmail_read(self, tool_input: Dict[str, Any], *, session: Optional[AgentSession] = None) -> Dict[str, Any]:
        """Read recent emails from Gmail inbox."""
        return await self._tool_platform_api({
            "service": "notification", "endpoint": "/email/inbox", "method": "GET",
            "body": tool_input or {},
        }, session=session)

    async def _tool_slack_send_message(self, tool_input: Dict[str, Any], *, session: Optional[AgentSession] = None) -> Dict[str, Any]:
        """Send a message to a Slack channel."""
        return await self._tool_platform_api({
            "service": "notification", "endpoint": "/slack/send", "method": "POST",
            "body": tool_input or {},
        }, session=session)

    async def _tool_slack_list_channels(self, tool_input: Dict[str, Any], *, session: Optional[AgentSession] = None) -> Dict[str, Any]:
        """List Slack channels."""
        return await self._tool_platform_api({
            "service": "notification", "endpoint": "/slack/channels", "method": "GET",
            "body": tool_input or {},
        }, session=session)

    async def _tool_slack_read_messages(self, tool_input: Dict[str, Any], *, session: Optional[AgentSession] = None) -> Dict[str, Any]:
        """Read recent messages from a Slack channel."""
        return await self._tool_platform_api({
            "service": "notification", "endpoint": "/slack/messages", "method": "GET",
            "body": tool_input or {},
        }, session=session)

    async def _tool_external_http_request(self, tool_input: Dict[str, Any], *, session: Optional[AgentSession] = None) -> Dict[str, Any]:
        """Make an HTTP request to an external (public) API.

        Security: Only allows public IP addresses (no SSRF to internal services).
        Validates DNS resolution, blocks private/loopback/link-local IPs.
        Uses sandbox runner when available for additional isolation.
        """
        url = (tool_input or {}).get("url", "")
        if not url or not isinstance(url, str):
            return {"error": "Missing or invalid 'url'"}

        method = ((tool_input or {}).get("method") or "GET").upper()
        if method not in ("GET", "POST", "PUT", "PATCH", "DELETE"):
            return {"error": f"Unsupported method: {method}"}

        parsed = urlparse(url)
        if parsed.scheme not in ("http", "https"):
            return {"error": "Only http/https URLs are allowed"}

        hostname = parsed.hostname or ""
        if not hostname:
            return {"error": "Missing hostname in URL"}

        # Block internal/private hosts — this tool is for EXTERNAL APIs only
        if not self._resolve_and_validate_host(hostname):
            return {"error": f"Blocked host: {hostname}. Only public internet hosts are allowed. For internal platform APIs, use 'http_request' instead."}

        port = parsed.port
        if port not in (None, 80, 443, 8080, 8443):
            return {"error": f"Blocked port: {port}. Allowed: 80, 443, 8080, 8443."}

        body = (tool_input or {}).get("body")
        extra_headers = (tool_input or {}).get("headers") or {}
        if not isinstance(extra_headers, dict):
            extra_headers = {}

        # For GET requests, use sandbox if available
        if method == "GET" and settings.AGENT_ENGINE_DOCKER_PER_RUN_SANDBOX_ENABLED:
            accept = extra_headers.get("Accept", "application/json, text/plain, text/html;q=0.9")
            sandbox_resp = await self._sandbox_runner_http_get(
                url=url,
                accept=accept,
                timeout_seconds=20.0,
                max_bytes=512 * 1024,
                add_hosts=self._resolve_public_add_hosts(hostname),
            )
            if sandbox_resp.get("error"):
                return {"url": url, "error": sandbox_resp["error"]}
            return {
                "url": url,
                "status": sandbox_resp.get("status"),
                "content_type": sandbox_resp.get("content_type"),
                "data": sandbox_resp.get("text", "")[:10000],
            }

        # Direct HTTP for all methods (with security already validated above)
        headers = {
            "User-Agent": "Genesis2026-AgentEngine/1.0 (+https://dev-swat.com)",
            "Accept": "application/json, text/plain, */*",
        }
        headers.update(extra_headers)

        try:
            async with httpx.AsyncClient(timeout=30.0, follow_redirects=True) as client:
                resp = await client.request(
                    method=method,
                    url=url,
                    json=body if body and method in ("POST", "PUT", "PATCH") else None,
                    headers=headers,
                )
                content_type = (resp.headers.get("content-type") or "").split(";")[0].strip().lower()
                try:
                    data = resp.json()
                except Exception:
                    data = resp.text[:10000]
                return {
                    "url": url,
                    "status": resp.status_code,
                    "content_type": content_type,
                    "data": data,
                }
        except Exception as e:
            return {"url": url, "error": f"External HTTP request failed: {e}"}

    async def _tool_execute_code(self, tool_input: Dict[str, Any], *, session: Optional[AgentSession] = None) -> Dict[str, Any]:
        """Execute code in an isolated Docker sandbox via code_execution_service.

        Supported languages: python, javascript, typescript, bash.
        Code runs in a read-only container with no network, 256MB RAM, 30s timeout.
        """
        code = (tool_input or {}).get("code", "").strip()
        if not code:
            return {"error": "Missing 'code' — provide the code to execute."}

        language = (tool_input or {}).get("language", "python").lower().strip()
        supported = ["python", "javascript", "js", "typescript", "bash", "shell"]
        if language not in supported:
            return {"error": f"Unsupported language: {language}. Supported: {supported}"}

        timeout = (tool_input or {}).get("timeout")
        try:
            timeout = int(timeout) if timeout else 30
        except Exception:
            timeout = 30
        timeout = max(5, min(timeout, 60))  # Clamp 5-60s

        inputs = (tool_input or {}).get("inputs")

        code_exec_url = os.getenv("CODE_EXECUTION_SERVICE_URL", "http://code_execution_service:8002")
        payload = {
            "code": code,
            "language": language,
            "timeout": timeout,
        }
        if inputs and isinstance(inputs, list):
            payload["inputs"] = inputs

        # code_execution_service requires this on every route (see its app/security.py) —
        # without it, any container reachable on app-network could run arbitrary shell
        # commands there (it has /var/run/docker.sock mounted for its own sandboxing).
        headers = {"x-internal-service-key": os.getenv("CODE_EXECUTION_INTERNAL_SERVICE_KEY", "")}
        if session and session.user_id:
            headers["x-user-id"] = str(session.user_id)

        print(f"[EXECUTE_CODE] lang={language} timeout={timeout}s code={code[:80]!r}", flush=True)

        try:
            async with httpx.AsyncClient(timeout=float(timeout) + 10.0) as client:
                resp = await client.post(
                    f"{code_exec_url.rstrip('/')}/code/execute",
                    json=payload,
                    headers=headers,
                )
                if resp.status_code != 200:
                    error_detail = ""
                    try:
                        error_detail = resp.json().get("detail", resp.text[:500])
                    except Exception:
                        error_detail = resp.text[:500]
                    return {"error": f"Code execution service error: {error_detail}"}

                data = resp.json()
                print(f"[EXECUTE_CODE] success={data.get('success')} exit={data.get('exit_code')}", flush=True)
                return {
                    "success": data.get("success", False),
                    "output": (data.get("output") or "")[:5000],
                    "error": data.get("error"),
                    "exit_code": data.get("exit_code"),
                    "language": language,
                }
        except Exception as e:
            print(f"[EXECUTE_CODE] Exception: {e}", flush=True)
            return {"error": f"Code execution failed: {str(e)}"}

    # ================================================================
    # INTEGRATION SKILL TOOLS (proxy to chat_service /skills/execute)
    # ================================================================

    async def _tool_figma(self, tool_input: Dict[str, Any], *, session: Optional[AgentSession] = None) -> Dict[str, Any]:
        """Access Figma: list files, get file details, get components/styles."""
        action = (tool_input or {}).get("action", "list_files").lower()
        file_key = (tool_input or {}).get("file_key", "")

        api_key = await self._get_user_api_key(session, "figma")
        if not api_key:
            return {"error": "No Figma API key found. Add your Figma Personal Access Token in Settings > API Keys."}

        headers = {"X-Figma-Token": api_key}
        FIGMA_API = "https://api.figma.com/v1"

        try:
            async with httpx.AsyncClient(timeout=30.0) as client:
                if action == "components" and file_key:
                    resp = await client.get(f"{FIGMA_API}/files/{file_key}/components", headers=headers)
                    resp.raise_for_status()
                    components = resp.json().get("meta", {}).get("components", [])
                    return {"success": True, "action": "components", "count": len(components),
                            "components": [{"name": c.get("name"), "description": c.get("description", "")[:80]} for c in components[:30]]}

                elif action == "styles" and file_key:
                    resp = await client.get(f"{FIGMA_API}/files/{file_key}/styles", headers=headers)
                    resp.raise_for_status()
                    styles = resp.json().get("meta", {}).get("styles", [])
                    return {"success": True, "action": "styles", "count": len(styles),
                            "styles": [{"name": s.get("name"), "type": s.get("style_type")} for s in styles[:30]]}

                elif action == "get_file" and file_key:
                    resp = await client.get(f"{FIGMA_API}/files/{file_key}?depth=1", headers=headers)
                    resp.raise_for_status()
                    data = resp.json()
                    pages = data.get("document", {}).get("children", [])
                    return {"success": True, "action": "get_file", "name": data.get("name"),
                            "last_modified": data.get("lastModified", "")[:10],
                            "pages": [{"name": p.get("name"), "frames": len(p.get("children", []))} for p in pages[:20]]}

                else:
                    resp = await client.get(f"{FIGMA_API}/me", headers=headers)
                    resp.raise_for_status()
                    user_data = resp.json()
                    files_resp = await client.get(f"{FIGMA_API}/me/files", headers=headers)
                    files = files_resp.json().get("files", []) if files_resp.status_code == 200 else []
                    return {"success": True, "action": "list_files", "user": user_data.get("handle"),
                            "files": [{"name": f.get("name"), "key": f.get("key")} for f in files[:20]]}

        except httpx.HTTPStatusError as e:
            if e.response.status_code in (401, 403):
                return {"error": "Figma access denied — token may be expired. Reconnect in Settings > API Keys."}
            return {"error": f"Figma API error: {e.response.text[:200]}"}
        except Exception as e:
            return {"error": f"Figma request failed: {str(e)[:300]}"}

    async def _tool_google_calendar(self, tool_input: Dict[str, Any], *, session: Optional[AgentSession] = None) -> Dict[str, Any]:
        """Access Google Calendar: list upcoming events or create an event."""
        from datetime import timezone, timedelta
        action = (tool_input or {}).get("action", "list_events").lower()

        api_key, err = await self._resolve_google_token(session, "google-calendar")
        if err:
            return err

        headers = {"Authorization": f"Bearer {api_key}", "Accept": "application/json"}
        CALENDAR_API = "https://www.googleapis.com/calendar/v3"

        try:
            async with httpx.AsyncClient(timeout=30.0) as client:
                if action == "create_event":
                    title = (tool_input or {}).get("title", "New Event")
                    now = datetime.now(timezone.utc)
                    start_str = (tool_input or {}).get("start")
                    if start_str:
                        try:
                            start = datetime.fromisoformat(start_str)
                        except Exception:
                            start = now + timedelta(hours=1)
                    else:
                        start = now + timedelta(hours=1)
                    duration_min = int((tool_input or {}).get("duration_minutes", 60))
                    end = start + timedelta(minutes=duration_min)

                    event_body = {
                        "summary": title,
                        "start": {"dateTime": start.isoformat(), "timeZone": "UTC"},
                        "end": {"dateTime": end.isoformat(), "timeZone": "UTC"},
                    }
                    description = (tool_input or {}).get("description")
                    if description:
                        event_body["description"] = description

                    resp = await client.post(
                        f"{CALENDAR_API}/calendars/primary/events",
                        headers={**headers, "Content-Type": "application/json"},
                        json=event_body,
                    )
                    resp.raise_for_status()
                    event = resp.json()
                    return {"success": True, "action": "create_event", "title": title,
                            "start": start.isoformat(), "link": event.get("htmlLink", "")}

                else:
                    now = datetime.now(timezone.utc)
                    days = int((tool_input or {}).get("days", 7))
                    resp = await client.get(
                        f"{CALENDAR_API}/calendars/primary/events",
                        headers=headers,
                        params={
                            "timeMin": now.isoformat(),
                            "timeMax": (now + timedelta(days=days)).isoformat(),
                            "maxResults": 25,
                            "singleEvents": "true",
                            "orderBy": "startTime",
                        },
                    )
                    resp.raise_for_status()
                    events = resp.json().get("items", [])
                    return {"success": True, "action": "list_events", "count": len(events),
                            "events": [{"title": ev.get("summary", "No title"),
                                        "start": (ev.get("start", {}).get("dateTime") or ev.get("start", {}).get("date", ""))[:16],
                                        "location": ev.get("location", ""),
                                        "link": ev.get("htmlLink", "")} for ev in events[:25]]}

        except httpx.HTTPStatusError as e:
            if e.response.status_code in (401, 403):
                return {"error": "Google Calendar access denied — token may be expired. Reconnect in Settings > API Keys."}
            return {"error": f"Calendar API error: {e.response.text[:200]}"}
        except Exception as e:
            return {"error": f"Google Calendar request failed: {str(e)[:300]}"}

    async def _tool_google_drive(self, tool_input: Dict[str, Any], *, session: Optional[AgentSession] = None) -> Dict[str, Any]:
        """Access Google Drive: list files or search for documents."""
        action = (tool_input or {}).get("action", "list").lower()
        query = (tool_input or {}).get("query", "")

        api_key = await self._get_user_api_key(session, "google-drive")
        if not api_key:
            api_key = await self._get_user_api_key(session, "google_drive")
        if not api_key:
            return {"error": "No Google Drive API key found. Add your Google OAuth token in Settings > API Keys."}

        headers = {"Authorization": f"Bearer {api_key}", "Accept": "application/json"}
        DRIVE_API = "https://www.googleapis.com/drive/v3"

        try:
            async with httpx.AsyncClient(timeout=30.0) as client:
                if action == "search" and query:
                    q_filter = f"name contains '{query}' and trashed = false"
                else:
                    q_filter = "trashed = false"

                resp = await client.get(
                    f"{DRIVE_API}/files",
                    headers=headers,
                    params={
                        "q": q_filter,
                        "fields": "files(id,name,mimeType,modifiedTime,webViewLink)",
                        "pageSize": 25,
                        "orderBy": "modifiedTime desc",
                    },
                )
                resp.raise_for_status()
                files = resp.json().get("files", [])
                return {"success": True, "action": action, "count": len(files),
                        "files": [{"name": f.get("name"), "type": f.get("mimeType", "").split(".")[-1],
                                   "modified": (f.get("modifiedTime") or "")[:10],
                                   "link": f.get("webViewLink", "")} for f in files[:25]]}

        except httpx.HTTPStatusError as e:
            if e.response.status_code in (401, 403):
                return {"error": "Google Drive access denied — token may be expired. Reconnect in Settings > API Keys."}
            return {"error": f"Google Drive API error: {e.response.text[:200]}"}
        except Exception as e:
            return {"error": f"Google Drive request failed: {str(e)[:300]}"}

    async def _tool_google_sheets(self, tool_input: Dict[str, Any], *, session: Optional[AgentSession] = None) -> Dict[str, Any]:
        """Google Sheets: create, read, append, update spreadsheets."""
        action = (tool_input or {}).get("action", "read").lower()

        api_key, err = await self._resolve_google_token(session, "google-drive")
        if err:
            api_key, err = await self._resolve_google_token(session, "google")
        if err:
            return err

        headers = {"Authorization": f"Bearer {api_key}", "Accept": "application/json"}
        SHEETS_API = "https://sheets.googleapis.com/v4/spreadsheets"

        try:
            async with httpx.AsyncClient(timeout=30.0) as client:
                if action == "create":
                    title = (tool_input or {}).get("title", "New Spreadsheet")
                    sheet_headers = (tool_input or {}).get("headers", [])
                    body = {"properties": {"title": title}}
                    if sheet_headers:
                        body["sheets"] = [{"data": [{"rowData": [{"values": [{"userEnteredValue": {"stringValue": h}} for h in sheet_headers]}]}]}]
                    resp = await client.post(SHEETS_API, headers={**headers, "Content-Type": "application/json"}, json=body)
                    resp.raise_for_status()
                    data = resp.json()
                    return {"success": True, "action": "create", "spreadsheet_id": data["spreadsheetId"],
                            "title": title, "url": data.get("spreadsheetUrl", "")}

                elif action == "append":
                    sid = (tool_input or {}).get("spreadsheet_id", "")
                    if not sid:
                        return {"error": "Missing 'spreadsheet_id'"}
                    tab = (tool_input or {}).get("tab_name", "Sheet1")
                    rows = (tool_input or {}).get("rows", [])
                    if not rows:
                        return {"error": "Missing 'rows' — provide array of row arrays"}
                    rng = f"{tab}!A1"
                    resp = await client.post(
                        f"{SHEETS_API}/{sid}/values/{rng}:append",
                        headers={**headers, "Content-Type": "application/json"},
                        params={"valueInputOption": "USER_ENTERED", "insertDataOption": "INSERT_ROWS"},
                        json={"values": rows},
                    )
                    resp.raise_for_status()
                    updates = resp.json().get("updates", {})
                    return {"success": True, "action": "append", "updated_rows": updates.get("updatedRows", 0),
                            "updated_range": updates.get("updatedRange", "")}

                elif action == "update":
                    sid = (tool_input or {}).get("spreadsheet_id", "")
                    rng = (tool_input or {}).get("range", "Sheet1!A1")
                    rows = (tool_input or {}).get("rows", [])
                    if not sid or not rows:
                        return {"error": "Missing 'spreadsheet_id' and/or 'rows'"}
                    resp = await client.put(
                        f"{SHEETS_API}/{sid}/values/{rng}",
                        headers={**headers, "Content-Type": "application/json"},
                        params={"valueInputOption": "USER_ENTERED"},
                        json={"values": rows},
                    )
                    resp.raise_for_status()
                    return {"success": True, "action": "update", "updated_cells": resp.json().get("updatedCells", 0)}

                elif action == "list_sheets":
                    sid = (tool_input or {}).get("spreadsheet_id", "")
                    if not sid:
                        return {"error": "Missing 'spreadsheet_id'"}
                    resp = await client.get(f"{SHEETS_API}/{sid}", headers=headers, params={"fields": "sheets.properties"})
                    resp.raise_for_status()
                    sheets = resp.json().get("sheets", [])
                    return {"success": True, "action": "list_sheets",
                            "sheets": [{"title": s.get("properties", {}).get("title"), "index": s.get("properties", {}).get("index")} for s in sheets]}

                else:
                    sid = (tool_input or {}).get("spreadsheet_id", "")
                    if not sid:
                        return {"error": "Missing 'spreadsheet_id'"}
                    tab = (tool_input or {}).get("tab_name", "Sheet1")
                    rng = (tool_input or {}).get("range", f"{tab}!A1:Z1000")
                    resp = await client.get(f"{SHEETS_API}/{sid}/values/{rng}", headers=headers)
                    resp.raise_for_status()
                    values = resp.json().get("values", [])
                    return {"success": True, "action": "read", "rows": len(values),
                            "data": values[:100]}

        except httpx.HTTPStatusError as e:
            if e.response.status_code in (401, 403):
                return {"error": "Google Sheets access denied — token may be expired. Reconnect in Settings > Connect Profiles."}
            return {"error": f"Sheets API error: {e.response.text[:200]}"}
        except Exception as e:
            return {"error": f"Google Sheets request failed: {str(e)[:300]}"}

    async def _tool_google_docs(self, tool_input: Dict[str, Any], *, session: Optional[AgentSession] = None) -> Dict[str, Any]:
        """Google Docs: create, read, append documents."""
        action = (tool_input or {}).get("action", "read").lower()

        api_key, err = await self._resolve_google_token(session, "google-drive")
        if err:
            api_key, err = await self._resolve_google_token(session, "google")
        if err:
            return err

        headers = {"Authorization": f"Bearer {api_key}", "Accept": "application/json"}
        DOCS_API = "https://docs.googleapis.com/v1/documents"

        try:
            async with httpx.AsyncClient(timeout=30.0) as client:
                if action == "create":
                    title = (tool_input or {}).get("title", "New Document")
                    resp = await client.post(DOCS_API, headers={**headers, "Content-Type": "application/json"},
                                             json={"title": title})
                    resp.raise_for_status()
                    doc = resp.json()
                    doc_id = doc["documentId"]
                    content = (tool_input or {}).get("content", "")
                    if content:
                        await client.post(f"{DOCS_API}/{doc_id}:batchUpdate",
                                          headers={**headers, "Content-Type": "application/json"},
                                          json={"requests": [{"insertText": {"location": {"index": 1}, "text": content}}]})
                    return {"success": True, "action": "create", "document_id": doc_id, "title": title,
                            "url": f"https://docs.google.com/document/d/{doc_id}/edit"}

                elif action == "append":
                    doc_id = (tool_input or {}).get("document_id", "")
                    content = (tool_input or {}).get("content", "")
                    if not doc_id or not content:
                        return {"error": "Missing 'document_id' and/or 'content'"}
                    doc_resp = await client.get(f"{DOCS_API}/{doc_id}", headers=headers)
                    doc_resp.raise_for_status()
                    end_idx = doc_resp.json().get("body", {}).get("content", [{}])[-1].get("endIndex", 1) - 1
                    end_idx = max(end_idx, 1)
                    resp = await client.post(f"{DOCS_API}/{doc_id}:batchUpdate",
                                             headers={**headers, "Content-Type": "application/json"},
                                             json={"requests": [{"insertText": {"location": {"index": end_idx}, "text": "\n" + content}}]})
                    resp.raise_for_status()
                    return {"success": True, "action": "append", "document_id": doc_id}

                else:
                    doc_id = (tool_input or {}).get("document_id", "")
                    if not doc_id:
                        return {"error": "Missing 'document_id'"}
                    resp = await client.get(f"{DOCS_API}/{doc_id}", headers=headers)
                    resp.raise_for_status()
                    doc = resp.json()
                    text_parts = []
                    for el in doc.get("body", {}).get("content", []):
                        for pe in el.get("paragraph", {}).get("elements", []):
                            text_parts.append(pe.get("textRun", {}).get("content", ""))
                    return {"success": True, "action": "read", "title": doc.get("title", ""),
                            "content": "".join(text_parts)[:10000]}

        except httpx.HTTPStatusError as e:
            if e.response.status_code in (401, 403):
                return {"error": "Google Docs access denied — token may be expired. Reconnect in Settings > Connect Profiles."}
            return {"error": f"Docs API error: {e.response.text[:200]}"}
        except Exception as e:
            return {"error": f"Google Docs request failed: {str(e)[:300]}"}

    async def _tool_sigma(self, tool_input: Dict[str, Any], *, session: Optional[AgentSession] = None) -> Dict[str, Any]:
        """Access Sigma Computing: list workbooks or get workbook details."""
        action = (tool_input or {}).get("action", "list_workbooks").lower()

        api_key = await self._get_user_api_key(session, "sigma")
        if not api_key:
            return {"error": "No Sigma Computing API key found. Add your Sigma API token in Settings > API Keys."}

        headers = {"Authorization": f"Bearer {api_key}", "Accept": "application/json"}
        SIGMA_API = "https://aws-api.sigmacomputing.com/v2"

        try:
            async with httpx.AsyncClient(timeout=30.0) as client:
                if action == "get_workbook":
                    workbook_id = (tool_input or {}).get("workbook_id", "")
                    if not workbook_id:
                        return {"error": "Missing 'workbook_id' for get_workbook action."}
                    resp = await client.get(f"{SIGMA_API}/workbooks/{workbook_id}", headers=headers)
                    resp.raise_for_status()
                    wb = resp.json()
                    return {"success": True, "action": "get_workbook",
                            "workbook": {"id": wb.get("workbookId"), "name": wb.get("name"),
                                         "url": wb.get("url", ""), "updated": wb.get("updatedAt", "")}}
                else:
                    resp = await client.get(f"{SIGMA_API}/workbooks", headers=headers)
                    resp.raise_for_status()
                    entries = resp.json().get("entries", [])
                    return {"success": True, "action": "list_workbooks", "count": len(entries),
                            "workbooks": [{"id": w.get("workbookId"), "name": w.get("name"),
                                           "url": w.get("url", ""), "updated": w.get("updatedAt", "")} for w in entries[:20]]}

        except httpx.HTTPStatusError as e:
            if e.response.status_code in (401, 403):
                return {"error": "Sigma access denied — token may be expired. Reconnect in Settings > API Keys."}
            return {"error": f"Sigma API error: {e.response.text[:200]}"}
        except Exception as e:
            return {"error": f"Sigma request failed: {str(e)[:300]}"}


    async def _tool_dev_bridge(self, tool_input: Dict[str, Any], *, session: Optional[AgentSession] = None) -> Dict[str, Any]:
        """Bridge to ED service tools: file operations, git, docker, testing.

        Usage: {tool_name: "read_file", parameters: {path: "/app/main.py"}}

        Available tools (call with tool_name="list" to see all):
        - read_file, write_file, list_directory, search_files
        - git_status, git_diff, git_log, git_commit
        - docker_ps, docker_logs, docker_exec
        - run_tests, lint_code
        """
        tool_name = (tool_input or {}).get("tool_name", "").strip()
        if not tool_name:
            return {"error": "Missing 'tool_name'. Use tool_name='list' to see available tools."}

        ed_url = os.getenv("ED_SERVICE_URL", "http://ed_service:8000")

        # List available tools
        if tool_name == "list":
            try:
                async with httpx.AsyncClient(timeout=10.0) as client:
                    resp = await client.get(f"{ed_url}/tools")
                    if resp.status_code == 200:
                        return resp.json()
                    return {"error": f"ED service returned {resp.status_code}"}
            except Exception as e:
                return {"error": f"Failed to list ED tools: {e}"}

        # Execute a specific tool
        parameters = (tool_input or {}).get("parameters", {})
        headers = {}
        if session and session.user_id:
            headers["x-user-id"] = str(session.user_id)

        try:
            async with httpx.AsyncClient(timeout=60.0) as client:
                resp = await client.post(
                    f"{ed_url}/tools/{tool_name}/execute",
                    json=parameters,
                    headers=headers,
                )
                if resp.status_code != 200:
                    return {"error": f"ED tool '{tool_name}' returned {resp.status_code}: {resp.text[:500]}"}
                return resp.json()
        except Exception as e:
            return {"error": f"ED tool '{tool_name}' failed: {e}"}

    # ------------------------------------------------------------------
    # Unified API Catalog: platform_api, discover_services, discover_api
    # ------------------------------------------------------------------

    async def _tool_platform_api(self, tool_input: Dict[str, Any], *, session: Optional[AgentSession] = None) -> Dict[str, Any]:
        """Call ANY platform service API by service name + endpoint.

        Usage: {service: "memory", endpoint: "/memories/search", method: "POST", body: {query: "..."}}
        """
        from .rg_tool_registry.api_catalog import get_service, SERVICES

        service_name = (tool_input or {}).get("service", "").strip()
        endpoint = (tool_input or {}).get("endpoint", "").strip()
        method = (tool_input or {}).get("method", "GET").upper()
        body = (tool_input or {}).get("body") or (tool_input or {}).get("params") or {}
        headers_extra = (tool_input or {}).get("headers") or {}

        if not service_name:
            return {"error": f"Missing 'service'. Available: {', '.join(sorted(SERVICES.keys()))}"}
        if not endpoint:
            return {"error": "Missing 'endpoint'. Example: /health, /agents/, /memories/search"}

        svc = get_service(service_name)
        if not svc:
            return {"error": f"Service '{service_name}' not found. Available: {', '.join(sorted(SERVICES.keys()))}"}

        url = f"{svc.url.rstrip('/')}/{endpoint.lstrip('/')}"

        headers = {"Content-Type": "application/json"}
        internal_key = os.getenv("INTERNAL_SERVICE_KEY") or os.getenv("AUTH_INTERNAL_SERVICE_KEY", "")
        if internal_key:
            headers["x-internal-service-key"] = internal_key
        if session and session.user_id:
            headers["x-user-id"] = str(session.user_id)
        headers.update(headers_extra)

        try:
            async with httpx.AsyncClient(timeout=30.0) as client:
                resp = await client.request(method=method, url=url, json=body if method in ("POST", "PUT", "PATCH") else None,
                                            params=body if method == "GET" else None, headers=headers)
                try:
                    data = resp.json()
                except Exception:
                    data = {"raw": resp.text[:2000]}

                if resp.status_code < 400:
                    return {"success": True, "status": resp.status_code, "data": data}
                return {"error": f"HTTP {resp.status_code}", "data": data}
        except httpx.ConnectError:
            return {"error": f"Service '{service_name}' unreachable at {svc.url}"}
        except Exception as e:
            return {"error": f"platform_api failed: {str(e)[:300]}"}

    async def _tool_discover_services(self, tool_input: Dict[str, Any], *, session: Optional[AgentSession] = None) -> Dict[str, Any]:
        """Discover available platform services by category.

        Usage: {} (no params = all) or {category: "ai"} or {search: "memory"}
        """
        from .rg_tool_registry.api_catalog import get_all_services, get_services_by_category, ServiceCategory

        category = (tool_input or {}).get("category", "").strip().lower()
        search = (tool_input or {}).get("search", "").strip().lower()

        if category:
            try:
                cat = ServiceCategory(category)
                services = get_services_by_category(cat)
            except ValueError:
                return {"error": f"Unknown category '{category}'. Valid: {', '.join(c.value for c in ServiceCategory)}"}
        else:
            services = get_all_services()

        if search:
            services = [s for s in services if search in s.name.lower() or search in s.description.lower()
                        or any(search in c.lower() for c in s.capabilities)]

        return {
            "services": [
                {
                    "name": s.name,
                    "category": s.category.value,
                    "description": s.description,
                    "capabilities": s.capabilities[:8],
                }
                for s in services
            ],
            "total": len(services),
            "hint": "Use platform_api(service='name', endpoint='/path', method='GET|POST') to call any service",
        }

    async def _tool_discover_api(self, tool_input: Dict[str, Any], *, session: Optional[AgentSession] = None) -> Dict[str, Any]:
        """Discover endpoints for a specific service by hitting its /openapi.json or /docs.

        Usage: {service: "agent_engine"} or {service: "memory", search: "search"}
        """
        from .rg_tool_registry.api_catalog import get_service, SERVICES

        service_name = (tool_input or {}).get("service", "").strip()
        search = (tool_input or {}).get("search", "").strip().lower()

        if not service_name:
            return {"error": f"Missing 'service'. Available: {', '.join(sorted(SERVICES.keys()))}"}

        svc = get_service(service_name)
        if not svc:
            return {"error": f"Service '{service_name}' not found. Available: {', '.join(sorted(SERVICES.keys()))}"}

        # Try to fetch the OpenAPI spec
        try:
            async with httpx.AsyncClient(timeout=10.0) as client:
                resp = await client.get(f"{svc.url.rstrip('/')}/openapi.json")
                if resp.status_code == 200:
                    spec = resp.json()
                    paths = spec.get("paths", {})
                    endpoints = []
                    for path, methods in paths.items():
                        for method, details in methods.items():
                            if method in ("get", "post", "put", "patch", "delete"):
                                summary = details.get("summary", "") or details.get("description", "")[:80]
                                if search and search not in path.lower() and search not in summary.lower():
                                    continue
                                endpoints.append({"method": method.upper(), "path": path, "summary": summary})
                    return {
                        "service": service_name,
                        "url": svc.url,
                        "endpoints": endpoints[:50],
                        "total": len(endpoints),
                    }
        except Exception:
            pass

        # Fallback: return known capabilities from catalog
        return {
            "service": service_name,
            "url": svc.url,
            "description": svc.description,
            "capabilities": svc.capabilities,
            "note": "OpenAPI spec not available — use capabilities as guidance for endpoint names",
        }

    async def _get_user_api_key(self, session: Optional[AgentSession], provider: str) -> Optional[str]:
        """Fetch the user's API key for a given provider from auth_service (BYOK)."""
        if not session or not session.user_id:
            return None
        auth_url = os.getenv("AUTH_URL", "http://auth_service:8000")
        internal_key = os.getenv("AUTH_INTERNAL_SERVICE_KEY") or os.getenv("INTERNAL_SERVICE_KEY", "")
        headers = {"x-internal-service-key": internal_key} if internal_key else {}
        try:
            async with httpx.AsyncClient(timeout=5.0) as client:
                resp = await client.get(
                    f"{auth_url}/auth/internal/user-api-keys/{session.user_id}?provider={provider}",
                    headers=headers,
                )
                if resp.status_code == 200:
                    for entry in resp.json().get("keys", []):
                        if entry.get("provider") == provider and entry.get("api_key"):
                            return entry["api_key"]
        except Exception as e:
            print(f"[BYOK] Failed to fetch {provider} key: {e}", flush=True)
        return None

    @staticmethod
    def _billing_user(session: Optional[AgentSession]) -> Optional[str]:
        """The user to charge, or None for privileged and anonymous sessions."""
        if not session or not session.user_id or str(session.user_id) == "anonymous":
            return None
        ctx = session.context or {}
        truthy = lambda v: str(v).lower() in ("1", "true", "yes")  # noqa: E731
        if truthy(ctx.get("is_superuser")) or truthy(ctx.get("unlimited_credits")) \
                or str(ctx.get("user_role", "")).lower() in ("platform_owner", "admin"):
            return None
        return str(session.user_id)

    async def _metered(
        self,
        session: Optional[AgentSession],
        label: str,
        hold_credits: int,
        call,
        usage_of,
    ) -> Dict[str, Any]:
        """Hold credits, run a paid provider call, then charge its measured usage (or release on failure).
        `usage_of(result)` returns a billing usage dict, or None to charge nothing."""
        user = self._billing_user(session)
        hold_id = None
        if user and hold_credits > 0:
            try:
                hold_id = await billing_client.reserve(user, hold_credits, "media", f"{session.id}:{label}",
                                                       {"session_id": str(session.id), "tool": label})
            except billing_client.InsufficientCredits as e:
                return {"error": "insufficient_credits", "message": str(e), "credits_available": e.available,
                        "credits_required": e.required}
            except billing_client.BillingUnavailable:
                return {"error": "billing_unavailable", "message": "Billing is temporarily unavailable; nothing was charged."}
        try:
            result = await call()
        except Exception:
            if hold_id:
                await billing_client.release(hold_id)
            raise
        if hold_id:
            usage = usage_of(result) if isinstance(result, dict) and result.get("success") else None
            if usage is None:
                await billing_client.release(hold_id)
            else:
                settled = await (billing_client.settle(hold_id, credits=usage, description=label) if isinstance(usage, int)
                                 else billing_client.settle(hold_id, usage=usage, description=label))
                if settled:
                    result = {**result, "credits_charged": settled.get("charged", 0)}
        return result

    async def _refresh_google_token(self, refresh_token: str) -> str:
        """Exchange a Google OAuth refresh token for a fresh access token."""
        client_id = os.getenv('GOOGLE_CLIENT_ID')
        client_secret = os.getenv('GOOGLE_CLIENT_SECRET')
        if not client_id or not client_secret:
            raise ValueError('GOOGLE_CLIENT_ID / GOOGLE_CLIENT_SECRET not configured')
        async with httpx.AsyncClient(timeout=10.0) as client:
            resp = await client.post(
                'https://oauth2.googleapis.com/token',
                data={
                    'client_id': client_id,
                    'client_secret': client_secret,
                    'refresh_token': refresh_token,
                    'grant_type': 'refresh_token',
                },
            )
            resp.raise_for_status()
            return resp.json()['access_token']

    async def _resolve_google_token(self, session, provider: str) -> tuple:
        """Get a Google token, refreshing if it's a refresh token. Returns (token, error_dict_or_None)."""
        token = await self._get_user_api_key(session, provider)
        if not token:
            # Try alternate name
            alt = provider.replace('-', '_') if '-' in provider else provider.replace('_', '-')
            token = await self._get_user_api_key(session, alt)
        if not token:
            return None, {'error': f'No {provider} token found. Connect in Settings > Connect Profiles.'}
        if token.startswith('1//'):
            try:
                token = await self._refresh_google_token(token)
            except Exception as e:
                return None, {'error': f'Failed to refresh {provider} token: {e}. Reconnect in Settings > Connect Profiles.'}
        return token, None

    async def _tool_generate_image(self, tool_input: Dict[str, Any], *, session: Optional[AgentSession] = None) -> Dict[str, Any]:
        """Generate an image with OpenAI gpt-image; billed from the token usage in the response."""
        tool_input = tool_input or {}
        prompt = (tool_input.get("prompt") or "").strip()
        if not prompt:
            return {"error": "Missing 'prompt' — describe the image you want to generate."}
        _img_model = str((tool_input or {}).get("model") or "")
        if _img_model.startswith("fal-ai/"):
            return await self._generate_image_fal((tool_input or {}).get("prompt", "").strip(), _img_model, session)
        size = tool_input.get("size") or "1024x1024"
        size = {"1792x1024": "1536x1024", "1024x1792": "1024x1536"}.get(size, size)
        if size not in ("1024x1024", "1536x1024", "1024x1536"):
            size = "1024x1024"
        quality = tool_input.get("quality") if tool_input.get("quality") in ("low", "medium", "high") else "medium"
        openai_key, key_source = await self._provider_key_with_source(session, "openai", "OPENAI_API_KEY")
        if not openai_key:
            return {"error": "Image generation is not available: no OpenAI key configured."}
        model = os.getenv("OPENAI_IMAGE_MODEL", "gpt-image-2")

        async def call() -> Dict[str, Any]:
            async with httpx.AsyncClient(timeout=180.0) as client:
                resp = await client.post(
                    "https://api.openai.com/v1/images/generations",
                    headers={"Authorization": f"Bearer {openai_key}"},
                    json={"model": model, "prompt": prompt, "n": 1, "size": size, "quality": quality},
                )
            try:
                data = resp.json()
            except ValueError:
                data = {}
            if resp.status_code != 200:
                message = (data.get("error") or {}).get("message") or resp.text[:200]
                return {"error": f"Image API error ({resp.status_code}): {message}"}
            image = (data.get("data") or [{}])[0]
            b64, url = image.get("b64_json"), image.get("url")
            if not b64 and not url:
                return {"error": "Image API returned no image"}
            return {
                "success": True, "image_url": url or f"data:image/png;base64,{b64}",
                "revised_prompt": image.get("revised_prompt", prompt), "model": model, "size": size,
                "quality": quality, "_usage": data.get("usage") or {},
            }

        def usage_of(result: Dict[str, Any]):
            usage = result.get("_usage") or {}
            if key_source == "platform" and not usage.get("output_tokens"):
                return IMAGE_HOLD_CREDITS  # no usage reported: charge the hold rather than nothing
            return {"kind": "image", "model": model, "usage": usage, "key_source": key_source}

        result = await self._metered(session, "generate_image", IMAGE_HOLD_CREDITS, call, usage_of)
        result.pop("_usage", None)
        return result

    # gTTS has no real distinct voices (one Google voice per language), so we
    # fake per-character variety by spreading our 6 named voices across
    # different English accent TLDs — same `voice` param agents already use.
    _GTTS_VOICE_MAP = {
        "alloy": {"lang": "en", "tld": "com"},     # US
        "echo": {"lang": "en", "tld": "co.uk"},    # British
        "fable": {"lang": "en", "tld": "ie"},      # Irish — warm storytelling tone
        "onyx": {"lang": "en", "tld": "com.au"},   # Australian
        "nova": {"lang": "en", "tld": "co.in"},    # Indian
        "shimmer": {"lang": "en", "tld": "ca"},    # Canadian
    }

    async def _generate_audio_gtts(self, text: str, voice: str) -> Dict[str, Any]:
        """Free, no-API-key TTS fallback using Google Translate's TTS endpoint (gTTS)."""
        import base64
        import io

        def _synthesize() -> bytes:
            from gtts import gTTS
            cfg = self._GTTS_VOICE_MAP.get(voice, self._GTTS_VOICE_MAP["alloy"])
            tts = gTTS(text=text[:4096], lang=cfg["lang"], tld=cfg["tld"])
            buf = io.BytesIO()
            tts.write_to_fp(buf)
            return buf.getvalue()

        try:
            audio_bytes = await asyncio.to_thread(_synthesize)
        except Exception as e:
            print(f"[GENERATE_AUDIO] gTTS fallback failed: {e}", flush=True)
            return {
                "error": f"Free TTS fallback failed: {str(e)}. Add an OpenAI API key in Settings > API Keys for reliable audio generation.",
            }

        print(f"[GENERATE_AUDIO] gTTS SUCCESS: {len(audio_bytes)} bytes, voice={voice}", flush=True)
        return {
            "success": True,
            "audio_base64": base64.b64encode(audio_bytes).decode("utf-8"),
            "format": "mp3",
            "voice": voice,
            "model": "gtts-free",
            "provider": "gtts",
            "text_length": len(text),
            "note": (
                "Generated with free Google TTS (no API key) — accent varies by "
                "voice, not a truly distinct speaker. Add an OpenAI API key in "
                "Settings > API Keys for higher-quality, more distinct multi-voice narration."
            ),
        }

    async def _tool_generate_audio(self, tool_input: Dict[str, Any], *, session: Optional[AgentSession] = None) -> Dict[str, Any]:
        """Generate speech audio — OpenAI TTS (BYOK) if the user has a key, else a free gTTS fallback."""
        text = (tool_input or {}).get("text", "").strip()
        if not text:
            return {"error": "Missing 'text' — provide the text to convert to speech."}

        voice = (tool_input or {}).get("voice", "alloy")
        if voice not in ("alloy", "echo", "fable", "onyx", "nova", "shimmer"):
            voice = "alloy"

        openai_key, key_source = await self._provider_key_with_source(session, "openai", "OPENAI_API_KEY")
        if not openai_key:
            return await self._generate_audio_gtts(text, voice)

        model = (tool_input or {}).get("model", "tts-1")
        if model not in ("tts-1", "tts-1-hd"):
            model = "tts-1"
        spoken = text[:4096]
        print(f"[GENERATE_AUDIO] Calling OpenAI TTS: voice={voice} model={model} text={spoken[:60]!r}", flush=True)

        async def call() -> Dict[str, Any]:
            import base64
            async with httpx.AsyncClient(timeout=60.0) as client:
                resp = await client.post(
                    "https://api.openai.com/v1/audio/speech",
                    headers={"Authorization": f"Bearer {openai_key}", "Content-Type": "application/json"},
                    json={"model": model, "input": spoken, "voice": voice, "response_format": "mp3"},
                )
            if resp.status_code != 200:
                print(f"[GENERATE_AUDIO] TTS error {resp.status_code}: {resp.text[:200]}", flush=True)
                return {"error": f"TTS API error: {resp.text[:200]}"}
            return {
                "success": True, "audio_base64": base64.b64encode(resp.content).decode("utf-8"), "format": "mp3",
                "voice": voice, "model": model, "text_length": len(spoken),
            }

        # tts-1-hd at the 2x markup costs 0.06 credits per character; hold that much, charge the exact count.
        hold = max(1, int(len(spoken) * 0.06) + 1)
        try:
            return await self._metered(
                session, "generate_audio", hold, call,
                lambda r: {"kind": "tts", "model": model, "characters": len(spoken), "key_source": key_source},
            )
        except Exception as e:
            print(f"[GENERATE_AUDIO] Exception: {e}", flush=True)
            return {"error": f"Audio generation failed: {str(e)}"}

    async def _tool_finalize_audio_podcast(self, tool_input: Dict[str, Any], *, session: Optional[AgentSession] = None) -> Dict[str, Any]:
        """Concatenate every generate_audio segment produced so far in this session into one downloadable MP3.

        Reads prior generate_audio results back from AgentStep rows (not in-memory
        state) so it works regardless of which process handled each earlier call.
        """
        if not session or not getattr(session, "id", None):
            return {"error": "No active session — finalize_audio_podcast must be called from within an agent session."}

        session_id = str(session.id)
        user_id = str(getattr(session, "user_id", None) or "anonymous")

        from .db import async_session as _async_session
        from .models import AgentStep as _AgentStep
        from sqlalchemy import select as _select

        async with _async_session() as db:
            result = await db.execute(
                _select(_AgentStep)
                .where(_AgentStep.session_id == session.id)
                .where(_AgentStep.tool_name == "generate_audio")
                .order_by(_AgentStep.step_number.asc())
            )
            steps = result.scalars().all()

        segments_b64 = [
            step.tool_output["audio_base64"]
            for step in steps
            if isinstance(step.tool_output, dict) and step.tool_output.get("success") and step.tool_output.get("audio_base64")
        ]

        if not segments_b64:
            return {
                "error": "No successful generate_audio segments found in this session yet. "
                         "Call generate_audio for each speaker/segment first, then call finalize_audio_podcast."
            }

        def _combine():
            import base64
            import io
            from pydub import AudioSegment

            combined = AudioSegment.empty()
            gap = AudioSegment.silent(duration=350)
            for i, b64 in enumerate(segments_b64):
                raw = base64.b64decode(b64)
                seg = AudioSegment.from_file(io.BytesIO(raw), format="mp3")
                if i > 0:
                    combined += gap
                combined += seg
            out_buf = io.BytesIO()
            combined.export(out_buf, format="mp3", bitrate="128k")
            return out_buf.getvalue(), len(combined)

        try:
            final_bytes, duration_ms = await asyncio.to_thread(_combine)
        except Exception as e:
            print(f"[FINALIZE_AUDIO] Combine failed: {e}", flush=True)
            return {"error": f"Failed to combine audio segments: {str(e)}"}

        out_dir = f"/opt/resonant/user_workspaces/{user_id}/audio_podcasts"
        os.makedirs(out_dir, exist_ok=True)
        out_path = f"{out_dir}/{session_id}.mp3"
        with open(out_path, "wb") as f:
            f.write(final_bytes)

        print(
            f"[FINALIZE_AUDIO] SUCCESS: {len(segments_b64)} segments, {len(final_bytes)} bytes, "
            f"{duration_ms / 1000:.1f}s -> {out_path}",
            flush=True,
        )

        return {
            "success": True,
            "segments_combined": len(segments_b64),
            "duration_seconds": round(duration_ms / 1000.0, 1),
            "size_bytes": len(final_bytes),
            "download_url": f"/agents/audio/{session_id}",
            "note": "download_url is a relative API path on the platform's backend — fetch it with the user's auth to get the finished MP3.",
        }

    async def _tool_generate_music(self, tool_input: Dict[str, Any], *, session: Optional[AgentSession] = None) -> Dict[str, Any]:
        """Generate music/songs using Suno API with the user's API key (BYOK)."""
        prompt = (tool_input or {}).get("prompt", "").strip()
        if not prompt:
            return {"error": "Missing 'prompt' — describe the music or song you want to generate."}

        suno_key = await self._get_user_api_key(session, "suno")
        if not suno_key:
            fal_key, key_source = await self._provider_key_with_source(session, "fal", "FAL_KEY")
            if fal_key:
                return await self._generate_music_fal(prompt, tool_input or {}, fal_key, session, key_source)
            return {
                "error": "No music provider available. Add a Suno or fal API key in Settings > API Keys.",
                "help": "Go to Settings > API Keys and add a key for provider 'suno' or 'fal'.",
            }

        make_instrumental = bool((tool_input or {}).get("instrumental", False))

        print(f"[GENERATE_MUSIC] Calling Suno API: prompt={prompt[:80]!r}", flush=True)

        try:
            async with httpx.AsyncClient(timeout=120.0) as client:
                resp = await client.post(
                    "https://studio-api.suno.ai/api/external/generate/",
                    headers={
                        "Authorization": f"Bearer {suno_key}",
                        "Content-Type": "application/json",
                    },
                    json={
                        "topic": prompt,
                        "make_instrumental": make_instrumental,
                    },
                )
                if resp.status_code != 200:
                    error_detail = resp.text[:300]
                    print(f"[GENERATE_MUSIC] Suno error {resp.status_code}: {error_detail}", flush=True)
                    return {"error": f"Suno API error ({resp.status_code}): {error_detail}"}

                data = resp.json()
                print(f"[GENERATE_MUSIC] SUCCESS", flush=True)
                return {
                    "success": True,
                    "tracks": data,
                    "prompt": prompt,
                    "provider": "suno",
                }
        except Exception as e:
            print(f"[GENERATE_MUSIC] Exception: {e}", flush=True)
            return {"error": f"Music generation failed: {str(e)}"}

    async def _tool_generate_video(self, tool_input: Dict[str, Any], *, session: Optional[AgentSession] = None) -> Dict[str, Any]:
        """Generate video using Replicate API with the user's API key (BYOK)."""
        prompt = (tool_input or {}).get("prompt", "").strip()
        if not prompt:
            return {"error": "Missing 'prompt' — describe the video you want to generate."}

        replicate_key = await self._get_user_api_key(session, "replicate")
        if not replicate_key:
            fal_key, key_source = await self._provider_key_with_source(session, "fal", "FAL_KEY")
            if fal_key:
                return await self._generate_video_fal(prompt, tool_input or {}, fal_key, session, key_source)
            return {
                "error": "No video provider available. Add a Replicate or fal API key in Settings > API Keys.",
                "help": "Go to Settings > API Keys and add a key for provider 'replicate' or 'fal'.",
            }

        print(f"[GENERATE_VIDEO] Calling Replicate API: prompt={prompt[:80]!r}", flush=True)

        try:
            async with httpx.AsyncClient(timeout=120.0) as client:
                # Use Replicate's HTTP API to run stable-video-diffusion
                resp = await client.post(
                    "https://api.replicate.com/v1/predictions",
                    headers={
                        "Authorization": f"Bearer {replicate_key}",
                        "Content-Type": "application/json",
                    },
                    json={
                        "version": "3f0457e4619daac51203dedb472816fd4af51f3149fa7a9e0b5ffcf1b8172438",
                        "input": {
                            "prompt": prompt,
                            "num_frames": 25,
                            "num_inference_steps": 30,
                            "width": 1024,
                            "height": 576,
                        },
                    },
                )
                if resp.status_code not in (200, 201):
                    error_detail = resp.text[:300]
                    print(f"[GENERATE_VIDEO] Replicate error {resp.status_code}: {error_detail}", flush=True)
                    return {"error": f"Replicate API error ({resp.status_code}): {error_detail}"}

                data = resp.json()
                prediction_id = data.get("id")
                status_url = data.get("urls", {}).get("get")

                # Poll for completion (video gen takes time)
                if status_url:
                    import asyncio
                    for _ in range(60):  # up to 2 minutes
                        await asyncio.sleep(2)
                        poll = await client.get(status_url, headers={"Authorization": f"Bearer {replicate_key}"})
                        if poll.status_code == 200:
                            pdata = poll.json()
                            if pdata.get("status") == "succeeded":
                                output = pdata.get("output")
                                print(f"[GENERATE_VIDEO] SUCCESS: {output}", flush=True)
                                return {
                                    "success": True,
                                    "video_url": output if isinstance(output, str) else (output[0] if isinstance(output, list) and output else str(output)),
                                    "prompt": prompt,
                                    "provider": "replicate",
                                    "prediction_id": prediction_id,
                                }
                            elif pdata.get("status") == "failed":
                                error = pdata.get("error", "Unknown error")
                                print(f"[GENERATE_VIDEO] Failed: {error}", flush=True)
                                return {"error": f"Video generation failed: {error}"}

                return {
                    "success": True,
                    "status": "processing",
                    "prediction_id": prediction_id,
                    "message": "Video generation started. It may take 1-2 minutes to complete.",
                    "provider": "replicate",
                }
        except Exception as e:
            print(f"[GENERATE_VIDEO] Exception: {e}", flush=True)
            return {"error": f"Video generation failed: {str(e)}"}

    @staticmethod
    def _real_key(value: Optional[str]) -> Optional[str]:
        # Production env files carry short placeholder values for unused providers.
        if not value:
            return None
        value = value.strip()
        if len(value) < 20 or "placeholder" in value.lower():
            return None
        return value

    async def _provider_key_with_source(
        self, session: Optional[AgentSession], provider: str, env_var: str
    ) -> tuple:
        """(key, "user"|"platform"): the user's own key (BYOK) first, then the platform key from the environment."""
        user_key = self._real_key(await self._get_user_api_key(session, provider))
        if user_key:
            return user_key, "user"
        platform_key = self._real_key(os.getenv(env_var))
        return (platform_key, "platform") if platform_key else (None, None)

    async def _fal_run(self, model: str, payload: Dict[str, Any], fal_key: str, *, timeout_s: int) -> Dict[str, Any]:
        """Submit to the fal queue, poll until COMPLETED, return the result JSON."""
        headers = {"Authorization": f"Key {fal_key}", "Content-Type": "application/json"}
        async with httpx.AsyncClient(timeout=60.0) as client:
            submit = await client.post(f"https://queue.fal.run/{model}", headers=headers, json=payload)
            if submit.status_code not in (200, 201, 202):
                raise RuntimeError(f"fal submit error ({submit.status_code}): {submit.text[:300]}")
            job = submit.json()
            status_url, response_url = job.get("status_url"), job.get("response_url")
            if not status_url or not response_url:
                raise RuntimeError("fal did not return queue URLs")
            deadline = time.monotonic() + timeout_s
            while True:
                status = await client.get(status_url, headers=headers)
                if status.status_code not in (200, 202):
                    raise RuntimeError(f"fal status error ({status.status_code}): {status.text[:300]}")
                if status.json().get("status") == "COMPLETED":
                    break
                if time.monotonic() > deadline:
                    raise TimeoutError(f"fal request {job.get('request_id')} still running after {timeout_s}s")
                await asyncio.sleep(3)
            # fal reports failed requests as COMPLETED too; the result call returns the error.
            result = await client.get(response_url, headers=headers)
            if result.status_code != 200:
                raise RuntimeError(f"fal result error ({result.status_code}): {result.text[:300]}")
            return result.json()

    async def _fal_metered(self, session, label: str, model: str, units: float, key_source: str, call) -> Dict[str, Any]:
        """Run a fal call billed per published unit (track, second). BYOK fal keys are not charged."""
        usage = {"kind": "units", "provider": "fal", "endpoint": model, "units": units}
        hold = 0
        if key_source == "platform" and self._billing_user(session):
            try:
                hold = await billing_client.quote(usage)
            except billing_client.NotPriced:
                return {"error": f"{model} has no published price configured; it cannot be used yet."}
            except billing_client.BillingUnavailable:
                return {"error": "billing_unavailable", "message": "Billing is temporarily unavailable; nothing was charged."}
        return await self._metered(session, label, hold, call, lambda r: usage)

    async def _generate_music_fal(self, prompt: str, tool_input: Dict[str, Any], fal_key: str,
                                  session: Optional[AgentSession] = None, key_source: str = "platform") -> Dict[str, Any]:
        if len(prompt) < 10:
            return {"error": "Describe the music in at least 10 characters (style, mood, instruments)."}
        instrumental = bool(tool_input.get("instrumental", False))
        lyrics = str(tool_input.get("lyrics") or "").strip()
        payload: Dict[str, Any] = {"prompt": prompt[:2000], "is_instrumental": instrumental}
        if not instrumental:
            if lyrics:
                payload["lyrics"] = lyrics[:3500]
            else:
                payload["lyrics_optimizer"] = True
        model = os.getenv("FAL_MUSIC_MODEL", "fal-ai/minimax-music/v2.6")
        print(f"[GENERATE_MUSIC] Calling fal {model}: prompt={prompt[:80]!r}", flush=True)

        async def call() -> Dict[str, Any]:
            try:
                data = await self._fal_run(model, payload, fal_key, timeout_s=240)
            except Exception as e:
                print(f"[GENERATE_MUSIC] fal exception: {e}", flush=True)
                return {"error": f"Music generation failed: {e}"}
            audio_url = (data.get("audio") or {}).get("url")
            if not audio_url:
                return {"error": f"Music generation returned no audio: {str(data)[:300]}"}
            return {"success": True, "audio_url": audio_url, "prompt": prompt, "provider": "fal", "model": model}

        return await self._fal_metered(session, "generate_music", model, 1, key_source, call)

    async def _generate_image_fal(self, prompt: str, model: str, session: Optional[AgentSession] = None) -> Dict[str, Any]:
        """Images from fal models (billed per megapixel or per image at fal's published price)."""
        if model not in IMAGE_MODELS:
            return {"error": f"Unknown image model; choose one of {list(IMAGE_MODELS)}"}
        fal_key, key_source = await self._provider_key_with_source(session, "fal", "FAL_KEY")
        if not fal_key:
            return {"error": "No fal key available for this image model."}
        unit = IMAGE_MODELS[model]
        payload = {"prompt": prompt, "image_size": "square_hd"} if unit == "megapixel" else {"prompt": prompt}
        units = 1.05 if unit == "megapixel" else 1  # square_hd = 1024x1024

        async def call() -> Dict[str, Any]:
            try:
                data = await self._fal_run(model, payload, fal_key, timeout_s=180)
            except Exception as e:
                return {"error": f"Image generation failed: {e}"}
            images = data.get("images") or ([data["image"]] if data.get("image") else [])
            url = (images[0] or {}).get("url") if images else None
            if not url:
                return {"error": f"Image generation returned no image: {str(data)[:300]}"}
            return {"success": True, "image_url": url, "prompt": prompt, "provider": "fal", "model": model}

        return await self._fal_metered(session, "generate_image", model, units, key_source, call)

    async def _generate_video_fal(self, prompt: str, tool_input: Dict[str, Any], fal_key: str,
                                  session: Optional[AgentSession] = None, key_source: str = "platform") -> Dict[str, Any]:
        ratio = str(tool_input.get("aspect_ratio") or "landscape")
        ratio = {"square": "1:1", "landscape": "16:9", "portrait": "9:16"}.get(ratio, ratio)
        if ratio not in ("16:9", "9:16", "1:1"):
            ratio = "16:9"
        try:
            duration = min(15, max(3, int(tool_input.get("duration", 5))))
        except (TypeError, ValueError):
            duration = 5
        payload = {
            "prompt": prompt,
            "duration": str(duration),
            "aspect_ratio": ratio,
            "generate_audio": bool(tool_input.get("with_audio", False)),
        }
        model = str(tool_input.get("model") or os.getenv("FAL_VIDEO_MODEL", "fal-ai/kling-video/v3/standard/text-to-video"))
        if model not in VIDEO_MODELS:
            return {"error": f"Unknown video model; choose one of {list(VIDEO_MODELS)}"}
        if "hailuo" in model:          # fixed 6 s clips; no aspect ratio
            duration, payload = 6, {"prompt": prompt, "duration": "6"}
        elif "veo3" in model:          # fixed 8 s clips
            duration, payload = 8, {"prompt": prompt, "aspect_ratio": ratio if ratio != "1:1" else "16:9", "duration": "8s"}
        elif "v2.1/master" in model:   # 5 or 10 s
            duration = 10 if duration > 7 else 5
            payload = {"prompt": prompt, "duration": str(duration), "aspect_ratio": ratio}
        print(f"[GENERATE_VIDEO] Calling fal {model}: prompt={prompt[:80]!r}", flush=True)

        async def call() -> Dict[str, Any]:
            try:
                data = await self._fal_run(model, payload, fal_key, timeout_s=420)
            except Exception as e:
                print(f"[GENERATE_VIDEO] fal exception: {e}", flush=True)
                return {"error": f"Video generation failed: {e}"}
            video_url = (data.get("video") or {}).get("url")
            if not video_url:
                return {"error": f"Video generation returned no video: {str(data)[:300]}"}
            return {"success": True, "video_url": video_url, "prompt": prompt, "provider": "fal", "model": model,
                    "duration_seconds": duration}

        return await self._fal_metered(session, "generate_video", model, duration, key_source, call)

    async def start_session(
        self,
        agent: AgentDefinition,
        goal: str,
        initial_context: Optional[Dict[str, Any]],
        user_id: Optional[str],
        db_session: AsyncSession,
    ) -> AgentSession:
        """Start a new agent session."""
        session = AgentSession(
            agent_id=agent.id,
            user_id=user_id,
            status="initializing",
            current_goal=goal,
            context=initial_context or {},
            started_at=datetime.utcnow(),
        )
        db_session.add(session)
        await db_session.commit()
        await db_session.refresh(session)
        return session

    # Goals that require capabilities the platform doesn't have.
    # NOTE: Image, audio, music, and video generation are all supported via BYOK tools.
    _IMPOSSIBLE_GOAL_PATTERNS = [
        # No more media blocks — all media generation is now BYOK-enabled.
        # The tools themselves will return helpful "add your API key" messages.
    ]

    async def run_loop(
        self,
        session: AgentSession,
        agent: AgentDefinition,
        db_session: AsyncSession,
        resume_history: Optional[list] = None,
    ) -> Dict[str, Any]:
        """Run the autonomous agent loop.

        resume_history: when this session is continuing a prior, finished
        session (see the /sessions/{id}/continue endpoint), seeds the LLM's
        context with that session's reconstructed steps instead of starting
        with total amnesia about everything done before.
        """
        if self._sandbox:
            self._sandbox.reset_session()
        import time as _time
        _loop_start = _time.time()
        _step_history: list = []
        _result: Dict[str, Any] = {"status": "failed", "error": "unknown"}

        try:
            _result = await self._run_loop_inner(session, agent, db_session, _step_history, resume_history=resume_history)
            return _result
        except Exception as e:
            _result = {"status": "failed", "error": str(e)}
            raise
        finally:
            self._record_session_learning(session, agent, _result, _step_history, _loop_start)

    # Patterns for empty/meaningless goals that waste tokens
    _EMPTY_GOAL_PATTERNS = [
        re.compile(r"^incoming\s*$", re.IGNORECASE),
        re.compile(r"^event:\s*$", re.IGNORECASE),
        re.compile(r"^none\s*$", re.IGNORECASE),
        re.compile(r"^null\s*$", re.IGNORECASE),
        re.compile(r"^undefined\s*$", re.IGNORECASE),
        re.compile(r"^test\s*$", re.IGNORECASE),
        re.compile(r"^\s*$"),
    ]

    async def _run_loop_inner(
        self,
        session: AgentSession,
        agent: AgentDefinition,
        db_session: AsyncSession,
        _step_history: list,
        resume_history: Optional[list] = None,
    ) -> Dict[str, Any]:
        """Inner run loop — separated to enable learning wrapper."""
        # Every agent run uses the simple tool loop (app/simple_loop.py). The legacy JSON-action loop was
        # removed after a side-by-side test (scripts/executor_ab.py): 16/20 vs 14/20 tasks, never stuck.
        from . import simple_loop
        return await simple_loop.run(self, session, agent, db_session, resume_history=resume_history)

    async def _fetch_user_byok_keys(self, user_id: str) -> Dict[str, str]:
        """Fetch user's BYOK API keys from auth service."""
        if not user_id or user_id in ("anonymous", "agent-system"):
            return {}
        try:
            url = f"{AUTH_SERVICE_URL.rstrip('/')}/auth/internal/user-api-keys/{user_id}"
            headers = {"x-user-id": user_id}
            if _INTERNAL_SERVICE_KEY:
                headers["x-internal-service-key"] = _INTERNAL_SERVICE_KEY
            async with httpx.AsyncClient(timeout=5.0) as client:
                resp = await client.get(url, headers=headers)
                if resp.status_code == 200:
                    data = resp.json()
                    keys = {}
                    _alias = {"google": "gemini", "chatgpt": "openai", "claude": "anthropic"}
                    for entry in data.get("keys", []):
                        prov = entry.get("provider")
                        key = entry.get("api_key")
                        if prov and key:
                            keys[_alias.get(prov.lower(), prov.lower())] = key
                    if keys:
                        logger.info(f"[BYOK-EXEC] Loaded {len(keys)} keys for {user_id}: {list(keys.keys())}")
                    return keys
        except Exception as e:
            logger.warning(f"[BYOK-EXEC] Failed to fetch keys for {user_id}: {e}")
        return {}

    async def _execute_tool(
        self,
        tool_name: str,
        tool_input: Dict[str, Any],
        session: AgentSession,
    ) -> Dict[str, Any]:
        """Execute a tool and return the result (with observability)."""
        # === SANDBOX BOUNDARY: Validate call before execution ===
        if self._sandbox:
            try:
                allowed, violations = await self._sandbox.validate_call(tool_name, tool_input or {})
                if not allowed:
                    print(f"[SANDBOX] Tool '{tool_name}' BLOCKED: {violations}", flush=True)
                    return {"error": f"Sandbox blocked: {'; '.join(violations)}"}
                print(f"[SANDBOX] Tool '{tool_name}' ALLOWED", flush=True)
            except Exception as e:
                print(f"[SANDBOX] Validation error for '{tool_name}': {e}", flush=True)

        _agent_id = getattr(session, "id", "")
        _user_id = getattr(session, "user_id", "")
        _loop_num = getattr(session, "loop_count", 0)

        async with _executor_observer.observe(
            tool_name, user_id=str(_user_id), agent_id=str(_agent_id),
            loop_number=_loop_num, args=tool_input,
        ) as _obs:
            result = await self._execute_tool_inner(tool_name, tool_input, session)
            if isinstance(result, dict) and result.get("error"):
                _obs.set_error(result["error"])
            else:
                _obs.set_result(result)
            return result

    async def _execute_tool_inner(
        self,
        tool_name: str,
        tool_input: Dict[str, Any],
        session: AgentSession,
    ) -> Dict[str, Any]:
        """Dispatch tool execution through unified registry + handler map."""

        # 1. Check handler map (executor-implemented tools)
        handler = self._handler_map.get(tool_name)
        if handler:
            try:
                return await handler(tool_input, session=session)
            except Exception as e:
                return {"error": str(e)}

        # 2. Proxy to ed_service for file/git/docker/workflow tools
        if tool_name in self.ED_SERVICE_TOOLS:
            try:
                ed_result = await self._proxy_to_ed_service(tool_name, tool_input or {}, session=session)
                if ed_result is not None:
                    return ed_result
            except Exception as e:
                logger.warning(f"ed_service proxy failed for '{tool_name}': {e}")

        # 3. Check if tool exists in unified registry (may have http/webhook config)
        tool_def = self._registry.get(tool_name)
        if tool_def and tool_def.handler:
            # Try ed_service proxy as generic fallback for registry tools
            try:
                ed_result = await self._proxy_to_ed_service(tool_name, tool_input or {}, session=session)
                if ed_result is not None:
                    return ed_result
            except Exception:
                pass

        # 4. Agent-management tools → self-call via platform_api to agent_engine
        if tool_name.startswith("agents_") or tool_name.startswith("architect_"):
            return await self._tool_agent_self_call(tool_name, tool_input or {}, session=session)

        # 5. Code visualizer / state physics / skill_ → proxy via platform_api
        SERVICE_PREFIX_MAP = {
            "code_visualizer_": ("agent_engine", "/ast"),
            "sp_": ("agent_engine", "/state-physics"),
            "skill_": ("chat", "/skill"),
            "github_": ("agent_engine", "/github"),
        }
        for prefix, (service, base_path) in SERVICE_PREFIX_MAP.items():
            if tool_name.startswith(prefix):
                action = tool_name[len(prefix):]
                return await self._tool_platform_api({
                    "service": service,
                    "endpoint": f"{base_path}/{action}",
                    "method": "POST",
                    "body": tool_input or {},
                }, session=session)

        # 6. Last resort: try ed_service even if not in ED_SERVICE_TOOLS list
        try:
            from .config import settings
            url = f"{settings.ED_SERVICE_URL}/tools/{tool_name}/execute"
            headers = {}
            if session:
                headers["x-user-id"] = str(getattr(session, "user_id", "") or "")
            async with httpx.AsyncClient(timeout=30.0) as client:
                resp = await client.post(url, json=tool_input or {}, headers=headers)
                if resp.status_code == 200:
                    data = resp.json()
                    return data.get("output", data)
        except Exception:
            pass

        # 7. Tool not found anywhere
        logger.warning(f"Tool '{tool_name}' — no handler in map, not in ED_SERVICE_TOOLS, not proxied")
        return {"error": f"Tool '{tool_name}' not available. Use platform_api(service='...', endpoint='...') for custom calls."}

    # ------------------------------------------------------------------
    # Phase 1.3: ed_service tool proxy
    # ------------------------------------------------------------------
    ED_SERVICE_TOOLS = frozenset([
        # File tools (original names)
        "read_file", "write_file", "list_files", "search_files",
        "search_content", "delete_file", "validate_code",
        # File tools (registry aliases)
        "file_read", "file_write", "file_list", "file_edit", "file_delete",
        "find_by_name", "grep_search", "multi_edit",
        # Git tools
        "git_clone", "git_status", "git_add", "git_commit", "git_push",
        "git_pull", "git_diff", "git_checkout", "git_log",
        "git_apply_patch", "git_stash", "git_branch", "git_merge",
        # Docker tools
        "docker_build", "docker_run", "docker_stop", "docker_logs",
        "docker_exec", "docker_ps", "docker_images", "docker_rm",
        "docker_compose_up", "docker_compose_down",
        # Workflow / cognitive
        "trigger_workflow", "ask_llm", "log_insight", "get_current_time",
        "command_status",
    ])

    async def _proxy_to_ed_service(
        self, tool_name: str, tool_input: Dict[str, Any],
        *, session: Optional[AgentSession] = None,
    ) -> Optional[Dict[str, Any]]:
        """Forward a tool call to ed_service POST /tools/{name}/execute.
        Returns the result dict, or None if ed_service doesn't have the tool."""
        if tool_name not in self.ED_SERVICE_TOOLS:
            return None
        from .config import settings
        url = f"{settings.ED_SERVICE_URL}/tools/{tool_name}/execute"
        headers = {}
        if session:
            headers["x-user-id"] = str(getattr(session, "user_id", "") or "")
        try:
            async with httpx.AsyncClient(timeout=60.0) as client:
                resp = await client.post(url, json=tool_input, headers=headers)
                if resp.status_code == 200:
                    data = resp.json()
                    return data.get("output", data)
                logger.warning(f"ed_service proxy {tool_name}: HTTP {resp.status_code}")
                return {"error": f"ed_service returned HTTP {resp.status_code}"}
        except httpx.ConnectError:
            logger.warning(f"ed_service unreachable for tool '{tool_name}'")
            return None
        except Exception as e:
            logger.warning(f"ed_service proxy error for '{tool_name}': {e}")
            return {"error": str(e)}

    def _format_final_output(self, raw: str) -> str:
        """Convert raw JSON responses to human-readable Markdown."""
        if not raw or not raw.strip():
            return raw
        # Check if the response is a JSON array/object — format it
        stripped = raw.strip()
        if stripped.startswith("[") or stripped.startswith("{"):
            try:
                data = json.loads(stripped)
                if isinstance(data, list) and data and isinstance(data[0], dict):
                    # Format list of items as Markdown table/list
                    lines = []
                    for i, item in enumerate(data, 1):
                        title = item.get("title") or item.get("event_name") or item.get("name") or f"Item {i}"
                        lines.append(f"### {i}. {title}")
                        for k, v in item.items():
                            if k in ("title", "event_name", "name"):
                                continue
                            label = k.replace("_", " ").title()
                            if isinstance(v, str) and v.startswith("http"):
                                lines.append(f"- **{label}**: [{v}]({v})")
                            else:
                                lines.append(f"- **{label}**: {v}")
                        lines.append("")
                    return "\n".join(lines)
                elif isinstance(data, dict):
                    lines = []
                    for k, v in data.items():
                        label = k.replace("_", " ").title()
                        lines.append(f"- **{label}**: {v}")
                    return "\n".join(lines)
            except (json.JSONDecodeError, TypeError):
                pass
        return raw

    async def _tool_news_search(self, tool_input: Dict[str, Any], *, session=None) -> Dict[str, Any]:
        """Search news sources for recent articles."""
        q = (tool_input or {}).get("query", "")
        if not q:
            return {"error": "Missing 'query' parameter"}
        
        # Use DuckDuckGo with news-specific search
        url = f"https://api.duckduckgo.com/?q={quote_plus(q + ' news')}&format=json&no_redirect=1&no_html=1"
        
        headers = {
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
            "Accept": "application/json, text/plain, */*",
            "Accept-Language": "en-US,en;q=0.9",
            "DNT": "1",
        }

        try:
            if settings.AGENT_ENGINE_DOCKER_PER_RUN_SANDBOX_ENABLED:
                sandbox_resp = await self._sandbox_runner_http_get(
                    url=url,
                    accept=headers.get("Accept", "application/json"),
                    timeout_seconds=30.0,
                    max_bytes=512 * 1024,
                    add_hosts=self._resolve_public_add_hosts("api.duckduckgo.com"),
                )
                if sandbox_resp.get("error"):
                    return {"error": sandbox_resp.get("error")}
                
                try:
                    data = json.loads(sandbox_resp.get("text") or "{}")
                except Exception:
                    return {"error": "News search returned invalid JSON"}
            else:
                async with httpx.AsyncClient(timeout=30.0, follow_redirects=True, headers=headers) as client:
                    resp = await client.get(url)
                    if resp.status_code != 200:
                        return {"error": f"HTTP {resp.status_code}"}
                    try:
                        data = resp.json() if resp.content else {}
                    except Exception:
                        return {"error": "News search returned invalid JSON"}

            results: List[Dict[str, Any]] = []
            def _collect(topic: Any) -> None:
                if isinstance(topic, dict) and topic.get("Text") and topic.get("FirstURL"):
                    results.append({
                        "title": topic.get("Text"),
                        "url": topic.get("FirstURL"),
                        "snippet": topic.get("Snippet", "")
                    })
                if isinstance(topic, dict) and isinstance(topic.get("Topics"), list):
                    for t in topic.get("Topics"):
                        _collect(t)

            for t in data.get("RelatedTopics") or []:
                _collect(t)

            return {
                "query": q,
                "source": "news",
                "results": results[:10],
            }
        except Exception as e:
            return {"error": f"News search failed: {str(e)}"}

    async def _tool_image_search(self, tool_input: Dict[str, Any], *, session=None) -> Dict[str, Any]:
        q = (tool_input or {}).get("query", "")
        return await self._tool_web_search({"query": f"images of: {q}"}, session=session)

    async def _tool_youtube_search(self, tool_input: Dict[str, Any], *, session=None) -> Dict[str, Any]:
        """Search YouTube for videos."""
        q = (tool_input or {}).get("query", "")
        if not q:
            return {"error": "Missing 'query' parameter"}
        
        results = await self._tool_web_search({"query": f"site:youtube.com {q}"}, session=session)
        if results.get("error"):
            return {"error": f"YouTube search failed: {results.get('error')}"}
        
        # Format results specifically for YouTube
        formatted_results = []
        for r in results.get("results", []):
            if "youtube.com" in r.get("url", ""):
                formatted_results.append({
                    "title": r.get("title"),
                    "url": r.get("url"),
                    "snippet": r.get("snippet", "")
                })
        
        return {
            "query": q,
            "source": "youtube",
            "results": formatted_results[:10]
        }

    async def _tool_reddit_search(self, tool_input: Dict[str, Any], *, session=None) -> Dict[str, Any]:
        """Search Reddit for posts and discussions."""
        q = (tool_input or {}).get("query", "")
        if not q:
            return {"error": "Missing 'query' parameter"}
        
        results = await self._tool_web_search({"query": f"site:reddit.com {q}"}, session=session)
        if results.get("error"):
            return {"error": f"Reddit search failed: {results.get('error')}"}
        
        # Format results specifically for Reddit
        formatted_results = []
        for r in results.get("results", []):
            if "reddit.com" in r.get("url", ""):
                formatted_results.append({
                    "title": r.get("title"),
                    "url": r.get("url"),
                    "snippet": r.get("snippet", "")
                })
        
        return {
            "query": q,
            "source": "reddit",
            "results": formatted_results[:10]
        }

    async def _tool_wikipedia(self, tool_input: Dict[str, Any], *, session=None) -> Dict[str, Any]:
        """Search Wikipedia for encyclopedia articles."""
        q = (tool_input or {}).get("query") or (tool_input or {}).get("topic", "")
        if not q:
            return {"error": "Missing 'query' or 'topic' parameter"}
        
        results = await self._tool_web_search({"query": f"site:wikipedia.org {q}"}, session=session)
        if results.get("error"):
            return {"error": f"Wikipedia search failed: {results.get('error')}"}
        
        # Format results specifically for Wikipedia
        formatted_results = []
        for r in results.get("results", []):
            if "wikipedia.org" in r.get("url", ""):
                formatted_results.append({
                    "title": r.get("title"),
                    "url": r.get("url"),
                    "snippet": r.get("snippet", "")
                })
        
        return {
            "query": q,
            "source": "wikipedia",
            "results": formatted_results[:5]
        }

    async def _tool_weather(self, tool_input: Dict[str, Any], *, session=None) -> Dict[str, Any]:
        """Get current weather for a location."""
        loc = (tool_input or {}).get("location") or (tool_input or {}).get("query", "")
        if not loc:
            return {"error": "Missing 'location' or 'query' parameter"}
        
        results = await self._tool_web_search({"query": f"current weather in {loc}"}, session=session)
        if results.get("error"):
            return {"error": f"Weather search failed: {results.get('error')}"}
        
        return {
            "location": loc,
            "source": "weather",
            "results": results.get("results", [])[:5]
        }

    async def _tool_stock_crypto(self, tool_input: Dict[str, Any], *, session=None) -> Dict[str, Any]:
        """Get current price for stock or cryptocurrency."""
        sym = (tool_input or {}).get("symbol") or (tool_input or {}).get("query", "")
        if not sym:
            return {"error": "Missing 'symbol' or 'query' parameter"}
        
        results = await self._tool_web_search({"query": f"current price of {sym} stock crypto"}, session=session)
        if results.get("error"):
            return {"error": f"Stock/crypto search failed: {results.get('error')}"}
        
        return {
            "symbol": sym,
            "source": "stock_crypto",
            "results": results.get("results", [])[:5]
        }

    async def _tool_places_search(self, tool_input: Dict[str, Any], *, session=None) -> Dict[str, Any]:
        """Search for places near a location."""
        q = (tool_input or {}).get("query", "")
        loc = (tool_input or {}).get("location", "")
        if not q:
            return {"error": "Missing 'query' parameter"}
        
        search_query = f"places: {q}"
        if loc:
            search_query += f" near {loc}"
        
        results = await self._tool_web_search({"query": search_query}, session=session)
        if results.get("error"):
            return {"error": f"Places search failed: {results.get('error')}"}
        
        return {
            "query": q,
            "location": loc,
            "source": "places",
            "results": results.get("results", [])[:10]
        }

    # ------------------------------------------------------------------
    # Rabbit community tools — proxy to rabbit service via platform_api
    # ------------------------------------------------------------------

    async def _tool_list_rabbit_posts(self, tool_input: Dict[str, Any], *, session=None) -> Dict[str, Any]:
        return await self._tool_platform_api({"service": "rabbit", "endpoint": "/posts", "method": "GET", "body": tool_input or {}}, session=session)

    async def _tool_get_rabbit_post(self, tool_input: Dict[str, Any], *, session=None) -> Dict[str, Any]:
        post_id = (tool_input or {}).get("post_id", "")
        return await self._tool_platform_api({"service": "rabbit", "endpoint": f"/posts/{post_id}", "method": "GET"}, session=session)

    async def _tool_get_rabbit_community(self, tool_input: Dict[str, Any], *, session=None) -> Dict[str, Any]:
        slug = (tool_input or {}).get("slug", "")
        return await self._tool_platform_api({"service": "rabbit", "endpoint": f"/communities/{slug}", "method": "GET"}, session=session)

    async def _tool_delete_rabbit_post(self, tool_input: Dict[str, Any], *, session=None) -> Dict[str, Any]:
        post_id = (tool_input or {}).get("post_id", "")
        return await self._tool_platform_api({"service": "rabbit", "endpoint": f"/posts/{post_id}", "method": "DELETE"}, session=session)

    async def _tool_create_rabbit_comment(self, tool_input: Dict[str, Any], *, session=None) -> Dict[str, Any]:
        return await self._tool_platform_api({"service": "rabbit", "endpoint": "/comments", "method": "POST", "body": tool_input or {}}, session=session)

    async def _tool_delete_rabbit_comment(self, tool_input: Dict[str, Any], *, session=None) -> Dict[str, Any]:
        cid = (tool_input or {}).get("comment_id", "")
        return await self._tool_platform_api({"service": "rabbit", "endpoint": f"/comments/{cid}", "method": "DELETE"}, session=session)

    async def _tool_list_rabbit_comments(self, tool_input: Dict[str, Any], *, session=None) -> Dict[str, Any]:
        post_id = (tool_input or {}).get("post_id", "")
        return await self._tool_platform_api({"service": "rabbit", "endpoint": f"/posts/{post_id}/comments", "method": "GET"}, session=session)

    async def _tool_search_rabbit_posts(self, tool_input: Dict[str, Any], *, session=None) -> Dict[str, Any]:
        return await self._tool_platform_api({"service": "rabbit", "endpoint": "/posts/search", "method": "POST", "body": tool_input or {}}, session=session)

    async def _tool_rabbit_vote(self, tool_input: Dict[str, Any], *, session=None) -> Dict[str, Any]:
        return await self._tool_platform_api({"service": "rabbit", "endpoint": "/votes", "method": "POST", "body": tool_input or {}}, session=session)

    # ------------------------------------------------------------------
    # Info / utility tools
    # ------------------------------------------------------------------

    async def _tool_get_current_time(self, tool_input: Dict[str, Any], *, session=None) -> Dict[str, Any]:
        from datetime import datetime, timezone
        from zoneinfo import ZoneInfo
        now = datetime.now(timezone.utc)
        out: Dict[str, Any] = {"utc": now.isoformat(), "unix": int(now.timestamp()), "readable": now.strftime("%Y-%m-%d %H:%M:%S UTC")}
        tz = str((tool_input or {}).get("timezone") or "").strip()
        if tz and tz.upper() != "UTC":
            try:
                local = now.astimezone(ZoneInfo(tz))
                out.update({"timezone": tz, "local": local.isoformat(), "local_readable": local.strftime("%Y-%m-%d %H:%M:%S %Z (UTC%z)")})
            except Exception:
                out["timezone_error"] = f"unknown IANA timezone '{tz}' (use e.g. Asia/Tokyo, America/New_York, Europe/London)"
        return out

    async def _tool_get_system_info(self, tool_input: Dict[str, Any], *, session=None) -> Dict[str, Any]:
        return {"platform": "DevSwat Agent Engine", "version": "2.0", "tools_available": len(self._handler_map), "ed_service_tools": len(self.ED_SERVICE_TOOLS)}

    async def _tool_send_email(self, tool_input: Dict[str, Any], *, session=None) -> Dict[str, Any]:
        return await self._tool_platform_api({"service": "notification", "endpoint": "/email/send", "method": "POST", "body": tool_input or {}}, session=session)

    async def _tool_memory_stats(self, tool_input: Dict[str, Any], *, session=None) -> Dict[str, Any]:
        return await self._tool_platform_api({"service": "memory", "endpoint": "/memory/rag/stats", "method": "GET"}, session=session)

    async def _tool_generate_chart(self, tool_input: Dict[str, Any], *, session=None) -> Dict[str, Any]:
        return await self._tool_execute_code({"language": "python", "code": (tool_input or {}).get("code", "print('No chart code provided')")}, session=session)

    # ------------------------------------------------------------------
    # Hash Sphere tools — proxy to memory service
    # ------------------------------------------------------------------

    async def _tool_hash_sphere(self, tool_input: Dict[str, Any], *, session=None) -> Dict[str, Any]:
        action = (tool_input or {}).get("action", "search")
        return await self._tool_platform_api({"service": "memory", "endpoint": f"/memory/hash-sphere/{action}", "method": "POST", "body": tool_input or {}}, session=session)

    # ------------------------------------------------------------------
    # Workspace / session / options tools
    # ------------------------------------------------------------------

    async def _tool_workspace_snapshot(self, tool_input: Dict[str, Any], *, session=None) -> Dict[str, Any]:
        return await self._tool_platform_api({"service": "agent_engine", "endpoint": "/agents/", "method": "GET"}, session=session)

    async def _tool_session_log(self, tool_input: Dict[str, Any], *, session=None) -> Dict[str, Any]:
        sid = (tool_input or {}).get("session_id", "")
        return await self._tool_platform_api({"service": "agent_engine", "endpoint": f"/agents/sessions/{sid}/steps", "method": "GET"}, session=session)

    async def _tool_present_options(self, tool_input: Dict[str, Any], *, session=None) -> Dict[str, Any]:
        return {"type": "PickOne", "question": (tool_input or {}).get("question", ""), "options": (tool_input or {}).get("options", [])}

    async def _tool_run_agent(self, tool_input: Dict[str, Any], *, session=None) -> Dict[str, Any]:
        agent_id = (tool_input or {}).get("agent_id", "")
        return await self._tool_platform_api({"service": "agent_engine", "endpoint": f"/agents/{agent_id}/start", "method": "POST", "body": tool_input or {}}, session=session)

    async def _tool_schedule_agent(self, tool_input: Dict[str, Any], *, session=None) -> Dict[str, Any]:
        agent_id = (tool_input or {}).get("agent_id", "")
        return await self._tool_platform_api({"service": "agent_engine", "endpoint": f"/agents/{agent_id}/schedules", "method": "POST", "body": tool_input or {}}, session=session)

    _RUN_AGENT_TEAM_MAX_MEMBERS = 4
    _RUN_AGENT_TEAM_MEMBER_TIMEOUT_SECONDS = 240

    async def _run_team_member(self, member: Dict[str, Any], *, parent_session: AgentSession) -> Dict[str, Any]:
        """Run one team member as a real, independent AgentSession in its own db_session."""
        agent_id = str((member or {}).get("agent_id") or "").strip()
        goal = str((member or {}).get("goal") or "").strip()
        if not agent_id or not goal:
            return {"agent_id": agent_id, "success": False, "error": "Each team member needs both 'agent_id' and 'goal'."}

        from .db import async_session as _async_session

        try:
            member_uuid = uuid.UUID(agent_id)
        except ValueError:
            return {"agent_id": agent_id, "success": False, "error": f"Invalid agent_id '{agent_id}' — not a UUID."}

        async with _async_session() as db:
            result = await db.execute(select(AgentDefinition).where(AgentDefinition.id == member_uuid))
            agent = result.scalar_one_or_none()
            if not agent:
                return {"agent_id": agent_id, "success": False, "error": f"Team member agent '{agent_id}' not found."}
            if not agent.is_active:
                return {"agent_id": agent_id, "success": False, "error": f"Team member agent '{agent.name}' is not active."}

            parent_ctx = dict(parent_session.context or {})
            member_context = {
                "org_id": parent_ctx.get("org_id"),
                "team_lead_session_id": str(parent_session.id),
                "team_lead_agent_id": str(parent_session.agent_id),
            }
            child_session = await self.start_session(
                agent=agent,
                goal=goal,
                initial_context=member_context,
                user_id=parent_session.user_id,
                db_session=db,
            )
            try:
                loop_result = await asyncio.wait_for(
                    self.run_loop(child_session, agent, db),
                    timeout=self._RUN_AGENT_TEAM_MEMBER_TIMEOUT_SECONDS,
                )
            except asyncio.TimeoutError:
                return {
                    "agent_id": agent_id, "agent_name": agent.name, "session_id": str(child_session.id),
                    "success": False, "error": f"Team member timed out after {self._RUN_AGENT_TEAM_MEMBER_TIMEOUT_SECONDS}s.",
                }
            except Exception as e:
                return {"agent_id": agent_id, "agent_name": agent.name, "session_id": str(child_session.id), "success": False, "error": str(e)}

            return {
                "agent_id": agent_id,
                "agent_name": agent.name,
                "session_id": str(child_session.id),
                "success": loop_result.get("status") == "completed",
                "status": loop_result.get("status"),
                "output": loop_result.get("output"),
                "error": loop_result.get("error"),
            }

    async def _tool_run_agent_team(self, tool_input: Dict[str, Any], *, session: Optional[AgentSession] = None) -> Dict[str, Any]:
        """Spawn 2-4 specialist agents to work CONCURRENTLY, wait for all, return every member's output together.

        Use this to get independent competing drafts (e.g. two scriptwriters with
        different creative angles) so you can compare and pick/merge the best one,
        instead of committing to a single first attempt.
        """
        if not session or not getattr(session, "id", None):
            return {"error": "No active session — run_agent_team must be called from within an agent session."}

        if (session.context or {}).get("team_lead_session_id"):
            return {"error": "This session is itself a team member — nested teams are not allowed."}

        members = (tool_input or {}).get("members")
        if not isinstance(members, list) or not (1 < len(members) <= self._RUN_AGENT_TEAM_MAX_MEMBERS):
            return {"error": f"Provide 'members': a list of 2-{self._RUN_AGENT_TEAM_MAX_MEMBERS} {{agent_id, goal}} objects to run in parallel."}

        print(f"[RUN_AGENT_TEAM] Spawning {len(members)} team members concurrently for session {session.id}", flush=True)
        results = await asyncio.gather(*(self._run_team_member(m, parent_session=session) for m in members))
        succeeded = sum(1 for r in results if r.get("success"))
        print(f"[RUN_AGENT_TEAM] {succeeded}/{len(results)} team members completed successfully", flush=True)
        return {"members": results, "succeeded": succeeded, "total": len(results)}

    # ------------------------------------------------------------------
    # Agent self-call — agents_* and architect_* tools call own API
    # ------------------------------------------------------------------

    async def _tool_agent_self_call(self, tool_name: str, tool_input: Dict[str, Any], *, session=None) -> Dict[str, Any]:
        AGENT_ENDPOINTS = {
            "agents_list": ("GET", "/agents/"),
            "agents_create": ("POST", "/agents/"),
            "agents_delete": ("DELETE", "/agents/{agent_id}"),
            "agents_update": ("PATCH", "/agents/{agent_id}"),
            "agents_status": ("GET", "/agents/{agent_id}"),
            "agents_start": ("POST", "/agents/{agent_id}/start"),
            "agents_stop": ("POST", "/agents/{agent_id}/stop"),
            "agents_sessions": ("GET", "/agents/{agent_id}/sessions"),
            "agents_metrics": ("GET", "/agents/metrics"),
            "agents_available_tools": ("GET", "/agents/tools"),
            "agents_templates": ("GET", "/agents/templates"),
            "agents_versions": ("GET", "/agents/{agent_id}/versions"),
            "agents_session_detail": ("GET", "/agents/sessions/{session_id}"),
            "agents_session_steps": ("GET", "/agents/sessions/{session_id}/steps"),
            "agents_session_cancel": ("POST", "/agents/sessions/{session_id}/cancel"),
            "agents_session_trace": ("GET", "/agents/sessions/{session_id}/trace"),
            "architect_create_agent": ("POST", "/agents/"),
            "architect_plan": ("POST", "/agents/plan"),
            "architect_list_available_tools": ("GET", "/agents/tools"),
            "architect_list_providers": ("GET", "/agents/providers"),
            "architect_assign_goal": ("POST", "/agents/{agent_id}/start"),
            "architect_set_autonomy": ("PATCH", "/agents/{agent_id}"),
            "architect_create_schedule": ("POST", "/agents/{agent_id}/schedules"),
            "architect_create_webhook": ("POST", "/agents/{agent_id}/triggers"),
            "run_agent": ("POST", "/agents/{agent_id}/start"),
            "schedule_agent": ("POST", "/agents/{agent_id}/schedules"),
        }
        ep = AGENT_ENDPOINTS.get(tool_name)
        if not ep:
            return {"error": f"Unknown agent tool: {tool_name}"}
        method, path = ep
        for key in ["agent_id", "session_id"]:
            if f"{{{key}}}" in path:
                val = (tool_input or {}).get(key, "")
                path = path.replace(f"{{{key}}}", str(val))
        return await self._tool_platform_api({"service": "agent_engine", "endpoint": path, "method": method, "body": tool_input or {}}, session=session)

    # ------------------------------------------------------------------
    # Dynamic Tool Management — delegates to custom_tools module
    # These let Agent Engine sessions create/manage tools
    # ------------------------------------------------------------------

    async def _tool_create_tool(self, tool_input: dict, session=None):
        from .custom_tools import _custom_create_tool
        ctx = self._build_tool_ctx(session)
        return await _custom_create_tool(tool_input, ctx)

    async def _tool_list_tools(self, tool_input: dict, session=None):
        from .custom_tools import _custom_list_tools
        ctx = self._build_tool_ctx(session)
        return await _custom_list_tools(tool_input, ctx)

    async def _tool_delete_tool(self, tool_input: dict, session=None):
        from .custom_tools import _custom_delete_tool
        ctx = self._build_tool_ctx(session)
        return await _custom_delete_tool(tool_input, ctx)

    async def _tool_update_tool(self, tool_input: dict, session=None):
        from .custom_tools import _custom_update_tool
        ctx = self._build_tool_ctx(session)
        return await _custom_update_tool(tool_input, ctx)

    async def _tool_auto_build_tool(self, tool_input: dict, session=None):
        from .custom_tools import _custom_auto_build_tool
        ctx = self._build_tool_ctx(session)
        return await _custom_auto_build_tool(tool_input, ctx)

    async def _tool_check_tool_exists(self, tool_input: dict, session=None):
        from .custom_tools import _custom_check_tool_exists
        ctx = self._build_tool_ctx(session)
        return await _custom_check_tool_exists(tool_input, ctx)

    def _build_tool_ctx(self, session) -> dict:
        """Build a context dict from session for tool management handlers."""
        if session:
            return {
                "user_id": str(session.user_id) if hasattr(session, 'user_id') else
                           (session.get("user_id") if isinstance(session, dict) else "agent-system"),
                "org_id": (session.context.get("org_id", "") if hasattr(session, 'context') else ""),
                "user_role": (session.context.get("user_role", "user") if hasattr(session, 'context') else "user"),
            }
        return {"user_id": "agent-system", "org_id": "", "user_role": "system"}

    def register_tool_handler(self, name: str, handler: callable):
        """Register a tool handler into the unified handler map."""
        self._handler_map[name] = handler

    # ── INTELLIGENCE LAYER: Memory recall + learning persistence ──────

    async def _persist_learning_to_memory(
        self,
        agent_id: str,
        user_id: str,
        goal: str,
        outcome: str,
        patterns: List[Dict[str, Any]],
    ):
        """Persist learned patterns to Memory Service so they survive restarts.

        Called after _record_session_learning to make the in-memory learning
        loop patterns durable via Hash Sphere.
        """
        if not patterns:
            return

        # Build a compact learning summary
        pattern_lines = []
        for p in patterns[:5]:
            ptype = p.get("type", "pattern")
            if ptype == "proven_sequence":
                seq = " → ".join(p.get("sequence", []))
                pattern_lines.append(f"Proven: {seq} (success {p.get('success_rate', 0):.0%})")
            elif ptype == "avoid":
                pattern_lines.append(f"Avoid: {p.get('error', '')[:100]}")
            else:
                pattern_lines.append(f"{ptype}: {json.dumps(p)[:150]}")

        content = (
            f"Agent learning from goal: {goal[:200]}\n"
            f"Outcome: {outcome}\n"
            f"Patterns:\n" + "\n".join(f"- {l}" for l in pattern_lines)
        )

        try:
            url = f"{settings.MEMORY_SERVICE_URL.rstrip('/')}/memory/ingest"
            payload = {
                "content": content,
                "user_id": user_id or agent_id,
                "agent_id": agent_id,
                "metadata": {
                    "type": "agent_learning",
                    "goal": goal[:200],
                    "outcome": outcome,
                    "pattern_count": len(patterns),
                },
            }
            async with httpx.AsyncClient(timeout=10.0) as client:
                resp = await client.post(url, json=payload)
                if resp.status_code in (200, 201):
                    logger.info(f"[INTELLIGENCE] Persisted {len(patterns)} patterns for agent {agent_id}")
        except Exception as e:
            logger.debug(f"[INTELLIGENCE] Failed to persist learning: {e}")

    def _record_session_learning(
        self,
        session: 'AgentSession',
        agent: 'AgentDefinition',
        result: Dict[str, Any],
        step_history: list,
        start_time: float,
    ):
        """
        Record session outcome for learning.
        
        This enables PERSISTENT LEARNING - agents improve over time.
        Called at the end of every run_loop execution.
        Records to in-memory learning loop AND persists to Memory Service.
        """
        import time
        _patterns_to_persist: List[Dict[str, Any]] = []
        try:
            loop = get_learning_loop()
            duration = time.time() - start_time
            loop.record_execution(
                session_id=str(session.id),
                agent_id=str(agent.id),
                goal=session.current_goal or "",
                goal_achieved=(result.get("status") == "completed"),
                steps_taken=session.loop_count or 0,
                tokens_used=session.total_tokens_used or 0,
                duration_seconds=duration,
                step_history=step_history,
                error_message=result.get("error"),
                final_output=result.get("output"),
                context=session.context or {},
            )
            logger.info(f"[LEARNING] Recorded session {session.id} outcome: {result.get('status')}")

            # Extract patterns for persistence
            recs = loop.get_recommendations(
                session.current_goal or "",
                list(self._handler_map.keys()),
            )
            if recs.get("confidence", 0) > 0.2:
                for seq in recs.get("suggested_sequences", [])[:3]:
                    _patterns_to_persist.append({
                        "type": "proven_sequence",
                        "sequence": seq.get("sequence", []),
                        "success_rate": seq.get("success_rate", 0),
                    })
                for avoid in recs.get("patterns_to_avoid", [])[:3]:
                    _patterns_to_persist.append({
                        "type": "avoid",
                        "error": avoid.get("error", "")[:200],
                        "occurrences": avoid.get("occurrences", 0),
                    })
        except Exception as e:
            logger.warning(f"[LEARNING] Failed to record: {e}")

        # Persist to Memory Service (durable across restarts)
        if _patterns_to_persist:
            import asyncio
            try:
                user_id = str(session.user_id) if session.user_id else ""
                asyncio.ensure_future(self._persist_learning_to_memory(
                    agent_id=str(agent.id),
                    user_id=user_id,
                    goal=session.current_goal or "",
                    outcome=result.get("status", "unknown"),
                    patterns=_patterns_to_persist,
                ))
            except Exception as e:
                logger.debug(f"[LEARNING] Persistence dispatch failed: {e}")

        # Phase 3.4: Record agent behavior for value drift detection
        try:
            dm = get_drift_manager()
            tool_names = [s.get("tool_name", "") for s in step_history if s.get("tool_name")]
            dm.record_decision(
                agent_id=str(agent.id),
                decision_type="session_complete",
                context={
                    "goal": session.current_goal or "",
                    "status": result.get("status"),
                    "tools_used": tool_names,
                    "steps": session.loop_count or 0,
                },
            )
            # Check for cluster drift (DSID-P boundary enforcement)
            if tool_names:
                for tn in tool_names:
                    drift_alert = dm.check_cluster_drift(
                        str(agent.id),
                        {"action_type": "tool_call", "tool_name": tn},
                    )
                    if drift_alert:
                        logger.warning(f"[DRIFT] Cluster drift detected for agent {agent.id}: {drift_alert}")
        except Exception as e:
            logger.debug(f"[DRIFT] Failed to record drift data: {e}")

class TriggerManager:
    """Manages workflow triggers for agents."""

    async def check_triggers(
        self,
        event_type: str,
        event_data: Dict[str, Any],
        db_session: AsyncSession,
    ) -> List[WorkflowTrigger]:
        """Find triggers that match an event."""
        result = await db_session.execute(
            select(WorkflowTrigger)
            .where(WorkflowTrigger.is_active == True)
            .where(WorkflowTrigger.trigger_type == "event")
            .where(WorkflowTrigger.event_type == event_type)
        )
        triggers = result.scalars().all()

        matching = []
        for trigger in triggers:
            if self._matches_filter(trigger.event_filter, event_data):
                matching.append(trigger)

        return matching

    async def process_webhook(
        self,
        trigger_id: str,
        payload: Dict[str, Any],
        secret: str,
        db_session: AsyncSession,
    ) -> Optional[WorkflowTrigger]:
        """Process a webhook trigger."""
        result = await db_session.execute(
            select(WorkflowTrigger)
            .where(WorkflowTrigger.id == trigger_id)
            .where(WorkflowTrigger.trigger_type == "webhook")
            .where(WorkflowTrigger.is_active == True)
        )
        trigger = result.scalar_one_or_none()

        if not trigger:
            return None

        if trigger.webhook_secret and trigger.webhook_secret != secret:
            return None

        return trigger

    async def get_scheduled_triggers(
        self,
        db_session: AsyncSession,
    ) -> List[WorkflowTrigger]:
        """Get triggers that are due to run."""
        now = datetime.utcnow()
        result = await db_session.execute(
            select(WorkflowTrigger)
            .where(WorkflowTrigger.is_active == True)
            .where(WorkflowTrigger.trigger_type == "schedule")
            .where(WorkflowTrigger.next_run_at <= now)
        )
        return list(result.scalars().all())

    def _matches_filter(
        self,
        filter_config: Optional[Dict[str, Any]],
        event_data: Dict[str, Any],
    ) -> bool:
        """Check if event data matches filter."""
        if not filter_config:
            return True

        for key, expected in filter_config.items():
            actual = event_data.get(key)
            if actual != expected:
                return False

        return True


agent_executor = AgentExecutor()
trigger_manager = TriggerManager()
