"""Client for the billing service's metering API (hold credits, then charge measured usage).

Fails closed: if billing cannot be reached, platform-paid work does not run."""
from __future__ import annotations

import logging
import os
from typing import Any, Dict, Optional

import httpx

logger = logging.getLogger(__name__)


class InsufficientCredits(Exception):
    def __init__(self, available: int, required: int):
        super().__init__(f"Not enough credits (available {available}, required {required})")
        self.available = available
        self.required = required


class BillingUnavailable(Exception):
    pass


def _base() -> str:
    return os.getenv("BILLING_SERVICE_URL", "http://billing_service:8000").rstrip("/")


def _headers() -> Dict[str, str]:
    key = os.getenv("BILLING_INTERNAL_KEY") or os.getenv("AUTH_INTERNAL_SERVICE_KEY") or ""
    return {"X-Internal-Service-Key": key}


async def _post(path: str, payload: Dict[str, Any]) -> httpx.Response:
    try:
        async with httpx.AsyncClient(timeout=10.0) as client:
            return await client.post(f"{_base()}{path}", json=payload, headers=_headers())
    except httpx.HTTPError as e:
        raise BillingUnavailable(f"billing unreachable: {e}") from e


async def reserve(user_id: str, credits: int, reference_type: str, reference_id: str,
                  metadata: Optional[Dict[str, Any]] = None) -> str:
    resp = await _post("/billing/credits/reserve", {
        "user_id": user_id, "credits": credits, "reference_type": reference_type,
        "reference_id": reference_id, "metadata": metadata or {},
    })
    if resp.status_code == 402:
        body = resp.json()
        available = int(body.get("available") or 0)
        if 1 <= available < credits:
            # Hold what is left rather than refusing a user who still has credits; settle charges
            # the measured cost and tolerates a small overage.
            return await reserve(user_id, available, reference_type, reference_id, metadata)
        raise InsufficientCredits(body.get("available", 0), body.get("required", credits))
    if resp.status_code != 200:
        raise BillingUnavailable(f"reserve failed ({resp.status_code}): {resp.text[:200]}")
    return resp.json()["reservation_id"]


async def settle(reservation_id: str, usage: Optional[Dict[str, Any]] = None, credits: Optional[int] = None,
                 description: Optional[str] = None) -> Dict[str, Any]:
    payload: Dict[str, Any] = {"reservation_id": reservation_id, "description": description}
    if usage is not None:
        payload["usage"] = usage
    else:
        payload["credits"] = credits or 0
    resp = await _post("/billing/credits/settle", payload)
    if resp.status_code != 200:
        # The hold stays in place and expires back to the user; never charge twice by retrying blindly.
        logger.error("settle %s failed (%s): %s", reservation_id, resp.status_code, resp.text[:200])
        return {}
    return resp.json()


async def release(reservation_id: str) -> None:
    try:
        resp = await _post("/billing/credits/release", {"reservation_id": reservation_id})
        if resp.status_code != 200:
            logger.error("release %s failed (%s)", reservation_id, resp.status_code)
    except BillingUnavailable:
        logger.error("release %s failed: billing unreachable (hold will expire)", reservation_id)


class NotPriced(Exception):
    pass


async def quote(usage: Dict[str, Any]) -> int:
    """Credits the billing service would charge for this usage (used to size holds)."""
    resp = await _post("/billing/credits/quote", usage)
    if resp.status_code == 422:
        raise NotPriced(resp.json().get("detail", "no published rate"))
    if resp.status_code != 200:
        raise BillingUnavailable(f"quote failed ({resp.status_code})")
    return int(resp.json()["credits"])
