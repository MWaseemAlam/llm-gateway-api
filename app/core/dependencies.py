from __future__ import annotations

from fastapi import Header, HTTPException, status


async def get_current_user_id(x_api_key: str | None = Header(default=None)) -> str:
    """
    Minimal auth stub: treats the API key itself as the user/tenant id so
    token usage and rate limits can be tracked per caller.

    Swap this for real JWT/OAuth2 validation (see notes in README) -
    the rest of the app only depends on getting a stable user_id string back,
    so nothing else needs to change.
    """
    if not x_api_key:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing X-API-Key header",
        )
    return x_api_key
