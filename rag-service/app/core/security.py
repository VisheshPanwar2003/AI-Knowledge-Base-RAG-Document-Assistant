from fastapi import Header, HTTPException, status
from app.core.config import settings


async def verify_internal_api_key(
    x_internal_api_key: str = Header(..., alias="X-Internal-API-Key")
) -> str:
    if x_internal_api_key != settings.internal_api_key:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing internal API key.",
        )
    return x_internal_api_key