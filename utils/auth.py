"""Firebase ID token verification and user-isolation helpers for FastAPI."""

import logging
import os
from typing import Dict, Optional

from fastapi import HTTPException, Security, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from google.auth.transport import requests as google_requests
from google.oauth2 import id_token as google_id_token

logger = logging.getLogger(__name__)

_bearer_scheme = HTTPBearer(auto_error=False)
_google_request = google_requests.Request()


def _is_auth_required() -> bool:
    return os.getenv("REQUIRE_AUTH", "true").lower() == "true"


def _get_firebase_project_id() -> str:
    return os.getenv("FIREBASE_PROJECT_ID", "farmerai-8cb32").strip()


def verify_firebase_claims(
    credentials: Optional[HTTPAuthorizationCredentials] = Security(_bearer_scheme),
) -> Optional[Dict[str, Optional[str]]]:
    """Verify Firebase Bearer ID token and return {'uid', 'email'} (or None when auth disabled)."""
    if not _is_auth_required():
        if not credentials or not credentials.credentials:
            return None

    if not credentials or credentials.scheme.lower() != "bearer" or not credentials.credentials:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing or invalid Authorization Bearer token.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    token = credentials.credentials
    project_id = _get_firebase_project_id()

    try:
        decoded = google_id_token.verify_firebase_token(
            token,
            _google_request,
            audience=project_id,
        )
    except Exception as exc:
        logger.warning("Firebase ID token verification failed: %s", exc)
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or expired Firebase authentication token.",
            headers={"WWW-Authenticate": "Bearer"},
        ) from exc

    uid = decoded.get("user_id") or decoded.get("sub")
    if not uid:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Token missing user identifier.",
            headers={"WWW-Authenticate": "Bearer"},
        )
    return {
        "uid": str(uid),
        "email": decoded.get("email"),
    }


def verify_firebase_token(
    credentials: Optional[HTTPAuthorizationCredentials] = Security(_bearer_scheme),
) -> Optional[str]:
    """Verify Firebase Bearer ID token and return authenticated UID (or None when auth disabled)."""
    claims = verify_firebase_claims(credentials)
    return claims["uid"] if claims else None


def resolve_authorized_user_id(
    verified_uid: Optional[str],
    requested_user_id: Optional[str],
) -> str:
    """Ensure the caller cannot impersonate or access another user's resources."""
    if verified_uid is None:
        return requested_user_id or "anonymous"

    if requested_user_id and requested_user_id != verified_uid:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Forbidden: user_id does not match authenticated Firebase user.",
        )
    return verified_uid
