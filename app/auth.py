"""Zero-dependency HMAC-SHA256 signed session cookie helpers for /admin authentication."""

from __future__ import annotations

import base64
import hashlib
import hmac
import secrets
import time

from fastapi import Request

ADMIN_COOKIE_NAME = "admin_session"
SESSION_TTL_SECONDS = 86_400


def get_signing_key(admin_password: str, session_secret: str = "") -> bytes:
    """Derive a 32-byte HMAC signing key from ADMIN_SESSION_SECRET or ADMIN_PASSWORD."""
    secret = session_secret.strip()
    if secret:
        return hashlib.sha256(secret.encode("utf-8")).digest()
    return hashlib.sha256(f"indic-empathy-admin:{admin_password}".encode()).digest()


def verify_credentials(
    username: str,
    password: str,
    expected_username: str,
    expected_password: str,
) -> bool:
    """Fail closed if ADMIN_PASSWORD is empty; otherwise verify with constant-time compare."""
    if not expected_password.strip():
        return False
    user_ok = secrets.compare_digest(
        username.encode("utf-8"),
        expected_username.encode("utf-8"),
    )
    pass_ok = secrets.compare_digest(
        password.encode("utf-8"),
        expected_password.encode("utf-8"),
    )
    return user_ok and pass_ok


def create_session_token(
    username: str,
    signing_key: bytes,
    ttl_seconds: int = SESSION_TTL_SECONDS,
    now: int | None = None,
) -> str:
    """Create a base64url(username:exp_ts).hmac_hex session token."""
    current_ts = int(time.time()) if now is None else int(now)
    exp_ts = current_ts + ttl_seconds
    payload_bytes = f"{username}:{exp_ts}".encode()
    payload_b64 = base64.urlsafe_b64encode(payload_bytes).decode("ascii").rstrip("=")
    sig = hmac.new(signing_key, payload_b64.encode("ascii"), hashlib.sha256).hexdigest()
    return f"{payload_b64}.{sig}"


def verify_session_token(
    token: str | None,
    expected_username: str,
    signing_key: bytes,
    now: int | None = None,
) -> bool:
    """Verify HMAC signature, expiration timestamp, and username cleanly."""
    if not token or "." not in token:
        return False
    payload_b64, sig = token.split(".", 1)
    if not payload_b64 or not sig:
        return False

    expected_sig = hmac.new(
        signing_key,
        payload_b64.encode("ascii"),
        hashlib.sha256,
    ).hexdigest()
    if not secrets.compare_digest(sig.encode("utf-8"), expected_sig.encode("utf-8")):
        return False

    padding = "=" * (-len(payload_b64) % 4)
    try:
        decoded = base64.urlsafe_b64decode(f"{payload_b64}{padding}".encode("ascii")).decode(
            "utf-8"
        )
    except Exception:
        return False

    if ":" not in decoded:
        return False
    username, exp_raw = decoded.rsplit(":", 1)
    try:
        exp_ts = int(exp_raw)
    except ValueError:
        return False

    current_ts = int(time.time()) if now is None else int(now)
    if exp_ts <= current_ts:
        return False
    return secrets.compare_digest(
        username.encode("utf-8"),
        expected_username.encode("utf-8"),
    )


def is_https_request(request: Request) -> bool:
    """Return True when served over HTTPS directly or behind an HTTPS proxy."""
    if request.url.scheme.lower() == "https":
        return True
    forwarded_proto = request.headers.get("x-forwarded-proto", "")
    first_proto = forwarded_proto.split(",", 1)[0].strip().lower()
    return first_proto == "https"
