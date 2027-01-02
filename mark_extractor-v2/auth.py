import base64
import hashlib
import hmac
import json
import os
import re
import secrets
import time
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

from fastapi import HTTPException, Request, Response

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
USERS_FILE = os.path.join(BASE_DIR, "users.json")
SECRET_FILE = os.path.join(BASE_DIR, ".auth_secret")
COOKIE_NAME = "markflow_session"
SESSION_TTL_SECONDS = 14 * 24 * 3600  # 14 days

# Simple in-memory rate limiter for auth failures: ip -> [timestamps]
_FAILED_ATTEMPTS: Dict[str, List[float]] = {}
_MAX_FAILS = 12
_WINDOW_SECONDS = 120


def _load_secret() -> bytes:
    env_secret = os.getenv("AUTH_SECRET", "").strip()
    if env_secret:
        return env_secret.encode("utf-8")
    if os.path.exists(SECRET_FILE):
        try:
            with open(SECRET_FILE, "r", encoding="utf-8") as f:
                s = f.read().strip()
                if len(s) >= 32:
                    return s.encode("utf-8")
        except Exception:
            pass
    new_secret = secrets.token_hex(32)
    try:
        with open(SECRET_FILE, "w", encoding="utf-8") as f:
            f.write(new_secret)
    except Exception:
        pass
    return new_secret.encode("utf-8")


_AUTH_SECRET = _load_secret()


def _hash_value(value: str) -> str:
    salt = secrets.token_bytes(16)
    dk = hashlib.scrypt(value.encode("utf-8"), salt=salt, n=2**14, r=8, p=1, dklen=32)
    return f"{salt.hex()}:{dk.hex()}"


def _verify_hash(value: str, stored: str) -> bool:
    try:
        salt_hex, dk_hex = stored.split(":", 1)
        salt = bytes.fromhex(salt_hex)
        expected = bytes.fromhex(dk_hex)
        actual = hashlib.scrypt(value.encode("utf-8"), salt=salt, n=2**14, r=8, p=1, dklen=32)
        return hmac.compare_digest(actual, expected)
    except Exception:
        return False


def _load_users() -> List[Dict[str, Any]]:
    if os.path.exists(USERS_FILE):
        try:
            with open(USERS_FILE, "r", encoding="utf-8") as f:
                data = json.load(f)
                if isinstance(data, list):
                    return data
        except Exception:
            return []
    return []


def _save_users(users: List[Dict[str, Any]]) -> None:
    tmp_path = f"{USERS_FILE}.tmp.{os.getpid()}"
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(users, f, indent=2)
    os.replace(tmp_path, USERS_FILE)


def seed_admin_from_env() -> None:
    """Optionally seed an admin from Render env vars so it persists across restarts."""
    env_user = os.getenv("ADMIN_USERNAME", "").strip()
    env_pass = os.getenv("ADMIN_PASSWORD", "")
    if not env_user or len(env_pass) < 6:
        return
    users = _load_users()
    if any((u.get("username") or "").strip().lower() == env_user.lower() for u in users):
        return
    env_email = os.getenv("ADMIN_EMAIL", "").strip().lower()
    users.append({
        "username": env_user,
        "email": env_email,
        "full_name": env_user,
        "password_hash": _hash_value(env_pass),
        "token_version": 1,
        "created_at": datetime.now().strftime("%Y-%m-%d %H:%M"),
    })
    _save_users(users)


def _public_user(u: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "username": u.get("username", ""),
        "email": u.get("email", ""),
        "full_name": u.get("full_name", "") or u.get("username", ""),
        "created_at": u.get("created_at", ""),
    }


def _sign_token(username: str, token_version: int) -> str:
    exp = int(time.time()) + SESSION_TTL_SECONDS
    payload = json.dumps({"u": username, "v": token_version, "exp": exp}, separators=(",", ":")).encode("utf-8")
    b64 = base64.urlsafe_b64encode(payload).rstrip(b"=").decode("ascii")
    sig = hmac.new(_AUTH_SECRET, b64.encode("ascii"), hashlib.sha256).hexdigest()
    return f"{b64}.{sig}"


def _verify_token(token: str) -> Optional[Tuple[str, int]]:
    if not token or "." not in token:
        return None
    try:
        b64, sig = token.split(".", 1)
        expected = hmac.new(_AUTH_SECRET, b64.encode("ascii"), hashlib.sha256).hexdigest()
        if not hmac.compare_digest(sig, expected):
            return None
        padded = b64 + "=" * (-len(b64) % 4)
        payload = json.loads(base64.urlsafe_b64decode(padded.encode("ascii")).decode("utf-8"))
        if int(payload.get("exp", 0)) < int(time.time()):
            return None
        return str(payload["u"]), int(payload.get("v", 1))
    except Exception:
        return None


def set_session_cookie(response: Response, user: Dict[str, Any], request: Optional[Request] = None) -> None:
    token = _sign_token(user["username"], int(user.get("token_version", 1)))
    is_https = False
    if request is not None:
        proto = (request.headers.get("x-forwarded-proto") or request.url.scheme or "").lower()
        is_https = proto == "https"
    response.set_cookie(
        key=COOKIE_NAME,
        value=token,
        max_age=SESSION_TTL_SECONDS,
        httponly=True,
        samesite="lax",
        secure=is_https,
        path="/",
    )


def clear_session_cookie(response: Response) -> None:
    response.delete_cookie(key=COOKIE_NAME, path="/", samesite="lax")


def _client_ip(request: Request) -> str:
    fwd = request.headers.get("x-forwarded-for", "")
    if fwd:
        return fwd.split(",")[0].strip()
    return request.client.host if request.client else "unknown"


def _check_rate_limit(request: Request) -> None:
    ip = _client_ip(request)
    now = time.time()
    recent = [t for t in _FAILED_ATTEMPTS.get(ip, []) if now - t < _WINDOW_SECONDS]
    _FAILED_ATTEMPTS[ip] = recent
    if len(recent) >= _MAX_FAILS:
        raise HTTPException(
            status_code=429,
            detail="Too many failed attempts. Please wait 2 minutes and try again.",
        )


def _record_failure(request: Request) -> None:
    ip = _client_ip(request)
    _FAILED_ATTEMPTS.setdefault(ip, []).append(time.time())


def _clear_failures(request: Request) -> None:
    _FAILED_ATTEMPTS.pop(_client_ip(request), None)


def get_current_user(request: Request) -> Optional[Dict[str, Any]]:
    token = request.cookies.get(COOKIE_NAME, "")
    if not token:
        auth_header = request.headers.get("authorization", "")
        if auth_header.lower().startswith("bearer "):
            token = auth_header[7:].strip()
    parsed = _verify_token(token)
    if not parsed:
        return None
    username, token_version = parsed
    for u in _load_users():
        if (u.get("username") or "").strip().lower() == username.strip().lower():
            if int(u.get("token_version", 1)) == token_version:
                return u
            return None
    return None


def require_admin(request: Request) -> Dict[str, Any]:
    user = get_current_user(request)
    if not user:
        raise HTTPException(status_code=401, detail="Authentication required. Please sign in.")
    return user


def has_admin() -> bool:
    return len(_load_users()) > 0


def auth_status_payload(request: Request) -> Dict[str, Any]:
    users = _load_users()
    current = get_current_user(request)
    return {
        "has_admin": len(users) > 0,
        "authenticated": current is not None,
        "user": _public_user(current) if current else None,
    }


def register_admin(
    request: Request,
    username: str,
    password: str,
    email: str = "",
) -> Dict[str, Any]:
    _check_rate_limit(request)
    username = (username or "").strip()
    email = (email or "").strip().lower()

    if not re.fullmatch(r"[A-Za-z0-9._-]{3,32}", username):
        raise HTTPException(
            status_code=400,
            detail="Username must be 3–32 characters (letters, numbers, dot, underscore, hyphen).",
        )
    if not email or not re.fullmatch(r"[^@\s]+@[^@\s]+\.[^@\s]+", email):
        raise HTTPException(status_code=400, detail="Please enter a valid email address.")
    if not password or len(password) < 6:
        raise HTTPException(status_code=400, detail="Password must be at least 6 characters.")

    users = _load_users()
    if any((u.get("username") or "").strip().lower() == username.lower() for u in users):
        raise HTTPException(status_code=409, detail="That username is already taken. Please Sign In instead.")
    if any((u.get("email") or "").strip().lower() == email for u in users):
        raise HTTPException(status_code=409, detail="That email is already registered. Please Sign In instead.")

    new_user = {
        "username": username,
        "email": email,
        "full_name": username,
        "password_hash": _hash_value(password),
        "token_version": 1,
        "created_at": datetime.now().strftime("%Y-%m-%d %H:%M"),
    }
    users.append(new_user)
    _save_users(users)
    _clear_failures(request)
    return new_user


def authenticate_user(request: Request, identifier: str, password: str) -> Dict[str, Any]:
    _check_rate_limit(request)
    ident = (identifier or "").strip().lower()
    if not ident or not password:
        raise HTTPException(status_code=400, detail="Enter both username/email and password.")

    users = _load_users()
    if not users:
        raise HTTPException(
            status_code=404,
            detail="No account found yet. If the server restarted on Free Tier, tap Sign Up to create your account again.",
        )

    matched_user = None
    for u in users:
        u_name = (u.get("username") or "").strip().lower()
        u_email = (u.get("email") or "").strip().lower()
        if u_name == ident or (u_email and u_email == ident):
            matched_user = u
            break

    if not matched_user:
        _record_failure(request)
        raise HTTPException(
            status_code=404,
            detail="Account not found. Check your username/email or tap Sign Up to create it.",
        )

    if not _verify_hash(password, matched_user.get("password_hash", "")):
        _record_failure(request)
        raise HTTPException(status_code=401, detail="Incorrect password. Please try again or use Forgot password.")

    _clear_failures(request)
    return matched_user


def reset_password(
    request: Request,
    identifier: str,
    new_password: str,
) -> Dict[str, Any]:
    _check_rate_limit(request)
    ident = (identifier or "").strip().lower()
    if not ident:
        raise HTTPException(status_code=400, detail="Enter your username or email.")
    if not new_password or len(new_password) < 6:
        raise HTTPException(status_code=400, detail="New password must be at least 6 characters.")

    users = _load_users()
    for u in users:
        u_name = (u.get("username") or "").strip().lower()
        u_email = (u.get("email") or "").strip().lower()
        if u_name == ident or (u_email and u_email == ident):
            u["password_hash"] = _hash_value(new_password)
            u["token_version"] = int(u.get("token_version", 1)) + 1
            _save_users(users)
            _clear_failures(request)
            return u

    _record_failure(request)
    raise HTTPException(status_code=404, detail="No account found with that username or email.")


def recover_username(request: Request, email: str) -> str:
    _check_rate_limit(request)
    email_norm = (email or "").strip().lower()
    if not email_norm or not re.fullmatch(r"[^@\s]+@[^@\s]+\.[^@\s]+", email_norm):
        raise HTTPException(status_code=400, detail="Enter a valid registered email address.")

    for u in _load_users():
        if (u.get("email") or "").strip().lower() == email_norm:
            _clear_failures(request)
            return u.get("username", "")

    _record_failure(request)
    raise HTTPException(status_code=404, detail="No account found for that email address.")


def list_admins_public() -> List[Dict[str, Any]]:
    return [_public_user(u) for u in _load_users()]
