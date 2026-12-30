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

USERS_FILE = "users.json"
SECRET_FILE = ".auth_secret"
COOKIE_NAME = "markflow_session"
SESSION_TTL_SECONDS = 14 * 24 * 3600  # 14 days
_RECOVERY_ALPHABET = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789"  # No ambiguous 0/O/1/I

# Simple in-memory rate limiter for auth failures: ip -> [timestamps]
_FAILED_ATTEMPTS: Dict[str, List[float]] = {}
_MAX_FAILS = 8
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


def generate_recovery_key() -> str:
    parts = [
        "".join(secrets.choice(_RECOVERY_ALPHABET) for _ in range(4))
        for _ in range(3)
    ]
    return "MF-" + "-".join(parts)


def _normalize_recovery_key(key: str) -> str:
    return re.sub(r"[^A-Z0-9]", "", (key or "").upper())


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
    with open(USERS_FILE, "w", encoding="utf-8") as f:
        json.dump(users, f, indent=2)


def seed_admin_from_env() -> None:
    """Optionally seed the first admin from Render env vars if no admin exists."""
    users = _load_users()
    if users:
        return
    env_user = os.getenv("ADMIN_USERNAME", "").strip()
    env_pass = os.getenv("ADMIN_PASSWORD", "")
    if not env_user or len(env_pass) < 6:
        return
    env_email = os.getenv("ADMIN_EMAIL", "").strip().lower()
    env_name = os.getenv("ADMIN_NAME", "Administrator").strip() or "Administrator"
    rec_key = os.getenv("ADMIN_RECOVERY_CODE", "").strip() or generate_recovery_key()
    users.append({
        "username": env_user,
        "email": env_email,
        "full_name": env_name,
        "password_hash": _hash_value(env_pass),
        "recovery_hash": _hash_value(_normalize_recovery_key(rec_key)),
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
    now = time.time()
    _FAILED_ATTEMPTS.setdefault(ip, []).append(now)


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
        if u.get("username", "").lower() == username.lower():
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
        "setup_code_required": len(users) > 0 and current is None,
    }


def _env_recovery_matches(raw_key: str) -> bool:
    env_code = os.getenv("ADMIN_RECOVERY_CODE", "").strip()
    if not env_code or not raw_key:
        return False
    return hmac.compare_digest(_normalize_recovery_key(raw_key), _normalize_recovery_key(env_code))


def _env_setup_matches(raw_code: str) -> bool:
    env_code = os.getenv("ADMIN_SETUP_CODE", "").strip()
    if not env_code or not raw_code:
        return False
    return hmac.compare_digest(raw_code.strip(), env_code)


def register_admin(
    request: Request,
    username: str,
    password: str,
    email: str = "",
    full_name: str = "",
    setup_code: str = "",
) -> Tuple[Dict[str, Any], str]:
    _check_rate_limit(request)
    username = (username or "").strip()
    email = (email or "").strip().lower()
    full_name = (full_name or "").strip()

    if not re.fullmatch(r"[A-Za-z0-9._-]{3,32}", username):
        raise HTTPException(
            status_code=400,
            detail="Username must be 3–32 characters (letters, numbers, dot, underscore, hyphen).",
        )
    if not password or len(password) < 6:
        raise HTTPException(status_code=400, detail="Password must be at least 6 characters.")
    if email and not re.fullmatch(r"[^@\s]+@[^@\s]+\.[^@\s]+", email):
        raise HTTPException(status_code=400, detail="Please enter a valid email address.")

    users = _load_users()
    current = get_current_user(request)

    # First admin can always be created freely; additional admins require an active admin session
    # or a valid setup/recovery code so strangers cannot register on a deployed site.
    if users and current is None:
        code_ok = _env_setup_matches(setup_code) or _env_recovery_matches(setup_code)
        if not code_ok and setup_code:
            norm_code = _normalize_recovery_key(setup_code)
            code_ok = any(_verify_hash(norm_code, u.get("recovery_hash", "")) for u in users)
        if not code_ok:
            _record_failure(request)
            raise HTTPException(
                status_code=403,
                detail="An admin already exists. Enter an existing Admin Recovery Key (or sign in as admin) to add a new admin.",
            )

    if any(u.get("username", "").lower() == username.lower() for u in users):
        raise HTTPException(status_code=409, detail="That username is already taken.")
    if email and any((u.get("email") or "").lower() == email for u in users):
        raise HTTPException(status_code=409, detail="That email is already registered.")

    recovery_key = generate_recovery_key()
    new_user = {
        "username": username,
        "email": email,
        "full_name": full_name or username,
        "password_hash": _hash_value(password),
        "recovery_hash": _hash_value(_normalize_recovery_key(recovery_key)),
        "token_version": 1,
        "created_at": datetime.now().strftime("%Y-%m-%d %H:%M"),
    }
    users.append(new_user)
    _save_users(users)
    _clear_failures(request)
    return new_user, recovery_key


def authenticate_user(request: Request, identifier: str, password: str) -> Dict[str, Any]:
    _check_rate_limit(request)
    ident = (identifier or "").strip().lower()
    if not ident or not password:
        raise HTTPException(status_code=400, detail="Enter both username/email and password.")

    users = _load_users()
    for u in users:
        if u.get("username", "").lower() == ident or (u.get("email") and u["email"].lower() == ident):
            if _verify_hash(password, u.get("password_hash", "")):
                _clear_failures(request)
                return u
            break

    _record_failure(request)
    raise HTTPException(status_code=401, detail="Invalid username or password.")


def reset_password_with_recovery(
    request: Request,
    username: str,
    recovery_key: str,
    new_password: str,
) -> Tuple[Dict[str, Any], str]:
    _check_rate_limit(request)
    ident = (username or "").strip().lower()
    if not ident:
        raise HTTPException(status_code=400, detail="Enter your username or email.")
    if not recovery_key or not recovery_key.strip():
        raise HTTPException(status_code=400, detail="Enter your Admin Recovery Key.")
    if not new_password or len(new_password) < 6:
        raise HTTPException(status_code=400, detail="New password must be at least 6 characters.")

    users = _load_users()
    norm_key = _normalize_recovery_key(recovery_key)
    for u in users:
        if u.get("username", "").lower() == ident or (u.get("email") and u["email"].lower() == ident):
            matched = _env_recovery_matches(recovery_key) or _verify_hash(norm_key, u.get("recovery_hash", ""))
            if not matched:
                _record_failure(request)
                raise HTTPException(status_code=401, detail="Incorrect Recovery Key for this account.")
            new_recovery_key = generate_recovery_key()
            u["password_hash"] = _hash_value(new_password)
            u["recovery_hash"] = _hash_value(_normalize_recovery_key(new_recovery_key))
            u["token_version"] = int(u.get("token_version", 1)) + 1
            _save_users(users)
            _clear_failures(request)
            return u, new_recovery_key

    _record_failure(request)
    raise HTTPException(status_code=404, detail="No admin account found with that username or email.")


def recover_username_with_key(
    request: Request,
    recovery_key: str,
    email: str = "",
) -> str:
    _check_rate_limit(request)
    email_norm = (email or "").strip().lower()
    if not recovery_key or not recovery_key.strip():
        raise HTTPException(status_code=400, detail="Enter your Admin Recovery Key.")

    users = _load_users()
    norm_key = _normalize_recovery_key(recovery_key)
    env_match = _env_recovery_matches(recovery_key)

    for u in users:
        if email_norm and (u.get("email") or "").lower() != email_norm:
            continue
        if env_match or _verify_hash(norm_key, u.get("recovery_hash", "")):
            _clear_failures(request)
            return u.get("username", "")

    _record_failure(request)
    raise HTTPException(status_code=404, detail="Recovery Key did not match any admin account.")


def rotate_recovery_key_for_user(username: str) -> str:
    users = _load_users()
    for u in users:
        if u.get("username", "").lower() == (username or "").lower():
            new_key = generate_recovery_key()
            u["recovery_hash"] = _hash_value(_normalize_recovery_key(new_key))
            _save_users(users)
            return new_key
    raise HTTPException(status_code=404, detail="Admin account not found.")


def list_admins_public() -> List[Dict[str, Any]]:
    return [_public_user(u) for u in _load_users()]
