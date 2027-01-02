import json
import os
import re
import threading
import uuid
from io import BytesIO
from typing import Any, Dict, List, Optional, Tuple

try:
    import psycopg
    from psycopg.rows import dict_row
except ImportError:
    psycopg = None
    dict_row = None

try:
    from PIL import Image, ImageOps
except ImportError:
    Image = None
    ImageOps = None

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
WORKSPACES_DIR = os.path.join(BASE_DIR, "workspaces")
LOCAL_USERS_FILE = os.path.join(BASE_DIR, "users.json")
LOCAL_SECRET_FILE = os.path.join(BASE_DIR, ".auth_secret")

_LOCK = threading.RLock()
_INITIALIZED = False


def _get_database_url() -> str:
    url = (os.getenv("DATABASE_URL") or "").strip()
    if url.startswith("postgres://"):
        url = "postgresql://" + url[len("postgres://"):]
    return url


def using_postgres() -> bool:
    return bool(_get_database_url()) and psycopg is not None


def _connect():
    url = _get_database_url()
    return psycopg.connect(url, autocommit=True, row_factory=dict_row)


def _owner_key(username: str) -> str:
    return (username or "").strip().lower()


def _safe_folder_name(username: str) -> str:
    cleaned = re.sub(r"[^a-z0-9._-]", "_", _owner_key(username))
    return cleaned or "default"


def _user_dir(username: str) -> str:
    d = os.path.join(WORKSPACES_DIR, _safe_folder_name(username))
    os.makedirs(d, exist_ok=True)
    return d


def _user_uploads_dir(username: str) -> str:
    d = os.path.join(_user_dir(username), "uploads")
    os.makedirs(d, exist_ok=True)
    return d


def _atomic_write_json(path: str, data: Any) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = f"{path}.tmp.{os.getpid()}.{threading.get_ident()}"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    os.replace(tmp, path)


def _read_json(path: str, default: Any) -> Any:
    if os.path.exists(path):
        try:
            with open(path, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return default
    return default


def init_db() -> None:
    """Create Postgres tables if DATABASE_URL is configured; otherwise ensure local workspace dir."""
    global _INITIALIZED
    with _LOCK:
        if _INITIALIZED:
            return
        if using_postgres():
            with _connect() as conn:
                with conn.cursor() as cur:
                    cur.execute(
                        """
                        CREATE TABLE IF NOT EXISTS mf_users (
                            username_key TEXT PRIMARY KEY,
                            username TEXT NOT NULL,
                            email TEXT NOT NULL DEFAULT '',
                            full_name TEXT NOT NULL DEFAULT '',
                            password_hash TEXT NOT NULL,
                            token_version INTEGER NOT NULL DEFAULT 1,
                            created_at TEXT NOT NULL
                        )
                        """
                    )
                    cur.execute(
                        """
                        CREATE TABLE IF NOT EXISTS mf_settings (
                            owner_key TEXT PRIMARY KEY,
                            data JSONB NOT NULL
                        )
                        """
                    )
                    cur.execute(
                        """
                        CREATE TABLE IF NOT EXISTS mf_records (
                            owner_key TEXT PRIMARY KEY,
                            data JSONB NOT NULL
                        )
                        """
                    )
                    cur.execute(
                        """
                        CREATE TABLE IF NOT EXISTS mf_images (
                            image_id TEXT PRIMARY KEY,
                            owner_key TEXT NOT NULL,
                            mime_type TEXT NOT NULL,
                            ext TEXT NOT NULL,
                            content BYTEA NOT NULL,
                            created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
                        )
                        """
                    )
                    cur.execute(
                        "CREATE INDEX IF NOT EXISTS idx_mf_images_owner ON mf_images(owner_key)"
                    )
                    cur.execute(
                        """
                        CREATE TABLE IF NOT EXISTS mf_meta (
                            key TEXT PRIMARY KEY,
                            value TEXT NOT NULL
                        )
                        """
                    )
        else:
            os.makedirs(WORKSPACES_DIR, exist_ok=True)
        _INITIALIZED = True


def load_or_create_auth_secret() -> str:
    """Keep the session signing secret stable across restarts when Postgres is enabled."""
    env_secret = (os.getenv("AUTH_SECRET") or "").strip()
    if env_secret:
        return env_secret
    init_db()
    if using_postgres():
        with _connect() as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT value FROM mf_meta WHERE key = 'auth_secret'")
                row = cur.fetchone()
                if row and len(row["value"]) >= 32:
                    return row["value"]
                import secrets
                new_secret = secrets.token_hex(32)
                cur.execute(
                    """
                    INSERT INTO mf_meta (key, value) VALUES ('auth_secret', %s)
                    ON CONFLICT (key) DO NOTHING
                    """,
                    (new_secret,),
                )
                cur.execute("SELECT value FROM mf_meta WHERE key = 'auth_secret'")
                row = cur.fetchone()
                return row["value"] if row else new_secret
    if os.path.exists(LOCAL_SECRET_FILE):
        try:
            with open(LOCAL_SECRET_FILE, "r", encoding="utf-8") as f:
                s = f.read().strip()
                if len(s) >= 32:
                    return s
        except Exception:
            pass
    import secrets
    new_secret = secrets.token_hex(32)
    try:
        with open(LOCAL_SECRET_FILE, "w", encoding="utf-8") as f:
            f.write(new_secret)
    except Exception:
        pass
    return new_secret


# ---------------- Users ----------------
def load_users() -> List[Dict[str, Any]]:
    init_db()
    with _LOCK:
        if using_postgres():
            with _connect() as conn:
                with conn.cursor() as cur:
                    cur.execute(
                        """
                        SELECT username, email, full_name, password_hash, token_version, created_at
                        FROM mf_users
                        ORDER BY created_at ASC, username ASC
                        """
                    )
                    return [dict(r) for r in cur.fetchall()]
        data = _read_json(LOCAL_USERS_FILE, [])
        return data if isinstance(data, list) else []


def save_user(user: Dict[str, Any]) -> None:
    """Insert or update a single user safely."""
    init_db()
    key = _owner_key(user["username"])
    with _LOCK:
        if using_postgres():
            with _connect() as conn:
                with conn.cursor() as cur:
                    cur.execute(
                        """
                        INSERT INTO mf_users (username_key, username, email, full_name, password_hash, token_version, created_at)
                        VALUES (%s, %s, %s, %s, %s, %s, %s)
                        ON CONFLICT (username_key) DO UPDATE SET
                            username = EXCLUDED.username,
                            email = EXCLUDED.email,
                            full_name = EXCLUDED.full_name,
                            password_hash = EXCLUDED.password_hash,
                            token_version = EXCLUDED.token_version
                        """,
                        (
                            key,
                            user["username"],
                            user.get("email", ""),
                            user.get("full_name", user["username"]),
                            user["password_hash"],
                            int(user.get("token_version", 1)),
                            user.get("created_at", ""),
                        ),
                    )
        else:
            users = load_users()
            replaced = False
            for i, u in enumerate(users):
                if _owner_key(u.get("username", "")) == key:
                    users[i] = user
                    replaced = True
                    break
            if not replaced:
                users.append(user)
            _atomic_write_json(LOCAL_USERS_FILE, users)


# ---------------- Per-Admin Workspace Records ----------------
def load_records(username: str) -> List[Dict[str, Any]]:
    init_db()
    key = _owner_key(username)
    with _LOCK:
        if using_postgres():
            with _connect() as conn:
                with conn.cursor() as cur:
                    cur.execute("SELECT data FROM mf_records WHERE owner_key = %s", (key,))
                    row = cur.fetchone()
                    if row and isinstance(row["data"], list):
                        return row["data"]
                    return []
        path = os.path.join(_user_dir(username), "records.json")
        data = _read_json(path, [])
        return data if isinstance(data, list) else []


def save_records(username: str, records: List[Dict[str, Any]]) -> None:
    init_db()
    key = _owner_key(username)
    with _LOCK:
        if using_postgres():
            with _connect() as conn:
                with conn.cursor() as cur:
                    cur.execute(
                        """
                        INSERT INTO mf_records (owner_key, data)
                        VALUES (%s, %s::jsonb)
                        ON CONFLICT (owner_key) DO UPDATE SET data = EXCLUDED.data
                        """,
                        (key, json.dumps(records)),
                    )
        else:
            path = os.path.join(_user_dir(username), "records.json")
            _atomic_write_json(path, records)


# ---------------- Per-Admin Workspace Settings ----------------
def load_settings(username: str, defaults: Dict[str, Any]) -> Dict[str, Any]:
    init_db()
    key = _owner_key(username)
    with _LOCK:
        if using_postgres():
            with _connect() as conn:
                with conn.cursor() as cur:
                    cur.execute("SELECT data FROM mf_settings WHERE owner_key = %s", (key,))
                    row = cur.fetchone()
                    if row and isinstance(row["data"], dict):
                        return {**defaults, **row["data"]}
                    return dict(defaults)
        path = os.path.join(_user_dir(username), "settings.json")
        saved = _read_json(path, {})
        if isinstance(saved, dict):
            return {**defaults, **saved}
        return dict(defaults)


def save_settings(username: str, settings: Dict[str, Any]) -> None:
    init_db()
    key = _owner_key(username)
    with _LOCK:
        if using_postgres():
            with _connect() as conn:
                with conn.cursor() as cur:
                    cur.execute(
                        """
                        INSERT INTO mf_settings (owner_key, data)
                        VALUES (%s, %s::jsonb)
                        ON CONFLICT (owner_key) DO UPDATE SET data = EXCLUDED.data
                        """,
                        (key, json.dumps(settings)),
                    )
        else:
            path = os.path.join(_user_dir(username), "settings.json")
            _atomic_write_json(path, settings)


def _make_preview_thumbnail(
    image_bytes: bytes,
    mime_type: str,
    ext: str,
    max_side: int = 1000,
    quality: int = 68,
) -> Tuple[bytes, str, str]:
    """Create a lightweight, readable JPEG preview thumbnail (~50-100 KB) for storage only.
    Does NOT affect the full-resolution bytes sent to Gemini for mark extraction.
    """
    if Image is None or not image_bytes:
        return image_bytes, mime_type, ext
    try:
        with Image.open(BytesIO(image_bytes)) as im:
            im = ImageOps.exif_transpose(im)
            if im.mode in ("RGBA", "LA") or (im.mode == "P" and "transparency" in im.info):
                rgba = im.convert("RGBA")
                bg = Image.new("RGB", rgba.size, (255, 255, 255))
                bg.paste(rgba, mask=rgba.split()[-1])
                im = bg
            elif im.mode != "RGB":
                im = im.convert("RGB")

            w, h = im.size
            longest = max(w, h)
            if longest > max_side:
                scale = max_side / longest
                im = im.resize(
                    (max(1, int(round(w * scale))), max(1, int(round(h * scale)))),
                    Image.Resampling.LANCZOS,
                )

            out = BytesIO()
            im.save(out, format="JPEG", quality=quality, optimize=True)
            thumb = out.getvalue()
            if thumb and len(thumb) < len(image_bytes):
                return thumb, "image/jpeg", ".jpg"
    except Exception:
        pass
    return image_bytes, mime_type, ext


# ---------------- Per-Admin Private Sheet Images ----------------
def save_image(username: str, image_bytes: bytes, mime_type: str, ext: str) -> str:
    """Save a compact preview thumbnail privately for this admin and return its protected URL."""
    init_db()
    key = _owner_key(username)
    thumb_bytes, thumb_mime, thumb_ext = _make_preview_thumbnail(image_bytes, mime_type, ext)
    image_id = uuid.uuid4().hex
    safe_ext = thumb_ext if thumb_ext in (".jpg", ".jpeg", ".png", ".webp") else ".jpg"
    safe_mime = thumb_mime if (thumb_mime or "").startswith("image/") else "image/jpeg"

    if using_postgres():
        with _connect() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    INSERT INTO mf_images (image_id, owner_key, mime_type, ext, content)
                    VALUES (%s, %s, %s, %s, %s)
                    """,
                    (image_id, key, safe_mime, safe_ext, thumb_bytes),
                )
    else:
        path = os.path.join(_user_uploads_dir(username), f"{image_id}{safe_ext}")
        with open(path, "wb") as f:
            f.write(thumb_bytes)
    return f"/media/{image_id}"


def delete_all_images(username: str) -> None:
    """Delete all stored preview thumbnails for this admin (used on Clear All)."""
    init_db()
    key = _owner_key(username)
    if using_postgres():
        with _connect() as conn:
            with conn.cursor() as cur:
                cur.execute("DELETE FROM mf_images WHERE owner_key = %s", (key,))
        return
    uploads = _user_uploads_dir(username)
    try:
        for fname in os.listdir(uploads):
            fpath = os.path.join(uploads, fname)
            if os.path.isfile(fpath):
                os.remove(fpath)
    except Exception:
        pass


def load_image(username: str, image_id: str) -> Optional[Tuple[bytes, str]]:
    """Load an image ONLY if it belongs to the currently authenticated admin."""
    init_db()
    if not re.fullmatch(r"[a-f0-9]{32}", image_id or ""):
        return None
    key = _owner_key(username)
    if using_postgres():
        with _connect() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT content, mime_type FROM mf_images WHERE image_id = %s AND owner_key = %s",
                    (image_id, key),
                )
                row = cur.fetchone()
                if not row:
                    return None
                return bytes(row["content"]), str(row["mime_type"])
    uploads = _user_uploads_dir(username)
    for ext, mime in ((".png", "image/png"), (".jpg", "image/jpeg"), (".jpeg", "image/jpeg"), (".webp", "image/webp")):
        path = os.path.join(uploads, f"{image_id}{ext}")
        if os.path.exists(path):
            with open(path, "rb") as f:
                return f.read(), mime
    return None
