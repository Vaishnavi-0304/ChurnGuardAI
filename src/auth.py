"""
User Authentication and Database Management Module
Author: ChurnGuard AI Team
Description:
    Provides SQLite (local) and PostgreSQL (production/Render) user authentication
    with PBKDF2-HMAC-SHA256 password hashing + salts, safe schema migrations,
    strict registration validation, profile management, and secure expiring
    Remember Me session tokens.
"""

from datetime import datetime, timedelta, timezone
import hashlib
import hmac
import os
import re
import secrets
import sqlite3
import threading
from urllib.parse import unquote

_INIT_DB_LOCK = threading.Lock()

DB_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "database")
DB_PATH = os.path.join(DB_DIR, "users.db")
SECRET_KEY_PATH = os.path.join(DB_DIR, ".auth_secret")

REMEMBER_COOKIE_NAME = "cg_remember_session"
REMEMBER_DAYS = 30
REMEMBER_MAX_AGE_SECONDS = REMEMBER_DAYS * 24 * 60 * 60


def _get_config_value(key: str, default: str = None):
    """Read configuration from environment variables first, then Streamlit secrets (top-level or nested)."""
    env_val = os.environ.get(key)
    if env_val is not None and str(env_val).strip() != "":
        return str(env_val).strip()

    try:
        import streamlit as st
        if hasattr(st, "secrets"):
            key_lower = key.lower()
            for k, v in st.secrets.items():
                if str(k).lower() == key_lower and not hasattr(v, "items"):
                    if v is not None and str(v).strip() != "":
                        return str(v).strip()
            for _, v in st.secrets.items():
                if hasattr(v, "items"):
                    for nk, nv in v.items():
                        if str(nk).lower() == key_lower and nv is not None and str(nv).strip() != "":
                            return str(nv).strip()
    except Exception:
        pass

    return default


def get_database_url():
    """Return configured PostgreSQL connection URL if set, else None."""
    db_url = _get_config_value("DATABASE_URL")
    if not db_url:
        return None
    if db_url.startswith("postgres://"):
        db_url = "postgresql://" + db_url[len("postgres://"):]
    return db_url


def get_db_backend() -> str:
    """Return active database backend identifier ('postgresql' or 'sqlite')."""
    db_url = get_database_url()
    if db_url and db_url.startswith("postgresql://"):
        return "postgresql"
    return "sqlite"


def get_db_path() -> str:
    """Return SQLite database file path (supports CHURNGUARD_DB_PATH override)."""
    override = os.environ.get("CHURNGUARD_DB_PATH")
    if override and override.strip():
        return override.strip()
    return DB_PATH


def _get_auth_secret() -> bytes:
    """
    Return persistent HMAC signing key for Remember Me tokens.
    Uses AUTH_SECRET_KEY / CHURNGUARD_AUTH_SECRET env or Streamlit secrets,
    falling back to a persisted local secret file for local development.
    """
    secret = _get_config_value("AUTH_SECRET_KEY") or _get_config_value("CHURNGUARD_AUTH_SECRET")
    if secret:
        return secret.encode("utf-8")

    secret_path = os.path.join(os.path.dirname(get_db_path()), ".auth_secret")
    os.makedirs(os.path.dirname(secret_path), exist_ok=True)
    if os.path.exists(secret_path):
        with open(secret_path, "r", encoding="utf-8") as f:
            stored = f.read().strip()
        if stored:
            return stored.encode("utf-8")

    generated = secrets.token_hex(32)
    with open(secret_path, "w", encoding="utf-8") as f:
        f.write(generated)
    return generated.encode("utf-8")


def get_connection():
    """Get database connection with dict-like row access for SQLite or PostgreSQL."""
    backend = get_db_backend()
    if backend == "postgresql":
        try:
            import psycopg2
            from psycopg2.extras import RealDictCursor
        except ImportError as exc:
            raise RuntimeError(
                "DATABASE_URL is configured for PostgreSQL, but psycopg2-binary is not installed."
            ) from exc

        db_url = get_database_url()
        if "sslmode=" not in db_url and "localhost" not in db_url and "127.0.0.1" not in db_url:
            sep = "&" if "?" in db_url else "?"
            db_url = f"{db_url}{sep}sslmode=require"
        conn = psycopg2.connect(db_url, cursor_factory=RealDictCursor)
        return conn

    db_path = get_db_path()
    os.makedirs(os.path.dirname(db_path), exist_ok=True)
    conn = sqlite3.connect(db_path, timeout=30.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def _adapt_query(query: str, backend: str) -> str:
    """Convert SQLite '?' parameter placeholders to PostgreSQL '%s' when needed."""
    if backend == "postgresql":
        return query.replace("?", "%s")
    return query


def _execute(conn, query: str, params: tuple = (), backend: str = None):
    """Execute a SQL statement across SQLite or PostgreSQL and return the cursor."""
    if backend is None:
        backend = get_db_backend()
    cursor = conn.cursor()
    cursor.execute(_adapt_query(query, backend), params)
    return cursor


def _is_integrity_error(exc: Exception) -> bool:
    """Check whether an exception represents a uniqueness/integrity constraint violation."""
    if isinstance(exc, sqlite3.IntegrityError):
        return True
    return exc.__class__.__name__ in ("IntegrityError", "UniqueViolation")


def hash_password(password: str, salt: str = None) -> tuple:
    """Hash password using PBKDF2-HMAC-SHA256 with cryptographic salt."""
    if salt is None:
        salt = os.urandom(16).hex()
    pwd_bytes = password.encode("utf-8")
    salt_bytes = salt.encode("utf-8")
    key = hashlib.pbkdf2_hmac("sha256", pwd_bytes, salt_bytes, 100000)
    return key.hex(), salt


def verify_password(stored_hash: str, salt: str, provided_password: str) -> bool:
    """Verify input password against stored PBKDF2 hash in constant time."""
    hashed, _ = hash_password(provided_password, salt)
    return hmac.compare_digest(hashed, stored_hash)


def _derive_unique_username(email: str, user_id: int, taken_lower: set) -> str:
    """Generate a deterministic, unique fallback username for pre-migration accounts."""
    local_part = (email or "").split("@")[0]
    cleaned = re.sub(r"[^A-Za-z0-9_.-]", "", local_part)
    if len(cleaned) < 3:
        cleaned = f"user_{user_id}"
    cleaned = cleaned[:24]

    candidate = cleaned
    if candidate.lower() not in taken_lower:
        return candidate

    candidate = f"{cleaned}_{user_id}"[:32]
    if candidate.lower() not in taken_lower:
        return candidate

    suffix = 2
    while True:
        alt = f"{cleaned[:22]}_{user_id}_{suffix}"[:32]
        if alt.lower() not in taken_lower:
            return alt
        suffix += 1


def _migrate_users_table(conn, backend: str):
    """
    Safely migrate existing users table without deleting or recreating records:
    - Add username column if missing
    - Backfill missing usernames for legacy accounts
    - Enforce case-insensitive uniqueness via indexes
    """
    if backend == "postgresql":
        cur = _execute(
            conn,
            "SELECT column_name FROM information_schema.columns WHERE table_name = 'users'",
            backend=backend,
        )
        columns = {row["column_name"] for row in cur.fetchall()}
        if "username" not in columns:
            try:
                _execute(conn, "ALTER TABLE users ADD COLUMN IF NOT EXISTS username TEXT", backend=backend)
                conn.commit()
            except Exception:
                conn.rollback()
    else:
        cur = _execute(conn, "PRAGMA table_info(users)", backend=backend)
        columns = {row["name"] for row in cur.fetchall()}
        if "username" not in columns:
            try:
                _execute(conn, "ALTER TABLE users ADD COLUMN username TEXT", backend=backend)
                conn.commit()
            except sqlite3.OperationalError as exc:
                if "duplicate column" not in str(exc).lower():
                    raise

    # Backfill usernames for any pre-existing accounts safely
    cur_taken = _execute(
        conn,
        "SELECT username FROM users WHERE username IS NOT NULL AND TRIM(username) != ''",
        backend=backend,
    )
    taken_lower = {str(row["username"]).strip().lower() for row in cur_taken.fetchall()}

    cur_missing = _execute(
        conn,
        "SELECT id, email FROM users WHERE username IS NULL OR TRIM(username) = '' ORDER BY id",
        backend=backend,
    )
    missing_rows = cur_missing.fetchall()
    for row in missing_rows:
        new_username = _derive_unique_username(row["email"], row["id"], taken_lower)
        taken_lower.add(new_username.lower())
        _execute(
            conn,
            "UPDATE users SET username = ? WHERE id = ?",
            (new_username, row["id"]),
            backend=backend,
        )
    if missing_rows:
        conn.commit()

    # Create case-insensitive unique indexes (safe if already present)
    _execute(
        conn,
        "CREATE UNIQUE INDEX IF NOT EXISTS idx_users_username_lower ON users (LOWER(username))",
        backend=backend,
    )
    _execute(
        conn,
        "CREATE UNIQUE INDEX IF NOT EXISTS idx_users_email_lower ON users (LOWER(email))",
        backend=backend,
    )
    conn.commit()


def init_db():
    """Initialize users & auth_sessions tables, run safe migrations, and ensure demo user exists."""
    with _INIT_DB_LOCK:
        backend = get_db_backend()
        conn = get_connection()
        try:
            if backend == "postgresql":
                _execute(
                    conn,
                    """
                    CREATE TABLE IF NOT EXISTS users (
                        id SERIAL PRIMARY KEY,
                        username TEXT,
                        full_name TEXT NOT NULL,
                        email TEXT UNIQUE NOT NULL,
                        organization TEXT NOT NULL,
                        role TEXT NOT NULL,
                        password_hash TEXT NOT NULL,
                        salt TEXT NOT NULL,
                        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                    )
                    """,
                    backend=backend,
                )
                _execute(
                    conn,
                    """
                    CREATE TABLE IF NOT EXISTS auth_sessions (
                        token_hash TEXT PRIMARY KEY,
                        user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                        expires_at TEXT NOT NULL,
                        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                    )
                    """,
                    backend=backend,
                )
            else:
                _execute(conn, "PRAGMA journal_mode = WAL", backend=backend)
                _execute(
                    conn,
                    """
                    CREATE TABLE IF NOT EXISTS users (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        username TEXT,
                        full_name TEXT NOT NULL,
                        email TEXT UNIQUE NOT NULL,
                        organization TEXT NOT NULL,
                        role TEXT NOT NULL,
                        password_hash TEXT NOT NULL,
                        salt TEXT NOT NULL,
                        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                    )
                    """,
                    backend=backend,
                )
                _execute(
                    conn,
                    """
                    CREATE TABLE IF NOT EXISTS auth_sessions (
                        token_hash TEXT PRIMARY KEY,
                        user_id INTEGER NOT NULL,
                        expires_at TEXT NOT NULL,
                        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                        FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
                    )
                    """,
                    backend=backend,
                )
            conn.commit()

            _migrate_users_table(conn, backend)

            # Prune expired remember-me tokens
            now_iso = datetime.now(timezone.utc).isoformat()
            _execute(conn, "DELETE FROM auth_sessions WHERE expires_at <= ?", (now_iso,), backend=backend)
            conn.commit()

            # Preserve any existing demo account; seed idempotently without race-condition failures
            cur = _execute(
                conn,
                "SELECT id FROM users WHERE LOWER(email) = LOWER(?)",
                ("demo@churnguard.ai",),
                backend=backend,
            )
            if not cur.fetchone():
                demo_hash, demo_salt = hash_password("Admin@123")
                demo_username = "demo"
                cur_u = _execute(
                    conn,
                    "SELECT id FROM users WHERE LOWER(username) = LOWER(?)",
                    (demo_username,),
                    backend=backend,
                )
                if cur_u.fetchone():
                    demo_username = "demo_admin"
                insert_sql = (
                    """
                    INSERT INTO users (username, full_name, email, organization, role, password_hash, salt)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT DO NOTHING
                    """
                    if backend == "postgresql"
                    else """
                    INSERT OR IGNORE INTO users (username, full_name, email, organization, role, password_hash, salt)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    """
                )
                try:
                    _execute(
                        conn,
                        insert_sql,
                        (
                            demo_username,
                            "Alex Morgan",
                            "demo@churnguard.ai",
                            "Global Telecom Enterprise",
                            "Lead Retention Strategist",
                            demo_hash,
                            demo_salt,
                        ),
                        backend=backend,
                    )
                    conn.commit()
                except Exception as exc:
                    if _is_integrity_error(exc):
                        conn.rollback()
                    else:
                        raise
        finally:
            conn.close()


def is_valid_email(email: str) -> bool:
    """Validate email address format."""
    if not email:
        return False
    pattern = r"^[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}$"
    return bool(re.match(pattern, email.strip()))


def validate_username(username: str) -> tuple:
    """
    Validate username presence and reasonable length.
    Allows letters, numbers, spaces, underscores, dots, hyphens, and reasonable symbols.
    """
    cleaned = (username or "").strip()
    if not cleaned:
        return False, "Username is required."
    if len(cleaned) < 2:
        return False, "Username must be at least 2 characters long."
    if len(cleaned) > 50:
        return False, "Username must be 50 characters or fewer."
    if any(ord(ch) < 32 or ord(ch) == 127 for ch in cleaned):
        return False, "Username cannot contain line breaks or control characters."
    return True, ""


def validate_password_strength(password: str) -> tuple:
    """
    Validate password strength:
    - At least 6 characters
    - At least one alphabetic letter
    - At least one numeric digit
    - At least one special character
    """
    if not password or len(password) < 6:
        return False, "Password must be at least 6 characters long."
    missing = []
    if not re.search(r"[A-Za-z]", password):
        missing.append("one letter")
    if not re.search(r"[0-9]", password):
        missing.append("one number")
    if not re.search(r"[^A-Za-z0-9]", password):
        missing.append("one special character")
    if missing:
        return False, "Password must contain at least " + ", ".join(missing) + "."
    return True, ""


def register_user(
    username: str,
    email: str,
    password: str,
    confirm_password: str,
    full_name: str = None,
    organization: str = None,
    role: str = None,
) -> tuple:
    """
    Validate credentials and register a new user.
    Returns (success: bool, message: str).
    """
    username = (username or "").strip()
    email = (email or "").strip().lower()

    ok_user, user_msg = validate_username(username)
    if not ok_user:
        return False, user_msg

    if not is_valid_email(email):
        return False, "Please enter a valid email address (e.g., name@company.com)."

    ok_pwd, pwd_msg = validate_password_strength(password or "")
    if not ok_pwd:
        return False, pwd_msg

    if password != confirm_password:
        return False, "Passwords do not match. Please confirm your password."

    display_name = (full_name or "").strip() or username
    org_value = (organization or "").strip() or "ChurnGuard Workspace"
    role_value = (role or "").strip() or "Retention Analyst"

    pwd_hash, salt = hash_password(password)
    backend = get_db_backend()
    conn = get_connection()
    try:
        cur_u = _execute(
            conn,
            "SELECT id FROM users WHERE LOWER(username) = LOWER(?)",
            (username,),
            backend=backend,
        )
        if cur_u.fetchone():
            return False, f"Username '{username}' is already taken. Please choose another."

        cur_e = _execute(
            conn,
            "SELECT id FROM users WHERE LOWER(email) = LOWER(?)",
            (email,),
            backend=backend,
        )
        if cur_e.fetchone():
            return False, f"An account with email '{email}' already exists."

        _execute(
            conn,
            """
            INSERT INTO users (username, full_name, email, organization, role, password_hash, salt)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (username, display_name, email, org_value, role_value, pwd_hash, salt),
            backend=backend,
        )
        conn.commit()
        return True, "Account created successfully! Please sign in with your email and password."
    except Exception as exc:
        if _is_integrity_error(exc):
            return False, "An account with this username or email already exists."
        return False, f"Registration error: {str(exc)}"
    finally:
        conn.close()


def _row_to_user_dict(row) -> dict:
    """Convert a database user row into a safe public user dictionary."""
    if not row:
        return None
    return {
        "id": row["id"],
        "username": row["username"] if "username" in row.keys() else "",
        "full_name": row["full_name"],
        "email": row["email"],
        "organization": row["organization"],
        "role": row["role"],
        "created_at": str(row["created_at"]),
    }


def authenticate_user(email: str, password: str) -> tuple:
    """
    Authenticate user credentials using email and password.
    Returns (user_dict or None, message: str).
    """
    email = (email or "").strip().lower()
    if not email or not password:
        return None, "Please enter both email and password."

    backend = get_db_backend()
    conn = get_connection()
    try:
        cur = _execute(
            conn,
            "SELECT * FROM users WHERE LOWER(email) = LOWER(?)",
            (email,),
            backend=backend,
        )
        row = cur.fetchone()
    finally:
        conn.close()

    if not row:
        return None, "Invalid email or password."

    if verify_password(row["password_hash"], row["salt"], password):
        return _row_to_user_dict(row), "Authentication successful."
    return None, "Invalid email or password."


def _sign_remember_token(raw_token: str) -> str:
    """Sign an opaque remember-me token with HMAC-SHA256."""
    secret = _get_auth_secret()
    sig = hmac.new(secret, raw_token.encode("utf-8"), hashlib.sha256).hexdigest()
    return f"{raw_token}.{sig}"


def _verify_remember_signature(cookie_value: str):
    """Verify HMAC signature on a remember-me cookie value and return raw token or None."""
    if not cookie_value or "." not in cookie_value:
        return None
    decoded = unquote(str(cookie_value).strip())
    if "." not in decoded:
        return None
    raw_token, provided_sig = decoded.rsplit(".", 1)
    if not raw_token or not provided_sig:
        return None
    secret = _get_auth_secret()
    expected_sig = hmac.new(secret, raw_token.encode("utf-8"), hashlib.sha256).hexdigest()
    if not hmac.compare_digest(expected_sig, provided_sig):
        return None
    return raw_token


def create_remember_token(user_id: int, days: int = REMEMBER_DAYS) -> str:
    """
    Create a cryptographically random, expiring persistent session token.
    Only the SHA-256 hash of the token is stored in the database.
    """
    raw_token = secrets.token_urlsafe(32)
    token_hash = hashlib.sha256(raw_token.encode("utf-8")).hexdigest()
    expires_at = (datetime.now(timezone.utc) + timedelta(days=days)).isoformat()

    backend = get_db_backend()
    conn = get_connection()
    try:
        _execute(
            conn,
            """
            INSERT INTO auth_sessions (token_hash, user_id, expires_at)
            VALUES (?, ?, ?)
            """,
            (token_hash, int(user_id), expires_at),
            backend=backend,
        )
        conn.commit()
    finally:
        conn.close()

    return _sign_remember_token(raw_token)


def verify_remember_token(cookie_value: str):
    """
    Validate a signed Remember Me cookie against the database and expiration timestamp.
    Returns user_dict if valid, else None.
    """
    raw_token = _verify_remember_signature(cookie_value)
    if not raw_token:
        return None

    token_hash = hashlib.sha256(raw_token.encode("utf-8")).hexdigest()
    now_iso = datetime.now(timezone.utc).isoformat()

    backend = get_db_backend()
    conn = get_connection()
    try:
        cur = _execute(
            conn,
            """
            SELECT u.id, u.username, u.full_name, u.email, u.organization, u.role, u.created_at, s.expires_at
            FROM auth_sessions s
            JOIN users u ON u.id = s.user_id
            WHERE s.token_hash = ?
            """,
            (token_hash,),
            backend=backend,
        )
        row = cur.fetchone()
        if not row:
            return None

        if str(row["expires_at"]) <= now_iso:
            _execute(conn, "DELETE FROM auth_sessions WHERE token_hash = ?", (token_hash,), backend=backend)
            conn.commit()
            return None

        return _row_to_user_dict(row)
    finally:
        conn.close()


def revoke_remember_token(cookie_value: str):
    """Invalidate a remembered session token on Sign Out."""
    raw_token = _verify_remember_signature(cookie_value)
    if not raw_token:
        return
    token_hash = hashlib.sha256(raw_token.encode("utf-8")).hexdigest()
    backend = get_db_backend()
    conn = get_connection()
    try:
        _execute(conn, "DELETE FROM auth_sessions WHERE token_hash = ?", (token_hash,), backend=backend)
        conn.commit()
    finally:
        conn.close()


def revoke_user_remember_tokens(user_id: int):
    """Invalidate all remembered sessions for a given user ID."""
    backend = get_db_backend()
    conn = get_connection()
    try:
        _execute(conn, "DELETE FROM auth_sessions WHERE user_id = ?", (int(user_id),), backend=backend)
        conn.commit()
    finally:
        conn.close()


def update_user_profile(user_id: int, full_name: str, organization: str, role: str) -> tuple:
    """Update profile attributes for logged in user."""
    backend = get_db_backend()
    conn = get_connection()
    try:
        _execute(
            conn,
            """
            UPDATE users
            SET full_name = ?, organization = ?, role = ?
            WHERE id = ?
            """,
            (full_name.strip(), organization.strip(), role.strip(), user_id),
            backend=backend,
        )
        conn.commit()
        return True, "Profile updated successfully."
    except Exception as exc:
        return False, f"Failed to update profile: {str(exc)}"
    finally:
        conn.close()


def get_user_by_id(user_id: int):
    """Retrieve user dictionary by ID."""
    backend = get_db_backend()
    conn = get_connection()
    try:
        cur = _execute(
            conn,
            "SELECT id, username, full_name, email, organization, role, created_at FROM users WHERE id = ?",
            (user_id,),
            backend=backend,
        )
        row = cur.fetchone()
        return _row_to_user_dict(row) if row else None
    finally:
        conn.close()


if __name__ == "__main__":
    init_db()
    print("Database initialized successfully using backend:", get_db_backend())
    user, msg = authenticate_user("demo@churnguard.ai", "Admin@123")
    print("Demo user authentication test:", "SUCCESS" if user else "FAILED", msg)
