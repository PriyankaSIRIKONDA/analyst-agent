"""Who is calling: API keys, signed tokens (JWT), and per-caller limits for the HTTP API.

Keys are never stored in clear. ``API_KEYS`` holds ``name:sha256`` pairs, comma-separated:

    API_KEYS=alice:9f86d081...,bob:2c26b46b...:manager

The optional third part is the role (policy.py), `analyst` when it is missing.

Make a new key with ``python -m analyst_agent.security new-key alice``: it prints the key
(give it to the user once) and the ``name:hash`` entry to add to API_KEYS.

Set ``AUTH_DISABLED=true`` only for local development; without keys and without that flag
the API refuses questions, so a forgotten setting fails closed.

JWTs come from the login system of a client (Supabase, Cognito, Auth0, Keycloak...). They are
checked, never issued, here: signature, expiry, and issuer and audience when configured. See
JWTVerifier.

The rate limiter counts requests per key in memory (per minute and per UTC day). That is
enough for one instance; with several instances it moves to Postgres or Redis.
"""

from __future__ import annotations

import hashlib
import hmac
import os
import secrets
import sys
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from datetime import UTC, datetime

import jwt

from analyst_agent.access import AccessError, Scope, make_scope
from analyst_agent.policy import DEFAULT_ROLE

KEY_PREFIX = "aa_"
DEMO_PREFIX = "demo-"  # user names of public demo visitors


def hash_key(key: str) -> str:
    return hashlib.sha256(key.encode()).hexdigest()


def new_key() -> str:
    return KEY_PREFIX + secrets.token_urlsafe(32)


@dataclass(frozen=True)
class Identity:
    """The caller of a request."""

    user: str
    role: str = DEFAULT_ROLE
    rows: Scope = field(default_factory=dict)  # narrower than the role's, from a token


class AuthError(ValueError):
    """A credential that must be refused. The message is safe to show."""


def parse_api_keys(value: str | None) -> dict[str, str]:
    """'alice:hash,bob:hash' -> {hash: name}. Malformed entries are an error, not ignored."""
    return {digest: name for digest, (name, _) in parse_key_entries(value).items()}


def parse_key_entries(value: str | None) -> dict[str, tuple[str, str]]:
    """'alice:hash,bob:hash:manager' -> {hash: (name, role)}."""
    keys: dict[str, tuple[str, str]] = {}
    for entry in (value or "").split(","):
        entry = entry.strip()
        if not entry:
            continue
        name, sep, rest = entry.partition(":")
        digest, _, role = rest.partition(":")
        digest = digest.strip().lower()
        if name.strip().startswith(DEMO_PREFIX):
            raise ValueError(f"API_KEYS names cannot start with {DEMO_PREFIX!r}")
        if not sep or not name.strip() or len(digest) != 64:
            raise ValueError(f"Bad API_KEYS entry {entry[:20]!r}: expected name:sha256hex[:role]")
        keys[digest] = (name.strip(), role.strip() or DEFAULT_ROLE)
    return keys


@dataclass
class KeyStore:
    hashes: dict[str, str]  # sha256 -> name
    disabled: bool = False
    roles: dict[str, str] = field(default_factory=dict)  # name -> role

    @classmethod
    def from_env(cls) -> KeyStore:
        """API_KEYS, with the names in ADMIN_USERS promoted to admin."""
        disabled = os.getenv("AUTH_DISABLED", "").lower() in ("1", "true", "yes")
        entries = parse_key_entries(os.getenv("API_KEYS"))
        roles = dict(entries.values())
        admins = {n.strip() for n in os.getenv("ADMIN_USERS", "").split(",") if n.strip()}
        roles |= {name: "admin" for name in admins}
        return cls({d: name for d, (name, _) in entries.items()}, disabled, roles)

    def role_of(self, name: str) -> str:
        if self.disabled and name == "local":
            return "admin"
        return self.roles.get(name, DEFAULT_ROLE)

    @property
    def configured(self) -> bool:
        return self.disabled or bool(self.hashes)

    def identify(self, key: str | None) -> str | None:
        """The key owner's name, or None. Constant-time comparison of the hashes."""
        if self.disabled:
            return "local"
        if not key:
            return None
        digest = hash_key(key)
        for known, name in self.hashes.items():
            if hmac.compare_digest(known, digest):
                return name
        return None


@dataclass
class JWTVerifier:
    """Checks the signed tokens of an outside login system.

    Set one of JWT_JWKS_URL (public keys, RS256 or ES256: the usual choice) or JWT_SECRET (a shared
    secret of at least 32 characters, HS256). The accepted algorithms follow from that choice and
    never from the token, which is what stops the classic "alg" tricks. JWT_ISSUER and JWT_AUDIENCE
    are checked when set. The user is the `sub` claim; the role is read from JWT_ROLE_CLAIM
    (default `analyst_role`), and a token without it gets the default role. JWT_ROWS_CLAIM
    (default `analyst_rows`) may hold the rows of this person, ``{"country": ["France"]}``: it can
    narrow what the role allows, never widen it.
    """

    secret: str | None = None
    jwks_url: str | None = None
    issuer: str | None = None
    audience: str | None = None
    role_claim: str = "analyst_role"
    rows_claim: str = "analyst_rows"
    _jwks: jwt.PyJWKClient | None = None

    def __post_init__(self):
        if bool(self.secret) == bool(self.jwks_url):
            raise ValueError("Set exactly one of JWT_SECRET and JWT_JWKS_URL.")
        if self.secret and len(self.secret) < 32:
            raise ValueError("JWT_SECRET must have at least 32 characters.")
        if self.jwks_url:
            if not self.jwks_url.startswith("https://"):
                raise ValueError("JWT_JWKS_URL must be an https:// address.")
            self._jwks = jwt.PyJWKClient(self.jwks_url, cache_keys=True, timeout=5)

    @classmethod
    def from_env(cls) -> JWTVerifier | None:
        secret, url = os.getenv("JWT_SECRET"), os.getenv("JWT_JWKS_URL")
        if not secret and not url:
            return None
        return cls(secret or None, url or None, os.getenv("JWT_ISSUER") or None,
                   os.getenv("JWT_AUDIENCE") or None,
                   os.getenv("JWT_ROLE_CLAIM") or "analyst_role",
                   os.getenv("JWT_ROWS_CLAIM") or "analyst_rows")

    @staticmethod
    def looks_like_token(value: str) -> bool:
        return value.count(".") == 2 and not value.startswith(KEY_PREFIX)

    def identify(self, token: str) -> Identity:
        """The caller, or AuthError."""
        try:
            key = (self.secret if self._jwks is None
                   else self._jwks.get_signing_key_from_jwt(token).key)
            claims = jwt.decode(
                token, key,
                algorithms=["HS256"] if self._jwks is None else ["RS256", "ES256"],
                issuer=self.issuer, audience=self.audience, leeway=30,
                options={"require": ["exp", "sub"], "verify_aud": self.audience is not None},
            )
        except jwt.ExpiredSignatureError:
            raise AuthError("The token has expired.") from None
        except jwt.PyJWTError:
            raise AuthError("Invalid token.") from None
        try:  # a claim that is there but unreadable must not turn into "every row"
            rows = make_scope(claims.get(self.rows_claim, {}))
        except AccessError as exc:
            raise AuthError(f"Invalid {self.rows_claim} claim: {exc}") from None
        # The prefix keeps a token user apart from an API key with the same name.
        return Identity(f"jwt-{claims['sub']}", str(claims.get(self.role_claim) or DEFAULT_ROLE),
                        rows)


@dataclass
class RateLimiter:
    per_minute: int = 10
    per_day: int = 200
    _minute: dict[str, deque] = field(default_factory=dict)
    _day: dict[str, tuple[str, int]] = field(default_factory=dict)
    _lock: threading.Lock = field(default_factory=threading.Lock)

    @classmethod
    def from_env(cls) -> RateLimiter:
        return cls(
            per_minute=int(os.getenv("RATE_LIMIT_PER_MINUTE") or 10),
            per_day=int(os.getenv("DAILY_QUERY_CAP") or 200),
        )

    def check(self, who: str, now: float | None = None) -> int | None:
        """Count one request. Returns None if allowed, else seconds to wait (Retry-After)."""
        now = time.time() if now is None else now
        today = datetime.fromtimestamp(now, UTC).strftime("%Y-%m-%d")
        with self._lock:
            day, count = self._day.get(who, (today, 0))
            if day != today:
                count = 0
            if self.per_day and count >= self.per_day:
                midnight = datetime.fromtimestamp(now, UTC).replace(
                    hour=0, minute=0, second=0, microsecond=0
                ).timestamp() + 86400
                return max(1, int(midnight - now))
            window = self._minute.setdefault(who, deque())
            while window and window[0] <= now - 60:
                window.popleft()
            if self.per_minute and len(window) >= self.per_minute:
                return max(1, int(window[0] + 60 - now) + 1)
            window.append(now)
            self._day[who] = (today, count + 1)
        return None


@dataclass
class DemoAccess:
    """Visitors of a public demo: no key, a small allowance each and a cap for all of them.

    A visitor is a hash of their address, so the address itself is never stored or logged. The
    shared cap is what bounds the model bill: addresses are cheap to change.
    """

    per_visitor: RateLimiter
    everyone: RateLimiter
    trust_proxy: bool = False
    salt: str = field(default_factory=lambda: secrets.token_hex(16))

    @classmethod
    def from_env(cls) -> DemoAccess | None:
        """None unless PUBLIC_DEMO=true."""
        if os.getenv("PUBLIC_DEMO", "").lower() not in ("1", "true", "yes"):
            return None
        return cls(
            per_visitor=RateLimiter(
                per_minute=5, per_day=int(os.getenv("DEMO_QUERIES_PER_VISITOR") or 15)
            ),
            everyone=RateLimiter(
                per_minute=20, per_day=int(os.getenv("DEMO_DAILY_CAP") or 150)
            ),
            trust_proxy=os.getenv("TRUST_PROXY", "").lower() in ("1", "true", "yes"),
        )

    def visitor(self, peer: str | None, forwarded_for: str | None) -> str:
        """A name such as demo-3f2a9c1b04de. Behind a proxy (TRUST_PROXY=true) the address is
        the last X-Forwarded-For entry, the one the proxy added; earlier ones can be made up."""
        address = peer or "unknown"
        if self.trust_proxy and forwarded_for:
            address = forwarded_for.split(",")[-1].strip() or address
        return DEMO_PREFIX + hash_key(self.salt + address)[:12]

    def check(self, visitor: str) -> int | None:
        """Count one question. Returns None if allowed, else the seconds to wait."""
        wait = self.per_visitor.check(visitor)
        return wait if wait is not None else self.everyone.check("everyone")


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) not in (2, 3) or argv[0] != "new-key":
        print("usage: python -m analyst_agent.security new-key <name> [role]", file=sys.stderr)
        return 2
    key = new_key()
    print(f"key (give it to the user, it is not stored): {key}")
    role = f":{argv[2]}" if len(argv) == 3 else ""
    print(f"add to API_KEYS: {argv[1]}:{hash_key(key)}{role}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
