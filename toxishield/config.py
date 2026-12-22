from dataclasses import dataclass
import os
from pathlib import Path

from dotenv import load_dotenv


_ENV_FILE = Path(__file__).resolve().parent.parent / ".env"
if not _ENV_FILE.exists():
    _ENV_FILE = Path(".env")


def _env_first_nonempty(name: str, default: str = "") -> str:
    """Read a setting, recovering the first non-empty .env entry if needed.

    This guards against duplicate keys in a local ``.env`` file (where a later
    blank ``KEY=`` line would otherwise hide an earlier real key).
    """
    value = os.getenv(name)
    if value not in (None, ""):
        return value.strip()
    try:
        for line in _ENV_FILE.read_text(encoding="utf-8").splitlines():
            stripped = line.strip()
            if not stripped or stripped.startswith("#") or "=" not in stripped:
                continue
            key, raw = stripped.split("=", 1)
            if key.strip() != name:
                continue
            candidate = raw.strip().strip('"').strip("'")
            if candidate:
                return candidate
    except OSError:
        pass
    return (value if value is not None else default).strip()


@dataclass(frozen=True)
class Settings:
    app_password: str
    gemini_api_key: str
    gemini_model: str
    tavily_api_key: str
    google_maps_api_key: str
    database_path: str
    max_upload_mb: int
    request_timeout_seconds: int
    deployment_mode: str = "local"
    osm_contact_email: str = ""
    google_cloud_vision_api_key: str = ""
    groq_api_key: str = ""
    groq_model: str = "qwen/qwen3.8-27b"

    @classmethod
    def from_env(cls) -> "Settings":
        load_dotenv()
        return cls(
            app_password=_env_first_nonempty("APP_PASSWORD", ""),
            gemini_api_key=_env_first_nonempty("GEMINI_API_KEY", ""),
            gemini_model=_env_first_nonempty("GEMINI_MODEL", "gemini-3.5-flash-lite"),
            tavily_api_key=_env_first_nonempty("TAVILY_API_KEY", ""),
            google_maps_api_key=_env_first_nonempty("GOOGLE_MAPS_API_KEY", ""),
            database_path=_env_first_nonempty("TOXISHIELD_DB_PATH", ".data/toxishield.sqlite3"),
            max_upload_mb=_positive_int("MAX_UPLOAD_MB", 10),
            request_timeout_seconds=_positive_int("REQUEST_TIMEOUT_SECONDS", 20),
            deployment_mode=_env_first_nonempty("TOXISHIELD_DEPLOYMENT", "local").lower(),
            osm_contact_email=_env_first_nonempty("OSM_CONTACT_EMAIL", ""),
            google_cloud_vision_api_key=_env_first_nonempty("GOOGLE_CLOUD_VISION_API_KEY", ""),
            groq_api_key=_env_first_nonempty("GROQ_API_KEY", ""),
            groq_model=_env_first_nonempty("GROQ_MODEL", "qwen/qwen3.8-27b"),
        )


def _positive_int(name: str, default: int) -> int:
    try:
        value = int(_env_first_nonempty(name, str(default)))
    except ValueError:
        return default
    return value if value > 0 else default
