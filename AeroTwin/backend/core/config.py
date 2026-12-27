"""Backend configuration loaded from environment variables and project YAML."""

from __future__ import annotations

import os
import secrets
from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


def _ensure_local_secret() -> str:
    env_val = os.environ.get("AEROTWIN_SECRET_KEY", "").strip()
    if env_val and env_val != "CHANGE_ME_GENERATE_64_HEX_CHARS":
        return env_val
    secret_file = Path("D:/AeroPnn/AeroTwin/data/.jwt_secret")
    secret_file.parent.mkdir(parents=True, exist_ok=True)
    if secret_file.is_file():
        return secret_file.read_text(encoding="utf-8").strip()
    token = secrets.token_hex(32)
    secret_file.write_text(token, encoding="utf-8")
    return token


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file="D:/AeroPnn/AeroTwin/.env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    aerotwin_env: str = "development"
    aerotwin_host: str = "127.0.0.1"
    aerotwin_backend_port: int = 8000
    aerotwin_frontend_port: int = 3000

    aerotwin_secret_key: str = ""
    aerotwin_jwt_algorithm: str = "HS256"
    aerotwin_access_token_expire_minutes: int = 60
    aerotwin_refresh_token_expire_days: int = 7
    aerotwin_cors_origins: str = "http://localhost:3000,http://127.0.0.1:3000"

    aerotwin_database_url: str = "sqlite:///D:/AeroPnn/AeroTwin/data/aerotwin.db"
    aerotwin_app_root: str = "D:/AeroPnn/AeroTwin"
    aerotwin_config_path: str = "D:/AeroPnn/AeroTwin/configs/project_config.yaml"

    def resolved_secret_key(self) -> str:
        if self.aerotwin_secret_key and self.aerotwin_secret_key != "CHANGE_ME_GENERATE_64_HEX_CHARS":
            return self.aerotwin_secret_key
        return _ensure_local_secret()

    @property
    def cors_origins_list(self) -> list[str]:
        return [o.strip() for o in self.aerotwin_cors_origins.split(",") if o.strip()]


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
