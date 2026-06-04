from pathlib import Path

from pydantic_settings import BaseSettings

_DEPLOYMENT_DIR = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    artifact_path: str = "model/deployment_artifact.joblib"
    max_batch_size: int = 100

    model_config = {
        "env_prefix": "APP_",
        "env_file": str(_DEPLOYMENT_DIR / ".env"),
        "env_file_encoding": "utf-8",
    }

    @property
    def artifact_abs_path(self) -> Path:
        p = Path(self.artifact_path)
        if p.is_absolute():
            return p
        return _DEPLOYMENT_DIR / p


settings = Settings()
