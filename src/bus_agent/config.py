"""Settings, read from environment variables or a .env file."""

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv


@dataclass(frozen=True)
class Settings:
    database_url: str = "postgresql://bus:bus@127.0.0.1:55432/bus"
    llm_base_url: str = "http://127.0.0.1:11434/v1"
    llm_api_key: str = "ollama"
    llm_model: str = "qwen2.5:7b"
    models_dir: Path = Path("models")
    public_url: str = ""  # address Twilio reaches this server at, e.g. https://bus.example.com
    twilio_auth_token: str = ""  # proves that a request really comes from Twilio
    staff_phone: str = ""  # where calls are transferred
    demo_mode: bool = False  # browser phone and staff page; never turn on in production

    @property
    def whisper_dir(self) -> Path:
        return self.models_dir / "whisper-base.en"

    def voice_file(self, name: str) -> Path:
        return self.models_dir / "voices" / f"{name}.onnx"


def load_settings() -> Settings:
    load_dotenv()
    values = {}
    for name, default in Settings().__dict__.items():
        raw = os.environ.get(name.upper())
        if raw:
            is_flag = isinstance(default, bool)
            values[name] = raw.lower() in ("1", "true", "yes") if is_flag else type(default)(raw)
    if "models_dir" in values:
        values["models_dir"] = Path(values["models_dir"])
    return Settings(**values)
