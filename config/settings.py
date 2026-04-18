"""
config/settings.py

Single source of truth for all tunable config.
Reads from environment variables first, then .env, then defaults.
Usage anywhere in the codebase:
    from config.settings import settings
    print(settings.rtsp_url)
"""
from pydantic_settings import BaseSettings
from pydantic import Field


class Settings(BaseSettings):
    # Stream
    rtsp_url: str = Field(..., env="RTSP_URL")
    stream_reconnect_delay: float = Field(2.0, env="STREAM_RECONNECT_DELAY")
    stream_max_retries: int = Field(10, env="STREAM_MAX_RETRIES")

    # Inference
    yolo_model: str = Field("yolov8n.pt", env="YOLO_MODEL")
    yolo_device: str = Field("auto", env="YOLO_DEVICE")
    yolo_conf_threshold: float = Field(0.5, env="YOLO_CONF_THRESHOLD")
    yolo_half_precision: bool = Field(False, env="YOLO_HALF_PRECISION")
    frame_skip: int = Field(3, env="FRAME_SKIP")

    # Buffer
    buffer_seconds: int = Field(10, env="BUFFER_SECONDS")
    fps: int = Field(30, env="FPS")

    # Zones
    zones_path: str = Field("config/zones.json", env="ZONES_PATH")

    # Storage — portable paths (no Windows drive letters)
    output_dir: str = Field("storage/events", env="OUTPUT_DIR")

    # Backend
    backend_url: str = Field("http://localhost:8000", env="BACKEND_URL")
    api_host: str = Field("0.0.0.0", env="API_HOST")
    api_port: int = Field(8000, env="API_PORT")

    # Database
    database_url: str = Field("sqlite:///./storage/events.db", env="DATABASE_URL")

    # Logging
    log_level: str = Field("INFO", env="LOG_LEVEL")

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"
        case_sensitive = False


settings = Settings()
