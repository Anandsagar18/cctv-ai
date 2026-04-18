"""
Entry point. Usage:

    python main.py

Reads all config from environment variables / .env file via Pydantic settings.
"""
import os
from dotenv import load_dotenv
load_dotenv()

from core.pipeline import Pipeline, PipelineConfig
from monitoring.logger import get_logger

logger = get_logger(__name__)


def main():
    config = PipelineConfig(
        rtsp_url=os.environ["RTSP_URL"],
        model_path=os.getenv("MODEL_PATH", "yolov8n.pt"),
        confidence_threshold=float(os.getenv("CONFIDENCE_THRESHOLD", "0.50")),
        frame_skip=int(os.getenv("FRAME_SKIP", "3")),
        pre_event_seconds=int(os.getenv("PRE_EVENT_SECONDS", "10")),
        fps=int(os.getenv("FPS", "30")),
        zones_path=os.getenv("ZONES_PATH", "config/zones.json"),
        output_dir=os.getenv("OUTPUT_DIR", "storage/events"),
        backend_url=os.getenv("BACKEND_URL", "http://localhost:8000"),
    )
    logger.info("Starting pipeline", rtsp_url=config.rtsp_url)
    pipeline = Pipeline(config)
    pipeline.start()


if __name__ == "__main__":
    main()