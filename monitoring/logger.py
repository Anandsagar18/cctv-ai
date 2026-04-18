import sys
from loguru import logger as _logger

# Remove loguru's default stderr handler and replace with structured JSON output.
# JSON logging is machine-readable: essential once you're tailing logs from a
# cloud deployment or piping into a log aggregator (Datadog, Loki, etc.)
_logger.remove()
_logger.add(
    sys.stderr,
    format=(
        "{time:YYYY-MM-DD HH:mm:ss.SSS} | "
        "{level: <8} | "
        "{extra[module]: <30} | "
        "{message} | "
        "{extra}"
    ),
    level="DEBUG",
    colorize=True,
    backtrace=True,
    diagnose=True,
)
_logger.add(
    "logs/pipeline.log",
    rotation="50 MB",
    retention="7 days",
    compression="gz",
    serialize=True,   # writes JSON to file — grep-friendly
    level="INFO",
)


def get_logger(module_name: str):
    """
    Returns a module-scoped logger. Usage:
        from monitoring.logger import get_logger
        logger = get_logger(__name__)
        logger.info("Started", key=value)
    """
    return _logger.bind(module=module_name)