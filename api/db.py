"""
api/db.py

SQLite database setup using SQLAlchemy Core (not ORM).
Using Core keeps the schema explicit and avoids metaclass magic
that can cause issues with FastAPI's async context.

For production (Phase 9), swap the DATABASE_URL to PostgreSQL:
    DATABASE_URL = "postgresql+psycopg2://user:pass@host/db"
No other changes needed.
"""
from __future__ import annotations
import os
from sqlalchemy import (
    create_engine, MetaData, Table, Column,
    Integer, String, Float, text
)
from sqlalchemy.pool import StaticPool

DATABASE_URL = os.getenv("DATABASE_URL", "sqlite:///./storage/events.db")

# StaticPool + check_same_thread=False is the correct config for SQLite
# with a single connection used from multiple threads (FastAPI's thread pool).
# Never use this pattern with PostgreSQL — use a real connection pool there.
_connect_args = {"check_same_thread": False} if DATABASE_URL.startswith("sqlite") else {}

engine = create_engine(
    DATABASE_URL,
    connect_args=_connect_args,
    poolclass=StaticPool if DATABASE_URL.startswith("sqlite") else None,
)

metadata = MetaData()

events_table = Table(
    "events",
    metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("event_id", String, unique=True, index=True, nullable=False),
    Column("timestamp", Float, nullable=False),
    Column("zone_id", String, nullable=False),
    Column("zone_name", String, nullable=False),
    Column("confidence", Float, nullable=False),
    Column("foot_x", Float, nullable=False),
    Column("foot_y", Float, nullable=False),
    Column("snapshot_path", String, nullable=False),
    Column("clip_path", String, nullable=False),
    Column("received_at", Float, nullable=False),
)


def create_tables() -> None:
    """Create all tables. Safe to call on every startup — skips existing tables."""
    import os
    # Ensure storage directory exists for SQLite file
    db_path = DATABASE_URL.replace("sqlite:///", "")
    os.makedirs(os.path.dirname(db_path) if os.path.dirname(db_path) else ".", exist_ok=True)
    metadata.create_all(engine)


def get_connection():
    """Dependency-injectable DB connection for FastAPI route handlers."""
    with engine.connect() as conn:
        yield conn