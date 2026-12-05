"""SQLAlchemy session management and explicit database health checks."""

from __future__ import annotations

from collections.abc import Generator
from functools import lru_cache

from sqlalchemy import create_engine, text
from sqlalchemy.engine import Engine
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session, sessionmaker

from app.core.config import get_settings
from app.core.exceptions import DatabaseUnavailableError
from app.core.logging import get_logger
from app.schemas.health import DependencyHealth

logger = get_logger(__name__)


@lru_cache(maxsize=1)
def get_engine() -> Engine | None:
    """Create and cache SQLAlchemy engine when DATABASE_URL is configured."""
    settings = get_settings()
    if not settings.database_url:
        return None
    if settings.database_url.startswith("sqlite"):
        return create_engine(
            settings.database_url,
            connect_args={"check_same_thread": False},
        )
    return create_engine(
        settings.database_url,
        pool_pre_ping=True,
        pool_size=settings.db_pool_size,
        max_overflow=settings.db_max_overflow,
        connect_args={"connect_timeout": settings.db_connect_timeout_seconds}
        if settings.database_url.startswith("postgresql")
        else {},
    )


@lru_cache(maxsize=1)
def get_session_factory() -> sessionmaker[Session] | None:
    """Return cached sessionmaker if database engine is configured."""
    engine = get_engine()
    if engine is None:
        return None
    return sessionmaker(bind=engine, autocommit=False, autoflush=False, expire_on_commit=False)


def get_db() -> Generator[Session, None, None]:
    """FastAPI dependency yielding a scoped SQLAlchemy session."""
    factory = get_session_factory()
    if factory is None:
        raise DatabaseUnavailableError("DATABASE_URL is not configured.")
    session = factory()
    try:
        yield session
    finally:
        session.close()


def get_optional_db() -> Generator[Session | None, None, None]:
    """FastAPI dependency yielding a Session when DATABASE_URL is set, else None."""
    factory = get_session_factory()
    if factory is None:
        yield None
        return
    session = factory()
    try:
        yield session
    finally:
        session.close()


def check_database_health() -> DependencyHealth:
    """Probe database connectivity explicitly without masking failures."""
    settings = get_settings()
    if not settings.database_url:
        return DependencyHealth(
            name="postgresql",
            status="unconfigured",
            detail="DATABASE_URL not set; running in stateless mode.",
        )

    engine = get_engine()
    if engine is None:
        return DependencyHealth(
            name="postgresql",
            status="unconfigured",
            detail="SQLAlchemy engine could not be initialized.",
        )

    try:
        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))
        backend_name = engine.dialect.name
        return DependencyHealth(
            name="postgresql" if backend_name == "postgresql" else backend_name,
            status="healthy",
            detail="Connection verified.",
        )
    except SQLAlchemyError as exc:
        logger.warning("Database health check failed", extra={"error": str(exc)})
        return DependencyHealth(
            name="postgresql",
            status="unreachable",
            detail=f"Database probe failed: {type(exc).__name__}",
        )
