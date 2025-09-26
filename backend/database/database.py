from __future__ import annotations

import os
from contextlib import asynccontextmanager
from typing import AsyncIterator

from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)
from sqlalchemy import text

from .models import Base

DEFAULT_DB_URL = "sqlite+aiosqlite:///./rfp_app.db"

_engine: AsyncEngine | None = None
_Session: async_sessionmaker[AsyncSession] | None = None


def get_database_url() -> str:
    return os.getenv("DATABASE_URL", DEFAULT_DB_URL)


def get_engine() -> AsyncEngine:
    global _engine
    if _engine is None:
        _engine = create_async_engine(get_database_url(), echo=False, future=True)
    return _engine


def get_session_factory() -> async_sessionmaker[AsyncSession]:
    global _Session
    if _Session is None:
        _Session = async_sessionmaker(bind=get_engine(), expire_on_commit=False)
    return _Session


@asynccontextmanager
async def get_session() -> AsyncIterator[AsyncSession]:
    session_factory = get_session_factory()
    session = session_factory()
    try:
        yield session
    finally:
        await session.close()


async def init_database() -> None:
    engine = get_engine()
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)


async def health_check() -> bool:
    try:
        async with get_engine().begin() as conn:
            result = await conn.execute(text("SELECT 1"))
            _ = result.scalar()
        return True
    except Exception:
        return False


@asynccontextmanager
async def transactional_session() -> AsyncIterator[AsyncSession]:
    async with get_session() as session:
        try:
            async with session.begin():
                yield session
        except Exception:
            await session.rollback()
            raise
