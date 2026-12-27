from sqlalchemy import inspect, text
from sqlalchemy.engine import URL, make_url
from sqlalchemy.pool import NullPool
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.orm import DeclarativeBase

from app.config import get_settings


class Base(DeclarativeBase):
    pass


def engine_options(database_url: str, null_pool: bool = False) -> tuple[URL, dict]:
    """Splits libpq-style `sslmode` out of the URL (asyncpg does not accept it) into connect_args."""
    url = make_url(database_url)
    options: dict = {"pool_pre_ping": True}
    if url.get_backend_name() == "postgresql":
        ssl_mode = url.query.get("sslmode") or url.query.get("ssl")
        url = url.difference_update_query(["sslmode", "ssl"])
        if ssl_mode and ssl_mode != "disable":
            options["connect_args"] = {"ssl": "require"}
        # Small hosted databases allow few connections: keep the pool modest, recycle idle ones
        options.update(pool_size=5, max_overflow=5, pool_recycle=1800)
    if null_pool:
        options = {field: value for field, value in options.items() if not field.startswith("pool_") and field != "max_overflow"}
        options.update(pool_pre_ping=False, poolclass=NullPool)
    return url, options


_database_url, _engine_options = engine_options(get_settings().database_url, get_settings().database_null_pool)
engine = create_async_engine(_database_url, **_engine_options)
SessionLocal = async_sessionmaker(engine, expire_on_commit=False, class_=AsyncSession)


def _add_missing_columns(sync_connection) -> None:
    """Tiny forward-only migration: adds nullable columns that exist in models but not in
    the database. Enough for this project; a real deployment would use Alembic."""
    inspector = inspect(sync_connection)
    for table in Base.metadata.sorted_tables:
        if not inspector.has_table(table.name):
            continue
        existing_columns = {column["name"] for column in inspector.get_columns(table.name)}
        for column in table.columns:
            if column.name not in existing_columns and column.nullable:
                column_type = column.type.compile(dialect=sync_connection.dialect)
                sync_connection.execute(text(f'ALTER TABLE {table.name} ADD COLUMN {column.name} {column_type}'))


async def init_db() -> None:
    from app import models  # noqa: F401  register tables

    async with engine.begin() as connection:
        await connection.run_sync(Base.metadata.create_all)
        await connection.run_sync(_add_missing_columns)
