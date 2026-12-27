from sqlalchemy import inspect, text
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.orm import DeclarativeBase

from app.config import get_settings


class Base(DeclarativeBase):
    pass


engine = create_async_engine(get_settings().database_url, pool_pre_ping=True)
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
