from sqlalchemy import create_engine, event
from sqlalchemy.orm import sessionmaker, Session
from sqlalchemy.pool import StaticPool
from app.config import settings
import logging

logger = logging.getLogger(__name__)


def get_engine():
    """Create and return database engine."""
    
    connect_args = {}
    poolclass = None
    
    # SQLite specific configuration
    if "sqlite" in settings.database_url:
        connect_args = {"check_same_thread": False}
        poolclass = StaticPool
    
    engine = create_engine(
        settings.database_url,
        connect_args=connect_args,
        poolclass=poolclass,
        echo=settings.api_debug
    )
    
    # Enable foreign keys for SQLite
    if "sqlite" in settings.database_url:
        @event.listens_for(engine, "connect")
        def set_sqlite_pragma(dbapi_connection, connection_record):
            cursor = dbapi_connection.cursor()
            cursor.execute("PRAGMA foreign_keys=ON")
            cursor.close()
    
    logger.info(f"Database engine created: {settings.database_url}")
    return engine


# Create engine and session factory
engine = get_engine()
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)


def get_db() -> Session:
    """Dependency to get database session."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def init_db():
    """Initialize database (create all tables)."""
    from app.database.models import Base
    Base.metadata.create_all(bind=engine)
    logger.info("Database tables created successfully")
