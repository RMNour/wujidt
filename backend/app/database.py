from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker, Session
from sqlalchemy import create_engine ,text , event
from dotenv import load_dotenv
import os
import psycopg2
load_dotenv()
DATABASE_URL = os.getenv("DATABASE_URL")
engine = create_engine(DATABASE_URL)
SessionLocal = sessionmaker(autocommit=False,autoflush=False,bind=engine)
Base = declarative_base()

@event.listens_for(engine, "connect")
def enable_pgvector(dbapi_conn, connection_record):
    cursor = dbapi_conn.cursor()
    cursor.execute("CREATE EXTENSION IF NOT EXISTS vector")
    cursor.close()
    dbapi_conn.commit()


def init_db():
    Base.metadata.create_all(bind=engine)
    print("Database tables created!")



def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()

