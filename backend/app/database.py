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

    with engine.connect() as conn:
        conn.execute(text("CREATE EXTENSION IF NOT EXISTS postgis"))

        conn.execute(text("""
            ALTER TABLE images
            ADD COLUMN IF NOT EXISTS location geography(POINT, 4326)
        """))

        conn.execute(text("""
            CREATE INDEX IF NOT EXISTS images_location_gist_idx
            ON images USING GIST (location)
        """))

        conn.execute(text("""
            UPDATE images
            SET location = ST_MakePoint(longitude, latitude)::geography
            WHERE latitude IS NOT NULL
              AND longitude IS NOT NULL
              AND location IS NULL
        """))

        conn.execute(text("""
            CREATE INDEX IF NOT EXISTS detected_object_embedding_idx
            ON detected_object
            USING hnsw (embedding vector_cosine_ops)
            WITH (m = 16, ef_construction = 64)
        """))

        conn.commit()
        print("PostGIS extension, spatial index, and HNSW index ready!")



def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()

