import psycopg

from pgvector.psycopg import register_vector
from app.config.settings import settings

def get_connection():
    conn = psycopg.connect(settings.database_url)
    register_vector(conn)
    return conn
