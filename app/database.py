"""The local and Docker profiles keep their own read-only demo corpus."""

from contextlib import contextmanager
from tempfile import TemporaryDirectory

import numpy as np
import pgserver
import psycopg
from pgvector.psycopg import register_vector
from psycopg_pool import ConnectionPool


class PostgresIndex:
    def __init__(self, pool):
        self.pool = pool

    def scores(self, query):
        # Small corpus: exact cosine distance, with deterministic tie ordering.
        with self.pool.connection() as conn:
            rows = conn.execute(
                "SELECT position, 1 - (embedding <=> %s) AS score "
                "FROM articles ORDER BY score DESC, position",
                (query,),
            ).fetchall()
        scores = np.empty(len(rows))
        for i, score in rows:
            scores[i] = score
        return scores


@contextmanager
def postgres_index(articles, vectors):
    # One fresh Unix-socket database per process. Never connect to a user's existing DB.
    with TemporaryDirectory(prefix="md-") as directory:
        pg = pgserver.get_server(directory)
        try:
            with psycopg.connect(pg.get_uri()) as conn:
                conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
                register_vector(conn)
                conn.execute("""CREATE TABLE articles (
                  position integer PRIMARY KEY, id text UNIQUE NOT NULL, title text NOT NULL,
                  passage text NOT NULL, url text NOT NULL, embedding vector(384) NOT NULL)""")
                with conn.cursor() as cur:
                    cur.executemany(
                        "INSERT INTO articles VALUES(%s,%s,%s,%s,%s,%s)",
                        [
                            (i, a.id, a.title, a.passage, a.url, vectors[i])
                            for i, a in enumerate(articles)
                        ],
                    )
            with ConnectionPool(
                pg.get_uri(),
                min_size=1,
                max_size=3,
                timeout=3,
                kwargs={"autocommit": True},
                configure=register_vector,
            ) as pool:
                yield PostgresIndex(pool)
        finally:
            pg.cleanup()
