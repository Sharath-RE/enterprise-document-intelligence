import secrets
import sqlite3
from contextlib import closing, contextmanager
from hashlib import sha256
from pathlib import Path


def token_digest(token):
    return sha256(token.encode("utf-8")).hexdigest()


class DocumentStore:
    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.connection() as connection:
            connection.execute("BEGIN IMMEDIATE")
            connection.execute("""
                CREATE TABLE IF NOT EXISTS users (
                    username TEXT PRIMARY KEY,
                    token_hash TEXT NOT NULL UNIQUE
                )
            """)
            columns = {row[1] for row in connection.execute("PRAGMA table_info(documents)")}
            if columns and "owner" not in columns:
                connection.execute("ALTER TABLE documents RENAME TO legacy_documents")
            connection.execute("""
                CREATE TABLE IF NOT EXISTS documents (
                    owner TEXT NOT NULL REFERENCES users(username),
                    document_id TEXT NOT NULL,
                    filename TEXT NOT NULL,
                    original BLOB NOT NULL,
                    PRIMARY KEY (owner, document_id)
                )
            """)

    @contextmanager
    def connection(self):
        with closing(sqlite3.connect(self.path)) as connection, connection:
            connection.execute("PRAGMA foreign_keys = ON")
            yield connection

    def check_ready(self):
        with self.connection() as connection:
            connection.execute("SELECT document_id FROM documents LIMIT 1").fetchone()
            connection.execute("SELECT username FROM users LIMIT 1").fetchone()

    def create_user(self, username):
        token = secrets.token_urlsafe(32)
        with self.connection() as connection:
            connection.execute(
                "INSERT INTO users (username, token_hash) VALUES (?, ?)",
                (username, token_digest(token)),
            )
        return token

    def owner_for_token(self, token):
        with self.connection() as connection:
            row = connection.execute(
                "SELECT username FROM users WHERE token_hash = ?",
                (token_digest(token),),
            ).fetchone()
        return row[0] if row else None

    def claim_legacy(self, owner):
        with self.connection() as connection:
            connection.execute("BEGIN IMMEDIATE")
            if not connection.execute("SELECT 1 FROM users WHERE username = ?", (owner,)).fetchone():
                raise ValueError("Create that owner before assigning legacy documents.")
            if not connection.execute(
                "SELECT 1 FROM sqlite_schema WHERE type = 'table' AND name = 'legacy_documents'"
            ).fetchone():
                return 0
            updated = connection.execute("""
                INSERT OR IGNORE INTO documents (owner, document_id, filename, original)
                SELECT ?, document_id, filename, original FROM legacy_documents
            """, (owner,)).rowcount
            connection.execute("DROP TABLE legacy_documents")
            return updated

    def add(self, owner, document):
        with self.connection() as connection:
            connection.execute(
                "INSERT INTO documents VALUES (?, ?, ?, ?) ON CONFLICT(owner, document_id) DO NOTHING",
                (owner, document.id, document.filename, document.original),
            )

    def list(self, owner):
        with self.connection() as connection:
            return [
                {"id": document_id, "filename": filename}
                for document_id, filename in connection.execute(
                    "SELECT document_id, filename FROM documents WHERE owner = ? ORDER BY filename, document_id",
                    (owner,),
                )
            ]

    def get(self, owner, document_id):
        with self.connection() as connection:
            return connection.execute(
                "SELECT filename, original FROM documents WHERE owner = ? AND document_id = ?",
                (owner, document_id),
            ).fetchone()

