"""SQLite storage for the local reviewer's uploaded PDFs.

Opening an older authenticated database performs an in-place, transactional
schema migration. PDF bytes and document identifiers are retained. If two old
owners used the same identifier, the later row receives a stable local alias.
"""
import sqlite3
from contextlib import closing, contextmanager
from hashlib import sha256
from pathlib import Path


def _alias(owner, document_id, filename, original, index):
    parts = (owner, document_id, filename, str(index))
    payload = "\0".join(parts).encode("utf-8", "surrogatepass") + b"\0" + bytes(original)
    return sha256(payload).hexdigest()


class DocumentStore:
    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._migrate()

    @contextmanager
    def connection(self):
        with closing(sqlite3.connect(self.path)) as connection, connection:
            connection.execute("PRAGMA foreign_keys = ON")
            yield connection

    def _migrate(self):
        # foreign_keys must be disabled before the transaction for old owner
        # references to be removable. Data is copied before any old table drops.
        with closing(sqlite3.connect(self.path)) as connection:
            connection.execute("PRAGMA foreign_keys = OFF")
            names = {row[0] for row in connection.execute(
                "SELECT name FROM sqlite_schema WHERE type = 'table' AND name NOT LIKE 'sqlite_%'")}
            if not names.intersection({"users", "documents", "legacy_documents"}):
                connection.execute("CREATE TABLE documents (document_id TEXT PRIMARY KEY, filename TEXT NOT NULL, original BLOB NOT NULL)")
                return

            if names == {"documents"}:
                schema = list(connection.execute('PRAGMA table_info("documents")'))
                columns = {row[1] for row in schema}
                has_primary_key = any(row[1] == "document_id" and row[5] == 1 for row in schema)
                invalid = connection.execute("""
                    SELECT 1 FROM documents
                    WHERE length(document_id) != 64
                       OR document_id GLOB '*[^0-9a-f]*'
                    LIMIT 1
                """).fetchone() if (columns == {"document_id", "filename", "original"}
                                    and has_primary_key) else (1,)
                if columns == {"document_id", "filename", "original"} and has_primary_key and not invalid:
                    return

            # No known application tables reference users or documents. Refuse
            # an unfamiliar dependent schema rather than silently lose records.
            for table in names - {"users", "documents", "legacy_documents"}:
                quoted = table.replace('"', '""')
                refs = {row[2] for row in connection.execute(f'PRAGMA foreign_key_list("{quoted}")')}
                if refs.intersection({"users", "documents", "legacy_documents"}):
                    raise RuntimeError(f"Cannot safely migrate document store while table {table!r} references legacy ownership.")

            connection.execute("BEGIN IMMEDIATE")
            try:
                rows = []
                for table in ("documents", "legacy_documents"):
                    if table not in names:
                        continue
                    columns = {row[1] for row in connection.execute(f'PRAGMA table_info("{table}")')}
                    required = {"document_id", "filename", "original"}
                    if not required.issubset(columns):
                        raise RuntimeError(f"Cannot safely migrate unexpected {table} schema.")
                    owner_expr = "owner" if "owner" in columns else "''"
                    rows.extend(connection.execute(
                        f'SELECT {owner_expr}, document_id, filename, original FROM "{table}" '
                        f'ORDER BY {owner_expr}, document_id, filename'))

                connection.execute("""CREATE TABLE IF NOT EXISTS documents_local (
                    document_id TEXT PRIMARY KEY,
                    filename TEXT NOT NULL,
                    original BLOB NOT NULL
                )""")
                used = set()
                for index, (owner, raw_id, filename, original) in enumerate(rows):
                    document_id = raw_id if isinstance(raw_id, str) and len(raw_id) == 64 and all(
                        character in "0123456789abcdef" for character in raw_id) else ""
                    if not document_id or document_id in used:
                        document_id = _alias(str(owner or ""), str(raw_id or ""), str(filename), original, index)
                        while document_id in used:
                            document_id = sha256((document_id + str(index)).encode()).hexdigest()
                    used.add(document_id)
                    connection.execute("INSERT INTO documents_local VALUES (?, ?, ?)",
                                       (document_id, filename, sqlite3.Binary(original)))

                # Verify the staged records before replacing any existing table.
                staged = connection.execute("SELECT COUNT(*) FROM documents_local").fetchone()[0]
                if staged != len(rows):
                    raise RuntimeError("Document migration count check failed; original database was left intact.")
                for table in ("documents", "legacy_documents", "users"):
                    if table in names:
                        connection.execute(f'DROP TABLE "{table}"')
                connection.execute("ALTER TABLE documents_local RENAME TO documents")
                connection.commit()
            except Exception:
                connection.rollback()
                raise

            violations = connection.execute("PRAGMA foreign_key_check").fetchall()
            if violations:
                raise RuntimeError("Database contains foreign-key references after migration.")

    def check_ready(self):
        with self.connection() as connection:
            connection.execute("SELECT document_id FROM documents LIMIT 1").fetchone()

    def add(self, document):
        with self.connection() as connection:
            row = connection.execute("SELECT filename, original FROM documents WHERE document_id = ?",
                                     (document.id,)).fetchone()
            if row is None:
                connection.execute("INSERT INTO documents VALUES (?, ?, ?)",
                                   (document.id, document.filename, sqlite3.Binary(document.original)))
                return document.id
            if row[1] == document.original:
                return document.id
            # Guard against a collision or a legacy alias matching a new hash.
            alias = sha256(document.original + b"\0local-document-alias").hexdigest()
            while connection.execute("SELECT 1 FROM documents WHERE document_id = ?", (alias,)).fetchone():
                alias = sha256((alias + document.id).encode()).hexdigest()
            connection.execute("INSERT INTO documents VALUES (?, ?, ?)",
                               (alias, document.filename, sqlite3.Binary(document.original)))
            return alias

    def list(self):
        with self.connection() as connection:
            return [{"id": document_id, "filename": filename} for document_id, filename in connection.execute(
                "SELECT document_id, filename FROM documents ORDER BY filename, document_id")]

    def get(self, document_id):
        with self.connection() as connection:
            return connection.execute("SELECT filename, original FROM documents WHERE document_id = ?",
                                      (document_id,)).fetchone()
