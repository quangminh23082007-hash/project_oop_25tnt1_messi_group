"""Optional durable interaction history, scoped by dataset namespace and account."""

import sqlite3
from contextlib import contextmanager
from numbers import Real
from pathlib import Path

from src.contracts.exceptions import InvalidParameterError
from src.service.validators import validate_id


class SQLiteInteractionStore:
    def __init__(self, path, *, namespace):
        self.path = Path(path).resolve()
        self.namespace = validate_id(namespace, "namespace")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as connection:
            connection.execute("""
                CREATE TABLE IF NOT EXISTS interactions (
                    namespace TEXT NOT NULL, account_id TEXT NOT NULL,
                    user_id TEXT NOT NULL, game_id TEXT NOT NULL, rating REAL NOT NULL,
                    PRIMARY KEY (namespace, account_id, user_id, game_id)
                )
            """)

    @contextmanager
    def _connect(self):
        connection = sqlite3.connect(self.path, timeout=30)
        try:
            with connection:
                yield connection
        finally:
            connection.close()

    def record(self, account_id, user_id, game_id, rating):
        account_id = validate_id(account_id, "account_id")
        user_id = validate_id(user_id, "user_id")
        game_id = validate_id(game_id, "game_id")
        if isinstance(rating, bool) or not isinstance(rating, Real) or rating not in (0, 1):
            raise InvalidParameterError("rating must be exactly 0.0 or 1.0.")
        with self._connect() as connection:
            connection.execute(
                "INSERT INTO interactions VALUES (?, ?, ?, ?, ?) "
                "ON CONFLICT(namespace, account_id, user_id, game_id) "
                "DO UPDATE SET rating=excluded.rating",
                (self.namespace, account_id, user_id, game_id, rating),
            )

    def read(self, account_id, user_id):
        account_id = validate_id(account_id, "account_id")
        user_id = validate_id(user_id, "user_id")
        with self._connect() as connection:
            return {row[0] for row in connection.execute(
                "SELECT game_id FROM interactions "
                "WHERE namespace=? AND account_id=? AND user_id=?",
                (self.namespace, account_id, user_id),
            )}
