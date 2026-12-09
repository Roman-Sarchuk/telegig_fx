from datetime import datetime, timedelta, timezone
from typing import Optional

import aiosqlite
import numpy as np


class Database:
    def __init__(self, db_path: str):
        self.db_path = db_path
        self.conn: Optional[aiosqlite.Connection] = None

    async def connect(self) -> None:
        self.conn = await aiosqlite.connect(self.db_path)
        self.conn.row_factory = aiosqlite.Row
        await self.conn.execute("PRAGMA journal_mode=WAL;")
        await self._init_tables()

    async def close(self) -> None:
        if self.conn:
            await self.conn.close()

    async def _init_tables(self) -> None:
        assert self.conn is not None
        await self.conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS posts (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                chat_username TEXT NOT NULL,
                msg_id INTEGER NOT NULL,
                raw_text TEXT NOT NULL,
                clean_text TEXT NOT NULL,
                text_hash TEXT,
                embedding BLOB,
                pred_class INTEGER,
                confidence REAL,
                user_label INTEGER,
                is_synthetic INTEGER NOT NULL DEFAULT 0,
                sent_to_user INTEGER NOT NULL DEFAULT 0,
                created_at TEXT NOT NULL,
                UNIQUE(chat_username, msg_id)
            );

            CREATE TABLE IF NOT EXISTS channels (
                username TEXT PRIMARY KEY,
                title TEXT DEFAULT '',
                is_active INTEGER NOT NULL DEFAULT 1,
                last_scanned_id INTEGER DEFAULT 0
            );

            CREATE TABLE IF NOT EXISTS bot_state (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            );

            CREATE INDEX IF NOT EXISTS idx_posts_created ON posts(created_at);
            CREATE INDEX IF NOT EXISTS idx_posts_label ON posts(user_label);
            CREATE INDEX IF NOT EXISTS idx_posts_hash ON posts(text_hash, created_at);
            """
        )

        # Стартові налаштування без ADMIN_ID (для TOFU)
        defaults = {
            "mode": "ACTIVE",
            "classifier_mode": "ENSEMBLE",
        }
        for key, val in defaults.items():
            await self.conn.execute(
                "INSERT OR IGNORE INTO bot_state (key, value) VALUES (?, ?)",
                (key, val),
            )
        await self.conn.commit()

    # --- bot_state ---

    async def get_state(self, key: str, default: Optional[str] = None) -> Optional[str]:
        assert self.conn is not None
        async with self.conn.execute(
            "SELECT value FROM bot_state WHERE key = ?", (key,)
        ) as cur:
            row = await cur.fetchone()
            return row["value"] if row else default

    async def set_state(self, key: str, value: str) -> None:
        assert self.conn is not None
        await self.conn.execute(
            """
            INSERT INTO bot_state (key, value) VALUES (?, ?)
            ON CONFLICT(key) DO UPDATE SET value = excluded.value
            """,
            (key, value),
        )
        await self.conn.commit()

    # --- channels ---

    async def add_channel(self, username: str, title: str = "") -> str:
        assert self.conn is not None
        clean_name = username.lstrip("@").strip().lower()
        await self.conn.execute(
            """
            INSERT INTO channels (username, title, is_active)
            VALUES (?, ?, 1)
            ON CONFLICT(username) DO UPDATE SET is_active = 1, title = COALESCE(NULLIF(excluded.title, ''), channels.title)
            """,
            (clean_name, title),
        )
        await self.conn.commit()
        return clean_name

    async def remove_channel(self, username: str) -> bool:
        assert self.conn is not None
        clean_name = username.lstrip("@").strip().lower()
        cur = await self.conn.execute(
            "UPDATE channels SET is_active = 0 WHERE username = ?", (clean_name,)
        )
        await self.conn.commit()
        return cur.rowcount > 0

    async def get_active_channels(self) -> list[dict]:
        assert self.conn is not None
        async with self.conn.execute(
            "SELECT username, title, last_scanned_id FROM channels WHERE is_active = 1 ORDER BY username"
        ) as cur:
            rows = await cur.fetchall()
            return [dict(r) for r in rows]

    async def update_last_scanned(self, username: str, msg_id: int) -> None:
        assert self.conn is not None
        await self.conn.execute(
            "UPDATE channels SET last_scanned_id = MAX(last_scanned_id, ?) WHERE username = ?",
            (msg_id, username.lower()),
        )
        await self.conn.commit()

    # --- posts ---

    async def get_post(self, chat_username: str, msg_id: int) -> Optional[dict]:
        assert self.conn is not None
        async with self.conn.execute(
            "SELECT * FROM posts WHERE chat_username = ? AND msg_id = ?",
            (chat_username.lower(), msg_id),
        ) as cur:
            row = await cur.fetchone()
            return dict(row) if row else None

    async def get_post_by_msg(self, chat_username: str, msg_id: int) -> Optional[dict]:
        assert self.conn is not None
        async with self.conn.execute(
            "SELECT id, raw_text, user_label FROM posts WHERE chat_username = ? AND msg_id = ?",
            (chat_username.strip().lstrip("@").lower(), int(msg_id)),
        ) as cur:
            row = await cur.fetchone()
            return dict(row) if row else None

    async def get_post_by_id(self, post_id: int) -> Optional[dict]:
        assert self.conn is not None
        async with self.conn.execute(
            "SELECT id, raw_text, user_label FROM posts WHERE id = ?", (int(post_id),)
        ) as cur:
            row = await cur.fetchone()
            return dict(row) if row else None

    async def save_post(
        self,
        chat_username: str,
        msg_id: int,
        raw_text: str,
        clean_text: str,
        embedding_bytes: Optional[bytes],
        pred_class: int,
        confidence: float,
        text_hash: Optional[str] = None,
        user_label: Optional[int] = None,
        is_synthetic: int = 0,
        sent_to_user: int = 0,
    ) -> int:
        assert self.conn is not None
        now_iso = datetime.now(timezone.utc).isoformat()
        uname = chat_username.lower()
        await self.conn.execute(
            """
            INSERT INTO posts (
                chat_username, msg_id, raw_text, clean_text, text_hash, embedding,
                pred_class, confidence, user_label, is_synthetic, sent_to_user, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(chat_username, msg_id) DO UPDATE SET
                raw_text = excluded.raw_text,
                clean_text = excluded.clean_text,
                text_hash = COALESCE(excluded.text_hash, posts.text_hash),
                embedding = COALESCE(excluded.embedding, posts.embedding),
                pred_class = excluded.pred_class,
                confidence = excluded.confidence
            """,
            (
                uname,
                msg_id,
                raw_text,
                clean_text,
                text_hash,
                embedding_bytes,
                pred_class,
                confidence,
                user_label,
                is_synthetic,
                sent_to_user,
                now_iso,
            ),
        )

        await self.conn.commit()

        async with self.conn.execute(
            "SELECT id FROM posts WHERE chat_username = ? AND msg_id = ?",
            (uname, msg_id),
        ) as cur:
            row = await cur.fetchone()
            return int(row["id"])

    async def mark_sent(self, post_id: int) -> None:
        assert self.conn is not None
        await self.conn.execute(
            "UPDATE posts SET sent_to_user = 1 WHERE id = ?", (post_id,)
        )
        await self.conn.commit()

    async def set_user_label(self, post_id: int, label: int) -> None:
        assert self.conn is not None
        await self.conn.execute(
            "UPDATE posts SET user_label = ? WHERE id = ?", (label, post_id)
        )
        await self.conn.commit()

    async def get_user_label(self, post_id: int) -> Optional[int]:
        assert self.conn is not None
        async with self.conn.execute(
            "SELECT user_label FROM posts WHERE id = ?", (post_id,)
        ) as cur:
            row = await cur.fetchone()
            return int(row["user_label"]) if row and row["user_label"] is not None else None

    async def get_recent_embeddings(
        self,
        hours: int = 48,
        exclude_chat_msg: Optional[tuple[str, int]] = None,
    ) -> list[np.ndarray]:
        assert self.conn is not None
        since = (datetime.now(timezone.utc) - timedelta(hours=hours)).isoformat()
        query = """
            SELECT chat_username, msg_id, embedding
            FROM posts
            WHERE is_synthetic = 0 AND embedding IS NOT NULL AND created_at >= ?
        """
        async with self.conn.execute(query, (since,)) as cur:
            rows = await cur.fetchall()

        vectors: list[np.ndarray] = []
        for row in rows:
            if exclude_chat_msg and (
                row["chat_username"] == exclude_chat_msg[0].lower()
                and row["msg_id"] == exclude_chat_msg[1]
            ):
                continue
            vec = np.frombuffer(row["embedding"], dtype=np.float32).copy()
            vectors.append(vec)
        return vectors

    async def get_labeled_dataset(self) -> list[tuple[np.ndarray, int, int]]:
        assert self.conn is not None
        async with self.conn.execute(
            """
            SELECT embedding, user_label, is_synthetic
            FROM posts
            WHERE user_label IS NOT NULL AND embedding IS NOT NULL
            """
        ) as cur:
            rows = await cur.fetchall()

        return [
            (
                np.frombuffer(r["embedding"], dtype=np.float32).copy(),
                int(r["user_label"]),
                int(r["is_synthetic"]),
            )
            for r in rows
        ]

    async def has_seed_data(self) -> bool:
        assert self.conn is not None
        async with self.conn.execute(
            "SELECT 1 FROM posts WHERE is_synthetic = 1 LIMIT 1"
        ) as cur:
            return (await cur.fetchone()) is not None

    async def get_stats(self) -> dict:
        assert self.conn is not None
        stats: dict = {}

        async with self.conn.execute(
            "SELECT COUNT(*) AS cnt FROM posts WHERE is_synthetic = 0"
        ) as cur:
            stats["real_posts"] = (await cur.fetchone())["cnt"]

        async with self.conn.execute(
            "SELECT COUNT(*) AS cnt FROM posts WHERE is_synthetic = 0 AND sent_to_user = 1"
        ) as cur:
            stats["sent_posts"] = (await cur.fetchone())["cnt"]

        async with self.conn.execute(
            """
            SELECT user_label, is_synthetic, COUNT(*) AS cnt
            FROM posts
            WHERE user_label IS NOT NULL
            GROUP BY user_label, is_synthetic
            """
        ) as cur:
            rows = await cur.fetchall()

        real_labels = {0: 0, 1: 0, 2: 0}
        synth_labels = {0: 0, 1: 0, 2: 0}
        for r in rows:
            lbl = int(r["user_label"])
            if r["is_synthetic"]:
                synth_labels[lbl] = r["cnt"]
            else:
                real_labels[lbl] = r["cnt"]

        stats["real_labels"] = real_labels
        stats["synth_labels"] = synth_labels

        async with self.conn.execute(
            "SELECT COUNT(*) AS cnt FROM channels WHERE is_active = 1"
        ) as cur:
            stats["channels"] = (await cur.fetchone())["cnt"]

        stats["last_train"] = await self.get_state("last_train_info", "ще не навчалась")
        return stats

    async def has_recent_hash(self, text_hash: str, hours: int = 48) -> bool:
        assert self.conn is not None
        since = (datetime.now(timezone.utc) - timedelta(hours=hours)).isoformat()
        async with self.conn.execute(
            "SELECT 1 FROM posts WHERE is_synthetic = 0 AND text_hash = ? AND created_at >= ? LIMIT 1",
            (text_hash, since),
        ) as cur:
            return (await cur.fetchone()) is not None
    