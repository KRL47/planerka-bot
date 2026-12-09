"""Хранение данных бота в SQLite: пользователи, настройки, задачи, рейтинг."""
from __future__ import annotations

import hashlib
import json
import sqlite3
import time
from dataclasses import asdict
from uuid import uuid4
from contextlib import closing
from datetime import date, datetime, timedelta
from typing import Optional
from zoneinfo import ZoneInfo

from dated_plan import DatedTask
from planner import PRIORITY, Plan, Task, fmt, to_min
from schedule import Occurrence, Rule, normalized, overlaps

START_RATING, MIN_RATING, MAX_RATING = 3.0, 0.0, 5.0
CONTEXT_TTL = 30 * 60
DAILY_ONLY = "План доступен только на сегодня и завтра."


def unsettled_points(task):
    if task["rating_settled"]:
        return 0
    _, _, award, penalty = PRIORITY[task["priority"]]
    return round((award if task["done"] else -penalty) - task["awarded"], 2) or 0


def change_restriction(change, today):
    """Validate dates for an entire confirmation against the current local day."""
    tomorrow = (today + timedelta(days=1)).isoformat()
    current = today.isoformat()
    steps = change["steps"] if change["op"] == "batch" else [change]
    for step in steps:
        op = step["op"]
        if any(task["date"] not in {current, tomorrow} for task in step["after"]):
            return DAILY_ONLY
        if op in {"edit", "delete"}:
            dates = {task["day"] for task in step["before"]}
            if current in dates:
                return ("Сегодняшние дела удалить нельзя." if op == "delete"
                        else "Сегодняшние сохранённые дела менять нельзя.")
            if dates - {tomorrow}:
                return "Менять можно только завтрашние дела."
        if op == "complete" and any(task["day"] != current for task in step["before"]):
            return "Отметить выполнение можно только в день задачи."
        if op == "undo" and any(task["day"] not in {current, tomorrow} for task in step["before"]):
            return "После закрытия дня снять отметку нельзя."
    return None

TASKS_SCHEMA = """
CREATE TABLE IF NOT EXISTS tasks(
    id        INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id   INTEGER NOT NULL,
    title     TEXT    NOT NULL,
    priority  INTEGER NOT NULL,
    minutes   INTEGER,
    deadline  TEXT,
    day       TEXT    NOT NULL,
    start     TEXT,
    done      INTEGER NOT NULL DEFAULT 0,
    awarded   REAL    NOT NULL DEFAULT 0,
    penalized INTEGER NOT NULL DEFAULT 0,
    difficulty INTEGER CHECK(difficulty IN (1, 2, 3)),
    fixed      INTEGER NOT NULL DEFAULT 0
);
"""

CHANGES_SCHEMA = """
CREATE TABLE IF NOT EXISTS discussion_changes(
    user_id INTEGER NOT NULL,
    chat_id INTEGER NOT NULL,
    topic INTEGER NOT NULL,
    revision TEXT NOT NULL,
    payload TEXT NOT NULL,
    snapshot TEXT,
    status TEXT NOT NULL,
    updated_at INTEGER NOT NULL,
    PRIMARY KEY (user_id, chat_id)
);
"""

SCHEMA = f"""
CREATE TABLE IF NOT EXISTS users(
    user_id     INTEGER PRIMARY KEY,
    rating      REAL    NOT NULL DEFAULT 3.0,
    day_start   TEXT    NOT NULL DEFAULT '09:00',
    day_minutes INTEGER NOT NULL DEFAULT 360
);
CREATE TABLE IF NOT EXISTS user_timezones(
    user_id INTEGER PRIMARY KEY,
    zone TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS menu_additions(
    user_id INTEGER NOT NULL,
    draft_id TEXT NOT NULL,
    PRIMARY KEY (user_id, draft_id)
);
CREATE TABLE IF NOT EXISTS day_closures(
    user_id INTEGER NOT NULL,
    day TEXT NOT NULL,
    delta REAL NOT NULL,
    rating REAL NOT NULL,
    reasons TEXT NOT NULL,
    notified INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY (user_id, day)
);
{TASKS_SCHEMA}
CREATE INDEX IF NOT EXISTS idx_tasks_user_day ON tasks(user_id, day);

CREATE TABLE IF NOT EXISTS discussion_state(
    user_id INTEGER PRIMARY KEY,
    topic   INTEGER NOT NULL,
    active  INTEGER NOT NULL,
    reply_chat INTEGER,
    reply_id   INTEGER,
    rule_json  TEXT,
    month_mode INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS discussion_messages(
    id       INTEGER PRIMARY KEY,
    user_id  INTEGER NOT NULL,
    topic    INTEGER NOT NULL,
    added_at INTEGER NOT NULL,
    role     TEXT NOT NULL,
    content  TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS discussion_user_topic ON discussion_messages(user_id, topic, id);
CREATE INDEX IF NOT EXISTS discussion_age ON discussion_messages(added_at);
CREATE TABLE IF NOT EXISTS task_context(
    user_id INTEGER NOT NULL,
    chat_id INTEGER NOT NULL,
    task_id INTEGER NOT NULL,
    updated_at INTEGER NOT NULL,
    PRIMARY KEY (user_id, chat_id)
);
CREATE TABLE IF NOT EXISTS pending_clarification(
    user_id INTEGER NOT NULL,
    chat_id INTEGER NOT NULL,
    command TEXT NOT NULL,
    missing TEXT NOT NULL,
    updated_at INTEGER NOT NULL,
    PRIMARY KEY (user_id, chat_id)
);
CREATE TABLE IF NOT EXISTS dated_plans(
    user_id INTEGER NOT NULL,
    topic INTEGER NOT NULL,
    revision TEXT NOT NULL,
    tasks_json TEXT NOT NULL,
    saved INTEGER NOT NULL DEFAULT 0,
    updated_at INTEGER NOT NULL,
    PRIMARY KEY (user_id, topic)
);
{CHANGES_SCHEMA}
CREATE TABLE IF NOT EXISTS telegram_updates(update_id INTEGER PRIMARY KEY, received_at INTEGER NOT NULL);
CREATE TABLE IF NOT EXISTS month_saves(
    user_id INTEGER NOT NULL,
    draft_id TEXT NOT NULL,
    PRIMARY KEY (user_id, draft_id)
);
"""


class Storage:
    def __init__(self, path: str):
        self.path = path

    def _c(self):
        c = sqlite3.connect(self.path)
        c.row_factory = sqlite3.Row
        return c

    def init(self):
        with closing(self._c()) as c:
            c.executescript(SCHEMA)
            c.execute("BEGIN IMMEDIATE")
            if "chat_id" not in {r["name"] for r in c.execute("PRAGMA table_info(discussion_changes)")}:
                c.execute("ALTER TABLE discussion_changes RENAME TO old_discussion_changes")
                c.execute(CHANGES_SCHEMA)
                c.execute("INSERT INTO discussion_changes SELECT user_id,COALESCE(json_extract(payload,'$.chat_id'),"
                          "user_id),topic,revision,payload,snapshot,status,updated_at FROM old_discussion_changes")
                c.execute("DROP TABLE old_discussion_changes")
            columns = {row["name"]: row for row in c.execute("PRAGMA table_info(tasks)")}
            if columns["minutes"]["notnull"] or not {"difficulty", "fixed"} <= columns.keys():
                self._migrate_tasks(c, columns)
            if "series_id" not in columns:
                c.execute("ALTER TABLE tasks ADD COLUMN series_id TEXT")
            if "rating_settled" not in columns:
                c.execute("ALTER TABLE tasks ADD COLUMN rating_settled INTEGER NOT NULL DEFAULT 0")
                c.execute("UPDATE tasks SET rating_settled=1 WHERE done=1 OR penalized=1")
            c.commit()

    @staticmethod
    def _migrate_tasks(connection, old_columns):
        sequence = connection.execute(
            "SELECT seq FROM sqlite_sequence WHERE name='tasks'"
        ).fetchone() if connection.execute(
            "SELECT 1 FROM sqlite_master WHERE name='sqlite_sequence'"
        ).fetchone() else None
        connection.execute("ALTER TABLE tasks RENAME TO tasks_before_nullable")
        connection.execute(TASKS_SCHEMA)
        target_names = "id,user_id,title,priority,minutes,deadline,day,start,done,awarded,penalized,difficulty,fixed"
        source_names = target_names.split(",")
        if "difficulty" not in old_columns:
            source_names[-2] = "NULL"
        if "fixed" not in old_columns:
            source_names[-1] = "0"
        if "series_id" in old_columns:
            connection.execute("ALTER TABLE tasks ADD COLUMN series_id TEXT")
            target_names += ",series_id"
            source_names.append("series_id")
        connection.execute(
            f"INSERT INTO tasks({target_names}) SELECT {','.join(source_names)} FROM tasks_before_nullable"
        )
        connection.execute("DROP TABLE tasks_before_nullable")
        connection.execute("CREATE INDEX idx_tasks_user_day ON tasks(user_id, day)")
        if sequence:
            connection.execute("DELETE FROM sqlite_sequence WHERE name='tasks'")
            connection.execute("INSERT INTO sqlite_sequence(name,seq) VALUES('tasks',?)", (sequence["seq"],))

    def dated_plan(self, uid: int):
        with closing(self._c()) as connection:
            row = connection.execute(
                "SELECT p.* FROM dated_plans p JOIN discussion_state s "
                "ON s.user_id=p.user_id AND s.topic=p.topic WHERE p.user_id=?", (uid,),
            ).fetchone()
        if row is None:
            return None
        items = [DatedTask(**data) for data in json.loads(row["tasks_json"])]
        return row["revision"], items, bool(row["saved"])

    def set_dated_plan(self, uid: int, tasks: list[DatedTask]) -> str:
        data = json.dumps([asdict(task) for task in tasks], ensure_ascii=False)
        revision = uuid4().hex[:16]
        with closing(self._c()) as connection, connection:
            connection.execute("BEGIN IMMEDIATE")
            topic = connection.execute("SELECT topic FROM discussion_state WHERE user_id=?", (uid,)).fetchone()["topic"]
            row = connection.execute(
                "SELECT revision,tasks_json,saved FROM dated_plans WHERE user_id=? AND topic=?", (uid, topic)
            ).fetchone()
            if row and (row["saved"] or row["tasks_json"] == data):
                return row["revision"]
            connection.execute(
                "INSERT INTO dated_plans(user_id,topic,revision,tasks_json,updated_at) VALUES(?,?,?,?,?) "
                "ON CONFLICT(user_id,topic) DO UPDATE SET revision=excluded.revision, "
                "tasks_json=excluded.tasks_json, updated_at=excluded.updated_at",
                (uid, topic, revision, data, int(time.time())),
            )
        return revision

    def save_dated_plan(self, uid: int, revision: str, *, chat_id=None, stamp=None, today=None) -> tuple[str, int]:
        with closing(self._c()) as connection, connection:
            connection.execute("BEGIN IMMEDIATE")
            row = connection.execute(
                "SELECT p.* FROM dated_plans p JOIN discussion_state s "
                "ON s.user_id=p.user_id AND s.topic=p.topic WHERE p.user_id=? AND p.revision=?",
                (uid, revision),
            ).fetchone()
            if row is None:
                return "stale", 0
            if row["saved"]:
                return "saved", 0
            items = [DatedTask(**data) for data in json.loads(row["tasks_json"])]
            today = today() if callable(today) else today or date.today()
            if any(task.date not in {today.isoformat(), (today + timedelta(days=1)).isoformat()} for task in items):
                return "stale", 0
            existing = self._calendar_rows(connection, uid, min(date.fromisoformat(t.date) for t in items),
                                           max(date.fromisoformat(t.date) for t in items)) if items else []
            seen = {(normalized(t["title"]), t["day"], t["start"], t["deadline"], t["minutes"]) for t in existing}
            for task in items:
                key = (normalized(task.title), task.date, task.start, task.deadline, task.minutes)
                if key in seen:
                    return "duplicate", 0
                seen.add(key)
            ids = []
            for task in items:
                cursor = connection.execute(
                    "INSERT INTO tasks(user_id,title,priority,minutes,deadline,day,start,difficulty,fixed) "
                    "VALUES(?,?,?,?,?,?,?,?,1)", (uid, task.title, task.priority, task.minutes, task.deadline,
                                                  task.date, task.start, task.difficulty),
                )
                ids.append(cursor.lastrowid)
            if chat_id is not None:
                self._remember_tasks(connection, uid, chat_id, ids, stamp)
            connection.execute("UPDATE dated_plans SET saved=1 WHERE user_id=? AND topic=?", (uid, row["topic"]))
            return "added", len(items)

    def cancel_dated_plan(self, uid: int, revision: str) -> bool:
        with closing(self._c()) as connection, connection:
            return bool(connection.execute(
                "DELETE FROM dated_plans WHERE user_id=? AND revision=? AND saved=0", (uid, revision),
            ).rowcount)

    def add_daily_task(self, uid, chat_id, draft_id, task, offset, clock):
        with closing(self._c()) as connection, connection:
            connection.execute("BEGIN IMMEDIATE")
            moment = clock()
            today = moment.date()
            if task.date != (today + timedelta(days=offset)).isoformat():
                return "shifted" if task.date == today.isoformat() else "expired"
            if not connection.execute("INSERT OR IGNORE INTO menu_additions VALUES(?,?)",
                                      (uid, draft_id)).rowcount:
                return "saved"
            cursor = connection.execute(
                "INSERT INTO tasks(user_id,title,priority,minutes,deadline,day,start,difficulty,fixed) "
                "VALUES(?,?,?,?,?,?,?,?,1)", (uid, task.title, task.priority, task.minutes, task.deadline,
                                              task.date, task.start, task.difficulty),
            )
            self._remember_tasks(connection, uid, chat_id, [cursor.lastrowid], int(moment.timestamp()))
            return "added"

    def _changes_row(self, connection, uid, chat_id=None):
        return connection.execute(
            "SELECT p.* FROM discussion_changes p JOIN discussion_state s "
            "ON s.user_id=p.user_id AND s.topic=p.topic WHERE p.user_id=? AND p.chat_id=? AND s.active=1", (uid, uid if chat_id is None else chat_id)
        ).fetchone()

    def changes(self, uid, chat_id=None, *, stamp=None):
        with closing(self._c()) as connection:
            row = self._changes_row(connection, uid, chat_id)
            if row is None or row["status"] != "pending":
                return None
            if stamp is not None and row["updated_at"] <= stamp - CONTEXT_TTL:
                return None
            return row["revision"], json.loads(row["payload"])

    def set_changes(self, uid, payload, *, stamp=None):
        revision = uuid4().hex[:16]
        with closing(self._c()) as connection, connection:
            connection.execute("BEGIN IMMEDIATE")
            topic = connection.execute(
                "SELECT topic FROM discussion_state WHERE user_id=?", (uid,)
            ).fetchone()[0]
            connection.execute(
                "INSERT INTO discussion_changes VALUES(?,?,?,?,?,NULL,'pending',?) "
                "ON CONFLICT(user_id,chat_id) DO UPDATE SET topic=excluded.topic, revision=excluded.revision, "
                "payload=excluded.payload, snapshot=NULL, status='pending', updated_at=excluded.updated_at",
                (uid, payload.get("chat_id", uid), topic, revision, json.dumps(payload, ensure_ascii=False),
                 int(time.time()) if stamp is None else stamp),
            )
        return revision

    def _schedule_snapshot(self, connection, uid):
        rows = connection.execute("SELECT * FROM tasks WHERE user_id=? ORDER BY id", (uid,)).fetchall()
        digest = hashlib.sha256(json.dumps([tuple(row) for row in rows]).encode()).hexdigest()
        return digest, [dict(row) for row in rows]

    def preview_changes(self, uid, revision, *, chat_id=None):
        with closing(self._c()) as connection, connection:
            connection.execute("BEGIN IMMEDIATE")
            row = self._changes_row(connection, uid, chat_id)
            if row is None or row["revision"] != revision or row["status"] != "pending":
                return None
            payload = json.loads(row["payload"])
            if chat_id is not None and payload.get("chat_id", chat_id) != chat_id:
                return None
            digest, tasks = self._schedule_snapshot(connection, uid)
            by_id = {task["id"]: task for task in tasks}
            if any(by_id.get(old["id"]) != old for old in payload["before"]):
                return None
            if payload["op"] == "add":
                existing = {(normalized(task["title"]), task["day"], task["start"], task["deadline"], task["minutes"])
                            for task in tasks}
                if any((normalized(task["title"]), task["date"], task["start"], task["deadline"], task["minutes"])
                       in existing for task in payload["after"]):
                    return None
            if payload.get("bulk_delete"):
                matching = {task["id"] for task in tasks if not task["done"]
                            and payload["first_day"] <= task["day"] <= payload["last_day"]}
                if matching != {task["id"] for task in payload["before"]}:
                    return None
                if row["snapshot"]:
                    return (payload, row["snapshot"][:16], tasks) if row["snapshot"][16:] == digest else None
            # Every preview has its own token. An older preview can never confirm a later snapshot.
            token = uuid4().hex[:16]
            connection.execute("UPDATE discussion_changes SET snapshot=? WHERE user_id=? AND revision=?",
                               (token + digest, uid, revision))
            return payload, token, tasks

    def finish_changes(self, uid, revision, token, *, cancel=False, earliest=None, chat_id=None, stamp=None,
                       text_confirmation=False, local_clock=None):
        with closing(self._c()) as connection, connection:
            connection.execute("BEGIN IMMEDIATE")
            row = self._changes_row(connection, uid, chat_id)
            if row is None or row["revision"] != revision or row["status"] != "pending":
                return "stale", 0, None
            payload = json.loads(row["payload"])
            if "chat_id" in payload and payload["chat_id"] != chat_id:
                return "stale", 0, None
            bulk = bool(payload.get("bulk_delete"))
            if bulk != text_confirmation:
                return "stale", 0, None
            if cancel:
                connection.execute("UPDATE discussion_changes SET status='cancelled', payload='{}', snapshot=NULL "
                                   "WHERE user_id=? AND revision=?", (uid, revision))
                return "cancelled", 0, payload
            stamp = int(time.time()) if stamp is None else stamp
            moment = local_clock() if local_clock else earliest
            today = moment.date() if moment else date.today()
            if reason := change_restriction(payload, today):
                return "restricted", 0, reason
            if row["updated_at"] <= stamp - CONTEXT_TTL:
                return "stale", 0, None
            if bulk:
                if (earliest is None or row["updated_at"] <= stamp - CONTEXT_TTL or not row["snapshot"]
                        or any(task["day"] < earliest.date().isoformat() for task in payload["before"])):
                    return "stale", 0, None
                token = row["snapshot"][:16]
            if "context_task_id" in payload and not connection.execute(
                "SELECT 1 FROM task_context c JOIN tasks t ON t.id=c.task_id AND t.user_id=c.user_id "
                "WHERE c.user_id=? AND c.chat_id=? AND c.task_id=? AND c.updated_at>?",
                (uid, chat_id, payload["context_task_id"], stamp - CONTEXT_TTL),
            ).fetchone():
                return "stale", 0, None
            digest, _ = self._schedule_snapshot(connection, uid)
            if row["snapshot"] != token + digest:
                return "stale", 0, None
            operation = payload["op"]
            before, after = payload["before"], payload["after"]
            steps = payload["steps"] if operation == "batch" else [payload]
            task_ids, created, outcomes = [], {}, []
            for step in steps:
                task_ids.extend(self._apply_step(connection, uid, step, created, outcomes,
                                                 today))
            payload["outcomes"] = outcomes
            if chat_id is not None:
                if operation in {"add", "edit", "batch", "complete", "undo"}:
                    self._remember_tasks(connection, uid, chat_id, list(dict.fromkeys(task_ids)), stamp)
                elif operation == "delete":
                    connection.execute(
                        "DELETE FROM task_context WHERE user_id=? AND NOT EXISTS "
                        "(SELECT 1 FROM tasks WHERE user_id=? AND id=task_context.task_id)", (uid, uid),
                    )
            connection.execute("UPDATE discussion_changes SET status='applied', payload='{}', snapshot=NULL "
                               "WHERE user_id=? AND revision=?", (uid, revision))
            payload["report_rows"] = self._report_tasks(connection, uid, task_ids)
            return operation, len(before) if operation == "delete" else len(after), payload

    @staticmethod
    def _report_tasks(connection, uid, task_ids):
        ids = list(dict.fromkeys(task_ids))[:8]
        if not ids:
            return []
        placeholders = ",".join("?" for _ in ids)
        return [dict(row) for row in connection.execute(
            "SELECT title, day, start, minutes, deadline, priority, done FROM tasks "
            f"WHERE user_id=? AND id IN ({placeholders}) ORDER BY day,start,id", (uid, *ids)
        )]

    def _apply_step(self, connection, uid, payload, created, outcomes, today):
        operation = payload["op"]
        before, after = payload["before"], payload["after"]
        task_ids = []
        for index in range(len(after) if operation == "add" else len(before)):
            old = before[index] if operation != "add" else None
            if old and old["id"] < 0:
                old = {**old, "id": created[old["id"]]}
            if operation in {"complete", "undo"}:
                status, delta, rating, task = self._mark(connection, uid, old["id"], today, operation == "undo")
                if status in {"missing", "expired"}:
                    raise sqlite3.IntegrityError("invalid completion")
                outcomes.append((status, delta, rating, task["title"]))
                task_ids.append(old["id"])
                continue
            if operation == "delete":
                connection.execute("DELETE FROM tasks WHERE user_id=? AND id=?", (uid, old["id"]))
                if connection.execute("SELECT 1 FROM tasks WHERE id=?", (old["id"],)).fetchone():
                    raise sqlite3.IntegrityError("task still exists")
                continue
            task = after[index]
            values = (task["title"], task["priority"], task["minutes"], task["deadline"],
                      task["date"], task["start"], task["difficulty"], payload.get("series"))
            if old is None:
                cursor = connection.execute(
                    "INSERT INTO tasks(title,priority,minutes,deadline,day,start,difficulty,series_id,user_id,fixed) "
                    "VALUES(?,?,?,?,?,?,?,?,?,1)", (*values, uid)
                )
                task_id = cursor.lastrowid
                if payload.get("virtual_ids"):
                    created[payload["virtual_ids"][index]] = task_id
            else:
                values = (*values[:-1], old["series_id"])
                task_id = old["id"]
                connection.execute(
                    "UPDATE tasks SET title=?,priority=?,minutes=?,deadline=?,day=?,start=?,difficulty=?,"
                    "series_id=?,fixed=? WHERE user_id=? AND id=?",
                    (*values, old["fixed"] if "context_task_id" in payload else 1, uid, task_id),
                )
            saved = connection.execute(
                "SELECT title,priority,minutes,deadline,day,start,difficulty,series_id "
                "FROM tasks WHERE user_id=? AND id=?", (uid, task_id)
            ).fetchone()
            if saved is None or tuple(saved) != values:
                raise sqlite3.IntegrityError("task verification failed")
            payload["after"][index] = asdict(DatedTask(saved["title"], saved["day"], saved["start"],
                                                       saved["deadline"], saved["minutes"], saved["priority"],
                                                       saved["difficulty"]))
            task_ids.append(task_id)
        return task_ids

    # ── пользователи и настройки ──
    def ensure_user(self, uid: int) -> sqlite3.Row:
        with closing(self._c()) as c:
            c.execute("INSERT OR IGNORE INTO users(user_id, rating) VALUES(?, ?)", (uid, START_RATING))
            c.commit()
            return c.execute("SELECT * FROM users WHERE user_id=?", (uid,)).fetchone()

    def set_settings(self, uid: int, day_start: Optional[str] = None, day_minutes: Optional[int] = None):
        self.ensure_user(uid)
        with closing(self._c()) as c:
            if day_start:
                c.execute("UPDATE users SET day_start=? WHERE user_id=?", (day_start, uid))
            if day_minutes:
                c.execute("UPDATE users SET day_minutes=? WHERE user_id=?", (day_minutes, uid))
            c.commit()

    def change_rating(self, uid: int, delta: float) -> tuple[float, float]:
        """Меняет рейтинг в пределах 0–5. Возвращает (новый рейтинг, фактическое изменение)."""
        with closing(self._c()) as connection, connection:
            connection.execute("BEGIN IMMEDIATE")
            return self._change_rating(connection, uid, delta)

    @staticmethod
    def _change_rating(connection, uid: int, delta: float) -> tuple[float, float]:
        connection.execute("INSERT OR IGNORE INTO users(user_id, rating) VALUES(?, ?)", (uid, START_RATING))
        old = connection.execute("SELECT rating FROM users WHERE user_id=?", (uid,)).fetchone()["rating"]
        new = max(MIN_RATING, min(MAX_RATING, round(old + delta, 2)))
        connection.execute("UPDATE users SET rating=? WHERE user_id=?", (new, uid))
        return new, round(new - old, 2)

    # ── задачи ──
    def tasks(self, uid: int, day: str):
        with closing(self._c()) as c:
            return c.execute(
                "SELECT * FROM tasks WHERE user_id=? AND day=? "
                "ORDER BY start IS NULL, start, priority DESC, id", (uid, day)).fetchall()

    def task(self, uid: int, tid: int):
        with closing(self._c()) as c:
            return c.execute("SELECT * FROM tasks WHERE id=? AND user_id=?", (tid, uid)).fetchone()

    def planned_tasks(self, uid: int, first: date, last: date | None = None):
        with closing(self._c()) as connection:
            return [dict(row) for row in connection.execute(
                "SELECT * FROM tasks WHERE user_id=? AND day>=? AND day<=? AND done=0 ORDER BY day,start,id",
                (uid, first.isoformat(), (last or date.max).isoformat()),
            )]

    def open_tasks(self, uid: int, day: str) -> list[Task]:
        """Невыполненные задачи дня – участвуют в пересборке плана."""
        return [Task(r["title"], r["priority"], r["minutes"], r["deadline"], difficulty=r["difficulty"])
                for r in self.tasks(uid, day) if not r["done"] and not r["fixed"]]

    def occupied(self, uid: int, day: date) -> tuple[tuple[int, int], ...]:
        previous = day - timedelta(days=1)
        slots = []
        for considered in (previous, day):
            for row in self.tasks(uid, considered.isoformat()):
                if row["start"] and row["minutes"] is not None and (row["fixed"] or row["done"]):
                    start = to_min(row["start"]) - (1440 if considered == previous else 0)
                    end = start + row["minutes"]
                    if end > 0:
                        slots.append((max(0, start), end))
        return tuple(slots)

    def save_plan(self, uid: int, day: date, plan: Plan):
        """Заменяет невыполненные задачи дня новым планом; не поместившиеся задачи – на следующий день."""
        d, nxt = day.isoformat(), (day + timedelta(days=1)).isoformat()
        saved = []
        with closing(self._c()) as c:
            c.execute("DELETE FROM tasks WHERE user_id=? AND day=? AND done=0 AND fixed=0", (uid, d))
            for s in plan.slots:
                t = s.task
                cursor = c.execute(
                    "INSERT INTO tasks(user_id,title,priority,minutes,deadline,day,start,difficulty) VALUES(?,?,?,?,?,?,?,?)",
                    (uid, t.title, t.priority, t.minutes, t.deadline, d, fmt(s.start), t.difficulty),
                )
                saved.append((t, cursor.lastrowid))
            for t in plan.postponed:
                cursor = c.execute(
                    "INSERT INTO tasks(user_id,title,priority,minutes,deadline,day,difficulty) VALUES(?,?,?,?,?,?,?)",
                    (uid, t.title, t.priority, t.minutes, None, nxt, t.difficulty),
                )
                saved.append((t, cursor.lastrowid))
            c.commit()
        return saved

    def _calendar_rows(self, connection, uid: int, first: date, last: date):
        return connection.execute(
            "SELECT * FROM tasks WHERE user_id=? AND day BETWEEN ? AND ? ORDER BY day,start,id",
            (uid, (first - timedelta(days=1)).isoformat(), (last + timedelta(days=1)).isoformat()),
        ).fetchall()

    def calendar_rows(self, uid: int, first: date, last: date):
        with closing(self._c()) as connection:
            return self._calendar_rows(connection, uid, first, last)

    def save_month(self, uid: int, draft_id: str, rule: Rule, slots: list[Occurrence], *, chat_id=None, stamp=None):
        """Append fixed tasks atomically. Recheck conflicts before writing any rows."""
        with closing(self._c()) as connection, connection:
            connection.execute("BEGIN IMMEDIATE")
            if connection.execute(
                "SELECT 1 FROM month_saves WHERE user_id=? AND draft_id=?", (uid, draft_id)
            ).fetchone():
                return "saved", 0
            if not slots:
                return "empty", 0
            existing = self._calendar_rows(connection, uid, slots[0].day, slots[-1].day)
            pending = []
            for slot in slots:
                collisions = overlaps(slot, existing + pending)
                if any(row["fixed"] and row["day"] == slot.day.isoformat() and row["start"] == slot.start
                       and row["minutes"] == slot.minutes and row["title"].casefold() == rule.title.casefold()
                       for row in collisions):
                    continue
                if collisions:
                    return "conflict", 0
                pending.append({"title": rule.title, "day": slot.day.isoformat(), "start": slot.start,
                                "minutes": slot.minutes, "fixed": 1})
            ids = []
            for item in pending:
                cursor = connection.execute(
                    "INSERT INTO tasks(user_id,title,priority,minutes,day,start,difficulty,fixed,series_id) "
                    "VALUES(?,?,?,?,?,?,?,1,?)", (uid, rule.title, rule.priority, item["minutes"], item["day"],
                                                  item["start"], rule.difficulty, draft_id),
                )
                ids.append(cursor.lastrowid)
            if chat_id is not None and ids:
                self._remember_tasks(connection, uid, chat_id, ids, stamp)
            connection.execute("INSERT INTO month_saves VALUES(?,?)", (uid, draft_id))
            return "saved", len(pending)

    def set_discussion(self, uid: int, active: bool, *, new: bool = False):
        with closing(self._c()) as connection, connection:
            connection.execute(
                "INSERT INTO discussion_state(user_id,topic,active) VALUES(?,1,?) "
                "ON CONFLICT(user_id) DO UPDATE SET active=excluded.active, "
                "topic=topic+?, reply_chat=CASE WHEN ? THEN NULL ELSE reply_chat END, "
                "reply_id=CASE WHEN ? THEN NULL ELSE reply_id END, "
                "rule_json=CASE WHEN ? THEN NULL ELSE rule_json END, "
                "month_mode=CASE WHEN ? OR NOT excluded.active THEN 0 ELSE month_mode END",
                (uid, active, new, new, new, new, new),
            )

    def set_month_context(self, uid: int, rule: Rule | None):
        with closing(self._c()) as connection, connection:
            connection.execute(
                "UPDATE discussion_state SET month_mode=1, rule_json=? WHERE user_id=?",
                (json.dumps(vars(rule), ensure_ascii=False) if rule else None, uid),
            )

    def discussion_status(self, uid: int):
        with closing(self._c()) as connection:
            return connection.execute("SELECT * FROM discussion_state WHERE user_id=?", (uid,)).fetchone()

    @staticmethod
    def _remember_tasks(connection, uid, chat_id, ids, stamp):
        if len(ids) != 1:
            connection.execute("DELETE FROM task_context WHERE user_id=? AND chat_id=?", (uid, chat_id))
            return
        connection.execute(
            "INSERT INTO task_context(user_id,chat_id,task_id,updated_at) "
            "SELECT ?,?,id,? FROM tasks WHERE id=? AND user_id=? "
            "ON CONFLICT(user_id,chat_id) DO UPDATE SET task_id=excluded.task_id, updated_at=excluded.updated_at",
            (uid, chat_id, int(time.time()) if stamp is None else stamp, ids[0], uid),
        )

    def remember_tasks(self, uid, chat_id, ids, stamp):
        with closing(self._c()) as connection, connection:
            self._remember_tasks(connection, uid, chat_id, ids, stamp)

    def remembered_task(self, uid, chat_id, stamp):
        with closing(self._c()) as connection:
            row = connection.execute(
                "SELECT t.* FROM task_context c JOIN tasks t ON t.id=c.task_id AND t.user_id=c.user_id "
                "WHERE c.user_id=? AND c.chat_id=? AND c.updated_at>?",
                (uid, chat_id, stamp - CONTEXT_TTL),
            ).fetchone()
        return dict(row) if row else None

    def clarification(self, uid, chat_id, stamp):
        with closing(self._c()) as connection:
            row = connection.execute(
                "SELECT command,missing FROM pending_clarification WHERE user_id=? AND chat_id=? AND updated_at>?",
                (uid, chat_id, stamp - CONTEXT_TTL),
            ).fetchone()
        return dict(row) if row else None

    def set_clarification(self, uid, chat_id, command, missing, stamp):
        with closing(self._c()) as connection, connection:
            connection.execute(
                "INSERT INTO pending_clarification VALUES(?,?,?,?,?) ON CONFLICT(user_id,chat_id) DO UPDATE SET "
                "command=excluded.command, missing=excluded.missing, updated_at=excluded.updated_at",
                (uid, chat_id, command, missing, stamp),
            )

    def clear_clarification(self, uid, chat_id):
        with closing(self._c()) as connection, connection:
            connection.execute("DELETE FROM pending_clarification WHERE user_id=? AND chat_id=?", (uid, chat_id))

    def clear_dialog_context(self, uid, chat_id):
        with closing(self._c()) as connection, connection:
            connection.execute("DELETE FROM pending_clarification WHERE user_id=? AND chat_id=?", (uid, chat_id))
            connection.execute("DELETE FROM task_context WHERE user_id=? AND chat_id=?", (uid, chat_id))

    def invalidate_changes(self, uid, chat_id):
        with closing(self._c()) as connection, connection:
            connection.execute(
                "UPDATE discussion_changes SET status='cancelled', payload='{}', snapshot=NULL "
                "WHERE user_id=? AND status='pending' AND "
                "(json_extract(payload,'$.chat_id') IS NULL OR json_extract(payload,'$.chat_id')=?)", (uid, chat_id),
            )

    def claim_update(self, update_id):
        with closing(self._c()) as connection, connection:
            return connection.execute("INSERT OR IGNORE INTO telegram_updates VALUES(?,?)",
                                      (update_id, int(time.time()))).rowcount == 1

    def prune_discussions(self):
        with closing(self._c()) as connection, connection:
            stamp = int(time.time())
            connection.execute("DELETE FROM telegram_updates WHERE received_at<?", (stamp - 2 * 86400,))
            cutoff = stamp - 30 * 86400
            connection.execute("DELETE FROM discussion_messages WHERE added_at<?", (cutoff,))
            connection.execute("DELETE FROM dated_plans WHERE updated_at<?", (cutoff,))
            connection.execute("DELETE FROM discussion_changes WHERE updated_at<?", (cutoff,))
            connection.execute(
                "DELETE FROM discussion_changes WHERE updated_at<=? AND "
                "(json_extract(payload,'$.op')='question' OR json_extract(payload,'$.context_task_id') IS NOT NULL)",
                (stamp - CONTEXT_TTL,),
            )
            connection.execute("DELETE FROM pending_clarification WHERE updated_at<=?", (stamp - CONTEXT_TTL,))
            connection.execute(
                "DELETE FROM task_context WHERE updated_at<=? OR NOT EXISTS "
                "(SELECT 1 FROM tasks WHERE id=task_context.task_id AND user_id=task_context.user_id)",
                (stamp - CONTEXT_TTL,),
            )

    def complete_task(self, uid: int, tid: int, today, *, undo=False):
        """Меняет отметку. Рейтинг пересчитывается при закрытии дня."""
        with closing(self._c()) as connection, connection:
            connection.execute("BEGIN IMMEDIATE")
            return self._mark(connection, uid, tid, today() if callable(today) else today, undo)

    def _mark(self, connection, uid, tid, today, undo):
        task = connection.execute("SELECT * FROM tasks WHERE user_id=? AND id=?", (uid, tid)).fetchone()
        if task is None:
            return "missing", 0.0, None, None
        allowed = {today.isoformat()}
        if undo:
            allowed.add((today + timedelta(days=1)).isoformat())
        if task["day"] not in allowed or task["penalized"] or connection.execute(
            "SELECT 1 FROM day_closures WHERE user_id=? AND day=?", (uid, task["day"]),
        ).fetchone():
            return "expired", 0.0, None, task
        user = connection.execute("SELECT rating FROM users WHERE user_id=?", (uid,)).fetchone()
        rating = user["rating"] if user else START_RATING
        if undo:
            if task["done"]:
                connection.execute("UPDATE tasks SET done=0, rating_settled=0 WHERE user_id=? AND id=?", (uid, tid))
            return "undone" if task["done"] else "already_open", 0.0, rating, task
        if task["done"]:
            return "already_done", 0.0, rating, task
        connection.execute("UPDATE tasks SET done=1 WHERE user_id=? AND id=?", (uid, tid))
        return "completed", 0.0, rating, task

    def delete(self, uid: int, tid: int, *, today=None):
        with closing(self._c()) as connection, connection:
            connection.execute("BEGIN IMMEDIATE")
            tomorrow = ((today or date.today()) + timedelta(days=1)).isoformat()
            return connection.execute("DELETE FROM tasks WHERE id=? AND user_id=? AND day=?",
                                      (tid, uid, tomorrow)).rowcount == 1

    def timezone(self, uid):
        with closing(self._c()) as connection:
            row = connection.execute("SELECT zone FROM user_timezones WHERE user_id=?", (uid,)).fetchone()
            return ZoneInfo(row["zone"]) if row else None

    def set_timezone(self, uid, zone):
        with closing(self._c()) as connection, connection:
            connection.execute("INSERT INTO user_timezones VALUES(?,?) ON CONFLICT(user_id) DO UPDATE SET zone=excluded.zone",
                               (uid, zone.key))

    def close_days(self, moment: datetime, default_zone: ZoneInfo):
        """Close elapsed local days in order. Store the report in the same transaction."""
        with closing(self._c()) as connection, connection:
            connection.execute("BEGIN IMMEDIATE")
            rows = connection.execute(
                "SELECT t.*, z.zone FROM tasks t LEFT JOIN user_timezones z ON t.user_id=z.user_id "
                "WHERE t.rating_settled=0 AND NOT EXISTS (SELECT 1 FROM day_closures d "
                "WHERE d.user_id=t.user_id AND d.day=t.day) ORDER BY t.day,t.user_id,t.id"
            )
            groups = {}
            local_days = {}
            for task in rows:
                uid = task["user_id"]
                if uid not in local_days:
                    zone = ZoneInfo(task["zone"]) if task["zone"] else default_zone
                    local_days[uid] = moment.astimezone(zone).date().isoformat()
                if task["day"] < local_days[uid]:
                    groups.setdefault((uid, task["day"]), []).append(task)
            for (uid, day), tasks in groups.items():
                reasons = []
                for task in tasks:
                    reasons.append((task["title"], task["priority"], bool(task["done"]), unsettled_points(task)))
                rating, delta = self._change_rating(connection, uid, sum(item[3] for item in reasons))
                connection.execute("INSERT INTO day_closures(user_id,day,delta,rating,reasons) VALUES(?,?,?,?,?)",
                                   (uid, day, delta, rating, json.dumps(reasons, ensure_ascii=False)))
                connection.execute("UPDATE tasks SET rating_settled=1, penalized=1-done WHERE user_id=? AND day=? "
                                   "AND rating_settled=0", (uid, day))
            return len(groups)

    def pending_day_reports(self):
        with closing(self._c()) as connection:
            return connection.execute("SELECT * FROM day_closures WHERE notified=0 ORDER BY day,user_id").fetchall()

    def latest_day_report(self, uid):
        with closing(self._c()) as connection:
            return connection.execute("SELECT day,delta,rating FROM day_closures WHERE user_id=? "
                                      "ORDER BY day DESC LIMIT 1", (uid,)).fetchone()

    def mark_day_report_sent(self, uid, day):
        with closing(self._c()) as connection, connection:
            connection.execute("UPDATE day_closures SET notified=1 WHERE user_id=? AND day=?", (uid, day))

    def stats(self, uid: int) -> tuple[int, int]:
        with closing(self._c()) as c:
            row = c.execute("SELECT COUNT(*), COALESCE(SUM(done),0) FROM tasks WHERE user_id=?", (uid,)).fetchone()
            return row[0], row[1]
