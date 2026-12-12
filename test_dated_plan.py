"""Regression for calendar dates and the preview-to-SQLite discussion flow."""
from contextlib import closing
from datetime import date, datetime, timedelta
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, patch
from zoneinfo import ZoneInfo

from dated_plan import DatedTask, from_action_parts, revise_dated, timing
from db import Storage
from test_bot import run

FRIDAY = date(2026, 12, 4)
NOW = datetime(2026, 12, 4, 12, tzinfo=ZoneInfo("Europe/Moscow"))
REQUEST = ("Хочу в субботу заправить машину, а в воскресенье купить продукты. "
           "Заправка в 16:00, а закупка в 12:00")
ACTIONS = [{"clause": 0, "title": "Заправить машину"}, {"clause": 1, "title": "Купить продукты"}]


class DatedPlanningTest(unittest.TestCase):
    def test_explicit_clock_and_unknown_duration(self):
        self.assertEqual(timing("Заправить в 16:00"), {"start": "16:00"})
        self.assertEqual(timing("Заправить до 16:00"), {"deadline": "16:00"})
        self.assertEqual(timing("Занятие в 15:40 длится час 20"), {"start": "15:40", "minutes": 80})
        self.assertEqual(timing("Занятие на час 20 декабря"), {"minutes": 60})
        self.assertEqual(timing("В 16:00 на 20 минут, до 18:00"), {
            "start": "16:00", "minutes": 20, "deadline": "18:00",
        })
        for text in (REQUEST, REQUEST.replace(", а закупка", " а закупка")):
            tasks = from_action_parts(text, FRIDAY, ACTIONS)
            self.assertEqual([(t.date, t.start, t.deadline, t.minutes) for t in tasks], [
                ("2026-12-05", "16:00", None, None), ("2026-12-06", "12:00", None, None),
            ])

    def test_clear_time_keeps_date_and_duration(self):
        task = DatedTask("Заправить машину", "2026-12-05", "16:00", "18:00", 20)
        tasks = revise_dated([task], "Давай без времени", FRIDAY)
        self.assertEqual(tasks, [DatedTask(task.title, task.date, minutes=20)])
        self.assertEqual(revise_dated(tasks, "Сегодня пятница", FRIDAY), tasks)
        self.assertEqual(revise_dated(tasks, "Так ведь сегодня пятница", FRIDAY), tasks)

    def test_nullable_migration_preserves_fields_and_sequence(self):
        with TemporaryDirectory() as directory:
            path = str(Path(directory) / "old.db")
            with closing(sqlite3.connect(path)) as connection, connection:
                connection.executescript(
                    "CREATE TABLE tasks(id INTEGER PRIMARY KEY AUTOINCREMENT,user_id INTEGER NOT NULL,title TEXT NOT NULL,"
                    "priority INTEGER NOT NULL,minutes INTEGER NOT NULL,deadline TEXT,day TEXT NOT NULL,start TEXT,"
                    "done INTEGER NOT NULL DEFAULT 0,awarded REAL NOT NULL DEFAULT 0,penalized INTEGER NOT NULL DEFAULT 0,"
                    "difficulty INTEGER,fixed INTEGER NOT NULL DEFAULT 0);"
                    "INSERT INTO tasks VALUES(5,1,'WORK IT',3,45,'16:00','2026-12-04','14:00',1,0.2,0,3,1);"
                    "UPDATE sqlite_sequence SET seq=70 WHERE name='tasks';"
                )
                before = connection.execute("SELECT * FROM tasks").fetchone()
            database = Storage(path)
            database.init()
            database.init()
            self.assertEqual(tuple(database.task(1, 5)), (*before, None, 1))
            database.set_discussion(1, True)
            revision = database.set_dated_plan(1, [DatedTask("Покупки", "2026-12-06")])
            self.assertEqual(database.save_dated_plan(1, revision, today=FRIDAY + timedelta(days=1)), ("added", 1))
            self.assertEqual(database.tasks(1, "2026-12-06")[0]["id"], 71)

    def test_exact_dialog_preview_restart_and_repeated_confirmation(self):
        import bot

        daily_request = REQUEST.replace("в воскресенье", "в пятницу")

        with TemporaryDirectory() as directory:
            path = str(Path(directory) / "bot.db")
            database = Storage(path)
            database.init()
            user = SimpleNamespace(id=1)
            database.ensure_user(1)
            database.set_settings(1, day_start="08:00", day_minutes=240)
            with closing(sqlite3.connect(path)) as connection, connection:
                connection.execute(
                    "INSERT INTO tasks(user_id,title,priority,minutes,day,start) VALUES(1,'WORK IT',3,30,'2026-12-04',NULL)"
                )
            before = tuple(database.tasks(1, "2026-12-04")[0])

            state = SimpleNamespace(get_data=AsyncMock(return_value={}))
            reply = SimpleNamespace(message_id=7, chat=SimpleNamespace(id=1))
            message = SimpleNamespace(
                text=daily_request, from_user=user, chat=SimpleNamespace(type="private", id=1),
                answer=AsyncMock(return_value=reply), bot=SimpleNamespace(send_chat_action=AsyncMock())
            )
            extract = AsyncMock(return_value=from_action_parts(daily_request, FRIDAY, ACTIONS))
            with patch.object(bot, "db", database), patch.object(bot.ai, "provider", "ollama"), patch.object(bot.ai, "dated_actions", extract), patch.object(bot, "now", return_value=NOW):
                run(bot.free_text(message, state))
                initial = database.dated_plan(1)
                shown = message.answer.await_args.args[0]
                self.assertIn("05.12.2026", shown)
                self.assertIn("04.12.2026", shown)
                self.assertIn("начало в 16:00", shown)
                self.assertIn("начало в 12:00", shown)
                message.text = "Давай без времени"
                run(bot.free_text(message, state))
                self.assertNotEqual(initial[0], database.dated_plan(1)[0])
            reopened = Storage(path)
            reopened.init()
            reply.answer = AsyncMock()
            reply.edit_text = AsyncMock()
            cb = SimpleNamespace(from_user=user, message=reply, answer=AsyncMock())
            with patch.object(bot, "db", reopened), patch.object(bot.ai, "provider", "ollama"), patch.object(bot.ai, "dated_actions", extract), patch.object(bot, "now", return_value=NOW):
                message.text = "Сегодня пятница"
                run(bot.free_text(message, state))
                self.assertEqual(reopened.stats(1), (1, 0))
                revision, tasks, _ = reopened.dated_plan(1)
                self.assertEqual(len(tasks), 2)
                self.assertTrue(all(t.start is None and t.deadline is None and t.minutes is None for t in tasks))
                keyboard = message.answer.await_args.kwargs["reply_markup"].inline_keyboard
                self.assertEqual([[button.text for button in row] for row in keyboard],
                                 [["Да, добавить"], ["К плану дня"]])
                cb.data = f"dated:save:{initial[0]}"
                run(bot.cb_dated_plan(cb))
                self.assertEqual(reopened.stats(1), (1, 0))
                cb.data = f"dated:show:{revision}"
                run(bot.cb_dated_plan(cb))
                text = reply.answer.await_args.args[0]
                self.assertIn("Суббота, 05.12.2026", text)
                self.assertIn("Пятница, 04.12.2026", text)
                self.assertNotRegex(text, r"WORK IT|[0-9]:[0-9]|опозд|Qwen|Ollama")
                self.assertEqual(reply.answer.await_args.kwargs["reply_markup"].inline_keyboard[0][0].text,
                                 "Да, добавить")
                self.assertEqual(reopened.stats(1), (1, 0))
                cb.data = f"dated:save:{revision}"
                run(bot.cb_dated_plan(cb))
                run(bot.cb_dated_plan(cb))
                self.assertEqual(reopened.stats(1), (3, 0))
                self.assertEqual(tuple(reopened.task(1, before[0])), before)
                self.assertEqual([(r["day"], r["start"], r["deadline"], r["minutes"]) for r in (
                    reopened.tasks(1, "2026-12-05")[0], next(r for r in reopened.tasks(1, "2026-12-04") if r["id"] != before[0])
                )], [("2026-12-05", None, None, None), ("2026-12-04", None, None, None)])
            extract.assert_awaited_once()
