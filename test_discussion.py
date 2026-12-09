from contextlib import closing
from datetime import date, datetime, timedelta
import json
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, patch
from zoneinfo import ZoneInfo

import bot
from dated_plan import from_action_parts, timing
from db import Storage
from discussion import calendar
from test_bot import run
from test_dated_plan import ACTIONS, REQUEST

TODAY = date(2026, 12, 4)
NOW = datetime(2026, 12, 4, 20, tzinfo=ZoneInfo("Europe/Moscow"))
DAILY_REQUEST = REQUEST.replace("в воскресенье", "в пятницу")


class DiscussionTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = str(Path(directory.name) / "test.db")
        self.storage = Storage(self.path)
        self.storage.init()
        self.storage.set_settings(1, "08:00", 240)
        self.storage.change_rating(1, 0.4)
        with closing(sqlite3.connect(self.path)) as conn, conn:
            conn.execute("INSERT INTO tasks(user_id,title,priority,day) VALUES(1,'WORK IT',3,?)",
                         (TODAY.isoformat(),))
        self.original = dict(self.storage.task(1, 1))
        self.user = SimpleNamespace(id=1)
        self.reply = SimpleNamespace(message_id=7, chat=SimpleNamespace(id=1),
                                     answer=AsyncMock(), edit_text=AsyncMock())
        self.message = SimpleNamespace(
            from_user=self.user, chat=SimpleNamespace(type="private", id=1),
            answer=AsyncMock(return_value=self.reply), bot=SimpleNamespace(send_chat_action=AsyncMock())
        )
        self.state = SimpleNamespace(get_data=AsyncMock(return_value={}), update_data=AsyncMock())
        self.patch_db = patch.object(bot, "db", self.storage)
        self.patch_db.start()
        self.addCleanup(self.patch_db.stop)
        clock = patch.object(bot, "now", return_value=NOW)
        clock.start()
        self.addCleanup(clock.stop)
        mock_intent = AsyncMock(side_effect=self.classify)
        classifier = patch("discussion.intent", mock_intent)
        classifier.start()
        self.addCleanup(classifier.stop)
        run(bot.cmd_discuss(SimpleNamespace(**vars(self.message), text="Обсудить"), self.state))

    @staticmethod
    def classify(ai, text, rows):
        intent = "delete" if "удали" in text else "edit" if "перенеси" in text else "add"
        return {"intent": intent, "ids": [], "scope": "unknown", "title": None,
                "priority": None, "difficulty": None}

    def send(self, text):
        self.message.text = text
        run(bot.free_text(self.message, self.state))
        return self.message.answer.await_args.args[0]

    def click(self, data):
        cb = SimpleNamespace(data=data, from_user=self.user, message=self.reply, answer=AsyncMock())
        run(bot.cb_changes(cb))
        return cb

    def preview(self):
        revision = self.storage.changes(1)[0]
        self.click(f"chg:show:{revision}")
        call = self.reply.answer.await_args
        self.assertIsNotNone(call)
        buttons = [button.callback_data for row in call.kwargs["reply_markup"].inline_keyboard for button in row]
        confirm = next(data for data in buttons if data.startswith("chg:apply:"))
        leave = next(data for data in buttons if data.startswith(("chg:back:", "chg:cancel:")))
        return call.args[0], confirm, leave

    def deletion_buttons(self):
        buttons = self.message.answer.await_args.kwargs["reply_markup"].inline_keyboard[0]
        self.assertEqual([button.text for button in buttons], ["Подтвердить удаление", "Отмена"])
        return buttons[0].callback_data, buttons[1].callback_data

    def reopen(self):
        self.storage = Storage(self.path)
        self.storage.init()
        bot.db = self.storage

    def test_explicit_times_clear_restart_and_schedule(self):
        with patch.object(bot.ai, "dated_actions", AsyncMock(return_value=from_action_parts(DAILY_REQUEST, TODAY, ACTIONS))):
            answer = self.send(DAILY_REQUEST)
            self.assertIn("начало в 16:00", answer)
            self.assertIn("начало в 12:00", answer)
            self.assertNotIn("до 16", answer)
            original_preview = self.preview()[1]
            self.send("давай без времени")
            self.reopen()
            self.send("сегодня пятница")
        self.click(original_preview)
        self.assertEqual(self.storage.stats(1), (1, 0))
        text, confirm, _ = self.preview()
        self.assertIn("05.12.2026", text)
        self.assertIn("04.12.2026", text)
        self.assertNotRegex(text, r"WORK IT|\d:\d|опозд|Qwen|Ollama")
        self.click(confirm)
        self.click(confirm)
        self.reopen()
        run(bot.cmd_schedule(self.message))
        schedule = self.message.answer.await_args.args[0]
        self.assertIn("WORK IT", schedule)
        self.assertIn("04.12.2026", schedule)
        run(bot.cmd_tomorrow(self.message))
        self.assertIn("05.12.2026", self.message.answer.await_args.args[0])
        rows = calendar(self.storage, 1, TODAY)
        self.assertEqual(len(rows), 3)
        self.assertTrue(all(row["start"] is row["deadline"] is row["minutes"] is None for row in rows))
        self.assertEqual(dict(self.storage.task(1, 1)), self.original)
        self.assertEqual(tuple(self.storage.ensure_user(1)), (1, 3.4, "08:00", 240))
        self.assertEqual(timing("в 16:00 до 17:00"), {"start": "16:00", "deadline": "17:00"})

    def test_single_delete_confirms_from_reply_and_checks_the_schedule(self):
        with closing(sqlite3.connect(self.path)) as conn, conn:
            conn.execute("UPDATE tasks SET title='Встреча', day='2026-12-05' WHERE id=1")
        original = dict(self.storage.task(1, 1))
        text = self.send("удали встречу 05.12")
        self.assertIn("05.12.2026", text)
        self.assertIn("Встреча", text)
        old_confirm, _ = self.deletion_buttons()
        self.assertEqual(dict(self.storage.task(1, 1)), original)

        with closing(sqlite3.connect(self.path)) as conn, conn:
            conn.execute("UPDATE tasks SET title='Встреча с командой' WHERE id=1")
        self.assertIn("изменилось", self.click(old_confirm).answer.await_args.args[0])
        self.assertIsNotNone(self.storage.task(1, 1))

        self.send("удали встречу 05.12")
        confirm, _ = self.deletion_buttons()
        self.click(confirm)
        self.assertIsNone(self.storage.task(1, 1))
        self.assertIn("Удалено задач: 1", self.reply.edit_text.await_args.args[0])

    def test_calendar_add_keeps_the_activity_and_numeric_duration(self):
        phrase = "Добавь в пятницу настольные игры в 7 вечера длительность 01:00"
        model = AsyncMock(return_value=json.dumps({"actions": [{"clause": 0, "title": phrase}]}))
        with patch.object(bot.ai, "_complete", model):
            answer = self.send(phrase)
        self.assertIn("0: настольные игры", model.await_args.args[0][-1]["content"])
        self.assertIn("Настольные игры · 19:00–20:00", answer)
        self.assertNotIn("Добавь", answer)
        self.click(self.preview()[1])
        added = self.storage.task(1, 2)
        self.assertEqual((added["title"], added["day"], added["start"], added["minutes"], added["deadline"]),
                         ("Настольные игры", "2026-12-04", "19:00", 60, None))
        self.assertEqual(timing("Игра в 19:15, продолжительность: 00:45"), {"start": "19:15", "minutes": 45})

    def test_changed_schedule_and_preview_version_block_confirmation(self):
        with patch.object(bot.ai, "dated_actions", AsyncMock(return_value=from_action_parts(DAILY_REQUEST, TODAY, ACTIONS))):
            self.send(DAILY_REQUEST)
        _, older, _ = self.preview()
        _, latest, _ = self.preview()
        self.assertIn("изменилось", self.click(older).answer.await_args.args[0])
        with closing(sqlite3.connect(self.path)) as conn, conn:
            conn.execute("UPDATE tasks SET title='Edited elsewhere' WHERE id=1")
        self.assertIn("изменилось", self.click(latest).answer.await_args.args[0])
        self.assertEqual(self.storage.stats(1), (1, 0))
        self.click(self.preview()[1])
        self.assertEqual(self.storage.stats(1), (3, 0))
