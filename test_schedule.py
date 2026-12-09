"""Regression coverage for calendar rules, discussion history, and schedule storage."""
from contextlib import closing
from datetime import date, datetime, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
import sqlite3
import time
import unittest

from ai import AIParser, visible_text
from db import Storage
from planner import Task, build_plan
from schedule import Occurrence, Rule, normalized, occurrences, overlaps, revise_rule, suggestion
from test_bot import FakeClient, run

FIRST = date(2026, 12, 4)
NOW = datetime(2026, 12, 4, 12)
REQUEST = "Хочу тренироваться по часу в зале в 19:00 каждый день, кроме воскресенья"


class CalendarTest(unittest.TestCase):
    def test_exact_and_informal_text_override_model(self):
        for text in (REQUEST, "трени в зале часик в 7 вечра кажды день кроме вс"):
            with self.subTest(text=text):
                rule, question = revise_rule(
                    {"title": "Посетить зал", "start_time": "17:00", "minutes": 45, "frequency": "once",
                     "weekday_times": {"0": "07:00"}},
                    text, FIRST, None,
                )
                self.assertIsNone(question)
                slots = occurrences(rule, FIRST, NOW)
                self.assertEqual(len(slots), 26)
                self.assertTrue(all(slot.start == "19:00" and slot.minutes == 60 and slot.day.weekday() != 6
                                    for slot in slots))
                self.assertEqual(slots[-1].day, FIRST + timedelta(days=29))

    def test_ambiguity_and_follow_up(self):
        with self.subTest("first phrase"):
            raw = {"title": "Зал", "start_time": "07:00", "minutes": 60}
            rule, question = revise_rule(raw, "зал по часу в 7 каждый день", FIRST, None)
            self.assertIsNone(rule)
            self.assertIn("ЧЧ:ММ", question)
        confirmed, question = revise_rule({"title": "Зал"}, "19:00", FIRST, None,
                                          ("зал по часу в 7 каждый день кроме вс",))
        self.assertIsNone(question)
        self.assertEqual((confirmed.start_time, confirmed.minutes, confirmed.frequency,
                          confirmed.exclude_weekdays), ("19:00", 60, "daily", [6]))
        rule, _ = revise_rule({"title": "Зал"}, REQUEST, FIRST, None)
        longer, _ = revise_rule({}, "занятие длится час 20", FIRST, rule)
        self.assertEqual(longer.minutes, 80)
        revised, _ = revise_rule({}, "по средам лучше в 20", FIRST, rule)
        self.assertEqual(revised.weekday_times, {"2": "20:00"})
        self.assertEqual(revised.start_time, "19:00")
        self.assertEqual(revised.exclude_weekdays, [6])
        self.assertEqual(rule.weekday_times, {})

    def test_start_exceptions_intervals_and_elapsed_slot(self):
        rule = Rule("Зал", FIRST.isoformat(), "19:00", 60, "daily", interval=2,
                    exclude_weekdays=[6], exclude_dates=["2026-12-08"])
        slots = occurrences(rule, FIRST, NOW.replace(hour=20))
        self.assertEqual(slots[0].day.isoformat(), "2026-12-10")
        self.assertTrue(all((slot.day - FIRST).days % 2 == 0 for slot in slots))
        alternate, _ = revise_rule({}, "в пятницу пропусти", FIRST, rule)
        self.assertIn(FIRST.isoformat(), alternate.exclude_dates)

    def test_overnight_overlap_and_suggestion(self):
        slot = Occurrence(FIRST + timedelta(days=1), "00:00", 45)
        rows = [{"day": FIRST.isoformat(), "start": "23:30", "minutes": 60}]
        self.assertEqual(overlaps(slot, rows), rows)
        self.assertEqual(suggestion(slot, rows), "00:30")

    def test_model_extraction_and_display_sanitization(self):
        ai = AIParser(client=FakeClient('{"title":"Зал","difficulty":2,"priority":3}'))
        rule, _ = run(ai.month_rule([{"role": "user", "content": REQUEST}], FIRST))
        self.assertEqual((rule.difficulty, rule.priority), (2, 2))
        self.assertEqual(visible_text("<think>скрыто</think>Ollama и qwen3:4b"), "модель и модель")
        self.assertIn("каждый", normalized("кажды день"))


class CalendarStorageTest(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = str(Path(self.temp.name) / "bot.db")
        self.db = Storage(self.path)
        self.db.init()
        self.rule = Rule("Зал", FIRST.isoformat(), "19:00", 60, "daily", difficulty=3, priority=1)

    def test_migration_preserves_existing_data(self):
        path = str(Path(self.temp.name) / "old.db")
        with closing(sqlite3.connect(path)) as old, old:
            old.executescript(
                "CREATE TABLE users(user_id INTEGER PRIMARY KEY,rating REAL,day_start TEXT,day_minutes INTEGER);"
                "INSERT INTO users VALUES(12,4.1,'08:00',240);"
                "CREATE TABLE tasks(id INTEGER PRIMARY KEY,user_id INTEGER,title TEXT,priority INTEGER,minutes INTEGER,"
                " deadline TEXT,day TEXT,start TEXT,done INTEGER, awarded REAL, penalized INTEGER);"
                "INSERT INTO tasks VALUES(4,12,'Старая задача',2,45,NULL,'2026-12-04','09:00',1,0.1,0);"
            )
        reopened = Storage(path)
        reopened.init()
        reopened.init()
        self.assertEqual(dict(reopened.ensure_user(12)), {
            "user_id": 12, "rating": 4.1, "day_start": "08:00", "day_minutes": 240,
        })
        task = reopened.task(12, 4)
        self.assertEqual((task["done"], task["fixed"], task["difficulty"]), (1, 0, None))

    def test_conflict_blocks_whole_save_and_retry_deduplicates(self):
        original = build_plan([Task("Встреча", minutes=30)], "19:15", 120)
        self.db.save_plan(1, FIRST, original)
        slots = [Occurrence(FIRST, "19:00", 60), Occurrence(FIRST + timedelta(days=1), "19:00", 60)]
        self.assertEqual(self.db.save_month(1, "draft1", self.rule, slots), ("conflict", 0))
        self.assertEqual(self.db.stats(1), (1, 0))
        self.assertEqual(self.db.save_month(1, "draft1", self.rule, slots[1:]), ("saved", 1))
        self.assertEqual(self.db.save_month(1, "draft1", self.rule, slots), ("saved", 0))
        self.assertEqual(self.db.save_month(1, "draft2", self.rule, slots[1:]), ("saved", 0))
        task = self.db.tasks(1, slots[1].day.isoformat())[0]
        self.assertEqual((task["start"], task["difficulty"], task["priority"]), ("19:00", 3, 1))

    def test_conflict_view_proposes_an_alternative_and_skip(self):
        from dataclasses import asdict
        from unittest.mock import patch
        import bot

        plan = build_plan([Task("Встреча", minutes=30)], "19:15", 120)
        self.db.save_plan(1, FIRST, plan)
        draft = {"id": "1234567890abcdef", "first": FIRST.isoformat(), "rule": asdict(self.rule)}
        with patch.object(bot, "db", self.db), patch.object(bot, "now", return_value=NOW):
            text, keyboard = bot.month_view(1, draft, 0)
        self.assertIn("⚠️ Встреча", text)
        self.assertIn("Свободно с", text)
        self.assertIn("Добавить только свободные занятия", [b.text for row in keyboard.inline_keyboard for b in row])

    def test_daily_save_preserves_fixed_slot_and_difficulty(self):
        self.db.save_month(1, "draft", self.rule, [Occurrence(FIRST, "19:00", 60)])
        for day in (FIRST, FIRST + timedelta(days=1)):
            plan = build_plan([Task("Звонок", minutes=50, difficulty=1)], "18:30", 180,
                              occupied=self.db.occupied(1, day))
            self.db.save_plan(1, day, plan)
        today = self.db.tasks(1, FIRST.isoformat())
        self.assertEqual([(t["start"], t["difficulty"]) for t in today], [("19:00", 3), ("20:00", 1)])
        self.assertEqual(self.db.tasks(1, (FIRST + timedelta(days=1)).isoformat())[0]["start"], "18:30")

    def test_discussion_reopen_new_topic_isolation_and_retention(self):
        self.db.set_discussion(1, True)
        self.db.set_month_context(1, self.rule)
        reopened = Storage(self.path)
        self.assertIn("19:00", reopened.discussion_status(1)["rule_json"])
        self.assertIsNone(reopened.discussion_status(2))
        reopened.set_discussion(1, True, new=True)
        self.assertIsNone(reopened.discussion_status(1)["rule_json"])
        with closing(sqlite3.connect(self.path)) as connection, connection:
            connection.execute(
                "INSERT INTO discussion_messages(user_id,topic,added_at,role,content) VALUES(1,1,?,'user','old')",
                (int(time.time()) - 31 * 86400,),
            )
        reopened.prune_discussions()
        with closing(sqlite3.connect(self.path)) as connection, connection:
            self.assertEqual(connection.execute("SELECT COUNT(*) FROM discussion_messages").fetchone()[0], 0)


class OrdinaryMessageTest(unittest.TestCase):
    def test_plain_message_uses_daily_draft_for_both_dates(self):
        from types import SimpleNamespace
        from unittest.mock import AsyncMock, patch

        import bot
        from ai import ParseResult

        with TemporaryDirectory() as directory:
            database = Storage(str(Path(directory) / "bot.db"))
            database.init()
            note = SimpleNamespace(message_id=52, edit_text=AsyncMock(), answer=AsyncMock())
            message = SimpleNamespace(
                text="Сегодня конспект, завтра звонок",
                from_user=SimpleNamespace(id=1),
                chat=SimpleNamespace(type="private", id=1),
                answer=AsyncMock(return_value=note),
                bot=SimpleNamespace(send_chat_action=AsyncMock()),
            )
            state = SimpleNamespace(get_data=AsyncMock(return_value={}), update_data=AsyncMock())
            parse = AsyncMock(return_value=ParseResult(
                [Task("Конспект", difficulty=1), Task("Звонок", day=1, difficulty=2)], "ai",
            ))
            with patch.object(bot, "db", database), patch.object(bot.ai, "provider", "ollama"), patch.object(bot.ai, "parse", parse), patch.object(bot, "now", return_value=NOW):
                run(bot.free_text(message, state))
            parse.assert_awaited_once()
            view = note.edit_text.await_args.args[0]
            self.assertIn("Сегодня", view)
            self.assertIn("Завтра", view)
            self.assertNotRegex(view, r"(?i)qwen|ollama")
            self.assertEqual(database.stats(1), (0, 0))
