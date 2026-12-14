"""Telegram handlers and the DeepSeek protocol with a separate SQLite database."""

import asyncio
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from datetime import datetime, timedelta
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, MagicMock, patch
from zoneinfo import ZoneInfo

import bot
from ai import AIParser
from db import Storage
from test_bot import run


NOW = datetime(2026, 12, 8, 10, tzinfo=ZoneInfo("Europe/Moscow"))
TODAY = NOW.date()
UID = 1
OTHER = 2


class DemonstrationTests(unittest.TestCase):
    def setUp(self):
        directory = self.enterContext(TemporaryDirectory())
        self.path = str(Path(directory) / "demonstration.sqlite")
        self.db = Storage(self.path)
        self.db.init()
        self.enterContext(patch.object(bot, "db", self.db))
        self.enterContext(patch.object(bot, "now", return_value=NOW))
        self.enterContext(patch.dict(os.environ, {"LLM_PROVIDER": "deepseek", "DEEPSEEK_API_KEY": "test-key"}))
        self.enterContext(patch.object(bot, "ai", AIParser()))
        self.report = self.enterContext(patch.object(bot.ai, "calendar_report", AsyncMock(return_value=None)))
        transport = self.enterContext(patch("ai.ClientSession"))
        self.session = transport.return_value.__aenter__.return_value
        self.session.post = MagicMock()
        response = self.session.post.return_value.__aenter__.return_value
        response.raise_for_status = MagicMock()
        self.response = response.json = AsyncMock()
        self.user = SimpleNamespace(id=UID)
        self.reply = SimpleNamespace(message_id=7, chat=SimpleNamespace(id=UID),
                                     answer=AsyncMock(), edit_text=AsyncMock())
        self.message = SimpleNamespace(
            from_user=self.user, chat=SimpleNamespace(type="private", id=UID),
            answer=AsyncMock(return_value=self.reply), bot=SimpleNamespace(send_chat_action=AsyncMock()),
        )
        self.state = SimpleNamespace(get_data=AsyncMock(return_value={}), update_data=AsyncMock())

    def seed(self, title, day, priority, uid=UID, start="14:00"):
        with closing(sqlite3.connect(self.path)) as conn, conn:
            return conn.execute(
                "INSERT INTO tasks(user_id,title,priority,day,start,minutes) VALUES(?,?,?,?,?,60)",
                (uid, title, priority, day.isoformat(), start),
            ).lastrowid

    def ask(self, phrase, *responses):
        self.response.side_effect = [
            {"choices": [{"finish_reason": "stop", "message": {"content": json.dumps(response)}}]}
            for response in responses
        ]
        before = self.response.await_count
        self.message.text = phrase
        run(bot.free_text(self.message, self.state))
        self.assertEqual(self.response.await_count - before, len(responses))
        return self.message.answer.await_args.args[0]

    @staticmethod
    def intent(operation, *ids, priority=None):
        return {"intent": operation, "ids": ids, "scope": "one", "title": None,
                "priority": priority, "difficulty": None}

    def click(self, data, user_id=UID, handler=bot.cb_changes):
        callback = SimpleNamespace(data=data, from_user=SimpleNamespace(id=user_id),
                                   message=self.reply, answer=AsyncMock())
        run(handler(callback))
        return callback

    def confirmation(self):
        keyboard = self.message.answer.await_args.kwargs["reply_markup"].inline_keyboard
        return next(button.callback_data for row in keyboard for button in row
                    if button.callback_data.startswith("chg:apply:"))

    def reopen(self):
        self.db = Storage(self.path)
        self.db.init()
        bot.db = self.db

    def menu_click(self, button, handler=bot.cb_menu_step):
        callback = SimpleNamespace(data=button, from_user=self.user, message=self.reply, answer=AsyncMock())
        run(handler(callback, self.state))
        return callback

    def test_help_describes_current_controls_and_daily_rating(self):
        run(bot.cmd_help(self.message))
        guide = self.message.answer.await_args.args[0]
        for label in ("Сегодня", "Завтра", "Без времени", "Снять отметку", "Да, удалить", "/rating", "00:00"):
            self.assertIn(label, guide)
        self.assertNotRegex(guide, r"месяц|недел")
        for off in (0, 1):
            _, markup = bot.plan_view(UID, off)
            self.assertIn(markup.inline_keyboard[0][0].text, guide)

    def track_menu_state(self):
        data = {}
        self.state.get_data.side_effect = lambda: data.copy()
        self.state.update_data.side_effect = data.update
        return data

    def open_add(self, off):
        day = (TODAY + timedelta(days=off)).isoformat()
        self.menu_click(f"menu:add:{off}:{day}", bot.cb_menu_open)
        self.assertIn("Как называется дело?", self.reply.answer.await_args.args[0])

    def test_daily_buttons_and_guided_add_work_without_model(self):
        state = self.track_menu_state()
        self.seed("Дело только сегодня", TODAY, 2)
        self.seed("Дело только завтра", TODAY + timedelta(days=1), 2)
        with patch.object(bot.ai, "_complete", AsyncMock(side_effect=TimeoutError)) as model:
            for cmd, title, other in ((bot.cmd_today, "Дело только сегодня", "Дело только завтра"),
                                      (bot.cmd_tomorrow, "Дело только завтра", "Дело только сегодня")):
                run(cmd(self.message, self.state))
                body = self.message.answer.await_args.args[0]
                self.assertIn("1. " + title, body)
                self.assertNotIn(other, body)
            self.assertIn("Дело только сегодня", self.ask("Привет, какой сегодня план?"))
            for off, title in ((0, "Убери тренировку сегодня"), (1, "Чтение")):
                self.open_add(off)
                self.assertIn("Во сколько начать?", self.ask(title))
                token = state["menu"]["token"]
                if off == 0:
                    self.assertIn("Сколько длится дело?", self.ask("20:00"))
                    self.menu_click(f"menu:skip:{token}")
                    token = state["menu"]["token"]
                else:
                    self.menu_click(f"menu:none:{token}")
                self.menu_click(f"menu:p3:{token}")
                self.assertEqual(self.db.stats(UID), (2 + off, 0))
                self.menu_click(f"menu:yes:{token}")
                self.menu_click(f"menu:yes:{token}")
                task = next(row for row in self.db.tasks(UID, (TODAY + timedelta(days=off)).isoformat())
                            if row["title"] == title)
                self.assertEqual((task["start"], task["minutes"], task["priority"]),
                                 ("20:00" if off == 0 else None, None, 3))
            self.assertIn("удалить нельзя", self.ask("Убери тренировку сегодня"))
            model.assert_not_awaited()

    def test_flexible_menu_and_priority_windows(self):
        state = self.track_menu_state()
        self.db.set_settings(UID, day_start="09:00", day_minutes=120)
        tomorrow = TODAY + timedelta(days=1)
        self.seed("Пара", tomorrow, 2, start="10:00")
        self.seed("Прогулка", tomorrow, 1, start=None)
        self.open_add(1)
        self.ask("Доклад")
        self.menu_click(f"menu:auto60:{state['menu']['token']}")
        self.menu_click(f"menu:p3:{state['menu']['token']}")
        self.menu_click(f"menu:yes:{state['menu']['token']}")
        body, _ = bot.plan_view(UID, 1)
        self.assertIn("Доклад · предлагаю 09:00–10:00", body)
        self.assertIn("Прогулка · нет свободного окна", body)
        self.assertEqual(self.db.stats(UID), (3, 0))
        self.assertEqual(sum(r["start"] is None for r in self.db.tasks(UID, tomorrow.isoformat())), 2)

    def test_flexible_today_rounds_and_respects_user(self):
        state = self.track_menu_state()
        self.seed("Чужая", TODAY, 3, OTHER, "10:00")
        self.open_add(0)
        self.ask("Чтение")
        self.ask("на 45 минут")
        self.menu_click(f"menu:p2:{state['menu']['token']}")
        self.menu_click(f"menu:yes:{state['menu']['token']}")
        with patch.object(bot, "now", return_value=NOW.replace(minute=2)):
            body, _ = bot.plan_view(UID, 0)
        self.assertIn("10:05–10:50", body)
        self.assertNotIn("Чужая", body)

    def test_fragmented_windows_allow_shorter_tasks(self):
        from planner import Task, build_plan
        result = build_plan([Task("Длинная", 3, 90), Task("Короткая", 1, 45)],
                            "09:00", 180, occupied=((600, 660),))
        self.assertEqual([s.task.title for s in result.slots], ["Короткая"])
        self.assertEqual([t.title for t in result.postponed], ["Длинная"])

    def test_menu_followup_and_no_invalidate_old_confirmations(self):
        state = self.track_menu_state()
        self.open_add(1)
        self.ask("Тренировка")
        self.ask("14:00")
        self.ask("час")
        old = state["menu"]["token"]
        choices = self.message.answer.await_args.kwargs["reply_markup"].inline_keyboard[0]
        self.assertEqual([button.text for button in choices], ["Очень важно", "Нужно", "Можно"])
        self.menu_click(f"menu:p2:{old}")
        preview = self.reply.answer.await_args.args[0]
        self.assertIn("14:00", preview)
        self.assertIn("Важность: Нужно", preview)
        self.assertNotIn("Сложность", preview)
        revised = self.ask("А давай на три")
        self.assertIn("15:00", revised)
        self.assertIn("Важность: Нужно", revised)
        new = state["menu"]["token"]
        self.menu_click(f"menu:yes:{old}")
        self.assertEqual(self.db.stats(UID), (0, 0))
        self.menu_click(f"menu:no:{new}")
        self.menu_click(f"menu:yes:{new}")
        self.assertEqual(self.db.stats(UID), (0, 0))
        self.open_add(1)
        self.ask("Тренировка")
        self.ask("14:00")
        self.menu_click(f"menu:dur60:{state['menu']['token']}")
        self.menu_click(f"menu:p2:{state['menu']['token']}")
        self.assertIn("15:00", self.ask("давай на три"))
        self.assertIn("14:00", self.ask("хотя поменяй время на 2 часа дня ,"))
        self.assertIn("15:00", self.ask("А давай на три"))
        self.menu_click(f"menu:yes:{state['menu']['token']}")
        row, = self.db.tasks(UID, "2026-12-09")
        self.assertEqual((row["start"], row["minutes"], row["priority"], row["difficulty"]),
                         ("15:00", 60, 2, None))

    def test_menu_model_understands_range_and_only_suggests_priority(self):
        state = self.track_menu_state()
        self.open_add(1)
        self.ask("Тренировка")
        self.assertIn("Насколько", self.ask("с восьми до девяти вечера", {"start": "20:00", "minutes": 60}))
        self.assertIn("Нужно", self.ask("Не знаю, как оценить", {"priority": 2, "reason": "Есть запас времени."}))
        self.assertEqual(state["menu"]["step"], "priority")
        self.assertEqual(self.db.stats(UID), (0, 0))
        token = state["menu"]["token"]
        self.menu_click(f"menu:p1:{token}")
        self.menu_click(f"menu:yes:{token}")
        row, = self.db.tasks(UID, "2026-12-09")
        self.assertEqual((row["start"], row["minutes"], row["priority"]), ("20:00", 60, 1))

    def test_fixed_start_prompts_for_duration_before_priority(self):
        state = self.track_menu_state()
        existing = self.seed("тренировка", TODAY + timedelta(days=1), 2, start="19:00")
        self.open_add(1)
        self.ask("Тренировка")
        self.assertIn("Сколько длится дело?", self.ask("17:00"))
        token = state["menu"]["token"]
        self.menu_click(f"menu:auto30:{token}")
        self.ask("не знаю")
        self.assertEqual(state["menu"]["step"], "duration")
        answer = self.ask("67 минут")
        self.assertIn("17:00 · 67 мин", answer)
        self.assertIn("Насколько важное дело?", answer)
        self.menu_click(f"menu:no:{token}")
        self.assertEqual(state["menu"]["step"], "priority")
        token = state["menu"]["token"]
        self.menu_click(f"menu:p2:{token}")
        self.assertIn("17:00 · 1 ч 7 мин", self.reply.answer.await_args.args[0])
        self.assertEqual(self.db.stats(UID), (1, 0))
        self.menu_click(f"menu:yes:{token}")
        self.menu_click(f"menu:yes:{token}")
        row, original = self.db.tasks(UID, "2026-12-09")
        self.assertEqual((original["id"], original["start"]), (existing, "19:00"))
        self.assertEqual((row["title"], row["start"], row["minutes"]), ("Тренировка", "17:00", 67))

    def test_generated_menu_buttons_match_aiogram_filters(self):
        body, markup = bot.plan_view(UID, 1)
        self.assertIn("Дел нет", body)
        registered = next(handler for handler in bot.router.callback_query.handlers
                          if handler.callback is bot.cb_menu_open)
        for row in markup.inline_keyboard:
            data = row[0].callback_data
            event = SimpleNamespace(data=data, message=SimpleNamespace(chat=self.message.chat))
            self.assertTrue(run(registered.check(event))[0], data)

    def test_menu_numbered_removal_today_completion_and_midnight(self):
        state = self.track_menu_state()
        tomorrow = TODAY + timedelta(days=1)
        completed = self.seed("Сегодня", TODAY, 3)
        first = self.seed("Первая", tomorrow, 2)
        second = self.seed("Вторая", tomorrow, 2)
        self.menu_click(f"menu:select:0:{TODAY}", bot.cb_menu_open)
        self.menu_click(f"menu:pick:{state['menu']['token']}:{completed}")
        self.assertTrue(self.db.task(UID, completed)["done"])
        self.assertEqual(self.db.ensure_user(UID)["rating"], 3.0)

        def choose(task):
            self.menu_click(f"menu:select:1:{tomorrow}", bot.cb_menu_open)
            self.menu_click(f"menu:pick:{state['menu']['token']}:{task}")
            card = self.reply.edit_text.await_args
            return card.args[0], [b.callback_data for b in card.kwargs["reply_markup"].inline_keyboard[0]]

        body, (yes, no) = choose(first)
        self.assertIn("Удалить дело №1 «Первая»", body)
        self.click(no)
        self.click(yes)
        self.assertIsNotNone(self.db.task(UID, first))
        _, (yes, _) = choose(first)
        self.click(yes)
        self.click(yes)
        self.assertIsNone(self.db.task(UID, first))
        self.assertIn("1. Вторая", self.reply.edit_text.await_args.args[0])
        midnight = NOW.replace(hour=0) + timedelta(days=1)
        with patch.object(bot, "now", return_value=midnight - timedelta(seconds=1)):
            _, (yes, _) = choose(second)
        with patch.object(bot, "now", return_value=midnight):
            self.assertIn("удалить нельзя", self.click(yes).answer.await_args.args[0])
        self.assertIsNotNone(self.db.task(UID, second))

    def test_menu_add_requires_new_confirmation_if_tomorrow_becomes_today(self):
        state = self.track_menu_state()
        self.open_add(1)
        self.ask("Учёба")
        self.ask("20:00")
        old = state["menu"]["token"]
        self.menu_click(f"menu:skip:{old}")
        old = state["menu"]["token"]
        self.menu_click(f"menu:p2:{old}")
        with patch.object(bot, "now", return_value=NOW.replace(hour=0) + timedelta(days=1)):
            self.menu_click(f"menu:yes:{old}")
            self.assertIn("09.12.2026", self.reply.edit_text.await_args.args[0])
            self.assertEqual(self.db.stats(UID), (0, 0))
            self.menu_click(f"menu:yes:{old}")
            self.assertEqual(self.db.stats(UID), (0, 0))
            self.menu_click(f"menu:yes:{state['menu']['token']}")
        self.assertEqual(self.db.tasks(UID, "2026-12-09")[0]["title"], "Учёба")

    def test_plan_actions_depend_on_day_and_available_tasks_without_model(self):
        def buttons(markup):
            return {button.text for row in markup.inline_keyboard for button in row}

        for off in (0, 1):
            _, keyboard = bot.plan_view(UID, off)
            self.assertEqual(buttons(keyboard), {"Добавить дело", "Назад"})
        task = self.seed("Важная тренировка", TODAY, 3)
        self.seed("Встреча", TODAY + timedelta(days=1), 2)
        _, keyboard = bot.plan_view(UID, 0)
        self.assertIn("Отметить выполненным", buttons(keyboard))
        _, keyboard = bot.plan_view(UID, 1)
        self.assertIn("Убрать дело", buttons(keyboard))

        with patch.object(bot.ai, "_complete", AsyncMock(side_effect=TimeoutError)) as model:
            self.click(f"t:c:{task}", handler=bot.cb_toggle)
            body = self.ask("Что сегодня?")
            self.assertIn("✅ выполнено", body)
            self.assertIn("за выполненные +0.50", body)
            keyboard = self.message.answer.await_args.kwargs["reply_markup"]
            self.assertEqual(buttons(keyboard), {"Добавить дело", "Назад", "Снять отметку"})
            self.assertNotIn("Встреча", body)
            body, keyboard = bot.calendar_view(UID)
            self.assertIn("✅ выполнено", body)
            self.assertEqual(buttons(keyboard), {"Добавить дело", "Назад", "Снять отметку"})
            self.assertIn("Рейтинг: 3.00", self.ask("Покажи мой рейтинг"))
            model.assert_not_awaited()

    def test_menu_can_undo_today_and_cannot_undo_after_closing(self):
        state = self.track_menu_state()
        task = self.seed("Тренировка", TODAY, 3)
        other = self.seed("Чтение", TODAY, 2)
        undo = f"menu:undo:0:{TODAY}"
        self.db.complete_task(UID, task, TODAY)
        self.menu_click(undo, bot.cb_menu_open)
        self.assertIn("Тренировка", self.reply.edit_text.await_args.args[0])
        self.assertNotIn("Чтение", self.reply.edit_text.await_args.args[0])
        token = state["menu"]["token"]
        self.menu_click(f"menu:pick:{token}:{other}")
        self.assertTrue(self.db.task(UID, task)["done"])
        selected = f"menu:pick:{token}:{task}"
        self.menu_click(selected)
        self.menu_click(selected)
        self.assertFalse(self.db.task(UID, task)["done"])
        self.assertIn("⬜ не выполнено", self.reply.edit_text.await_args.args[0])
        self.assertEqual(self.db.ensure_user(UID)["rating"], 3.0)

        self.db.complete_task(UID, other, TODAY)
        self.menu_click(undo, bot.cb_menu_open)
        late_button = f"menu:pick:{state['menu']['token']}:{other}"
        midnight = NOW.replace(hour=0) + timedelta(days=1)
        self.assertEqual(self.db.close_days(midnight, NOW.tzinfo), 1)
        with patch.object(bot, "now", return_value=midnight):
            notice = self.menu_click(late_button).answer.await_args.args[0]
        self.assertIn("устарел", notice)
        self.assertEqual(self.db.complete_task(UID, other, midnight.date(), undo=True)[0], "expired")
        self.assertTrue(self.db.task(UID, other)["done"])
        self.assertEqual(self.db.ensure_user(UID)["rating"], 2.25)
        self.assertEqual(self.db.close_days(midnight, NOW.tzinfo), 0)

    def test_rating_preview_tracks_both_directions_and_settles_once(self):
        done = self.seed("Обычная выполнена", TODAY, 2)
        self.seed("Важная пропущена", TODAY, 3)
        before = self.ask("Рейтинг")
        self.assertIn("Рейтинг: 3.00", before)
        self.assertIn("возможное списание -1.25", before)
        self.click(f"t:{done}", handler=bot.cb_toggle)
        preview = self.ask("Рейтинг")
        self.assertIn("Рейтинг: 3.00", preview)
        self.assertIn("за выполненные +0.25", preview)
        self.assertIn("возможное списание -1.00", preview)
        midnight = NOW.replace(hour=0) + timedelta(days=1)
        self.assertEqual(self.db.close_days(midnight, NOW.tzinfo), 1)
        self.reopen()
        self.assertEqual(self.db.close_days(midnight, NOW.tzinfo), 0)
        with patch.object(bot, "now", return_value=midnight):
            after = self.ask("Рейтинг")
        self.assertIn("Рейтинг: 2.25", after)
        self.assertIn("Последний итог 08.12.2026 · -0.75", after)

    def test_comma_task_is_sent_as_add_even_with_pending_task_lookup(self):
        self.db.set_clarification(UID, UID, "Удали встречу", "task", int(NOW.timestamp()))
        title = "Подготовка к контрольной работе"
        answer = self.ask("подготовка к контрольной работе , сегодня, 22:00",
                          self.intent("add"), {"actions": [{"clause": 0, "title": title}]})
        self.assertIn(title, answer)
        self.assertIn("22:00", answer)
        request = self.session.post.call_args_list[0].kwargs["json"]["messages"][-1]["content"]
        self.assertEqual(json.loads(request)["request"], "подготовка к контрольной работе , сегодня, 22:00")
        self.assertEqual(self.db.stats(UID), (0, 0))
        self.click(self.confirmation())
        task, = self.db.tasks(UID, TODAY.isoformat())
        self.assertEqual((task["title"], task["start"], task["deadline"]), (title, "22:00", None))
        self.assertIsNone(self.db.clarification(UID, UID, int(NOW.timestamp())))

    def test_deepseek_report_reads_committed_result_and_ignores_invalid_report(self):
        title = "Подготовка к контрольной работе"
        self.seed("Чужая задача", TODAY, 2, OTHER)
        self.ask(f"{title}, сегодня, 22:00", self.intent("add"),
                 {"actions": [{"clause": 0, "title": title}]})
        self.report.assert_not_awaited()
        self.assertEqual(self.db.stats(UID), (0, 0))
        confirm = self.confirmation()
        self.report.side_effect = AIParser.calendar_report.__get__(bot.ai)
        seen = []

        async def report_response():
            task, = self.db.tasks(UID, TODAY.isoformat())
            self.assertEqual((task["title"], task["start"]), (title, "22:00"))
            request = self.session.post.call_args.kwargs["json"]["messages"][-1]["content"]
            seen.append(json.loads(request))
            return {"choices": [{"finish_reason": "stop", "message": {"content": json.dumps(
                {"heading": "✅ Задача в расписании", "highlight": None}
            )}}]}

        self.response.side_effect = report_response
        self.click(confirm)
        self.assertEqual([task["title"] for task in seen[0]["tasks"]], [title])
        self.assertNotIn("id", seen[0]["tasks"][0])
        self.assertIn("✅ Задача в расписании", self.reply.edit_text.await_args.args[0])
        self.click(confirm)
        self.assertEqual(len(seen), 1)
        plan = self.ask("Как выглядит моё расписание сегодня?", self.intent("list"),
                        {"heading": "Удалено 999 задач", "highlight": True})
        self.assertIn(title, plan)
        self.assertNotIn("999", plan)

    def test_comma_task_checks_time_and_keeps_explicit_delete(self):
        self.assertIn("Какое время", self.ask("Контрольная, сегодня, 25:00", self.intent("add")))
        self.assertIsNone(self.db.changes(UID))
        self.seed("Контрольная", TODAY + timedelta(days=1), 2, start="22:00")
        answer = self.ask("Удали контрольную, завтра, 22:00", self.intent("delete"))
        self.assertIn("Удалить из расписания?", answer)
        self.assertEqual(self.db.stats(UID), (1, 0))


    def test_batch_keeps_order_and_rolls_back_on_ambiguity(self):
        cmd = "Добавь сегодня зарядку, потом отметь её выполненной"
        self.ask(cmd, self.intent("add"), {"actions": [{"clause": 0, "title": "Зарядка"}]},
                 self.intent("complete"))
        self.assertEqual(self.db.stats(UID), (0, 0))
        token = self.confirmation()
        self.reopen()
        self.click(token)
        self.click(token)
        self.assertEqual(self.db.stats(UID), (1, 1))
        self.assertEqual(self.db.ensure_user(UID)["rating"], 3.0)
        self.seed("Зарядка", TODAY + timedelta(days=1), 2)
        answer = self.ask("Добавь завтра прогулку; удали зарядку", self.intent("add"),
                          {"actions": [{"clause": 0, "title": "Прогулка"}]}, self.intent("delete"))
        self.assertIn("2026-12-08", answer)
        self.assertIn("2026-12-09", answer)
        self.assertIsNone(self.db.changes(UID))
        self.assertEqual(self.db.stats(UID), (2, 1))

    def test_invalid_json_contract_and_incomplete_batch_leave_no_draft(self):
        self.seed("Чтение", TODAY, 1)
        for response in ({**self.intent("edit"), "ids": [True]}, self.intent("execute_sql")):
            self.assertIn("уточнить", self.ask("Перенеси чтение на завтра", response))
            self.assertIsNone(self.db.changes(UID))
        self.ask("Добавь завтра пробежку, завтра чтение", self.intent("add"),
                 {"actions": [{"clause": 0, "title": "Пробежка"}]})
        self.assertIsNone(self.db.changes(UID))
        self.assertEqual(self.db.stats(UID), (1, 0))

    def test_batch_rollback_after_second_sql_write_fails(self):
        self.ask("Добавь завтра чтение; добавь завтра зарядку",
                 self.intent("add"), {"actions": [{"clause": 0, "title": "Чтение"}]},
                 self.intent("add"), {"actions": [{"clause": 0, "title": "Зарядка"}]})
        confirm = self.confirmation()
        with closing(sqlite3.connect(self.path)) as conn, conn:
            conn.execute("CREATE TRIGGER fail_second BEFORE INSERT ON tasks WHEN NEW.title='Зарядка' "
                         "BEGIN SELECT RAISE(ABORT,'test failure'); END")
        self.assertIn("не сохранены", self.click(confirm).answer.await_args.args[0])
        self.assertEqual(self.db.stats(UID), (0, 0))
        with closing(sqlite3.connect(self.path)) as conn, conn:
            conn.execute("DROP TRIGGER fail_second")
        self.click(confirm)
        self.assertEqual(self.db.stats(UID), (2, 0))

    def test_legacy_confirmation_migration_and_chat_isolation(self):
        task = self.seed("Чтение", TODAY + timedelta(days=1), 2)
        self.ask("Удали чтение", self.intent("delete"))
        confirm = self.confirmation()
        with closing(sqlite3.connect(self.path)) as conn, conn:
            conn.execute("ALTER TABLE discussion_changes RENAME TO new_changes")
            conn.execute("CREATE TABLE discussion_changes AS SELECT user_id,topic,revision,payload,snapshot,status,"
                         "updated_at FROM new_changes")
            conn.execute("DROP TABLE new_changes")
        self.reopen()
        self.reopen()
        self.db.set_changes(UID, {"op": "delete", "before": [], "after": [], "chat_id": 45})
        self.assertIsNotNone(self.db.changes(UID, 45))
        self.click(confirm)
        self.assertIsNone(self.db.task(UID, task))
        self.assertIsNotNone(self.db.changes(UID, 45))

    def test_update_deduplication_across_restart(self):
        self.assertTrue(self.db.claim_update(120))
        self.reopen()
        self.assertFalse(self.db.claim_update(120))
        self.assertTrue(self.db.claim_update(121))


    def test_relative_date_time_duration_and_priority_are_explicit(self):
        task = self.seed("Тренировка", TODAY + timedelta(days=1), 3)
        self.assertIn("только на сегодня и завтра", self.ask(
            "Перенеси тренировку на через неделю", self.intent("edit", task)))
        self.assertEqual(self.db.task(UID, task)["day"], "2026-12-09")
        for phrase, field, value in (
            ("Измени время тренировки на два часа дня", "start", "14:00"),
            ("Измени длительность тренировки на 45 минут", "minutes", 45),
            ("Измени важность тренировки на низкую, можно отложить", "priority", 1),
            ("Измени важность тренировки на среднюю, это нужно", "priority", 2),
        ):
            with self.subTest(phrase=phrase):
                if field == "start":
                    with closing(sqlite3.connect(self.path)) as conn, conn:
                        conn.execute("UPDATE tasks SET start='18:00' WHERE id=?", (task,))
                self.ask(phrase, self.intent("edit", task, priority=3))
                self.click(self.confirmation())
                self.assertEqual(self.db.task(UID, task)[field], value)
        self.assertEqual(self.db.ensure_user(UID)["rating"], 3.0)

    def test_priority_cues_for_daily_plan(self):
        for title, cue, expected in (("Шахматы", "можно", 1), ("Чтение", "нужно", 2),
                                     ("Доклад", "очень важно", 3)):
            with self.subTest(cue=cue):
                self.ask(f"Добавь завтра {title}, {cue}", self.intent("add", priority=3),
                         {"actions": [{"clause": 0, "title": title, "priority": 1}]})
                self.click(self.confirmation())
                task = next(row for row in self.db.tasks(UID, "2026-12-09") if row["title"] == title)
                self.assertEqual(task["priority"], expected)

    def test_recurring_and_weekly_modes_are_unavailable(self):
        self.assertIn("только на сегодня и завтра", self.ask(
            "Добавь тренировку каждую субботу в 13:00 на час", self.intent("add")))
        self.assertIn("только на сегодня и завтра", self.ask(
            "Покажи, что у меня на следующей неделе", self.intent("list")))
        self.assertEqual(self.db.stats(UID), (0, 0))

    def test_deepseek_conversation_keeps_short_context_and_does_not_change_schedule(self):
        def remember(**values):
            self.state.get_data.return_value.update(values)
        self.state.update_data.side_effect = remember
        answer = self.ask("Расскажи анекдот", {**self.intent("chat"),
                          "reply": "Почему календарь нервничал? У него были сочтены дни."})
        self.assertIn("сочтены дни", answer)
        answer = self.ask("Ещё один", {**self.intent("chat"), "reply": "Про будильник?"})
        self.assertIn("Про будильник?", answer)
        request = self.session.post.call_args.kwargs["json"]["messages"][-1]["content"]
        self.assertEqual(json.loads(request)["recent_chat"][0]["user"], "Расскажи анекдот")
        answer = self.ask("Как распределить дела на неделю?", {**self.intent("advice"),
                          "reply": "Начни с дел с фиксированными сроками."})
        self.assertIn("Начни с дел", answer)
        answer = self.ask("Объясни фразу «отмени встречу, и добавь тренировку»", {
            **self.intent("chat"), "reply": "Это две команды в одном сообщении.",
        })
        self.assertIn("две команды", answer)
        with patch.object(bot, "now", return_value=NOW + timedelta(minutes=16)):
            self.ask("Привет", {**self.intent("chat"), "reply": "Привет!"})
        request = self.session.post.call_args.kwargs["json"]["messages"][-1]["content"]
        self.assertNotIn("recent_chat", json.loads(request))
        self.assertIsNone(self.db.changes(UID))
        self.assertEqual(self.db.stats(UID), (0, 0))

    def test_deepseek_can_identify_a_move_from_verbatim_fragments(self):
        training = self.seed("Тренировка", TODAY + timedelta(days=1), 2)
        request = "Перекинь тренировку на сегодня в 19:00"
        response = {**self.intent("edit", training), "target_text": "тренировку",
                    "change_text": "сегодня в 19:00"}
        self.assertIn("Уточни", self.ask(request, {**response, "change_text": "суббота в 20:00"}))
        self.assertIsNone(self.db.changes(UID))
        self.assertIn("19:00", self.ask(request, response))
        self.assertEqual(self.db.task(UID, training)["day"], (TODAY + timedelta(days=1)).isoformat())
        self.click(self.confirmation())
        task = self.db.task(UID, training)
        self.assertEqual((task["day"], task["start"], task["minutes"]), ("2026-12-08", "19:00", 60))


    def test_direct_confirmation_shows_only_importance_for_a_legacy_draft(self):
        controls = [["Очень важно", "✓ Нужно", "Можно"], ["Да, добавить"], ["Отменить черновик"]]
        answer = self.ask("завтра на тренировку", self.intent("add"),
                          {"actions": [{"clause": 0, "title": "Тренировка", "difficulty": 2}]})
        self.assertIn("Тренировка · без времени · Важность: Нужно", answer)
        self.assertNotIn("Сложность", answer)
        keyboard = self.message.answer.await_args.kwargs["reply_markup"].inline_keyboard
        self.assertEqual([[button.text for button in row] for row in keyboard], controls)
        _, draft = self.db.changes(UID)
        draft["after"][0].update(start="14:00", difficulty=2)
        self.db.set_changes(UID, draft, stamp=int(NOW.timestamp()))
        self.reopen()
        answer = self.ask("Давай тренировку поменяем на 3 часа дня", self.intent("edit"))
        self.assertIn("Всё верно?", answer)
        self.assertIn("Тренировка · начало в 15:00 · Важность: Нужно", answer)
        self.assertNotIn("Сложность", answer)
        keyboard = self.message.answer.await_args.kwargs["reply_markup"].inline_keyboard
        self.assertEqual([[button.text for button in row] for row in keyboard], controls)
        initial = self.confirmation()
        revision = self.db.changes(UID)[0]
        old_button = self.click(f"chg:level:{revision}:1")
        old_button.answer.assert_awaited_once_with()
        self.assertNotIn("Сложность", self.reply.edit_text.await_args.args[0])
        refreshed = self.reply.edit_text.await_args.kwargs["reply_markup"].inline_keyboard
        self.assertEqual([[button.text for button in row] for row in refreshed], controls)
        self.assertEqual(self.db.changes(UID)[1]["after"][0]["difficulty"], 2)

        priority_button = keyboard[0][0].callback_data
        registered = next(handler for handler in bot.router.callback_query.handlers
                          if handler.callback is bot.cb_changes)
        event = SimpleNamespace(data=priority_button, message=SimpleNamespace(chat=self.message.chat))
        self.assertTrue(run(registered.check(event))[0], priority_button)
        self.click(priority_button)
        preview = self.reply.edit_text.await_args.args[0]
        self.assertIn("Важность: Очень важно", preview)
        self.assertNotIn("Сложность", preview)
        updated = self.reply.edit_text.await_args.kwargs["reply_markup"].inline_keyboard
        self.assertEqual([button.text for button in updated[0]], ["✓ Очень важно", "Нужно", "Можно"])
        self.assertEqual(self.db.stats(UID), (0, 0))
        stale = self.click(initial)
        self.assertIn("изменилось", stale.answer.await_args.args[0])
        updated_confirm = updated[1][0].callback_data
        self.click(updated_confirm)
        self.click(updated_confirm)
        task, = self.db.tasks(UID, "2026-12-09")
        self.assertEqual((task["difficulty"], task["priority"], task["start"]), (2, 3, "15:00"))
        self.assertIn("Тренировка · 15:00 · Очень важно", bot.plan_view(UID, 1)[0])
        self.assertEqual(self.db.ensure_user(UID)["rating"], 3.0)
        self.assertEqual(self.reply.edit_text.await_args.kwargs["reply_markup"].inline_keyboard[0][0].text,
                         "К плану дня")





    def test_ambiguity_and_deferred_commands_do_not_change_schedule(self):
        first = self.seed("Тренировка", TODAY + timedelta(days=1), 2)
        second = self.seed("Тренировка", TODAY + timedelta(days=2), 2)
        original = [dict(self.db.task(UID, task)) for task in (first, second)]
        answer = self.ask("Перенеси тренировку на через неделю", self.intent("edit", first))
        self.assertIn("Какое именно дело", answer)
        answer = self.ask("Перенеси тренировку с 09.12 на 7", self.intent("edit", first))
        self.assertIn("Уточни время", answer)
        answer = self.ask("Перенеси тренировку с 09.12 на 11.12 в 07:00 или 19:00", self.intent("edit", first))
        self.assertIn("Какое из указанных времён", answer)
        answer = self.ask("Перенеси тренировку с 09.12 на завтра или послезавтра", self.intent("edit", first))
        self.assertIn("Какую из указанных дат", answer)
        answer = self.ask("Перенеси семинар с 09.12 на завтра", self.intent("edit", first))
        self.assertIn("Какое именно дело", answer)
        answer = self.ask("Через неделю перенеси тренировку с 09.12 на завтра")
        self.assertIn("Отложенные команды пока недоступны", answer)
        self.assertIsNone(self.message.answer.await_args.kwargs.get("reply_markup"))
        self.assertEqual([dict(self.db.task(UID, task)) for task in (first, second)], original)

    def test_daily_report_awards_penalties_and_zero_at_midnight(self):
        completed = self.seed("Важная выполнена", TODAY, 3)
        self.seed("Обычная пропущена", TODAY, 2)
        self.seed("Необязательная пропущена", TODAY, 1)
        self.click(f"t:c:{completed}", handler=bot.cb_toggle)
        self.assertTrue(self.db.task(UID, completed)["done"])
        self.assertEqual(self.db.ensure_user(UID)["rating"], 3.0)
        midnight = NOW.replace(hour=0) + timedelta(days=1)
        zone = NOW.tzinfo
        self.assertEqual(self.db.close_days(midnight - timedelta(seconds=1), zone), 0)
        self.assertEqual(self.db.close_days(midnight, zone), 1)
        report, = self.db.pending_day_reports()
        self.assertEqual((report["delta"], report["rating"]), (0.25, 3.25))
        points = {row[0]: row[3] for row in json.loads(report["reasons"])}
        self.assertEqual(points, {"Важная выполнена": 0.50, "Обычная пропущена": -0.25,
                                  "Необязательная пропущена": 0})
        self.reopen()
        self.assertEqual(self.db.close_days(midnight, zone), 0)
        with patch.object(bot, "now", return_value=midnight):
            notice = self.click(f"t:c:{completed}", handler=bot.cb_toggle)
            self.assertIn("только в день задачи", notice.answer.await_args.args[0])
            telegram = SimpleNamespace(send_message=AsyncMock())
            with patch.object(bot.asyncio, "sleep", side_effect=asyncio.CancelledError):
                with self.assertRaises(asyncio.CancelledError):
                    run(bot.daily_close_loop(telegram))
            summary = telegram.send_message.await_args.args[1]
            self.assertIn("Важная выполнена · выполнено · +0.50", summary)
            self.assertIn("Обычная пропущена · пропущено · -0.25", summary)
            self.assertIn("Необязательная пропущена · пропущено · +0.00", summary)
            self.assertIn("3.25 / 5", summary)
            self.assertEqual(self.db.pending_day_reports(), [])
        self.assertEqual(self.db.ensure_user(UID)["rating"], 3.25)

    def test_atomic_close_and_startup_catchup_in_date_order(self):
        self.seed("Пропуск", TODAY - timedelta(days=2), 3)
        done = self.seed("Готово", TODAY - timedelta(days=1), 2)
        self.db.complete_task(UID, done, TODAY - timedelta(days=1))
        self.db.ensure_user(UID)
        with closing(sqlite3.connect(self.path)) as conn, conn:
            conn.execute("CREATE TRIGGER break_rating BEFORE UPDATE ON users "
                         "BEGIN SELECT RAISE(ABORT, 'simulated failure'); END")
        with self.assertRaises(sqlite3.IntegrityError):
            self.db.close_days(NOW, NOW.tzinfo)
        self.assertEqual(self.db.pending_day_reports(), [])
        self.assertEqual(self.db.ensure_user(UID)["rating"], 3)
        with closing(sqlite3.connect(self.path)) as conn, conn:
            conn.execute("DROP TRIGGER break_rating")
        self.reopen()
        with ThreadPoolExecutor(max_workers=2) as pool:
            counts = list(pool.map(lambda _: self.db.close_days(NOW, NOW.tzinfo), range(2)))
        self.assertCountEqual(counts, [2, 0])
        self.assertEqual([row["rating"] for row in self.db.pending_day_reports()], [2.0, 2.25])
        self.reopen()
        self.assertEqual(self.db.close_days(NOW, NOW.tzinfo), 0)

    def test_legacy_rating_and_settled_tasks_are_not_recalculated(self):
        old_done = self.seed("Ранее выполненная", TODAY - timedelta(days=1), 3)
        old_missed = self.seed("Ранее оштрафованная", TODAY - timedelta(days=1), 3)
        self.db.change_rating(UID, 0.15)
        with closing(sqlite3.connect(self.path)) as conn, conn:
            conn.execute("UPDATE tasks SET done=1, awarded=.20 WHERE id=?", (old_done,))
            conn.execute("UPDATE tasks SET penalized=1 WHERE id=?", (old_missed,))
            conn.execute("ALTER TABLE tasks DROP COLUMN rating_settled")
        self.reopen()
        self.assertEqual(self.db.complete_task(UID, old_done, TODAY)[0], "expired")
        self.assertEqual(self.db.close_days(NOW, NOW.tzinfo), 0)
        self.assertEqual(self.db.ensure_user(UID)["rating"], 3.15)
        self.assertEqual(self.db.task(UID, old_done)["awarded"], 0.20)

    def test_today_can_be_added_and_completed_but_cannot_be_changed(self):
        self.ask("Добавь сегодня тренировку в 14:00", self.intent("add"),
                 {"actions": [{"clause": 0, "title": "Тренировка"}]})
        self.click(self.confirmation())
        task, = self.db.tasks(UID, TODAY.isoformat())
        tid = task["id"]
        self.assertIn("Сегодняшние дела удалить нельзя", self.ask("Убери тренировку сегодня"))
        self.assertIn("Сегодняшние сохранённые дела менять нельзя", self.ask(
            "Перенеси тренировку на завтра", self.intent("edit", tid)))
        self.assertIn("удалить нельзя", self.click(f"x:{tid}", handler=bot.cb_delete).answer.await_args.args[0])
        self.assertIn("защищён", self.click("rp:0", handler=bot.cb_replan).answer.await_args.args[0])
        self.ask("Отметь тренировку выполненной", self.intent("complete", tid))
        self.click(self.confirmation())
        self.assertTrue(self.db.task(UID, tid)["done"])
        self.assertEqual(self.db.ensure_user(UID)["rating"], 3.0)
        self.assertIn("Отменить отметку", self.ask("Сними отметку с тренировки", self.intent("undo", tid)))
        self.click(self.confirmation())
        self.assertFalse(self.db.task(UID, tid)["done"])

    def test_tomorrows_delete_becomes_forbidden_at_midnight(self):
        tomorrow = TODAY + timedelta(days=1)
        task = self.seed("Звонок", tomorrow, 2)
        another = self.seed("Чтение", tomorrow, 1)
        self.click(f"x:{another}", handler=bot.cb_delete)
        keyboard = self.reply.edit_text.await_args.kwargs["reply_markup"].inline_keyboard
        self.click(keyboard[0][0].callback_data)
        self.assertIsNone(self.db.task(UID, another))
        self.assertIn("Звонок", self.reply.answer.await_args.args[0])
        midnight = NOW.replace(hour=0) + timedelta(days=1)
        with patch.object(bot, "now", return_value=midnight - timedelta(seconds=1)):
            self.ask("Удали звонок завтра", self.intent("delete", task))
            confirmation = self.confirmation()
        with patch.object(bot, "now", return_value=midnight):
            notice = self.click(confirmation).answer.await_args.args[0]
            self.assertIn("Сегодняшние дела удалить нельзя", notice)
        self.assertIsNotNone(self.db.task(UID, task))

    def test_close_uses_each_users_local_midnight(self):
        moscow = ZoneInfo("Europe/Moscow")
        london = ZoneInfo("Europe/London")
        self.db.set_timezone(OTHER, london)
        self.seed("Задача в Москве", TODAY, 2)
        self.seed("Задача в Лондоне", TODAY, 2, OTHER)
        midnight = NOW.replace(hour=0) + timedelta(days=1)
        self.assertEqual(self.db.close_days(midnight, moscow), 1)
        self.assertEqual([row["user_id"] for row in self.db.pending_day_reports()], [UID])
        self.assertEqual(self.db.close_days(midnight + timedelta(hours=3), moscow), 1)
        self.assertEqual([row["user_id"] for row in self.db.pending_day_reports()], [UID, OTHER])

    def test_short_follow_up_updates_single_unsaved_draft(self):
        self.ask("Поставь тренировку завтра на два на час",
                 self.intent("add"), {"actions": [{"clause": 0, "title": "Тренировка"}]})
        old_button = self.confirmation()
        self.reopen()
        answer = self.ask("А давай тогда на три")
        self.assertIn("15:00–16:00", answer)
        answer = self.ask("хотя поменяй время на 2 часа дня ,")
        self.assertIn("14:00–15:00", answer)
        self.assertIn("Важность: Нужно", answer)
        self.assertIn("15:00–16:00", self.ask("15:00"))
        new_button = self.confirmation()
        self.assertNotEqual(old_button, new_button)
        self.click(old_button)
        self.assertEqual(self.db.stats(UID), (0, 0))
        self.click(new_button)
        self.click(new_button)
        task, = self.db.tasks(UID, "2026-12-09")
        self.assertEqual((task["title"], task["start"], task["minutes"]), ("Тренировка", "15:00", 60))
        self.assertEqual(self.db.stats(UID), (1, 0))
        self.assertEqual(self.db.ensure_user(UID)["rating"], 3.0)

    def test_ambiguous_time_follow_up_preserves_multi_task_draft(self):
        self.ask("Добавь завтра прогулку, завтра чтение", self.intent("add"), {"actions": [
            {"clause": 0, "title": "Прогулка"}, {"clause": 1, "title": "Чтение"},
        ]})
        draft = self.db.changes(UID)
        self.assertIn("Какое дело в черновике", self.ask("А давай тогда на три"))
        self.assertIn("Какое дело в черновике", self.ask("хотя поменяй время на 2 часа дня"))
        self.assertEqual(self.db.changes(UID), draft)
        self.assertEqual(self.db.stats(UID), (0, 0))

    def test_explicit_other_task_is_not_edited_as_an_add_draft(self):
        call = self.seed("Звонок", TODAY + timedelta(days=1), 2)
        self.ask("Поставь тренировку завтра на два часа дня, на часик",
                 self.intent("add"), {"actions": [{"clause": 0, "title": "Тренировка"}]})
        answer = self.ask("Измени время звонка на 17:00", self.intent("edit", call))
        self.assertIn("Звонок", answer)
        self.assertNotIn("Тренировка", answer)
        self.click(self.confirmation())
        self.assertEqual(self.db.task(UID, call)["start"], "17:00")
        self.assertEqual(self.db.stats(UID), (1, 0))

    def test_short_follow_up_after_restart_sends_only_current_time(self):
        with closing(sqlite3.connect(self.path)) as conn, conn:
            conn.execute("INSERT INTO discussion_messages(user_id,topic,added_at,role,content) "
                         "VALUES(1,1,?,'user','private older dialogue')", (int(NOW.timestamp()),))
        answer = self.ask("Поставь тренировку завтра на два часа дня, на часик",
                          self.intent("add"), {"actions": [{"clause": 0, "title": "Тренировка"}]})
        self.assertIn("14:00–15:00", answer)
        self.click(self.confirmation())
        original = dict(self.db.tasks(UID, "2026-12-09")[0])
        self.reopen()
        answer = self.ask("А давай тогда на три", {"start": "15:00"})
        self.assertIn("15:00", answer)
        sent = self.session.post.call_args.kwargs["json"]["messages"]
        self.assertEqual(len(sent), 2)
        self.assertEqual(json.loads(sent[1]["content"]), {"request": "А давай тогда на три", "current_start": "14:00"})
        self.assertNotIn("private older dialogue", json.dumps(sent))
        confirm = self.confirmation()
        self.assertEqual(dict(self.db.task(UID, original["id"])), original)
        self.click(confirm)
        self.assertIn("15:00–16:00", self.reply.answer.await_args.args[0])
        self.assertEqual(dict(self.db.task(UID, original["id"])), {**original, "start": "15:00"})
        self.assertEqual(self.db.stats(UID), (1, 0))
        self.assertEqual(self.db.ensure_user(UID)["rating"], 3.0)
        self.click(confirm)
        self.assertEqual(self.db.ensure_user(UID)["rating"], 3.0)
        complete = f"t:c:{original['id']}"
        with patch.object(bot, "now", return_value=NOW + timedelta(days=1)):
            self.click(complete, handler=bot.cb_toggle)
            self.reopen()
            self.click(complete, handler=bot.cb_toggle)
        self.assertEqual(self.db.ensure_user(UID)["rating"], 3.0)
        with closing(sqlite3.connect(self.path)) as conn:
            self.assertEqual(conn.execute("SELECT COUNT(*) FROM discussion_messages").fetchone()[0], 1)

    def test_stale_context_cannot_prepare_or_confirm_a_change(self):
        task = self.seed("Тренировка", TODAY + timedelta(days=1), 2)
        self.db.remember_tasks(UID, UID, [task], int(NOW.timestamp()))
        self.ask("А давай на три", {"start": "15:00"})
        confirm = self.confirmation()
        with patch.object(bot, "now", return_value=NOW + timedelta(minutes=30)):
            self.assertIn("изменилось", self.click(confirm).answer.await_args.args[0])
            self.assertIn("Какую задачу", self.ask("А давай на три"))
        self.assertEqual(self.db.task(UID, task)["start"], "14:00")

    def test_identical_tasks_require_clarification_even_if_model_guesses(self):
        first = self.seed("Тренировка", TODAY + timedelta(days=1), 2)
        self.seed("Тренировка", TODAY + timedelta(days=1), 2)
        self.assertIn("Какое именно дело", self.ask("Измени время тренировки на 15:00",
                                                    self.intent("edit", first)))
        self.assertIn("Какую задачу", self.ask("А давай на три"))
        self.assertEqual([task["start"] for task in self.db.tasks(UID, "2026-12-09")], ["14:00", "14:00"])

    def test_context_isolated_by_user_and_chat_and_checks_deleted_task(self):
        task = self.seed("Тренировка", TODAY + timedelta(days=1), 2)
        foreign = self.seed("Тренировка", TODAY + timedelta(days=1), 3, OTHER)
        stamp = int(NOW.timestamp())
        self.db.remember_tasks(UID, UID, [task], stamp)
        self.db.remember_tasks(OTHER, UID, [foreign], stamp)
        self.assertEqual(self.db.remembered_task(OTHER, UID, stamp)["id"], foreign)
        self.message.chat.id = 99
        self.assertIn("Какую задачу", self.ask("А давай на три"))
        self.message.chat.id = UID
        self.ask("А давай на три", {"start": "15:00"})
        confirm = self.confirmation()
        self.reply.chat.id = 99
        self.assertIn("изменилось", self.click(confirm).answer.await_args.args[0])
        self.reply.chat.id = UID
        self.assertIn("изменилось", self.click(confirm, user_id=OTHER).answer.await_args.args[0])
        self.assertEqual(self.db.task(OTHER, foreign)["start"], "14:00")
        self.assertEqual(self.db.task(UID, task)["start"], "14:00")
        self.db.delete(UID, task, today=TODAY)
        self.assertIn("Какую задачу", self.ask("А давай на три"))

    def test_clarification_is_separate_and_survives_restart(self):
        phrase = "Добавь тренировку в два часа дня на часик"
        self.assertIn("На какой день", self.ask(phrase, self.intent("add")))
        stamp = int(NOW.timestamp())
        self.assertEqual(self.db.clarification(UID, UID, stamp), {"command": phrase, "missing": "date"})
        self.assertIsNone(self.db.clarification(OTHER, UID, stamp))
        self.assertIsNone(self.db.clarification(UID, 99, stamp))
        self.assertIsNone(self.db.changes(UID))
        self.assertIsNone(self.db.clarification(UID, UID, stamp + 30 * 60))
        self.reopen()
        self.ask("завтра", self.intent("add"), {"actions": [{"clause": 0, "title": "Тренировка"}]})
        self.assertIsNone(self.db.clarification(UID, UID, stamp))
        self.click(self.confirmation())
        self.assertEqual(self.db.tasks(UID, "2026-12-09")[0]["start"], "14:00")

    def test_find_one_task_and_ask_for_exact_time_if_no_start_is_known(self):
        task = self.seed("Тренировка", TODAY + timedelta(days=1), 2, start=None)
        self.seed("Чтение", TODAY + timedelta(days=1), 2)
        self.assertIn("Тренировка", self.ask("Найди тренировку на завтра", self.intent("list")))
        with patch.object(bot, "now", return_value=NOW + timedelta(seconds=1)):
            self.assertIn("Какое время начала", self.ask("А давай на три"))
            self.reopen()
            self.ask("15:00", {"start": "15:00"})
            self.click(self.confirmation())
        self.assertEqual(self.db.task(UID, task)["start"], "15:00")


if __name__ == "__main__":
    unittest.main()
