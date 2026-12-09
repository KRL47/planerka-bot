"""Автоматическая проверка логики бота (без Telegram и без реальных запросов к Ollama).
Запуск: python -m unittest -v test_bot"""
import asyncio
import os
import tempfile
import unittest
from datetime import date, datetime, time, timedelta
from zoneinfo import ZoneInfo
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

from aiohttp import ClientResponseError

from ai import AIError, AIParser, clean_tasks, extract_json, fallback_parse, grounded, norm_deadline, norm_minutes, norm_priority
from db import Storage
from planner import Task, build_plan, to_min


class FakeClient:
    """Подмена клиента Ollama: по очереди возвращает заданные ответы или исключения."""

    def __init__(self, *answers):
        self.answers = list(answers)
        self.calls = 0
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    async def _create(self, **kwargs):
        self.calls += 1
        a = self.answers.pop(0)
        if isinstance(a, Exception):
            raise a
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=a))])


def run(coro):
    return asyncio.run(coro)


TEXT = "сдать курсовую до 18 срочно, спортзал 1 час, купить продукты"
GOOD = ('{"tasks": [{"title": "Сдать курсовую", "priority": "high", "minutes": 120, "deadline": "18:00", "day": "today"},'
        '{"title": "Спортзал", "priority": "medium", "minutes": 60, "deadline": null, "day": "today"},'
        '{"title": "Купить продукты", "priority": "low", "minutes": 30, "deadline": null, "day": "today"}]}')


class TestAIResponse(unittest.TestCase):
    def test_json_in_code_block(self):
        self.assertEqual(len(extract_json("```json\n" + GOOD + "\n```")["tasks"]), 3)

    def test_json_with_text_around(self):
        self.assertEqual(len(extract_json("Вот план:\n" + GOOD + "\nУдачи!")["tasks"]), 3)

    def test_empty_answer(self):
        with self.assertRaises(AIError):
            extract_json("   ")

    def test_list_instead_of_object(self):
        self.assertEqual(len(extract_json('[{"title": "A"}]')["tasks"]), 1)

    def test_priority_variants(self):
        for v, exp in [("high", 3), ("Высокий", 3), ("срочно", 3), ("low", 1), ("неважно", 1),
                       ("medium", 2), (5, 3), (0, 1), ("2", 2), (None, 2), ("что-то", 2)]:
            self.assertEqual(norm_priority(v), exp, v)

    def test_minutes_variants(self):
        for v, exp in [(45, 45), ("1 час", 60), ("1,5 часа", 90), ("40 мин", 40), (0, 30), (-5, 30),
                       (2000, 480), (2, 5), ("около часа", 30), (None, 30)]:
            self.assertEqual(norm_minutes(v), exp, v)

    def test_deadline_variants(self):
        for v, exp in [("18", "18:00"), ("18:30", "18:30"), ("9.15", "09:15"), ("25:00", None),
                       ("вечером", None), (None, None)]:
            self.assertEqual(norm_deadline(v), exp, v)

    def test_hallucinated_task_removed(self):
        raw = [{"title": "Сдать курсовую"}, {"title": "Отдохнуть и выпить чаю"}]
        tasks, warnings = clean_tasks(raw, TEXT)
        self.assertEqual([t.title for t in tasks], ["Сдать курсовую"])
        self.assertTrue(warnings)

    def test_grounded_word_forms(self):
        self.assertTrue(grounded("Купить продукты", "надо купить продуктов"))

    def test_duplicates_removed(self):
        tasks, _ = clean_tasks([{"title": "Спортзал"}, {"title": "спортзал"}], TEXT)
        self.assertEqual(len(tasks), 1)


class TestAIParser(unittest.TestCase):
    def test_success(self):
        res = run(AIParser(None, client=FakeClient(GOOD)).parse(TEXT))
        self.assertEqual(res.source, "ai")
        self.assertEqual([t.priority for t in res.tasks], [3, 2, 2])
        self.assertEqual(res.tasks[0].deadline, "18:00")

    def test_retry_after_empty_answer(self):
        client = FakeClient("", GOOD)
        res = run(AIParser(None, client=client).parse(TEXT))
        self.assertEqual((res.source, client.calls), ("ai", 2))

    def test_fallback_when_api_fails(self):
        client = FakeClient(TimeoutError("timeout"), ConnectionError("network"))
        res = run(AIParser(None, client=client).parse(TEXT))
        self.assertEqual(res.source, "fallback")
        self.assertEqual(len(res.tasks), 3)

    def test_model_disabled(self):
        with patch.dict(os.environ, {"LLM_PROVIDER": "disabled"}):
            res = run(AIParser().parse(TEXT))
        self.assertEqual(res.source, "fallback")
        self.assertEqual(len(res.tasks), 3)

    def test_deepseek_calendar_intent_uses_json_mode(self):
        from discussion import intent

        content = '{"intent":"delete","ids":[3],"scope":"one","title":null,"priority":null,"difficulty":null}'
        with patch.dict(os.environ, {"LLM_PROVIDER": "deepseek", "DEEPSEEK_API_KEY": "test-key",
                                     "DEEPSEEK_MODEL": "deepseek-flash"}), patch("ai.ClientSession") as transport:
            session = transport.return_value.__aenter__.return_value
            response_context = MagicMock()
            session.post = MagicMock(return_value=response_context)
            response = response_context.__aenter__.return_value
            response.raise_for_status = MagicMock()
            response.json = AsyncMock(return_value={
                "choices": [{"finish_reason": "stop", "message": {"content": content}}],
            })
            rows = [{"id": 3, "title": "Семинар", "day": "2026-12-10", "start": "12:00", "series_id": None}]
            result = run(intent(AIParser(), "Удали семинар 10 декабря", rows))

        self.assertEqual((result["intent"], result["ids"]), ("delete", [3]))
        args, kwargs = session.post.call_args
        self.assertEqual(args, ("https://api.deepseek.com/chat/completions",))
        self.assertEqual(kwargs["headers"], {"Authorization": "Bearer test-key"})
        self.assertFalse(kwargs["allow_redirects"])
        payload = kwargs["json"]
        self.assertEqual(payload["response_format"], {"type": "json_object"})
        self.assertEqual(payload["thinking"], {"type": "disabled"})
        self.assertIn("Пример JSON", payload["messages"][0]["content"])
        self.assertNotIn("/no_think", payload["messages"][0]["content"])
        self.assertIn("Семинар", payload["messages"][1]["content"])

    def test_deepseek_billing_error_does_not_repeat_request(self):
        error = ClientResponseError(None, (), status=402)
        client = FakeClient(error)
        with patch.dict(os.environ, {"LLM_PROVIDER": "deepseek"}):
            res = run(AIParser(client=client).parse(TEXT))
        self.assertEqual((res.source, client.calls), ("fallback", 1))


class TestFallback(unittest.TestCase):
    def test_parse(self):
        tasks = fallback_parse(TEXT)
        self.assertEqual([t.title for t in tasks], ["Сдать курсовую", "Спортзал", "Купить продукты"])
        self.assertEqual((tasks[0].priority, tasks[0].deadline), (3, "18:00"))
        self.assertEqual(tasks[1].minutes, 60)

    def test_tomorrow(self):
        self.assertTrue(all(t.day == 1 for t in fallback_parse("завтра: зубной, отчёт")))


class TestPlanner(unittest.TestCase):
    def test_priority_selection_and_postpone(self):
        tasks = [Task("Низкая", 1, 120), Task("Высокая", 3, 120), Task("Средняя", 2, 120)]
        p = build_plan(tasks, "09:00", 240)
        self.assertEqual({s.task.title for s in p.slots}, {"Высокая", "Средняя"})
        self.assertEqual([t.title for t in p.postponed], ["Низкая"])

    def test_deadline_first(self):
        tasks = [Task("Без срока", 3, 60), Task("Со сроком", 2, 60, "11:00")]
        p = build_plan(tasks, "09:00", 360)
        self.assertEqual(p.slots[0].task.title, "Со сроком")
        self.assertEqual((p.slots[0].start, p.slots[0].end), (to_min("09:00"), to_min("10:00")))

    def test_late_flag(self):
        p = build_plan([Task("Отчёт", 3, 180, "10:00")], "09:00", 360)
        self.assertTrue(p.slots[0].late)

    def test_starts_from_now(self):
        p = build_plan([Task("A", 2, 60)], "09:00", 360, now=to_min("13:02"))
        self.assertEqual(p.slots[0].start, to_min("13:05"))
        self.assertEqual(p.available, to_min("15:00") - to_min("13:05"))

    def test_task_longer_than_day(self):
        p = build_plan([Task("Огромная", 3, 480)], "09:00", 240)
        self.assertEqual((len(p.slots), len(p.postponed)), (0, 1))

    def test_no_overlaps(self):
        p = build_plan([Task(str(i), (i % 3) + 1, 25 + i * 5) for i in range(8)], "08:00", 600)
        for a, b in zip(p.slots, p.slots[1:]):
            self.assertLessEqual(a.end, b.start)


class TestStorage(unittest.TestCase):
    def setUp(self):
        self.db = Storage(os.path.join(tempfile.mkdtemp(), "t.db"))
        self.db.init()
        self.today = date(2026, 11, 10)

    def _save(self, tasks, day):
        self.db.save_plan(1, day, build_plan(tasks, "09:00", 240))
        return self.db.tasks(1, day.isoformat())

    def test_rating_start(self):
        self.assertEqual(self.db.ensure_user(1)["rating"], 3.0)

    def test_completion_awards_once(self):
        tid = self._save([Task("A", 3, 30)], self.today)[0]["id"]
        self.assertEqual(self.db.complete_task(1, tid, self.today)[:3], ("completed", 0.0, 3.0))
        self.assertEqual(self.db.complete_task(1, tid, self.today)[:3], ("already_done", 0, 3.0))
        self._close(self.today + timedelta(days=1))
        self.assertEqual(self.db.ensure_user(1)["rating"], 3.50)

    def test_completion_at_upper_bound(self):
        self.db.change_rating(1, 1.95)  # 4.95
        tid = self._save([Task("A", 3, 30)], self.today)[0]["id"]
        self.assertEqual(self.db.complete_task(1, tid, self.today)[:3], ("completed", 0.0, 4.95))
        self.assertEqual(self.db.complete_task(1, tid, self.today)[:3], ("already_done", 0, 4.95))
        self._close(self.today + timedelta(days=1))
        self.assertEqual(self.db.ensure_user(1)["rating"], 5.0)

    def test_postponed_go_to_next_day(self):
        self._save([Task("A", 3, 200), Task("B", 1, 100)], self.today)
        nxt = self.db.tasks(1, "2026-11-11")
        self.assertEqual([t["title"] for t in nxt], ["B"])

    def _close(self, day):
        zone = ZoneInfo("Europe/Moscow")
        return self.db.close_days(datetime.combine(day, time.min, tzinfo=zone), zone)

    def test_penalty_once(self):
        self._save([Task("A", 3, 30)], self.today)
        tomorrow = date(2026, 11, 11)
        self.assertEqual(self._close(tomorrow), 1)
        self.assertEqual(self._close(tomorrow), 0)
        self.assertEqual(self.db.ensure_user(1)["rating"], 2.0)

    def test_done_not_penalized(self):
        tid = self._save([Task("A", 2, 30)], self.today)[0]["id"]
        self.db.complete_task(1, tid, self.today)
        self.assertEqual(self._close(date(2026, 11, 11)), 1)
        self.assertEqual(self.db.ensure_user(1)["rating"], 3.25)

    def test_replan_keeps_done(self):
        rows = self._save([Task("A", 3, 30), Task("B", 2, 30)], self.today)
        self.db.complete_task(1, rows[0]["id"], self.today)
        self.db.save_plan(1, self.today, build_plan(self.db.open_tasks(1, self.today.isoformat()), "09:00", 240))
        self.assertEqual(len(self.db.tasks(1, self.today.isoformat())), 2)


if __name__ == "__main__":
    unittest.main(verbosity=2)
