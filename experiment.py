"""One real DeepSeek intent request per phrase. Run explicitly, outside unittest."""
import asyncio
import csv
from datetime import datetime, timedelta
from time import perf_counter
from zoneinfo import ZoneInfo

from dotenv import load_dotenv

from ai import AIParser
from discussion import intent

CASES = {
    "list": ["Привет, какой сегодня план?", "Что у меня завтра?", "Что сегодня?",
             "Покажи дела на завтра", "Что осталось на сегодня?", "На завтра что-нибудь есть?"],
    "add": ["Поставь тренировку завтра на два часа дня, на часик",
            "Подготовка к контрольной работе, сегодня, 22:00", "Завтра в 19:00 настольные игры",
            "Запиши на сегодня чтение", "Добавь завтра бассейн, очень важно",
            "Напомни в плане про покупку хлеба сегодня"],
    "edit": ["А давай тогда на три", "Перенеси тренировку на 15:00",
             "Переименуй тренировку в растяжку", "Тренировка завтра теперь на час",
             "Поменяй важность тренировки на можно", "Давай тренировку на час позже"],
    "delete": ["Удали тренировку", "Убери тренировку завтра", "Завтра без тренировки, вычеркни её",
               "Удали абсолютно весь мой план", "Отмени завтрашнюю тренировку", "Очисти план на завтра"],
    "complete": ["Отметь чтение выполненным", "Чтение закончил", "Поставь галочку на чтении"],
    "undo": ["Сними отметку с чтения", "Ошибочно отметил чтение, верни обратно", "Чтение ещё не выполнено, убери галочку"],
    "rating": ["Какой у меня рейтинг?", "Сколько звёзд у меня сейчас?", "Покажи мой рейтинг"],
    "advice": ["Как лучше распределить дела?", "Как выбрать приоритет?", "Стоит ли делать перерывы между занятиями?"],
}


async def main():
    load_dotenv()
    ai = AIParser()
    if ai.provider != "deepseek" or not ai.enabled:
        raise RuntimeError("Требуется настроенный DeepSeek")
    today = datetime.now(ZoneInfo("Europe/Moscow")).date()
    rows = [dict(id=i, title=name, day=str(today + timedelta(days=i-1)), start=start, series_id=None)
            for i, name, start in [(1, "Чтение", "18:00"), (2, "Тренировка", "14:00")]]
    with open("experiment-run.csv", "x", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow("phrase expected actual ids ms input hit miss output model".split())
        for expected, phrases in CASES.items():
            for phrase in phrases:
                ai.last_usage = {}
                start = perf_counter()
                try:
                    spec = await intent(ai, phrase, rows[1:] if phrase.startswith("А давай") else rows)
                    actual, ids = spec["intent"], spec["ids"]
                except Exception as error:
                    actual, ids = type(error).__name__, []
                    if not ai.last_usage:
                        print(actual, getattr(error, "status", ""))
                        raise SystemExit(1)
                elapsed = round(1000 * (perf_counter() - start))
                usage = ai.last_usage
                writer.writerow([phrase, expected, actual, ids, elapsed, usage["prompt_tokens"],
                                 usage["prompt_cache_hit_tokens"], usage["prompt_cache_miss_tokens"],
                                 usage["completion_tokens"], ai.response_model])
                file.flush()


if __name__ == "__main__":
    asyncio.run(main())
