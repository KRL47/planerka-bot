"""One-off discussion plans with calendar dates and explicitly supplied timing."""
from __future__ import annotations

import re
from dataclasses import dataclass, replace
from datetime import date, datetime, timedelta

from schedule import WEEKDAY, compound_hour_minutes, normalized, weekdays

WEEK_NAMES = ("понедельник", "вторник", "среда", "четверг", "пятница", "суббота", "воскресенье")
DATE_TOKEN = r"\b(?:\d{4}-\d{2}-\d{2}|\d{1,2}\.\d{2}(?:\.\d{4})?)\b"
RELATIVE = r"\b(?:сегодня|завтра|послезавтра)\b"
WEEK_AHEAD = re.compile(r"\bчерез\s+(?:одну\s+)?неделю\b")
CLOCK = re.compile(r"\b(в|до|к)\s+(\d{1,2})(?::([0-5]\d))?(?:\s+(утра|дня|вечера|ночи))?\b(?![:.\d])", re.I)
DURATION = re.compile(
    r"\b(полчаса|(?:один\s+)?час(?:у|ик)?|[1-9]\d*(?:[.,]\d+)?\s*(?:час(?:ов|а|у)?|ч|минут[уы]?|мин))\b",
    re.I,
)
CLOCK_DURATION = re.compile(r"\b(?:длительность(?:ю)?|продолжительность(?:ю)?|длится)"
                            r"\s*[:=]?\s*(\d{1,2}):([0-5]\d)\b(?![:.\d])", re.I)
ADD_COMMAND = re.compile(r"^(?:пожалуйста,?\s+)?(?:добавь|запиши|запланируй|поставь|создай)\s+", re.I)
TITLE_DATE = re.compile(rf"(?:^|\b(?:в|на)\s+)(?:{WEEKDAY.pattern}|{RELATIVE}|{DATE_TOKEN})", re.I)
PRIORITY_NOTE = re.compile(r"(?:это\s+)?(?:(?:очень\s+)?важно|нужно|можно(?:\s+отложить)?|"
                           r"необязательно|срочно|обязательно)")
HOUR_WORDS = {
    word: hour for hour, words in enumerate((
        "ноль нуля", "один одного час часа", "два двух", "три трех", "четыре четырех",
        "пять пяти", "шесть шести", "семь семи", "восемь восьми", "девять девяти",
        "десять десяти", "одиннадцать одиннадцати", "двенадцать двенадцати",
    )) for word in words.split()
}
HOUR_TOKEN = "(?:" + "|".join(HOUR_WORDS) + ")"
WORD_CLOCK = re.compile(r"\b(в|до|к)\s+(" + HOUR_TOKEN + r")(?:\s+час(?:а|ов)?)?\b", re.I)
QUALIFIED_CLOCK = re.compile(rf"\bна\s+(?=(?:\d{{1,2}}|{HOUR_TOKEN})(?:\s+час(?:а|ов)?)?"
                             r"\s+(?:утра|дня|вечера|ночи)\b)", re.I)


@dataclass(frozen=True)
class DatedTask:
    title: str
    date: str
    start: str | None = None
    deadline: str | None = None
    minutes: int | None = None
    priority: int = 2
    difficulty: int | None = None


def resolve_day(text: str, today: date) -> date | None:
    text = normalized(text)
    explicit = re.search(DATE_TOKEN, text)
    if explicit:
        raw = explicit[0]
        try:
            if "-" in raw:
                return date.fromisoformat(raw)
            day, month, *year = map(int, raw.split("."))
            candidate = date(year[0] if year else today.year, month, day)
            if not year and candidate < today:
                candidate = candidate.replace(year=today.year + 1)
            return candidate
        except ValueError:
            return None
    relative = re.search(RELATIVE, text)
    if relative:
        return today + timedelta(days={"сегодня": 0, "завтра": 1, "послезавтра": 2}[relative[0]])
    if WEEK_AHEAD.search(text):
        return today + timedelta(days=7)
    weekday = WEEKDAY.search(text)
    if weekday:
        number = weekdays(weekday[0])[0]
        offset = (number - today.weekday()) % 7
        if re.search(r"следующ\w*\s+(?:недел\w*|" + re.escape(weekday[0]) + ")", text):
            offset = 7 - today.weekday() + number
        return today + timedelta(days=offset)
    return None


def clauses(text: str) -> list[str]:
    return [part.strip(" ,.!?") for part in re.split(
        r"[,;](?!\d)|[.!?](?=\s+\D|$)|\n+|\s+а\s+", text
    ) if part.strip(" ,.!?")]


def clock_text(text: str) -> str:
    text = QUALIFIED_CLOCK.sub("в ", text)
    text = WORD_CLOCK.sub(lambda match: f"{match[1]} {HOUR_WORDS[normalized(match[2])]}", text)
    return re.sub(r"(\b(?:в|до|к)\s+\d{1,2})\s+час(?:а|ов)?(?=\s+(?:утра|дня|вечера|ночи)\b)",
                  r"\1", text, flags=re.I)


def timing(text: str) -> dict:
    text = clock_text(normalized(text))
    values = {}
    for match in CLOCK.finditer(text):
        marker, raw_hour, minute, part = match.groups()
        hour = int(raw_hour)
        if part in {"дня", "вечера"} and hour < 12:
            hour += 12
        if part in {"утра", "ночи"} and hour == 12:
            hour = 0
        if hour < 24:
            values["start" if marker == "в" else "deadline"] = f"{hour:02d}:{minute or '00'}"
    if duration := CLOCK_DURATION.search(text):
        length = int(duration[1]) * 60 + int(duration[2])
        if 1 <= length <= 1440:
            values["minutes"] = length
        return values
    without_clock = CLOCK.sub(" ", text)
    compound = compound_hour_minutes(without_clock)
    if compound is not None:
        values["minutes"] = compound
        return values
    duration = DURATION.search(without_clock)
    if duration:
        amount = duration[0].replace(",", ".")
        numeric = re.match(r"\d+(?:\.\d+)?", amount)
        if numeric:
            length = round(float(numeric[0]) * (60 if "ч" in amount else 1))
            if 1 <= length <= 1440:
                values["minutes"] = length
        else:
            values["minutes"] = 30 if amount == "полчаса" else 60
    return values


def priority_hint(text: str) -> int | None:
    text = normalized(text)
    explicit = re.search(
        r"\b(высок\w*|средн\w*|низк\w*)\s+(?:приоритет\w*|важност\w*)"
        r"|\b(?:приоритет\w*|важност\w*)\s*(?:[:=—-]\s*|(?:[^,.;!?]+?\s+)?на\s+)?"
        r"(высок\w*|средн\w*|низк\w*)", text
    )
    if explicit:
        return {"выс": 3, "сре": 2, "низ": 1}[(explicit[1] or explicit[2])[:3]]
    if re.search(r"\b(?:не\s+(?:очень\s+)?важно|неважно|можно\s+отложить|если\s+успею|необязательно)\b", text):
        return 1
    if re.search(r"\b(?:очень\s+важн(?:о|ая|ую|ой|ым)|важно|обязательно|срочно)\b", text):
        return 3
    if re.search(r"\bнужно\b", text):
        return 2
    if re.search(r"\bможно\b", text) and not re.search(
        r"\b(?:если\s+можно|можно\s+(?:ли\s+)?(?:добавить|перенести|изменить|показать|удалить|сдвинуть))\b", text
    ):
        return 1
    return None


def _words(text: str) -> list[str]:
    stop = {"хочу", "надо", "нужно", "давай", "лучше", "время", "времени", "перенеси", "сегодня",
            "завтра", "послезавтра", "следующую", "следующий", "измени", "изменить", "сдвинь",
            "важность", "приоритет", "длительность", "удали", "поставь", "сделай"}
    text = WEEKDAY.sub("", normalized(text))
    return [word for word in re.findall(r"[а-яa-z]{3,}", text) if word not in stop]


def _match_score(left: str, right: str) -> int:
    left_words = _words(left)
    right_words = _words(right)
    return max((
        size for a in left_words for b in right_words
        for size in range(3, min(len(a), len(b)) + 1)
        if any(a[i:i + size] in b for i in range(len(a) - size + 1))
    ), default=0)


def unique_target(text: str, tasks: list[DatedTask]) -> int | None:
    scores = [_match_score(text, task.title) for task in tasks]
    if scores and (best := max(scores)) and scores.count(best) == 1:
        return scores.index(best)
    if len(tasks) == 1:
        return 0
    return None


def is_calendar_context(text: str) -> bool:
    text = normalized(text).strip()
    if re.match(r"^(?:так|но|вообще|уточнение)\b", text):
        text = re.sub(r"^.*?(?=\b(?:сегодня|завтра|послезавтра)\b)", "", text, count=1)
    match = re.fullmatch(r"(?:сегодня|завтра|послезавтра)\s*[-—:]?\s*(.+?)[. !]*", text)
    return bool(match and WEEKDAY.fullmatch(match[1]))


def clear_clock(text: str) -> bool:
    return bool(re.search(r"\b(?:без (?:времени|часов|указания времени)|убери время)\b", normalized(text)))


def wants_dated_plan(text: str) -> bool:
    clean = normalized(text)
    return bool(WEEKDAY.search(clean) or re.search(DATE_TOKEN, clean)
                or WEEK_AHEAD.search(clean) or CLOCK.search(clock_text(clean)))


def action_parts(text: str, today: date) -> list[tuple[int, str]]:
    parts = clauses(text)
    has_dates = any(resolve_day(part, today) for part in parts)
    return [
        (index, part) for index, part in enumerate(parts)
        if not is_calendar_context(part) and not clear_clock(part)
        and not PRIORITY_NOTE.fullmatch(normalized(part))
        and (not has_dates or resolve_day(part, today) or not timing(part))
    ]


def clean_action_title(text: str) -> str:
    command = ADD_COMMAND.match(text)
    if not command:
        return text
    title = TITLE_DATE.sub(" ", text[command.end():], count=1)
    title = re.sub(RELATIVE, " ", title, flags=re.I)
    title = re.sub(rf"(?:\bна\s+)?{WEEK_AHEAD.pattern}", " ", title, flags=re.I)
    title = CLOCK_DURATION.sub(" ", CLOCK.sub(" ", clock_text(title)))
    title = re.sub(rf"\b(?:на|длится|длительность(?:ю)?)\s+{DURATION.pattern}", " ", title, flags=re.I)
    return " ".join(title.split()).strip(" ,.!?:;")


def from_action_parts(text: str, today: date, actions: list) -> list[DatedTask]:
    parts = clauses(text)
    eligible = dict(action_parts(text, today))
    made = []
    used = set()
    for item in actions:
        if not isinstance(item, dict):
            continue
        index = item.get("clause")
        title = item.get("title")
        if type(index) is not int or index not in eligible or not isinstance(title, str):
            continue
        title = clean_action_title(" ".join(title.split()))[:80]
        if not title or not _match_score(title, parts[index]):
            continue
        day = resolve_day(parts[index], today)
        if day is None:
            day = next((found for part in reversed(parts[:index]) if (found := resolve_day(part, today))), today)
        key = (day, normalized(title))
        if key in used:
            continue
        used.add(key)
        difficulty = item.get("difficulty") if "сложност" in normalized(parts[index]) else None
        priority = priority_hint(parts[index])
        made.append((index, DatedTask(title[0].upper() + title[1:], day.isoformat(),
                                     priority=priority if priority is not None else 2,
                                     difficulty=difficulty if type(difficulty) is int and difficulty in (1, 2, 3) else None,
                                     **timing(parts[index]))))
    tasks = [task for _, task in made]
    action_indices = {index for index, _ in made}
    for index, part in enumerate(parts):
        if index in action_indices:
            continue
        values = timing(part)
        if (priority := priority_hint(part)) is not None:
            values["priority"] = priority
        if not values:
            continue
        target = unique_target(part, tasks)
        if target is not None:
            tasks[target] = replace(tasks[target], **values)
    return tasks


def revise_dated(tasks: list[DatedTask], text: str, today: date) -> list[DatedTask] | None:
    """Apply unambiguous follow-ups without generating new tasks."""
    if is_calendar_context(text):
        return tasks
    if clear_clock(text):
        named = [i for i, task in enumerate(tasks) if _match_score(text, task.title)]
        return [replace(task, start=None, deadline=None) if not named or i in named else task
                for i, task in enumerate(tasks)]
    text = normalized(text)
    values = timing(text)
    if (priority := priority_hint(text)) is not None:
        values["priority"] = priority
    explicit_edit = re.search(r"\b(?:перенеси|исправь|поставь|лучше|вместо|сдвинь)\b", text)
    if explicit_edit or (values and not re.search(r"\b(?:добавь|еще|хочу|нужно|надо)\b", text)):
        target = unique_target(text, tasks)
        if target is not None and (explicit_edit or _match_score(text, tasks[target].title) or not _words(text)):
            if day := resolve_day(text, today):
                values["date"] = day.isoformat()
            if values:
                result = list(tasks)
                result[target] = replace(tasks[target], **values)
                return result
    return None


def date_label(day: str) -> str:
    parsed = date.fromisoformat(day)
    return f"{WEEK_NAMES[parsed.weekday()].capitalize()}, {parsed:%d.%m.%Y}"


def overlaps_dated(task: DatedTask, row) -> bool:
    if task.start is None or row["start"] is None:
        return False
    start = datetime.fromisoformat(f"{task.date}T{task.start}")
    other = datetime.fromisoformat(f"{row['day']}T{row['start']}")
    if start == other:
        return True
    if start < other:
        return task.minutes is not None and start + timedelta(minutes=task.minutes) > other
    return row["minutes"] is not None and other + timedelta(minutes=row["minutes"]) > start
