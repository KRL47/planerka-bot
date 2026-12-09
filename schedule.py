"""Calendar rules, local occurrences, and overlap checks for the 30-day planner."""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import date, datetime, time, timedelta

from planner import to_min

DAYS = ("Пн", "Вт", "Ср", "Чт", "Пт", "Сб", "Вс")
WEEKDAY = re.compile(
    r"\b(понедельник(?:ам|[ауеи])?|пн|вторник(?:ам|[ауеи])?|вт|сред[ауые]|средам|ср|"
    r"четверг(?:ам|[ауеи])?|чт|пятниц(?:ам|[ауые])|пт|суббот(?:ам|[ауые])|сб|воскресень(?:ям|[еяю])|вс)\b"
)
REPEAT = re.compile(r"кажд\w*\s+(?:день|недел\w*|\d+\s+дн\w*|будн\w*|"
                    r"понедельник|вторник|сред\w*|четверг|пятниц\w*|суббот\w*|воскресень\w*)"
                    r"|ежеднев|еженедел|через день|по\s+(?:будням|выходным|воскресеньям|"
                    r"понедельникам|вторникам|средам|четвергам|пятницам|субботам)")
CLOCK = re.compile(r"\b(?:в\s+)?(\d{1,2}):(\d{2})\b|\bв\s+(\d{1,2})(?:\s+(утра|дня|вечера|ночи))?\b")


def normalized(text: str) -> str:
    text = text.casefold().replace("ё", "е")
    for wrong, right in {"кажды": "каждый", "вечра": "вечера", "утрa": "утра", "трени": "тренировки",
                         "часик": "час", "воскр": "воскресенье"}.items():
        text = re.sub(rf"\b{wrong}\b", right, text)
    return text


def compound_hour_minutes(text: str) -> int | None:
    match = re.search(
        r"\bчас\s+([0-5]?\d)\b"
        r"(?:\s*мин(?:ут[уы]?)?\b|(?=\s*(?:$|[,.!?;](?!\d)|кажд\w*\b)))",
        text,
    )
    return 60 + int(match[1]) if match else None


def weekdays(text: str) -> list[int]:
    prefixes = ("п", "вт", "ср", "ч", "пя", "сб", "вс")
    found = set()
    for match in WEEKDAY.finditer(text):
        word = match[0]
        if word.startswith("суб"):
            found.add(5)
        elif word.startswith("вос"):
            found.add(6)
        elif word.startswith("втор"):
            found.add(1)
        else:
            found.add(next(i for i in (4, 1, 2, 3, 5, 6, 0) if word.startswith(prefixes[i])))
    return sorted(found)


def explicit_clock(text: str) -> tuple[str | None, str | None]:
    matches = list(CLOCK.finditer(text))
    if not matches:
        return None, None
    h, m, bare, part = matches[-1].groups()
    hour, minute = (int(h), int(m)) if h else (int(bare), 0)
    if not h and not part and 1 <= hour <= 12:
        morning, evening = (0, 12) if hour == 12 else (hour, hour + 12)
        return None, f"Какое время начала: {morning:02d}:00 или {evening:02d}:00? Напиши в формате ЧЧ:ММ."
    if part in {"дня", "вечера"} and hour < 12:
        hour += 12
    if part == "ночи" and hour == 12:
        hour = 0
    if hour > 23 or minute > 59:
        return None, "Какое время начала указать? Напиши его в формате ЧЧ:ММ."
    return f"{hour:02d}:{minute:02d}", None


@dataclass
class Rule:
    title: str
    start_date: str
    start_time: str
    minutes: int
    frequency: str
    interval: int = 1
    weekdays: list[int] = field(default_factory=list)
    exclude_weekdays: list[int] = field(default_factory=list)
    exclude_dates: list[str] = field(default_factory=list)
    weekday_times: dict[str, str] = field(default_factory=dict)
    difficulty: int | None = None
    priority: int = 2


@dataclass(frozen=True)
class Occurrence:
    day: date
    start: str
    minutes: int

    @property
    def starts_at(self) -> datetime:
        return datetime.combine(self.day, time.fromisoformat(self.start))

    @property
    def ends_at(self) -> datetime:
        return self.starts_at + timedelta(minutes=self.minutes)


def occurrences(rule: Rule, first_day: date, now: datetime) -> list[Occurrence]:
    """The model supplies only the rule. All calendar arithmetic is local."""
    origin = date.fromisoformat(rule.start_date)
    origin_week = origin - timedelta(days=origin.weekday())
    excluded = set(rule.exclude_dates)
    local_now = now.replace(tzinfo=None)
    result = []
    for offset in range(30):
        day = first_day + timedelta(days=offset)
        elapsed = (day - origin).days
        weekday = day.weekday()
        if elapsed < 0 or weekday in rule.exclude_weekdays or day.isoformat() in excluded:
            continue
        if rule.weekdays and weekday not in rule.weekdays:
            continue
        if rule.frequency == "once" and elapsed != 0:
            continue
        if rule.frequency == "daily" and elapsed % rule.interval:
            continue
        if rule.frequency == "weekly" and (day - origin_week).days // 7 % rule.interval:
            continue
        if rule.frequency == "weekly" and not rule.weekdays and weekday != origin.weekday():
            continue
        slot = Occurrence(day, rule.weekday_times.get(str(weekday), rule.start_time), rule.minutes)
        if slot.starts_at >= local_now:
            result.append(slot)
    return result


def overlaps(slot: Occurrence, rows) -> list:
    conflicts = []
    for row in rows:
        if not row["start"]:
            continue
        start = datetime.fromisoformat(f"{row['day']}T{row['start']}")
        if row["minutes"] is None:
            if slot.starts_at <= start < slot.ends_at:
                conflicts.append(row)
        elif start < slot.ends_at and start + timedelta(minutes=row["minutes"]) > slot.starts_at:
            conflicts.append(row)
    return conflicts


def suggestion(slot: Occurrence, rows) -> str | None:
    for minute in range(to_min(slot.start) + 15, 1441 - slot.minutes, 15):
        candidate = Occurrence(slot.day, f"{minute // 60:02d}:{minute % 60:02d}", slot.minutes)
        if not overlaps(candidate, rows):
            return candidate.start
    return None


def mentioned_dates(text: str, today: date) -> list[str]:
    result = []
    for value in re.findall(r"\b\d{4}-\d{2}-\d{2}\b|\b\d{1,2}\.\d{1,2}(?:\.\d{4})?\b", text):
        try:
            if "-" in value:
                result.append(date.fromisoformat(value).isoformat())
            else:
                day, month, *year = map(int, value.split("."))
                result.append(date(year[0] if year else today.year, month, day).isoformat())
        except ValueError:
            continue
    return result


def revise_rule(raw: dict, latest: str, today: date, previous: Rule | None,
                earlier: tuple[str, ...] = ()) -> tuple[Rule | None, str | None]:
    from dated_plan import CLOCK_DURATION, WEEK_AHEAD, clock_text, priority_hint, resolve_day, timing

    requests = [*earlier, latest] if previous is None else [latest]
    clauses = [re.split(r"\b(?:кроме|исключая)\b", normalized(text), maxsplit=1) for text in requests]
    base = " ".join(parts[0] for parts in clauses)
    exception = " ".join(parts[1] for parts in clauses if len(parts) == 2)
    skip_once = bool(re.search(r"\bпропусти(?:ть)?\b", base))
    values = vars(previous).copy() if previous else {}
    allowed = set(Rule.__dataclass_fields__)
    if not previous:
        values.update({key: value for key, value in raw.items() if key in allowed and value is not None})
    elif raw.get("title") and re.search(r"переименуй|назови|замени занятие", base):
        values["title"] = raw["title"]
    values["priority"] = priority_hint(base) or (previous.priority if previous else 2)
    clock_input = CLOCK_DURATION.sub(" ", clock_text(base))
    if previous is None and (not weekdays(base) or len(list(CLOCK.finditer(clock_input))) <= 1):
        values["weekday_times"] = {}
    stated_time, time_question = explicit_clock(clock_input)
    if time_question:
        return None, time_question
    override_days = weekdays(base) if previous and stated_time and re.search(
        r"лучше|вместо|перенеси|по\s+", base
    ) and "только" not in base else []
    frequency = values.get("frequency", "once")
    if frequency not in {"daily", "weekly", "once"}:
        frequency = "once"
    recurrence_change = re.search(r"кажд\w*\s+день|ежеднев|через день|каждые\s+(\d+)\s+дн", base)
    if recurrence_change:
        frequency = "daily"
        values["interval"] = int(recurrence_change[1]) if recurrence_change[1] else (2 if "через день" in base else 1)
        values["weekdays"] = []
    elif "будн" in base or "выходным" in base:
        frequency = "weekly"
        values["weekdays"] = list(range(5)) if "будн" in base else [5, 6]
    elif (weekly := re.search(r"каждые\s+(\d+)\s+недел", base)):
        frequency = "weekly"
        values["interval"] = int(weekly[1])
    elif weekdays(base) and not override_days and not skip_once and REPEAT.search(base):
        frequency = "weekly"
        values["weekdays"] = weekdays(base)
        values["interval"] = 1
    values["frequency"] = frequency
    interval = values.get("interval")
    values["interval"] = max(1, interval) if type(interval) is int else 1
    for name in ("weekdays", "exclude_weekdays"):
        days = values.get(name, [])
        values[name] = sorted({n for n in days if type(n) is int and 0 <= n < 7}) if isinstance(days, list) else []
    if exception:
        values["exclude_weekdays"] = sorted(set(values["exclude_weekdays"]) | set(weekdays(exception)))
        values["exclude_dates"] = sorted(set(values.get("exclude_dates") or []) | set(mentioned_dates(exception, today)))
    if "включая воскресень" in base or "и по воскресень" in base:
        values["exclude_weekdays"] = [n for n in values["exclude_weekdays"] if n != 6]

    resolved = mentioned_dates(base, today)
    relative = re.search(r"\b(сегодня|послезавтра|завтра)\b", base)
    from_weekday = re.search(r"\bс\s+(?!егодня)([а-я]+)", base)
    if skip_once:
        if not resolved and relative:
            offset = {"сегодня": 0, "завтра": 1, "послезавтра": 2}[relative[0]]
            resolved = [(today + timedelta(days=offset)).isoformat()]
        if not resolved and weekdays(base):
            resolved = [(today + timedelta(days=(weekdays(base)[0] - today.weekday()) % 7)).isoformat()]
        values["exclude_dates"] = sorted(set(values.get("exclude_dates") or []) | set(resolved))
    elif resolved:
        values["start_date"] = resolved[0]
    elif relative:
        values["start_date"] = (today + timedelta(days={"сегодня": 0, "завтра": 1, "послезавтра": 2}[relative[0]])).isoformat()
    elif WEEK_AHEAD.search(base):
        values["start_date"] = (today + timedelta(days=7)).isoformat()
    elif from_weekday and weekdays(from_weekday[1]):
        values["start_date"] = (today + timedelta(days=(weekdays(from_weekday[1])[0] - today.weekday()) % 7)).isoformat()
    elif previous is None and (first_weekday := re.search(rf"\b(?:в|во)\s+{WEEKDAY.pattern}", base)):
        values["start_date"] = resolve_day(first_weekday[0], today).isoformat()
    try:
        values["start_date"] = date.fromisoformat(values.get("start_date", today.isoformat())).isoformat()
    except (TypeError, ValueError):
        return None, "С какой даты начать? Напиши дату в формате ДД.ММ.ГГГГ."

    if previous and "во все дни" in base:
        values["weekday_times"] = {}
    if stated_time and override_days:
        values["weekday_times"] = {**(values.get("weekday_times") or {}),
                                   **{str(day): stated_time for day in override_days}}
    elif stated_time:
        values["start_time"] = stated_time
    start = values.get("start_time")
    if not isinstance(start, str) or not re.fullmatch(r"(?:[01]\d|2[0-3]):[0-5]\d", start):
        return None, "Во сколько начать? Напиши время в формате ЧЧ:ММ."
    overrides = values.get("weekday_times")
    values["weekday_times"] = {
        str(day): clock for day, clock in overrides.items()
        if str(day) in "0123456" and len(str(day)) == 1 and isinstance(clock, str)
        and clock != start and re.fullmatch(r"(?:[01]\d|2[0-3]):[0-5]\d", clock)
    } if isinstance(overrides, dict) else {}
    if (duration := timing(base).get("minutes")) is not None:
        values["minutes"] = duration
    minutes = values.get("minutes")
    if type(minutes) is not int or not 1 <= minutes <= 1440:
        return None, "Сколько длится одно занятие?"
    title = values.get("title")
    if isinstance(title, str) and previous is None:
        title = re.sub(rf"\b(?:в|во|по|с|кажд\w*)\s+{WEEKDAY.pattern}", " ", title, flags=re.I).strip(" ,.!?:;")
    if not isinstance(title, str) or not title.strip():
        return None, "Какое действие нужно добавить в расписание?"
    values["title"] = " ".join(title.split())[:80]
    match = re.search(r"\b(легк\w*|средн\w*|сложн\w*|тяжел\w*)\s*(?:сложност\w*)?\b", base)
    if match:
        values["difficulty"] = 1 if match[1].startswith("легк") else 2 if match[1].startswith("средн") else 3
    if values.get("difficulty") not in (1, 2, 3):
        values["difficulty"] = None
    excluded = values.get("exclude_dates")
    values["exclude_dates"] = [d for d in excluded if isinstance(d, str)] if isinstance(excluded, list) else []
    return Rule(**values), None
