"""Расписание на один день. Неразмещённые задачи остаются на выбранной дате."""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Optional

# важность -> (значок, название, награда за выполнение, штраф за пропуск)
PRIORITY = {
    3: ("🔴", "Высокая", 0.50, 1.00),
    2: ("🟡", "Средняя", 0.25, 0.25),
    1: ("🟢", "Низкая", 0.20, 0.00),
}
DIFFICULTY = {1: "Лёгкая", 2: "Средняя", 3: "Сложная"}
DAY_END_LIMIT = 24 * 60  # план не может заканчиваться позже полуночи


@dataclass
class Task:
    title: str
    priority: int = 2          # 1 – низкая, 2 – средняя, 3 – высокая
    minutes: int = 30          # оценка длительности
    deadline: Optional[str] = None  # "ЧЧ:ММ" или None
    day: int = 0               # 0 – сегодня, 1 – завтра

    difficulty: Optional[int] = None

    def to_dict(self) -> dict:
        return asdict(self)

    @staticmethod
    def from_dict(d: dict) -> "Task":
        return Task(**{k: d[k] for k in ("title", "priority", "minutes", "deadline", "day", "difficulty") if k in d})


@dataclass
class Slot:
    task: Task
    start: int  # минуты от начала суток
    end: int
    late: bool = False  # задача не успевает к своему сроку


@dataclass
class Plan:
    slots: list[Slot] = field(default_factory=list)
    postponed: list[Task] = field(default_factory=list)
    start: int = 0
    available: int = 0

    @property
    def busy(self) -> int:
        return sum(s.task.minutes for s in self.slots)


def to_min(hhmm: str) -> int:
    h, m = hhmm.split(":")
    return int(h) * 60 + int(m)


def fmt(minutes: int) -> str:
    return f"{minutes // 60:02d}:{minutes % 60:02d}"


def fmt_duration(minutes: int) -> str:
    h, m = divmod(minutes, 60)
    if h and m:
        return f"{h} ч {m} мин"
    return f"{h} ч" if h else f"{m} мин"


def _round_up(minutes: int, step: int = 5) -> int:
    return -(-minutes // step) * step


def build_plan(tasks: list[Task], day_start: str, day_minutes: int, now: Optional[int] = None,
               occupied: tuple[tuple[int, int], ...] = ()) -> Plan:
    """Формирует план на один день.

    day_start   – время начала рабочего дня пользователя ("09:00");
    day_minutes – сколько минут пользователь готов потратить на задачи;
    now         – текущее время в минутах (только для плана на сегодня).
    """
    start = to_min(day_start)
    day_end = min(start + day_minutes, DAY_END_LIMIT)
    if now is not None and now > start:
        start = min(_round_up(now), day_end)
    windows = []
    cursor = start
    for left, right in sorted(occupied):
        if left > cursor and cursor < day_end:
            windows.append((cursor, min(left, day_end)))
        cursor = max(cursor, right)
    if cursor < day_end:
        windows.append((cursor, day_end))
    available = sum(right - left for left, right in windows)

    # шаг 1: отбор по важности
    order = sorted(
        tasks,
        key=lambda t: (-t.priority, to_min(t.deadline) if t.deadline else DAY_END_LIMIT, t.minutes),
    )
    chosen, postponed, used = [], [], 0
    for t in order:
        if used + t.minutes <= available and any(b - a >= t.minutes for a, b in windows):
            chosen.append(t)
            used += t.minutes
        else:
            postponed.append(t)

    # шаг 2: расписание – сначала задачи со сроком (по сроку), затем по важности
    chosen.sort(key=lambda t: (to_min(t.deadline) if t.deadline else DAY_END_LIMIT, -t.priority))
    slots = []
    remaining = []
    # После фрагментации окон может остаться место для короткого дела.
    for task in chosen + postponed:
        for i, (left, right) in enumerate(windows):
            end = left + task.minutes
            if end <= right:
                slots.append(Slot(task, left, end, bool(task.deadline) and end > to_min(task.deadline)))
                windows[i] = (end, right)
                break
        else:
            remaining.append(task)
    slots.sort(key=lambda slot: slot.start)
    return Plan(slots=slots, postponed=remaining, start=start, available=available)


def recommend(rows, settings, now=None, carry=0):
    """Return suggested slots by persistent ID, without modifying saved tasks."""
    occupied = [(0, carry)] if carry else []
    flexible = {}
    for row in rows:
        if row["done"]:
            continue
        if row["start"]:
            start = to_min(row["start"])
            # An unknown end blocks the rest of the window conservatively.
            end = start + row["minutes"] if row["minutes"] else DAY_END_LIMIT
            occupied.append((start, end))
        elif row["minutes"]:
            flexible[row["id"]] = Task(row["title"], row["priority"], row["minutes"], row["deadline"])
    plan = build_plan(list(flexible.values()), settings["day_start"], settings["day_minutes"],
                      now, tuple(occupied))
    by_task = {id(slot.task): slot for slot in plan.slots}
    return {key: by_task.get(id(task)) for key, task in flexible.items()}
