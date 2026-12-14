"""ПЛАНЁРКА БОТ – интеллектуальный Telegram-бот для формирования ежедневного плана
на основе пользовательских приоритетов.

Пользователь пишет список дел свободным текстом, языковая модель выделяет задачи,
оценивает их важность и длительность, а алгоритм планировщика составляет расписание дня
с учётом свободного времени пользователя. За выполнение задач растёт рейтинг (★),
за невыполненные – снижается."""
import asyncio
from contextvars import ContextVar
import json
import logging
import os
import re
import sqlite3
from dataclasses import asdict, replace
from datetime import date, datetime, timedelta
from html import escape
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError
from uuid import uuid4

from aiogram import Bot, Dispatcher, F, Router
from aiogram.client.default import DefaultBotProperties
from aiogram.enums import ChatAction, ParseMode
from aiogram.exceptions import TelegramBadRequest, TelegramForbiddenError
from aiogram.filters import Command, CommandStart
from aiogram.fsm.context import FSMContext
from aiogram.fsm.storage.memory import SimpleEventIsolation
from aiogram.types import (BotCommand, CallbackQuery, InlineKeyboardButton, InlineKeyboardMarkup,
                           KeyboardButton, Message, ReplyKeyboardMarkup)
from dotenv import load_dotenv

import discussion
from planner import recommend
from ai import MAX_TEXT, AIParser, visible_text
from dated_plan import (DatedTask, clear_clock, date_label, is_calendar_context, overlaps_dated,
                        resolve_day, revise_dated, wants_dated_plan)
from db import DAILY_ONLY, MAX_RATING, Storage, change_restriction, unsettled_points
from planner import PRIORITY, Task, build_plan, fmt, fmt_duration, to_min
from schedule import DAYS, REPEAT, Rule, normalized, occurrences, overlaps, suggestion

load_dotenv()
TZ = ZoneInfo(os.getenv("TIMEZONE") or "Europe/Moscow")
chat_timezone = ContextVar("chat_timezone", default=TZ)
db = Storage(os.getenv("DB_PATH", "planerka.db"))
ai = AIParser(local_now=lambda: now())

BTN_PLAN, BTN_TODAY, BTN_TOMORROW = "🧠 Составить план", "Сегодня", "Завтра"
BTN_RATING, BTN_SETTINGS, BTN_HELP = "⭐ Рейтинг", "⚙️ Настройки", "ℹ️ Как пользоваться"
HELP_LABELS = {BTN_HELP, "ℹ️ Помощь"}
BTN_DISCUSS = "💬 Обсудить"
BTN_MONTH = "🗓 На 30 дней"
BTN_SCHEDULE = "📆 Расписание"
BUTTONS = {BTN_PLAN, BTN_TODAY, BTN_TOMORROW, BTN_RATING, BTN_SETTINGS, *HELP_LABELS, "📅 Сегодня", "🌅 Завтра", BTN_DISCUSS, BTN_MONTH, "Обсудить", BTN_SCHEDULE, "Расписание"}

router = Router()


# ───────────────────────── вспомогательные функции ─────────────────────────
def now() -> datetime:
    return datetime.now(chat_timezone.get())


def day_of(offset: int) -> date:
    return now().date() + timedelta(days=offset)


def stars(r: float) -> str:
    n = int(r + 0.5)
    return "★" * n + "☆" * (5 - n)


def main_kb() -> ReplyKeyboardMarkup:
    return ReplyKeyboardMarkup(keyboard=[
        [KeyboardButton(text=BTN_TODAY), KeyboardButton(text=BTN_TOMORROW)],
    ], resize_keyboard=True, input_field_placeholder="Напиши сообщение…")


def btn(text: str, data: str) -> InlineKeyboardButton:
    return InlineKeyboardButton(text=text, callback_data=data)


def plan_period(days):
    today = day_of(0)
    tomorrow = today + timedelta(days=1)
    dates = sorted({date.fromisoformat(day) for day in days} & {today, tomorrow})
    first, last = (dates[0], dates[-1]) if dates else (today, today)
    return "К плану дня", first, last


def plan_button(period):
    label, first, last = period
    return btn(label, f"cal:{first.isoformat()}:{last.isoformat()}:0")


async def show(msg: Message, text: str, kb=None, edit: bool = False):
    """Редактирует сообщение, а если это невозможно – отправляет новое."""
    if edit:
        try:
            await msg.edit_text(text, reply_markup=kb)
            return
        except TelegramBadRequest as error:
            if "message is not modified" in str(error).casefold():
                return
        except Exception:
            pass
    await msg.answer(text, reply_markup=kb)


# ───────────────────────── черновик плана ─────────────────────────
def day_is_over(u) -> bool:
    """Рабочее время пользователя на сегодня уже закончилось."""
    n = now()
    return n.hour * 60 + n.minute >= min(to_min(u["day_start"]) + u["day_minutes"], 24 * 60)


def move_to_tomorrow_if_late(uid: int, tasks: list[Task]) -> list[str]:
    """Вечером задачи «на сегодня» планируются на завтра, иначе план на сегодня получился бы пустым."""
    u = db.ensure_user(uid)
    if not day_is_over(u) or not any(t.day == 0 for t in tasks):
        return []
    for t in tasks:
        t.day = 1
    end = fmt(min(to_min(u["day_start"]) + u["day_minutes"], 24 * 60 - 1))
    return [f"рабочее время на сегодня закончилось ({end}), задачи запланированы на завтра"]


def draft_plans(uid: int, new: list[Task]):
    """Строит планы для дней, к которым относятся новые задачи (вместе с уже запланированными)."""
    u = db.ensure_user(uid)
    n = now()
    plans = []
    for off in (0, 1):
        day_new = [t for t in new if t.day == off]
        if not day_new:
            continue
        d = day_of(off)
        existing = db.open_tasks(uid, d.isoformat())
        plan = build_plan(existing + day_new, u["day_start"], u["day_minutes"],
                          n.hour * 60 + n.minute if off == 0 else None, db.occupied(uid, d))
        plans.append((off, d, plan, len(existing)))
    return plans


def slot_line(s) -> str:
    t = s.task
    dl = f" (до {t.deadline})" if t.deadline else ""
    warn = " ⚠️ не успевает к сроку" if s.late else ""
    return f"{fmt(s.start)}–{fmt(s.end)} {PRIORITY[t.priority][0]} {escape(visible_text(t.title))}{dl}{warn}"


def draft_view(uid: int, new: list[Task], source_label: str, warnings: list[str]):
    head = "<b>Всё верно?</b>"
    if source_label:
        head += f" · {escape(source_label)}"
    parts = [head]
    for off, d, plan, existed in draft_plans(uid, new):
        name = "📅 Сегодня" if off == 0 else "🌅 Завтра"
        parts.append(f"\n<b>{name}, {d:%d.%m}</b> · доступно {fmt_duration(plan.available)}, "
                     f"занято {fmt_duration(plan.busy)}")
        if existed:
            parts.append(f"<i>учтено ранее запланированных задач: {existed}</i>")
        parts += [slot_line(s) for s in plan.slots] or ["— нет свободного времени"]
        if plan.postponed:
            parts.append("➡️ Не помещается, переносится на следующий день: " +
                         ", ".join(f"{PRIORITY[t.priority][0]} {escape(visible_text(t.title))}" for t in plan.postponed))
    for w in warnings:
        parts.append(f"⚠️ {escape(visible_text(w))}")
    label, _, _ = plan_period([day_of(task.day).isoformat() for task in new])
    rows = [[btn("Да, добавить", "ds")], [btn(label, "dc")]]
    return "\n".join(parts), InlineKeyboardMarkup(inline_keyboard=rows)


async def load_draft(state: FSMContext):
    data = await state.get_data()
    if not data.get("draft"):
        return None, None
    return [Task.from_dict(x) for x in data["draft"]], data


# ───────────────────────── план дня ─────────────────────────
MENU_PAGE_SIZE = 12
DAY_PRIORITIES = {3: "Очень важно", 2: "Нужно", 1: "Можно"}


def daily_lines(rows, *, first=1, suggestions=None):
    for number, task in enumerate(rows, first):
        title = escape(visible_text(task["title"])[:75])
        when = task["start"] or "без времени"
        if task["start"] and task["minutes"] is not None:
            end = to_min(task["start"]) + task["minutes"]
            when += f"–{fmt(end % 1440)}" + (" (+1 день)" if end >= 1440 else "")
        if suggestions and task["id"] in suggestions:
            slot = suggestions[task["id"]]
            when = "нет свободного окна"
            if slot:
                when = f"предлагаю {fmt(slot.start)}–{fmt(slot.end)}"
                if slot.late:
                    when += " (после срока)"
        duration = f" · {fmt_duration(task['minutes'])}" if task["minutes"] is not None else ""
        deadline = f" · до {task['deadline']}" if task["deadline"] else ""
        status = "✅ выполнено" if task["done"] else "⬜ не выполнено"
        yield f"{number}. {title} · {when}{duration}{deadline} · {DAY_PRIORITIES[task['priority']]} · {status}"


def day_points(rows):
    earned = sum(unsettled_points(task) for task in rows if task["done"])
    missed = sum(unsettled_points(task) for task in rows if not task["done"])
    text = f"К итогу в 00:00 · за выполненные {earned:+.2f} ★"
    if missed:
        text += f" · возможное списание {missed:+.2f} ★"
    return text


def plan_view(uid: int, off: int, page=0):
    day = day_of(off)
    return daily_plan(day, off, db.tasks(uid, day.isoformat()), page, uid=uid)


def daily_plan(day, off, rows, page=0, *, uid):
    suggestions = {}
    if any(not r["done"] and not r["start"] and r["minutes"] for r in rows):
        moment = now()
        current = moment.hour * 60 + moment.minute + int(bool(moment.second or moment.microsecond))
        previous = db.tasks(uid, (day - timedelta(days=1)).isoformat())
        carry = max((to_min(r["start"]) + r["minutes"] - 1440 for r in previous
                     if r["start"] and r["minutes"] and not r["done"]), default=0)
        settings = db.ensure_user(uid)
        suggestions = recommend(rows, settings, current if off == 0 else None, max(0, carry))
    label = "сегодня" if off == 0 else "завтра"
    page = min(page, max(0, (len(rows) - 1) // MENU_PAGE_SIZE))
    first = page * MENU_PAGE_SIZE
    lines = [f"<b>План на {label}</b> · {day:%d.%m.%Y}",
             *daily_lines(rows[first:first + MENU_PAGE_SIZE], first=first + 1, suggestions=suggestions)]
    if suggestions:
        end = min(1440, to_min(settings["day_start"]) + settings["day_minutes"])
        lines.append(f"Рекомендации на {settings['day_start']}–{fmt(end)} · /settings. Время пересчитывается при просмотре.")
        if any(r["start"] and not r["minutes"] and not r["done"] for r in rows):
            lines.append("У дела без длительности неизвестен конец. После его начала свободные окна не предлагаю.")
    if not rows:
        lines.append("Дел нет.")
    elif off == 0:
        lines.extend(["", day_points(rows)])
    keyboard = [[btn("Добавить дело", f"menu:add:{off}:{day.isoformat()}")]]
    if (off == 1 and rows) or (off == 0 and any(not task["done"] for task in rows)):
        label = "Отметить выполненным" if off == 0 else "Убрать дело"
        keyboard.append([btn(label, f"menu:select:{off}:{day.isoformat()}")])
    if off == 0 and any(task["done"] for task in rows):
        keyboard.append([btn("Снять отметку", f"menu:undo:0:{day.isoformat()}")])
    navigation = page_buttons(page, len(rows), f"mview:{off}")
    if navigation:
        keyboard.append(navigation)
    keyboard.append([btn("Назад", "menu:home")])
    return "\n".join(lines), InlineKeyboardMarkup(inline_keyboard=keyboard)


def page_buttons(page, count, prefix):
    return [btn(label, f"{prefix}:{destination}") for destination, label in
            ((page - 1, "◀"), (page + 1, "▶")) if 0 <= destination * MENU_PAGE_SIZE < count]


@router.callback_query(F.data.regexp(r"^mview:[01]:\d+$"), F.message.chat.type == "private")
async def cb_menu_page(cb: CallbackQuery, state: FSMContext):
    _, off, page = cb.data.split(":")
    await state.update_data(menu=None)
    await cb.answer()
    await show(cb.message, *plan_view(cb.from_user.id, int(off), int(page)), edit=True)


def rating_text(uid: int, *, snapshot=None) -> str:
    r, total, done = snapshot if snapshot is not None else (db.ensure_user(uid)["rating"], *db.stats(uid))
    rules = "\n".join(f"{ic} {DAY_PRIORITIES[priority]}: +{award:.2f} / "
                      f"{f'−{penalty:.2f}' if penalty else '0'} ★"
                      for priority, (ic, _, award, penalty) in PRIORITY.items())
    today = db.tasks(uid, day_of(0).isoformat())
    closing_note = "Рейтинг обновляется в 00:00 по твоему часовому поясу."
    if today:
        closing_note += "\n" + day_points(today)
    if last := db.latest_day_report(uid):
        day = date.fromisoformat(last["day"])
        closing_note += f"\nПоследний итог {day:%d.%m.%Y} · {last['delta']:+.2f} ★"
    return (f"⭐ <b>Рейтинг: {r:.2f} / {MAX_RATING:.1f}</b>\n{stars(r)}\n\n"
            f"{closing_note}\n\n"
            f"Всего задач: {total}\nВыполнено: {done}\n\n"
            f"<b>Правила</b> (за выполнение / за пропуск)\n{rules}")


@router.message(Command("week"), F.chat.type == "private")
async def cmd_week(m: Message):
    await m.answer(DAILY_ONLY, reply_markup=main_kb())



def settings_view(uid: int):
    u = db.ensure_user(uid)
    text = (f"⚙️ <b>Настройки</b>\n\nНачало рабочего интервала: <b>{u['day_start']}</b>\n"
            f"Длительность: <b>{fmt_duration(u['day_minutes'])}</b>\n\n"
            "В этом интервале подбираю время для дел без начала. Интервал помогает разобрать запись вроде «на два на час», если в него попадает "
            "только один вариант времени.\n"
            f"Часовой пояс: <b>{escape(chat_timezone.get().key)}</b>. Изменить его можно через /timezone.")
    starts = ["07:00", "08:00", "09:00", "10:00", "12:00"]
    mins = [120, 240, 360, 480, 600]
    kb = InlineKeyboardMarkup(inline_keyboard=[
        [btn(("• " if s == u["day_start"] else "") + s, f"st:{s}") for s in starts],
        [btn(("• " if m == u["day_minutes"] else "") + f"{m // 60} ч", f"dm:{m}") for m in mins],
    ])
    return text, kb


HELP = (
    "<b>Как пользоваться Планёркой</b>\n\n"
    "<b>Открыть план</b>\n"
    "Нажми «Сегодня» или «Завтра». Можно написать «Что сегодня?» или «Что у меня завтра?». "
    "Для каждого дела показаны номер, время, важность и отметка выполнения.\n\n"
    "<b>Добавить дело</b>\n"
    "Открой нужный день → «Добавить дело». Введи название и время, например 20:00, "
    "или нажми «Без времени». Если указал начало, бот спросит, сколько длится дело. "
    "Можно выбрать «Пропустить». Затем выбери «Очень важно», «Нужно» или «Можно». "
    "Проверь черновик и нажми «Да, добавить» или «Нет». "
    "До сохранения можно уточнить время, например «А давай на три», если в черновике было 14:00.\n\n"
    "<b>Подобрать время</b>\n"
    "На вопрос о начале напиши «на 45 минут» или выбери длительность. В плане появится "
    "рекомендация с учётом важности и свободных окон. Настройки интервала — /settings.\n\n"
    "<b>Сегодня</b>\n"
    "Нажми «Отметить выполненным» и выбери номер. У выполненного дела появится ✅. "
    "Если ошибся, выбери «Снять отметку» и номер дела до полуночи. "
    "Название, время и важность сохранённых дел на сегодня защищены от правок.\n\n"
    "<b>Завтра</b>\n"
    "Для удаления выбери «Убрать дело» → номер → «Да, удалить» или «Нет». "
    "Чтобы изменить дело, напиши, например, «Измени время завтрашней тренировки на 16:00» "
    "и подтверди черновик.\n\n"
    "<b>Рейтинг</b>\n"
    "/rating показывает текущий рейтинг и баллы к итогу дня. Начисления и списания "
    "применяются в 00:00 по твоему часовому поясу. Для настройки введи /timezone Europe/Moscow."
)


# ───────────────────────── обработчики ─────────────────────────
@router.message(CommandStart())
async def cmd_start(m: Message, state: FSMContext):
    await state.clear()
    r = db.ensure_user(m.from_user.id)["rating"]
    await m.answer(
        f"👋 Привет! Я <b>Планёрка</b>. Выбери «Сегодня» или «Завтра», чтобы открыть план и добавить дела.\n\nТвой рейтинг: <b>{r:.2f}</b> {stars(r)}",
        reply_markup=main_kb())
    await m.answer("В справке есть шаги для добавления, удаления и отметки дел.", reply_markup=InlineKeyboardMarkup(
        inline_keyboard=[[btn(BTN_HELP, "help:examples")]]
    ))


@router.message(Command("plan"))
@router.message(F.text == BTN_PLAN)
async def cmd_plan(m: Message, state: FSMContext):
    await state.update_data(menu=None)
    await m.answer("Выбери «Сегодня» или «Завтра», затем нажми «Добавить дело».", reply_markup=main_kb())


@router.message(Command("discuss", "new_discussion"))
@router.message(F.text.in_({BTN_DISCUSS, "Обсудить"}))
async def cmd_discuss(m: Message, state: FSMContext):
    if m.chat.type != "private":
        await m.answer("Обсуждение доступно в личном чате с ботом.")
        return
    uid = m.from_user.id
    new = bool(m.text and m.text.startswith("/new_discussion"))
    if new:
        db.clear_dialog_context(uid, m.chat.id)
        await state.update_data(recent_chat=[], menu=None)
    db.set_discussion(uid, True, new=new)
    await state.update_data(month=None if new else (await state.get_data()).get("month"), month_edit=False)
    old = db.dated_plan(uid)
    if old and not old[2] and not db.changes(uid, m.chat.id):
        db.set_discussion(uid, True, new=True)
        db.set_changes(uid, discussion.payload("add", after=old[1]))
    prompt = "Начнём заново. О чём поговорим?" if new else "О чём поговорим или что запланируем?"
    current = db.changes(uid, m.chat.id)
    if current and current[1]["op"] != "question":
        if card := change_card(uid, m.chat.id, current[0]):
            await show(m, *card)
            return
    await m.answer(prompt)


@router.callback_query(F.data == "discussion_new", F.message.chat.type == "private")
async def cb_new_discussion(cb: CallbackQuery, state: FSMContext):
    db.clear_dialog_context(cb.from_user.id, cb.message.chat.id)
    db.set_discussion(cb.from_user.id, True, new=True)
    await state.update_data(month=None, month_edit=False, recent_chat=[])
    await cb.answer()
    await cb.message.answer("💬 Новое обсуждение. Расскажи, какую задачу или цель хочешь обсудить.")


def dated_lines(tasks: list[DatedTask], *, metadata=False) -> list[str]:
    lines = []
    for day in sorted({task.date for task in tasks}):
        lines.append(f"\n<b>{date_label(day)}</b>")
        for task in tasks:
            if task.date != day:
                continue
            details = []
            if task.start:
                if task.minutes:
                    end = to_min(task.start) + task.minutes
                    details.append(f"{task.start}–{fmt(end % 1440)}" + (" (+1 день)" if end >= 1440 else ""))
                else:
                    details.append(f"начало в {task.start}")
            if task.deadline:
                details.append(f"до {task.deadline}")
            if task.minutes is not None:
                details.append(fmt_duration(task.minutes))
            if not details:
                details.append("без времени")
            if metadata:
                details.append(f"Важность: {DAY_PRIORITIES[task.priority]}")
            lines.append(f"• {escape(visible_text(task.title))} · {' · '.join(details)}")
    return lines


def dated_preview(uid: int, tasks: list[DatedTask]) -> str:
    lines = ["<b>Всё верно?</b>", *dated_lines(tasks, metadata=True)]
    days = [date.fromisoformat(task.date) for task in tasks]
    existing = db.calendar_rows(uid, min(days), max(days)) if days else []
    conflicts = [
        f"• {escape(visible_text(task.title))} — {escape(visible_text(row['title']))}, "
        f"{date.fromisoformat(row['day']):%d.%m} в {row['start']}"
        for task in tasks for row in existing if overlaps_dated(task, row)
    ]
    if conflicts:
        lines.extend(["\n<b>Пересечения с существующими делами</b>", *conflicts[:10]])
    return "\n".join(lines)


def dated_confirmation(uid, revision, tasks):
    label, _, _ = plan_period([task.date for task in tasks])
    body = dated_preview(uid, tasks)
    if len(body) > 3900:
        body = body[:3900].rsplit("\n", 1)[0] + "\n…"
    return body, InlineKeyboardMarkup(inline_keyboard=[
        [btn("Да, добавить", f"dated:save:{revision}")],
        [btn(label, f"dated:back:{revision}")],
    ])


async def answer_discussion(m: Message, *, dated: bool = False):
    uid = m.from_user.id
    text = m.text.strip()[:MAX_TEXT]
    if not text:
        await m.answer("Напиши задачу, вопрос или цель.")
        return
    today = day_of(0)
    current = db.dated_plan(uid)
    previous = current[1] if current else []
    revised = revise_dated(previous, text, today) if previous else None
    if current and current[2] and (dated or revised is not None):
        await m.answer("Этот план уже в расписании. Напиши, что добавить или изменить.")
        return

    tasks = previous
    try:
        if is_calendar_context(text):
            answer = f"Сегодня {date_label(today.isoformat()).lower()}."
        elif clear_clock(text):
            tasks = revised if revised is not None else previous
            answer = "Убрала время начала и дедлайны." if tasks else "В обсуждении пока нет задач."
        elif revised is not None:
            tasks = revised
            answer = "Обновила план."
        elif dated:
            await m.bot.send_chat_action(m.chat.id, ChatAction.TYPING)
            found = await ai.dated_actions(text, today)
            if not found:
                await m.answer("Какое действие нужно добавить? Напиши задачу и нужный день.")
                return
            tasks = list(previous)
            for task in found:
                same = next((index for index, old in enumerate(tasks)
                             if old.title.casefold() == task.title.casefold() and old.date == task.date), None)
                if same is None:
                    tasks.append(task)
                else:
                    tasks[same] = task
            answer = "План составлен."
        else:
            await m.bot.send_chat_action(m.chat.id, ChatAction.TYPING)
            answer, suggestions = await ai.discuss(text, today)
            if suggestions and not previous:
                tasks = suggestions
    except Exception as error:
        logging.warning("Не удалось обработать обсуждение: %s", type(error).__name__)
        await m.answer("Помощник сейчас не ответил. Попробуй ещё раз.")
        return

    body = escape(visible_text(answer))
    if tasks and not (current and current[2]):
        tasks = tasks[:15]
        revision = db.set_dated_plan(uid, tasks)
        if dated or revised is not None or not is_calendar_context(text):
            await show(m, *dated_confirmation(uid, revision, tasks))
            return
    await m.answer(body)


@router.callback_query(F.data.regexp(r"^dated:(?:(?:show|save|back):[a-f0-9]{16}|(?:level|prio):[a-f0-9]{16}:\d{1,2})$"),
                       F.message.chat.type == "private")
async def cb_dated_plan(cb: CallbackQuery):
    _, action, revision, *args = cb.data.split(":")
    uid = cb.from_user.id
    current = db.dated_plan(uid)
    if not current or current[0] != revision:
        await cb.answer("План изменился. Открой его под последним ответом.", show_alert=True)
        return
    if current[2]:
        await cb.answer("Этот план уже в расписании.")
        return
    if action != "back" and any(item.date not in {day_of(0).isoformat(), day_of(1).isoformat()} for item in current[1]):
        await cb.answer(DAILY_ONLY, show_alert=True)
        return
    if action == "back":
        if not db.cancel_dated_plan(uid, revision):
            await cb.answer("Этот черновик уже обработан.")
            return
        _, first, last = plan_period([task.date for task in current[1]])
        await cb.answer()
        await show(cb.message, *calendar_view(uid, first=first, last=last), edit=True)
        return
    if action in {"show", "prio", "level"}:
        tasks = current[1]
        if action == "prio":
            index = int(args[0])
            if not 0 <= index < len(tasks):
                await cb.answer("Задача не найдена")
                return
            tasks[index] = replace(tasks[index], priority=tasks[index].priority % 3 + 1)
            revision = db.set_dated_plan(uid, tasks)
        await cb.answer()
        await show(cb.message, *dated_confirmation(uid, revision, tasks), edit=action != "show")
        return
    moment = now()
    status, count = db.save_dated_plan(uid, revision, chat_id=cb.message.chat.id, stamp=int(moment.timestamp()),
                                      today=lambda: now().date())
    if status != "added":
        await cb.answer("Это уже есть в расписании." if status in {"saved", "duplicate"} else "Открой обновлённый план.")
        return
    await cb.answer("Добавлено в расписание")
    period = plan_period([task.date for task in current[1]])
    result = f"✅ Добавлено задач: {count}."
    if count == 1:
        result = "✅ Добавлено в расписание\n" + "\n".join(dated_lines(current[1]))
    await show(cb.message, result,
               InlineKeyboardMarkup(inline_keyboard=[[plan_button(period)]]), edit=True)


async def active_menu_input(m: Message, state: FSMContext):
    draft = (await state.get_data()).get("menu")
    return {"draft": draft} if draft and draft["step"] != "pick" else False


@router.message(F.chat.type == "private", F.text, ~F.text.startswith("/"), active_menu_input)
async def on_menu_text(m: Message, state: FSMContext, draft: dict):
    if len(m.text.strip()) > MAX_TEXT:
        await m.answer(f"Сообщение длиннее {MAX_TEXT} символов. Напиши короче.")
        return
    await menu_text(m, state, draft)


@router.message(Command("today"))
@router.message(F.text.in_({BTN_TODAY, "📅 Сегодня"}))
async def cmd_today(m: Message, state: FSMContext = None):
    if state:
        await state.update_data(menu=None)
    await show(m, *plan_view(m.from_user.id, 0))


@router.message(Command("tomorrow"))
@router.message(F.text.in_({BTN_TOMORROW, "🌅 Завтра"}))
async def cmd_tomorrow(m: Message, state: FSMContext = None):
    if state:
        await state.update_data(menu=None)
    await show(m, *plan_view(m.from_user.id, 1))


@router.message(Command("rating"))
@router.message(F.text == BTN_RATING)
async def cmd_rating(m: Message):
    await m.answer(rating_text(m.from_user.id))


@router.message(Command("settings"))
@router.message(F.text == BTN_SETTINGS)
async def cmd_settings(m: Message):
    await show(m, *settings_view(m.from_user.id))


@router.message(Command("help"))
@router.message(F.text.in_(HELP_LABELS))
async def cmd_help(m: Message):
    await m.answer(HELP)


@router.callback_query(F.data == "help:examples")
async def cb_help(cb: CallbackQuery):
    await cb.answer()
    if isinstance(cb.message, Message):
        await cmd_help(cb.message)


def month_calendar(uid: int, draft: dict):
    rule = Rule(**draft["rule"])
    first = date.fromisoformat(draft["first"])
    slots = occurrences(rule, first, now())
    last = first + timedelta(days=29)
    existing = db.calendar_rows(uid, first, last)
    conflicts, already = {}, set()
    for slot in slots:
        collisions = overlaps(slot, existing)
        if any(row["fixed"] and row["day"] == slot.day.isoformat() and row["start"] == slot.start
               and row["minutes"] == slot.minutes and row["title"].casefold() == rule.title.casefold()
               for row in collisions):
            already.add(slot)
        elif collisions:
            conflicts[slot] = collisions
        existing.append({"day": slot.day.isoformat(), "start": slot.start, "minutes": slot.minutes,
                         "title": rule.title, "fixed": 0})
    return rule, first, last, slots, conflicts, already, existing


def month_view(uid: int, draft: dict, page: int):
    rule, first, last, slots, conflicts, already, existing = month_calendar(uid, draft)
    monday = first - timedelta(days=first.weekday())
    pages = (last - monday).days // 7 + 1
    page = max(0, min(page, pages - 1))
    week_start = monday + timedelta(weeks=page)
    week_end = week_start + timedelta(days=6)
    lines = [
        f"<b>Всё верно?</b> · план на 30 дней · {first:%d.%m}–{last:%d.%m.%Y}",
        f"{escape(visible_text(rule.title))} · Всего занятий: <b>{len(slots)}</b>",
        f"Важность: {DAY_PRIORITIES[rule.priority]}",
        f"\n<b>Неделя {page + 1}/{pages} · {max(first, week_start):%d.%m}–{min(last, week_end):%d.%m}</b>",
    ]
    for slot in slots:
        if not week_start <= slot.day <= week_end:
            continue
        end = slot.ends_at.strftime("%H:%M")
        after_midnight = " (+1 день)" if slot.ends_at.date() != slot.day else ""
        line = f"{DAYS[slot.day.weekday()]} {slot.day:%d.%m} · {slot.start}–{end}{after_midnight}"
        if slot in already:
            line += " · уже в плане"
        elif slot in conflicts:
            names = ", ".join(visible_text(row["title"]) for row in conflicts[slot])[:85]
            alternative = suggestion(slot, existing)
            line += f" · ⚠️ {escape(names)}"
            line += f". Свободно с {alternative}" if alternative else ". Измени время или пропусти занятие"
        lines.append(line)
    if len(lines) == 4:
        lines.append("Занятий на этой неделе нет.")
    if conflicts:
        lines.append(f"\nКонфликтов: {len(conflicts)}. Можно исправить время или сохранить только свободные занятия.")
    prefix = f"mo:{draft['id']}"
    buttons = [[btn("◀️", f"{prefix}:page:{page - 1}")] if page else [],
               [btn("▶️", f"{prefix}:page:{page + 1}")] if page + 1 < pages else []]
    rows = [buttons[0] + buttons[1]] if any(buttons) else []
    if conflicts:
        rows.append([btn("Добавить только свободные занятия", f"{prefix}:skip:{page}")])
    else:
        rows.append([btn("Да, добавить", f"{prefix}:save:{page}")])
    rows.append([btn("Исправить", f"{prefix}:edit:{page}"), btn("К плану недели", f"{prefix}:cancel:{page}")])
    return "\n".join(lines), InlineKeyboardMarkup(inline_keyboard=rows)


@router.message(Command("month"))
@router.message(F.text == BTN_MONTH)
async def cmd_month(m: Message, state: FSMContext):
    await m.answer(DAILY_ONLY, reply_markup=main_kb())


@router.callback_query(F.data.regexp(r"^(?:ms:|mo:)"), F.message.chat.type == "private")
async def cb_month_disabled(cb: CallbackQuery):
    await cb.answer(DAILY_ONLY, show_alert=True)


def calendar_view(uid, page=0, first=None, last=None, *, remember_in=None):
    body, keyboard, _ = calendar_card(uid, page, first, last, remember_in=remember_in)
    return body, keyboard


def calendar_card(uid, page=0, first=None, last=None, *, remember_in=None):
    today = day_of(0)
    tomorrow = today + timedelta(days=1)
    first = first or today
    last = last or first
    if first < today or last > tomorrow or first > last:
        return DAILY_ONLY, None, []
    start = min(first + timedelta(days=page), last)
    rows = db.tasks(uid, start.isoformat())
    if remember_in is not None:
        db.remember_tasks(uid, remember_in, [row["id"] for row in rows], int(now().timestamp()))
        if len(rows) == 1:
            db.clear_clarification(uid, remember_in)
    body, keyboard = daily_plan(start, (start - today).days, rows, uid=uid)
    return body, keyboard, rows


async def calendar_report(body, operation, count, tasks, alternative, *, outcomes=(), rating=None):
    heading, separator, details = body.partition("\n")
    fields = ("title", "day", "start", "minutes", "deadline", "priority", "done")
    facts = {"operation": operation, "count": count,
             "tasks": [{field: task[field] for field in fields} for task in tasks[:8]]}
    if outcomes:
        facts["rating_changes"] = [{"status": status, "delta": delta, "rating": rating, "title": title}
                                   for status, delta, rating, title in outcomes[:8]]
    if rating is not None:
        score, _, done = rating
        facts.update(rating=score, completed=done)
    report = await ai.calendar_report(facts, (heading, alternative))
    if report is None:
        return body
    body = report["heading"] + separator + details
    if len(tasks) > 1 and (index := report["highlight"]) is not None:
        task = tasks[index]
        date_and_time = f"{date.fromisoformat(task['day']):%d.%m}" + (f" в {task['start']}" if task["start"] else "")
        body += f"\nВ фокусе · {escape(visible_text(task['title']))} · {date_and_time}"
    return body


async def answer_rating_report(m, uid):
    snapshot = (db.ensure_user(uid)["rating"], *db.stats(uid))
    body = rating_text(uid, snapshot=snapshot)
    alternative = body.partition("\n")[0].replace("Рейтинг", "Твой рейтинг")
    await m.answer(await calendar_report(body, "rating", snapshot[1], [], alternative, rating=snapshot))


@router.message(Command("schedule"))
@router.message(F.text.in_({BTN_SCHEDULE, "Расписание"}))
async def cmd_schedule(m: Message):
    await show(m, *calendar_view(m.from_user.id, remember_in=m.chat.id if m.chat.type == "private" else None))


@router.callback_query(F.data.regexp(r"^cal:\d{4}-\d{2}-\d{2}:\d{4}-\d{2}-\d{2}:\d$"),
                       F.message.chat.type == "private")
async def cb_calendar(cb: CallbackQuery):
    _, first, last, page = cb.data.split(":")
    await cb.answer()
    await show(cb.message, *calendar_view(cb.from_user.id, int(page),
                                         date.fromisoformat(first), date.fromisoformat(last),
                                         remember_in=cb.message.chat.id), edit=True)


async def answer_calendar_discussion(m: Message, state: FSMContext | None = None):
    uid = m.from_user.id
    chat_id = m.chat.id
    text = m.text.strip()[:MAX_TEXT]
    moment = now()
    stamp = int(moment.timestamp())
    try:
        recent = (await state.get_data()).get("recent_chat", []) if state else []
        recent = [turn for turn in recent if stamp - 900 < turn["stamp"] <= stamp][-3:]
        current = db.changes(uid, m.chat.id)
        if current and (current[1]["op"] == "question" or current[1].get("chat_id", chat_id) != chat_id):
            current = None
        clarification = db.clarification(uid, chat_id, stamp)
        await m.bot.send_chat_action(m.chat.id, ChatAction.TYPING)
        clean = normalized(text)
        follow_up = discussion.FOLLOW_UP_CLOCK.fullmatch(clean)
        clock_phrase = follow_up[1] if follow_up else None
        missing = clarification["missing"] if clarification else None
        if missing == "time" and clock_phrase and discussion.EXACT_CLOCK.fullmatch(clock_phrase):
            text = clock_phrase
            clock_phrase = None
        exact_clock = discussion.EXACT_CLOCK.fullmatch(clean)
        draft = db.changes(uid, chat_id, stamp=stamp) if clock_phrase or exact_clock else None
        add_draft = draft and draft[1]["op"] == "add"
        if exact_clock and (missing == "context_clock" or (not missing and add_draft)):
            clock_phrase = clean
        parts = discussion.command_parts(text)
        if len(parts) > 1:
            remembered = db.remembered_task(uid, chat_id, stamp)
            rows = discussion.calendar(db, uid, moment.date())
            answer, proposed, read = await discussion.plan_batch(ai, parts, rows, moment,
                                                               remembered["id"] if remembered else None)
        elif lookup := discussion.task_lookup(clean):
            rows = discussion.calendar(db, uid, moment.date())
            await discussion.intent(ai, text, rows)
            found = discussion.targets(lookup[1], moment.date(), rows, {"intent": "list"}, series=False)
            if len(found) == 1:
                task = found[0]
                db.remember_tasks(uid, chat_id, [task["id"]], stamp)
                db.clear_clarification(uid, chat_id)
                lines = dated_lines([discussion.item(task)], metadata=True)
                body = "\n".join(["<b>Найденное дело</b>", *lines])
                await m.answer(await calendar_report(body, "lookup", 1, [task], "<b>Дело из расписания</b>"))
                return
            answer = "Какую задачу показать? Укажи её название и дату."
            proposed = discussion.question_payload(text, "restate")
            read = False
        elif clock_phrase:
            read = False
            if add_draft:
                current = draft
                tasks = current[1]["after"]
                if len(tasks) != 1 or current[1].get("series"):
                    await m.answer("Какое дело в черновике перенести? Укажи его название и дату.")
                    return
                task = tasks[0]
                if task["date"] < moment.date().isoformat():
                    await m.answer("Дата в черновике уже прошла. Укажи новую дату для задачи.")
                    return
                start = discussion.follow_up_start(clock_phrase, task["start"])
                if start is None:
                    await m.answer("Какое время начала поставить? Напиши, например, «на 15:00».")
                    return
                answer = "Проверь, всё верно?"
                proposed = {**current[1], "after": [{**task, "start": start}]}
            else:
                task = db.remembered_task(uid, chat_id, stamp)
                if not task or task["day"] < moment.date().isoformat() or missing not in {None, "context_clock"}:
                    answer = "Какую задачу изменить? Укажи её название, дату и новое время."
                    proposed = discussion.question_payload(text, "restate")
                elif start := await discussion.contextual_time(ai, text, clock_phrase, task):
                    if start == task["start"]:
                        db.clear_clarification(uid, chat_id)
                        db.remember_tasks(uid, chat_id, [task["id"]], stamp)
                        await m.answer("У задачи уже стоит это время.")
                        return
                    updated = replace(discussion.item(task), start=start)
                    answer = f"Изменить начало «{task['title']}» на {start}?"
                    proposed = discussion.payload("edit", [task], [updated], context_task_id=task["id"])
                else:
                    answer = "Какое время начала поставить? Напиши, например, «на 15:00»."
                    proposed = discussion.question_payload(text, "context_clock", task["id"])
        else:
            rows = discussion.calendar(db, uid, moment.date())
            if discussion.refers_to_last(clean):
                remembered = db.remembered_task(uid, chat_id, stamp)
                rows = [remembered] if remembered and remembered["day"] >= moment.date().isoformat() else []
            work_window = None
            if discussion.SHORT_ADD_HOUR.search(text):
                settings = db.ensure_user(uid)
                work_window = to_min(settings["day_start"]), settings["day_minutes"]
            answer, proposed, read = await discussion.plan_turn(
                ai, text, rows, current[1] if current else None, moment, clarification,
                history=[{"user": turn["user"], "assistant": turn["assistant"]} for turn in recent],
                work_window=work_window,
            )
            if proposed and proposed["op"] in {"edit", "delete", "complete", "undo"} and discussion.refers_to_last(clean):
                proposed["context_task_id"] = proposed["before"][0]["id"]
        if proposed and proposed["op"] == "menu_help":
            await m.answer(answer, reply_markup=main_kb())
            return
        if proposed and proposed["op"] == "rating":
            await answer_rating_report(m, uid)
            return
        if proposed and proposed["op"] == "bulk_delete_request":
            await m.answer("Укажи завтрашнее дело, которое нужно удалить.")
            return
        if proposed and proposed["op"] == "chat":
            answer = visible_text(answer)[:1800]
            await m.answer(escape(answer))
            if state:
                await state.update_data(recent_chat=[*recent[-2:], {
                    "user": text[:500], "assistant": answer[:600], "stamp": stamp,
                }])
            return
        if proposed is not None and proposed["op"] == "question":
            db.invalidate_changes(uid, chat_id)
            db.set_clarification(uid, chat_id, proposed["command"], proposed["missing"], stamp)
            if proposed["task_id"] is not None and proposed["missing"] != "context_clock":
                db.remember_tasks(uid, chat_id, [proposed["task_id"]], stamp)
            await m.answer(escape(answer))
            return
        if proposed is not None and (reason := change_restriction(proposed, now().date())):
            await m.answer(reason)
            return
        if not read and proposed is not None:
            db.clear_clarification(uid, chat_id)
        if proposed is not None:
            proposed = {**proposed, "chat_id": chat_id}
            if proposed["op"] in {"edit", "delete"} and "context_task_id" not in proposed:
                db.remember_tasks(uid, chat_id, [row["id"] for row in proposed["before"]], stamp)
        revision = current[0] if current and proposed == current[1] else None
        if proposed is not None and revision is None:
            db.set_discussion(uid, True)
            revision = db.set_changes(uid, proposed, stamp=stamp)
        if read:
            requested = resolve_day(text, moment.date())
            if re.search(r"недел|месяц|30 дней", clean) and not requested:
                await m.answer(DAILY_ONLY)
                return
            body, keyboard, rows = calendar_card(uid, first=requested, last=requested, remember_in=chat_id)
            if body == DAILY_ONLY:
                await m.answer(body)
                return
            heading = body.partition("\n")[0]
            body = await calendar_report(body, "list", len(rows), rows, f"🗓 {heading}")
        elif revision and (current is None or proposed != current[1] or answer == "Проверь, всё верно?"):
            card = change_card(uid, chat_id, revision)
            if card is None:
                await m.answer("Расписание изменилось. Повтори запрос.")
                return
            body, keyboard = card
        else:
            body, keyboard = escape(visible_text(answer)[:1800]), None
        await m.answer(body, reply_markup=keyboard)
    except sqlite3.Error:
        await m.answer("Не удалось прочитать или сохранить черновик в расписании. Попробуй ещё раз.")
    except Exception as error:
        db.invalidate_changes(uid, chat_id)
        logging.warning("Разбор календаря %s / %s: %s", ai.provider, ai.model, type(error).__name__)
        await m.answer("Помощник не смог разобрать запрос. Попробуй уточнить, какое дело и на какую дату.")


def change_preview(change, existing):
    if change["op"] == "batch":
        lines = ["<b>Применить команды по порядку?</b>"]
        for index, step in enumerate(change["steps"], 1):
            lines.extend([f"\n{index}.", *change_preview(step, existing)])
        return lines
    old = change["before"]
    tasks = [DatedTask(**task) for task in change["after"]]
    action = change["op"]
    question = {"add": "Всё верно?", "edit": "Применить изменения?", "delete": "Удалить из расписания?",
                "complete": "Отметить выполненной?", "undo": "Отменить отметку о выполнении?"}[action]
    lines = [f"<b>{question}</b>"]
    if len(old or tasks) > 1:
        lines.append(f"Дел: {len(old or tasks)}")
    if action == "edit":
        lines.extend(["\n<b>Было</b>", *dated_lines([discussion.item(row) for row in old], metadata=True), "\n<b>Станет</b>"])
    lines.extend(dated_lines(tasks if action in {"add", "edit"} else [discussion.item(row) for row in old], metadata=True))
    target_ids = {row["id"] for row in old}
    conflicts = [f"• {escape(visible_text(row['title']))} · {date.fromisoformat(row['day']):%d.%m} в {row['start']}"
                 for row in existing if row["id"] not in target_ids
                 and any(overlaps_dated(task, row) for task in tasks)]
    if conflicts:
        lines.extend(["\n<b>Пересечения с существующими делами</b>", *conflicts[:10]])
    return lines


def change_period(change):
    dates = [task["date"] for task in change["after"]] or [row["day"] for row in change["before"]]
    return plan_period(dates)


def change_card(uid, chat_id, revision, *, compact=True):
    opened = db.preview_changes(uid, revision, chat_id=chat_id)
    if not opened:
        return None
    change, token, tasks = opened
    if change.get("bulk_delete") or change_restriction(change, now().date()):
        return None
    operation = change["op"]
    if operation == "question":
        return None
    if operation == "delete" and change.get("menu_number") is not None:
        task, = change["before"]
        title = escape(task["title"])
        return (f"Удалить дело №{change['menu_number']} «{title}» из плана на завтра?",
                InlineKeyboardMarkup(inline_keyboard=[[
                    btn("Да, удалить", f"chg:apply:{revision}:{token}"),
                    btn("Нет", f"chg:cancel:{revision}"),
                ]]))
    lines = change_preview(change, tasks)
    labels = {"add": "Да, добавить", "edit": "Да, изменить", "delete": "Подтвердить удаление",
              "complete": "Да, выполнено", "undo": "Снять отметку", "batch": "Применить все команды"}
    confirm = [btn(labels[operation], f"chg:apply:{revision}:{token}")]
    if operation == "delete":
        keyboard = [confirm + [btn("Отмена", f"chg:cancel:{revision}")]]
    else:
        keyboard = [confirm, [btn("Отменить черновик", f"chg:back:{revision}")]]
    if operation == "add" and len(change["after"]) == 1:
        priority = change["after"][0]["priority"]
        keyboard.insert(0, [
            btn(("✓ " if level == priority else "") + label, f"chg:priority:{revision}:{level}")
            for level, label in DAY_PRIORITIES.items()
        ])
    if not compact:
        return lines, InlineKeyboardMarkup(inline_keyboard=keyboard)
    body = ""
    for line in lines:
        if len(body) + len(line) > 3400:
            body += "\n…"
            keyboard.insert(-1, [btn("Все детали", f"chg:show:{revision}")])
            break
        body += ("\n" if body else "") + line
    return body, InlineKeyboardMarkup(inline_keyboard=keyboard)


async def show_changes(cb, revision):
    card = change_card(cb.from_user.id, cb.message.chat.id, revision, compact=False)
    if card is None:
        await cb.answer("План или задачи изменились. Повтори запрос, чтобы проверить свежий результат.",
                        show_alert=True)
        return
    await cb.answer()
    lines, keyboard = card
    chunk, size = [], 0
    for line in lines:
        if size + len(line) > 3500:
            await cb.message.answer("\n".join(chunk))
            chunk, size = [], 0
        chunk.append(line)
        size += len(line) + 1
    await cb.message.answer("\n".join(chunk), reply_markup=keyboard)


@router.callback_query(
    F.data.regexp(r"^chg:(?:show|apply|cancel|back|level|priority|prio|diff):[a-f0-9]{16}(?::[a-f0-9]{1,16})?$"),
    F.message.chat.type == "private",
)
async def cb_changes(cb: CallbackQuery):
    _, action, revision, *args = cb.data.split(":")
    uid = cb.from_user.id
    try:
        if action == "show":
            await show_changes(cb, revision)
            return
        if action in {"prio", "diff", "level", "priority"}:
            current = db.changes(uid, cb.message.chat.id)
            if not current or current[0] != revision or current[1].get("chat_id", cb.message.chat.id) != cb.message.chat.id:
                await cb.answer("Открой актуальный план.", show_alert=True)
                return
            change = current[1]
            tasks = change["after"]
            index = int(args[0]) if args and args[0].isdigit() else -1
            if action == "prio":
                if not 0 <= index < len(tasks):
                    await cb.answer("Задача не найдена.", show_alert=True)
                    return
                priority = tasks[index]["priority"] % 3 + 1
                for task in tasks if change.get("series") else [tasks[index]]:
                    task["priority"] = priority
                if change.get("rule"):
                    change["rule"]["priority"] = priority
                await show_changes(cb, db.set_changes(uid, change, stamp=int(now().timestamp())))
                return
            if action == "priority":
                if change["op"] != "add" or len(tasks) != 1 or index not in DAY_PRIORITIES:
                    await cb.answer("Выбери важность в черновике добавления.")
                    return
                if tasks[0]["priority"] == index:
                    await cb.answer()
                    return
                tasks[0]["priority"] = index
                if change.get("rule"):
                    change["rule"]["priority"] = index
                revision = db.set_changes(uid, change, stamp=int(now().timestamp()))
            # Old difficulty buttons refresh the card without changing the draft.
            card = change_card(uid, cb.message.chat.id, revision)
            if card is None:
                await cb.answer("Расписание изменилось. Повтори запрос.", show_alert=True)
                return
            await cb.answer()
            await show(cb.message, *card, edit=True)
            return
        moment = now()
        status, count, applied = db.finish_changes(
            uid, revision, args[0] if args else "", cancel=action in {"cancel", "back"},
            earliest=moment.replace(tzinfo=None),
            chat_id=cb.message.chat.id, stamp=int(moment.timestamp()), local_clock=now,
        )
    except sqlite3.Error:
        await cb.answer("Ошибка записи SQLite. Изменения не сохранены. Можно повторить подтверждение.",
                        show_alert=True)
        return
    if status == "restricted":
        await cb.answer(applied, show_alert=True)
        return
    if status == "stale":
        await cb.answer("План уже обработан или расписание изменилось. Проверь свежий предпросмотр.",
                        show_alert=True)
        return
    await cb.answer()
    if applied.get("menu_number") is not None:
        await show(cb.message, *plan_view(uid, 1), edit=True)
        return
    if action == "back":
        _, first, last = change_period(applied)
        await show(cb.message, *calendar_view(uid, first=first, last=last), edit=True)
        return
    messages = {"add": f"✅ Добавлено задач: {count}.", "edit": f"✅ Изменено задач: {count}.",
                "delete": f"✅ Удалено задач: {count}.", "cancelled": "Действие отменено."}
    messages.update(batch="✅ Команды применены.", complete="Отметка проверена.", undo="Отметка проверена.")
    result = messages[status]
    for event, delta, rating, title in applied.get("outcomes", []):
        label = {"completed": "Выполнена, баллы войдут в итог дня", "already_done": "Уже выполнена", "undone": "Отметка снята",
                 "already_open": "Отметки уже нет"}[event]
        result += f"\n{label} · {escape(title)} · {delta:+.2f} ★ · рейтинг {rating:.2f}"
    if status == "add" and count == 1:
        result = "✅ Добавлено в расписание\n" + "\n".join(dated_lines([DatedTask(**applied["after"][0])]))
    if status == "edit":
        after = [DatedTask(**task) for task in applied["after"]]
        moves = sorted({(old["day"], task.date) for old, task in zip(applied["before"], after)
                        if old["day"] != task.date})
        if moves:
            result += "\nПеренос: " + "; ".join(
                f"{date.fromisoformat(old):%d.%m.%Y} → {date.fromisoformat(new):%d.%m.%Y}"
                for old, new in moves
            )
    if status != "cancelled":
        alternatives = {
            "add": "✅ Задача в расписании" if count == 1 else f"✅ В расписание добавлено задач: {count}.",
            "edit": f"✅ Обновлено задач: {count}.",
            "delete": f"✅ Из расписания удалено задач: {count}.",
            "batch": "✅ Все подтверждённые команды применены.",
            "complete": "Результат отметки о выполнении",
            "undo": "Результат отмены отметки",
        }
        result = await calendar_report(result, status, count, applied["report_rows"], alternatives[status],
                                       outcomes=applied["outcomes"])
    await show(cb.message, result, InlineKeyboardMarkup(inline_keyboard=[[plan_button(change_period(applied))]]),
               edit=True)
    if status in {"complete", "undo", "batch", "add", "delete"}:
        _, first, last = change_period(applied)
        await show(cb.message, *calendar_view(uid, first=first, last=last))
    if status == "edit":
        dates = sorted({date.fromisoformat(task.date) for task in after}
                       | {date.fromisoformat(old) for old, _ in moves})
        if len(dates) <= 2:
            for day in dates:
                await show(cb.message, *calendar_view(uid, first=day, last=day))
        else:
            await show(cb.message, *calendar_view(uid, first=dates[0], last=dates[-1]))


def menu_cancel(draft):
    return [btn("Нет", f"menu:no:{draft['token']}")]


def menu_preview(draft):
    task = draft["task"]
    label = "сегодня" if draft["off"] == 0 else "завтра"
    day = date.fromisoformat(task["date"])
    when = task["start"] or "без времени"
    duration = f" · {fmt_duration(task['minutes'])}" if task["minutes"] is not None else ""
    body = (f"Добавить это дело в план на {label}?\n\n"
            f"<b>{day:%d.%m.%Y}</b>\n{escape(task['title'])} · {when}{duration}\n"
            f"Важность: {DAY_PRIORITIES[task['priority']]}")
    return body, InlineKeyboardMarkup(inline_keyboard=[
        [btn("Да, добавить", f"menu:yes:{draft['token']}"), *menu_cancel(draft)],
    ])


async def menu_model_time(text):
    if not ai.enabled:
        return None
    content = await ai._complete([
        {"role": "system", "content": (
            "Разбери только время начала и явно названную длительность. Верни JSON "
            'с полями start (ЧЧ:ММ или null) и minutes (целое или null). '
            '«вечером в восемь» — 20:00. «с восьми до девяти вечера» — 20:00 и 60 минут. '
            "Если время неоднозначно, верни start=null. Без длительности или диапазона minutes=null."
        )},
        {"role": "user", "content": text},
    ], max_tokens=120, json_example={"start": "20:00", "minutes": None})
    model = json.loads(content)
    if not isinstance(model, dict) or set(model) != {"start", "minutes"}:
        return None
    start, minutes = model["start"], model["minutes"]
    if (not isinstance(start, str) or not re.fullmatch(r"(?:[01]\d|2[0-3]):[0-5]\d", start)
            or minutes is not None and (type(minutes) is not int or not 1 <= minutes <= 1440)):
        return None
    clean = normalized(text)
    if "minutes" not in discussion.timing(clean) and not re.search(r"\bс\s+.+\s+до\s+", clean):
        minutes = None
    return start, minutes


def duration_answer(text):
    value = normalized(text).removeprefix("на ").strip()
    if len(value) > 60:
        return None
    if value == "полтора часа":
        return 90
    if re.fullmatch(r"[0-9]{1,4}", value):
        minutes = int(value)
    elif clock := re.fullmatch(r"(\d{1,2}):([0-5]\d)", value):
        minutes = int(clock[1]) * 60 + int(clock[2])
    elif parts := re.fullmatch(r"(?:([0-9]{1,2})\s*(?:час(?:а|ов)?|ч)|час)\s*"
                               r"([0-5]?\d)(?:\s*(?:минут[уы]?|мин))?", value):
        minutes = int(parts[1] or 1) * 60 + int(parts[2])
    elif discussion.DURATION.fullmatch(value):
        return discussion.timing(value).get("minutes")
    else:
        return None
    return minutes if 1 <= minutes <= 1440 else None


async def menu_text(m, state, draft):
    text = m.text.strip()
    task = draft["task"]
    step = draft["step"]
    if step == "title":
        if not text or len(text) > 80:
            await m.answer("Напиши название дела длиной до 80 символов.")
            return
        task["title"] = text
        draft["step"] = "time"
        await state.update_data(menu=draft)
        await m.answer("Во сколько начать? Напиши время, например 20:00.\n\n"
                       "Хочешь, чтобы я подобрал время? Выбери длительность ниже или напиши «на 45 минут».",
                       reply_markup=InlineKeyboardMarkup(inline_keyboard=[
            [btn(f"{n} мин", f"menu:auto{n}:{draft['token']}") for n in (15, 30, 60)],
            [btn("Без времени", f"menu:none:{draft['token']}")], menu_cancel(draft),
        ]))
        return
    if step == "duration":
        minutes = duration_answer(text)
        if minutes is None:
            await m.answer("Напиши длительность, например «45 минут», «час» или «1 час 30 минут».")
            return
        task["minutes"] = minutes
        draft["token"] = uuid4().hex[:12]
        draft["step"] = "priority"
        await state.update_data(menu=draft)
        await show_menu_priority(m, draft)
        return
    if step == "priority":
        hint = ""
        try:
            raw = await ai._complete([
                {"role": "system", "content": "Предложи важность дела от 1 до 3 и дай короткую причину без инструкций. JSON priority и reason."},
                {"role": "user", "content": json.dumps({"title": task["title"], "answer": text}, ensure_ascii=False)},
            ], max_tokens=120, json_example={"priority": 2, "reason": "Срок гибкий."})
            result = json.loads(raw)
            if type(result.get("priority")) is int and result["priority"] in DAY_PRIORITIES and isinstance(result.get("reason"), str):
                hint = f"Я бы предложил «{DAY_PRIORITIES[result['priority']]}». {escape(result['reason'][:160])}\n"
        except Exception as error:
            logging.info("Подсказка важности: %s", type(error).__name__)
        await show_menu_priority(m, draft, hint)
        return
    if step not in {"time", "confirm"}:
        await m.answer("Выбери дело кнопкой с номером.")
        return
    clean = normalized(text)
    clock_input = clean.removeprefix("начать в ").removeprefix("в ") if step == "time" else clean
    result = None
    if step == "time" and clean == "без времени":
        result = (None, None)
    elif step == "time" and (duration := re.fullmatch(r"(?:на )?(\d{1,4}) *(минуты?|минуту|минут|мин|час|часа|часов|ч)", clean)):
        minutes = int(duration[1]) * (60 if duration[2].startswith("ч") else 1)
        if 1 <= minutes <= 1440:
            result = (None, minutes)
    elif discussion.EXACT_CLOCK.fullmatch(clock_input):
        result = (clock_input.zfill(5), None)
    elif follow := discussion.FOLLOW_UP_CLOCK.fullmatch(clean):
        if start := discussion.follow_up_start(follow[1], task["start"]):
            result = (start, None)
    elif step == "time":
        try:
            result = await menu_model_time(text)
        except Exception as error:
            logging.info("Разбор времени в меню: %s", type(error).__name__)
    if result is None:
        await m.answer("Укажи время в формате ЧЧ:ММ, например 20:00.")
        return
    task["start"] = result[0]
    if step == "time":
        task["minutes"] = result[1]
        if task["start"] and task["minutes"] is None:
            draft["step"] = "duration"
            await state.update_data(menu=draft)
            await m.answer("Сколько длится дело? Выбери длительность или напиши свою, например «45 минут».",
                           reply_markup=InlineKeyboardMarkup(inline_keyboard=[
                               [btn(f"{n} мин", f"menu:dur{n}:{draft['token']}") for n in (15, 30, 60)],
                               [btn("Пропустить", f"menu:skip:{draft['token']}")], menu_cancel(draft),
                           ]))
            return
        draft["step"] = "priority"
        await state.update_data(menu=draft)
        await show_menu_priority(m, draft)
    else:
        draft["token"] = uuid4().hex[:12]
        await state.update_data(menu=draft)
        await show(m, *menu_preview(draft))


async def show_menu_priority(m, draft, hint=""):
    task = draft["task"]
    details = [escape(task["title"])]
    if task["start"]:
        details.append(task["start"])
    if task["minutes"] is not None:
        details.append(f"{task['minutes']} мин")
    summary = " · ".join(details)
    await m.answer(f"{summary}\n{hint}Насколько важное дело?", reply_markup=InlineKeyboardMarkup(inline_keyboard=[
        [btn(label, f"menu:p{priority}:{draft['token']}") for priority, label in DAY_PRIORITIES.items()],
        menu_cancel(draft),
    ]))


@router.callback_query(F.data.regexp(r"^menu:(?:home|(?:(?:add|select):[01]|undo:0):\d{4}-\d{2}-\d{2}(?::\d+)?)$"),
                       F.message.chat.type == "private")
async def cb_menu_open(cb: CallbackQuery, state: FSMContext):
    parts = cb.data.split(":")
    uid = cb.from_user.id
    action = parts[1]
    if action == "home":
        await cb.answer()
        await state.update_data(menu=None)
        await show(cb.message, "Выбери день в меню.", edit=True)
        return
    off = int(parts[2])
    day = day_of(off).isoformat()
    if parts[3] != day:
        await cb.answer("Дата сменилась. Открой актуальный план.", show_alert=True)
        return
    token = uuid4().hex[:12]
    if action == "add":
        await cb.answer()
        draft = {"step": "title", "token": token, "id": token, "off": off, "task": asdict(DatedTask("", day))}
        await state.update_data(menu=draft)
        await cb.message.answer("Как называется дело?", reply_markup=InlineKeyboardMarkup(inline_keyboard=[menu_cancel(draft)]))
        return
    rows = list(enumerate(db.tasks(uid, day), 1))
    choices = [(number, task) for number, task in rows if off == 1 or bool(task["done"]) == (action == "undo")]
    if not choices:
        notices = {"undo": "Нет выполненных дел.", "select": (
            "Нет дел для удаления." if off == 1 else "Нет незавершённых дел."
        )}
        await cb.answer(notices[action])
        await state.update_data(menu=None)
        await show(cb.message, *plan_view(uid, off), edit=True)
        return
    await cb.answer()
    page = min(int(parts[4]) if len(parts) > 4 else 0, (len(choices) - 1) // MENU_PAGE_SIZE)
    navigation = page_buttons(page, len(choices), f"menu:{action}:{off}:{day}")
    choices = choices[page * MENU_PAGE_SIZE:(page + 1) * MENU_PAGE_SIZE]
    selection = {"step": "pick", "token": token, "off": off, "day": day, "undo": action == "undo",
                 "ids": {str(task["id"]): number for number, task in choices}}
    await state.update_data(menu=selection)
    keyboard = [[btn(str(number), f"menu:pick:{token}:{task['id']}") for number, task in choices[i:i+5]]
                for i in range(0, len(choices), 5)]
    if navigation:
        keyboard.append(navigation)
    keyboard.append([btn("Назад", f"v:{off}")])
    prompt = "Выбери номер дела для выполнения." if off == 0 else "Выбери номер дела для удаления."
    if action == "undo":
        prompt = "С какого дела снять отметку? Выбери номер."
    await show(cb.message, "\n".join([prompt, *(next(daily_lines([task], first=number)) for number, task in choices)]),
               InlineKeyboardMarkup(inline_keyboard=keyboard), edit=True)


@router.callback_query(F.data.regexp(r"^menu:(?:yes|no|none|skip|(?:auto|dur)(?:15|30|60)|p[123]|pick):[a-f0-9]{12}(?::\d+)?$"),
                       F.message.chat.type == "private")
async def cb_menu_step(cb: CallbackQuery, state: FSMContext):
    _, action, token, *args = cb.data.split(":")
    draft = (await state.get_data()).get("menu")
    if not draft or token != draft["token"]:
        await cb.answer("Эта кнопка устарела.", show_alert=True)
        return
    uid, chat_id = cb.from_user.id, cb.message.chat.id
    off, step = draft["off"], draft["step"]
    if action == "no":
        await state.update_data(menu=None)
        await cb.answer("Отменено.")
        await show(cb.message, *plan_view(uid, off), edit=True)
    elif (action == "none" or action.startswith("auto")) and step == "time":
        draft["step"] = "priority"
        draft["task"].update(start=None, minutes=None if action == "none" else int(action[4:]))
        await state.update_data(menu=draft)
        await cb.answer()
        await show_menu_priority(cb.message, draft)
    elif step == "duration" and (action == "skip" or action.startswith("dur")):
        draft["task"]["minutes"] = None if action == "skip" else int(action[3:])
        draft["token"] = uuid4().hex[:12]
        draft["step"] = "priority"
        await state.update_data(menu=draft)
        await cb.answer()
        await show_menu_priority(cb.message, draft)
    elif action.startswith("p") and action != "pick" and step == "priority":
        draft["task"]["priority"] = int(action[1])
        draft["step"] = "confirm"
        await state.update_data(menu=draft)
        await cb.answer()
        await show(cb.message, *menu_preview(draft))
    elif action == "yes" and step == "confirm":
        try:
            status = db.add_daily_task(uid, chat_id, draft["id"], DatedTask(**draft["task"]), off, now)
        except sqlite3.Error:
            await cb.answer("Не удалось сохранить. Попробуй ещё раз.", show_alert=True)
            return
        if status == "shifted":
            draft.update(off=0, token=uuid4().hex[:12])
            await state.update_data(menu=draft)
            await cb.answer("Наступил новый день. Проверь дату и подтверди снова.", show_alert=True)
            await show(cb.message, *menu_preview(draft), edit=True)
            return
        await state.update_data(menu=None)
        if status == "expired":
            await cb.answer("Дата черновика уже прошла. Добавь дело заново.", show_alert=True)
        else:
            await cb.answer("Дело добавлено." if status == "added" else "Дело уже сохранено.")
        await show(cb.message, *plan_view(uid, off), edit=True)
    elif action == "pick" and step == "pick" and args and args[0] in draft["ids"]:
        task = db.task(uid, int(args[0]))
        if not task or task["day"] != draft["day"] or draft["day"] != day_of(off).isoformat():
            await cb.answer("Список устарел. Открой актуальный план.", show_alert=True)
            return
        await state.update_data(menu=None)
        if draft.get("undo"):
            status, _, _, _ = db.complete_task(uid, task["id"], lambda: day_of(0), undo=True)
            if status not in {"undone", "already_open"}:
                await cb.answer("Отметку уже нельзя снять. Открой актуальный план.", show_alert=True)
                return
            await cb.answer("Отметка снята." if status == "undone" else "Дело уже не выполнено.")
            await show(cb.message, *plan_view(uid, 0), edit=True)
        elif off == 0:
            await cb_toggle(cb)
        else:
            await prepare_delete(cb, task, number=draft["ids"][args[0]])
    else:
        await cb.answer("Выбери действие на последнем экране.")


@router.message(F.text & ~F.text.startswith("/") & ~F.text.in_(BUTTONS))
async def free_text(m: Message, state: FSMContext):
    """Обрабатывает список дел либо продолжает диалог с Планёркой."""
    uid = m.from_user.id
    data = await state.get_data()
    if len(m.text.strip()) > MAX_TEXT:
        await m.answer(f"Сообщение длиннее {MAX_TEXT} символов. Пришли команды короче.")
        return
    question = normalized(m.text.strip())
    if m.chat.type == "private":
        if draft := data.get("menu"):
            await menu_text(m, state, draft)
            return
        if re.fullmatch(r"(?:привет[,! ]+)?(?:какой\s+(?:сегодня|завтра)\s+план"
                        r"|что(?: у меня)?\s+(?:сегодня|завтра)"
                        r"|(?:(?:покажи|открой) (?:мой )?)?план на (?:сегодня|завтра))[?.! ]*", question):
            await show(m, *plan_view(uid, int("завтра" in question)))
            return
        if re.match(r"^(?:удали|убери|вычеркни)\b", question) and re.search(r"\bсегодня\b", question):
            await m.answer("Сегодняшние дела удалить нельзя.")
            return
        try:
            if len(discussion.command_parts(question)) > 1:
                await answer_calendar_discussion(m)
                return
            if re.fullmatch(r"(?:покажи |мой |какой у меня |покажи мой )?(?:статус|рейтинг)[?.! ]*"
                            r"|(?:подними|увеличь|повысь) (?:мой |мне )?рейтинг.*", question):
                await m.answer(rating_text(uid))
                return
            if discussion.bulk_delete_period(question) is not None or question in {
                discussion.BULK_CONFIRM, "да удалить все дела"
            }:
                await m.answer("Сегодняшние дела удалить нельзя. Укажи завтрашнее дело для удаления.")
                return
        except sqlite3.Error:
            await m.answer("Не удалось обработать удаление. Попробуй ещё раз.")
            return
        if ai.provider == "deepseek":
            await answer_calendar_discussion(m, state)
            return
    status = db.discussion_status(uid) if m.chat.type == "private" else None
    editing = data.get("month_edit")
    active = bool(status and status["active"])
    active_month = active and status["month_mode"]
    repeats = bool(REPEAT.search(question) or re.search(r"на (?:30 дней|месяц)", question))
    legacy = db.dated_plan(uid) if active and not active_month else None
    if m.chat.type == "private" and (
        discussion.calendar_query(question) or discussion.task_lookup(question)
        or discussion.comma_task_command(question)
        or discussion.COMPLETE.search(question) or discussion.UNDO.search(question) or discussion.DELETE.search(question)
        or (not editing and discussion.edit_request(question)
                                                and not (legacy and not legacy[2]))
        or (not editing and discussion.FOLLOW_UP_CLOCK.fullmatch(question))
        or (not editing and discussion.ADD.search(question)
            and (wants_dated_plan(question) or resolve_day(question, day_of(0))))
        or repeats or (active and not editing and not (legacy and not legacy[2]))
    ):
        await answer_calendar_discussion(m)
        return
    dated = wants_dated_plan(question) or clear_clock(question)
    one_off = not (editing or repeats) and dated and (
        not active_month or bool(re.search(r"\b(?:хочу|добавь|нужно|надо)\b", question))
    )
    if m.chat.type == "private" and one_off:
        db.set_discussion(uid, True, new=not active or bool(active_month))
        await answer_discussion(m, dated=True)
        return
    if m.chat.type == "private" and (active or question.startswith((
        "как ", "посоветуй", "с чего начать", "помоги с ", "что делать",
        "помоги составить план", "составь план для цели",
    ))):
        db.set_discussion(uid, True)
        await answer_discussion(m)
        return

    note = await m.answer("⏳ Секунду…")
    await m.bot.send_chat_action(m.chat.id, ChatAction.TYPING)
    res = await ai.parse(m.text)
    if not res.tasks:
        await note.edit_text(escape(res.reply) if res.reply else
                             "Не удалось найти задачи в сообщении. Попробуй перечислить дела через запятую.")
        return
    warnings = res.warnings + move_to_tomorrow_if_late(uid, res.tasks)
    await state.update_data(draft=[t.to_dict() for t in res.tasks], source_label=res.source_label, warnings=warnings, draft_anchor=note.message_id)
    await show(note, *draft_view(uid, res.tasks, res.source_label, warnings), edit=True)


@router.callback_query(F.data.regexp(r"^d[pdl]:\d+$"))
async def cb_draft_priority(cb: CallbackQuery, state: FSMContext):
    tasks, data = await load_draft(state)
    if tasks is None or cb.message.message_id != data.get("draft_anchor"):
        await cb.answer("Черновик устарел, отправь список дел заново", show_alert=True)
        return
    if cb.data.startswith("dp:"):
        i = int(cb.data.split(":")[1])
        if i >= len(tasks):
            await cb.answer("Задача не найдена.", show_alert=True)
            return
        tasks[i].priority = {3: 2, 2: 1, 1: 3}[tasks[i].priority]
        await state.update_data(draft=[t.to_dict() for t in tasks])
        await cb.answer(f"Важность: {DAY_PRIORITIES[tasks[i].priority]}")
    else:
        await cb.answer()
    await show(cb.message, *draft_view(cb.from_user.id, tasks, data["source_label"], data["warnings"]), edit=True)


@router.callback_query(F.data == "ds")
async def cb_draft_save(cb: CallbackQuery, state: FSMContext):
    tasks, data = await load_draft(state)
    if tasks is None or cb.message.message_id != data.get("draft_anchor"):
        await cb.answer("Черновик устарел, отправь список дел заново", show_alert=True)
        return
    await cb.answer("Открой новый черновик. Укажи «сегодня» или «завтра».", show_alert=True)


@router.callback_query(F.data == "dc")
async def cb_draft_cancel(cb: CallbackQuery, state: FSMContext):
    tasks, data = await load_draft(state)
    if not tasks or cb.message.message_id != data.get("draft_anchor"):
        await cb.answer("Черновик устарел")
        return
    await state.update_data(draft=None)
    await cb.answer()
    _, first, last = plan_period([day_of(task.day).isoformat() for task in tasks])
    await show(cb.message, *calendar_view(cb.from_user.id, first=first, last=last), edit=True)


@router.callback_query(F.data.regexp(r"^v:[01]$"))
async def cb_view(cb: CallbackQuery, state: FSMContext = None):
    if state:
        await state.update_data(menu=None)
    await show(cb.message, *plan_view(cb.from_user.id, int(cb.data[2:])), edit=True)
    await cb.answer()


@router.callback_query(F.data.regexp(r"^t:(?:c:)?\d+$"), F.message.chat.type == "private")
async def cb_toggle(cb: CallbackQuery):
    uid, tid = cb.from_user.id, int(cb.data.rsplit(":", 1)[-1])
    today = day_of(0)
    status, _, rating, task = db.complete_task(uid, tid, lambda: day_of(0))
    if status == "missing":
        await cb.answer("Задача не найдена")
        return
    if status == "expired":
        await cb.answer("Отметить выполнение можно только в день задачи.", show_alert=True)
        return
    if status == "already_done":
        await cb.answer(f"Уже выполнена. Рейтинг {rating:.2f}")
        return
    points = PRIORITY[task["priority"]][2]
    await cb.answer(f"Выполнено. +{points:.2f} ★ войдут в итог в 00:00.")
    day = date.fromisoformat(task["day"])
    if cb.data.startswith("t:c:"):
        await show(cb.message, *calendar_view(uid, first=day, last=day), edit=True)
    else:
        await show(cb.message, *plan_view(uid, (day - today).days), edit=True)


@router.callback_query(F.data.startswith("x:"))
async def cb_delete(cb: CallbackQuery):
    uid, tid = cb.from_user.id, int(cb.data[2:])
    t = db.task(uid, tid)
    if not t:
        await cb.answer("Задача не найдена")
        return
    if reason := change_restriction(discussion.payload("delete", [dict(t)]), now().date()):
        await cb.answer(reason, show_alert=True)
        return
    await prepare_delete(cb, t)


async def prepare_delete(cb, t, *, number=None):
    uid = cb.from_user.id
    db.set_discussion(uid, True)
    revision = db.set_changes(uid, discussion.payload("delete", [dict(t)], chat_id=cb.message.chat.id, menu_number=number),
                              stamp=int(now().timestamp()))
    card = change_card(uid, cb.message.chat.id, revision)
    if card:
        await show(cb.message, *card, edit=True)
    await cb.answer()


@router.callback_query(F.data.startswith("rp:"))
async def cb_replan(cb: CallbackQuery):
    await cb.answer("Сохранённый план на сегодня защищён. Завтрашние дела можно менять по одному.", show_alert=True)


@router.callback_query(F.data.startswith("st:") | F.data.startswith("dm:"))
async def cb_settings(cb: CallbackQuery):
    key, val = cb.data.split(":", 1)
    if key == "st":
        to_min(val)  # проверка формата
        db.set_settings(cb.from_user.id, day_start=val)
    else:
        db.set_settings(cb.from_user.id, day_minutes=int(val))
    await show(cb.message, *settings_view(cb.from_user.id), edit=True)
    await cb.answer("Сохранено")


# ───────────────────────── фоновая проверка штрафов ─────────────────────────
async def daily_close_loop(bot: Bot):
    while True:
        try:
            db.prune_discussions()
            db.close_days(now(), TZ)
            for report in db.pending_day_reports():
                day = date.fromisoformat(report["day"])
                items = json.loads(report["reasons"])
                lines = [f"<b>Итог дня · {day:%d.%m.%Y}</b>", ""]
                for title, priority, done, points in items[:25]:
                    label = "выполнено" if done else "пропущено"
                    lines.append(f"{PRIORITY[priority][0]} {escape(visible_text(title)[:70])} · {label} · {points:+.2f} ★")
                if len(items) > 25:
                    lines.append(f"Ещё дел в расчёте: {len(items) - 25}.")
                lines.append(f"\nИзменение: {report['delta']:+.2f} ★ · рейтинг <b>{report['rating']:.2f} / 5</b>")
                try:
                    await bot.send_message(report["user_id"], "\n".join(lines))
                except TelegramForbiddenError:
                    db.mark_day_report_sent(report["user_id"], report["day"])
                except Exception:
                    logging.exception("Не удалось отправить итог дня")
                else:
                    db.mark_day_report_sent(report["user_id"], report["day"])
        except Exception:
            logging.exception("Ошибка закрытия дня")
        await asyncio.sleep(60 - datetime.now().timestamp() % 60)


@router.message(Command("timezone"), F.chat.type == "private")
async def cmd_timezone(m: Message):
    parts = m.text.split(maxsplit=1)
    if len(parts) != 2:
        await m.answer(f"Твой часовой пояс — {chat_timezone.get().key}. Пример настройки: /timezone Europe/Moscow")
        return
    try:
        zone = ZoneInfo(parts[1].strip())
    except (ValueError, ZoneInfoNotFoundError):
        await m.answer("Укажи название часового пояса, например Europe/Moscow.")
        return
    moment = now()
    if moment.astimezone(zone).date() != moment.date():
        await m.answer("Сейчас в этих часовых поясах разные даты. Повтори команду, когда даты совпадут.")
        return
    db.set_timezone(m.from_user.id, zone)
    await m.answer(f"Часовой пояс — {escape(zone.key)}. Итог дня будет рассчитан в местную полночь.")


async def main():
    token = os.getenv("BOT_TOKEN")
    if not token:
        raise SystemExit("Укажи BOT_TOKEN в файле .env (получить у @BotFather)")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s",
                        handlers=[logging.StreamHandler(), logging.FileHandler("bot.log", encoding="utf-8")])
    if not ai.enabled:
        logging.warning("Локальная модель отключена – используется резервный разбор по правилам")
    db.init()
    db.prune_discussions()
    bot = Bot(token, default=DefaultBotProperties(parse_mode=ParseMode.HTML))
    dp = Dispatcher(events_isolation=SimpleEventIsolation())
    @dp.update.outer_middleware()
    async def once_per_update(handler, event, data):
        if db.claim_update(event.update_id):
            return await handler(event, data)

    @dp.update.outer_middleware()
    async def use_user_timezone(handler, event, data):
        user = data.get("event_from_user")
        zone = db.timezone(user.id) if user else None
        context_token = chat_timezone.set(zone or TZ)
        try:
            return await handler(event, data)
        finally:
            chat_timezone.reset(context_token)

    dp.include_router(router)
    await bot.delete_my_commands()
    await bot.set_my_commands([
        BotCommand(command="start", description="Открыть Планёрку"),
        BotCommand(command="today", description="План на сегодня"),
        BotCommand(command="tomorrow", description="План на завтра"),
        BotCommand(command="rating", description="Мой рейтинг"),
        BotCommand(command="timezone", description="Часовой пояс"),
        BotCommand(command="settings", description="Рабочий интервал"),
        BotCommand(command="help", description="Как пользоваться ботом"),
        BotCommand(command="new_discussion", description="Начать новый диалог"),
    ])
    asyncio.create_task(daily_close_loop(bot))
    await dp.start_polling(bot)


if __name__ == "__main__":
    asyncio.run(main())
