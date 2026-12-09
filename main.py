import asyncio
import html
import json
import logging
from datetime import datetime, timezone
from typing import Any, Awaitable, Callable, Dict, Optional

from aiogram import BaseMiddleware, Bot, Dispatcher, F, types
from aiogram.enums import ParseMode
from aiogram.filters import Command
from aiogram.types import CallbackQuery, Message, MessageOriginChannel, TelegramObject
from aiogram.utils.keyboard import InlineKeyboardBuilder
from telethon import TelegramClient, events

import config
from db import Database
from ml_engine import MLEngine, clean_text, extract_contacts, text_fingerprint

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("telegig")

MODE_LABELS = {
    "ACTIVE": "🟢 Шукаю",
    "PASSIVE": "🟡 Пасивно",
    "OFF": "🔴 Стоп",
}

CLF_LABELS = {
    "ENSEMBLE": "Ансамбль (70/30)",
    "MLP": "Тільки MLP",
    "CENTROID": "Векторна",
}
CLF_CYCLE = ["ENSEMBLE", "MLP", "CENTROID"]


class AppContext:
    def __init__(self, db: Database, ml: MLEngine, bot: Bot, userbot: TelegramClient):
        self.db = db
        self.ml = ml
        self.bot = bot
        self.userbot = userbot
        self.active_channels: set[str] = set()
        self.is_training = False
        self.is_scanning = False

    async def refresh_channels(self) -> None:
        rows = await self.db.get_active_channels()
        self.active_channels = {r["username"].lower() for r in rows}


# --- Захист доступу (TOFU: Trust On First Use) ---


class AdminOnlyMiddleware(BaseMiddleware):
    def __init__(self, db: Database):
        self.db = db

    async def __call__(
        self,
        handler: Callable[[TelegramObject, Dict[str, Any]], Awaitable[Any]],
        event: TelegramObject,
        data: Dict[str, Any],
    ) -> Any:
        user = data.get("event_from_user")
        if not user:
            return None

        admin_id = await self.db.get_state("ADMIN_ID")
        if admin_id is None:
            await self.db.set_state("ADMIN_ID", str(user.id))
            admin_id = str(user.id)
            data["first_time_owner"] = True
            logger.info("Зареєстровано ADMIN_ID=%s (TOFU)", admin_id)

        if str(user.id) != admin_id:
            if isinstance(event, Message):
                await event.answer("🔒 Цей бот приватний.")
            elif isinstance(event, CallbackQuery):
                await event.answer("🔒 Доступ заборонено.", show_alert=True)
            return None

        return await handler(event, data)


# --- Клавіатури та форматування ---


def main_menu_kb(mode: str, clf_mode: str) -> types.InlineKeyboardMarkup:
    kb = InlineKeyboardBuilder()
    for m_key, m_text in MODE_LABELS.items():
        prefix = "✅ " if mode == m_key else ""
        kb.button(text=f"{prefix}{m_text}", callback_data=f"mode:{m_key}")

    kb.button(
        text=f"🧠 Модель: {CLF_LABELS.get(clf_mode, clf_mode)}",
        callback_data="clf:cycle",
    )
    kb.button(text="🔍 Прогнати 100", callback_data="action:scan")
    kb.button(text="🔄 Перенавчити MLP", callback_data="action:train")
    kb.button(text="📊 Статистика", callback_data="action:stats")
    kb.button(text="📢 Канали", callback_data="action:channels")
    kb.adjust(3, 1, 2, 2)
    return kb.as_markup()


def feedback_kb(post_id: int, selected: Optional[int] = None) -> types.InlineKeyboardMarkup:
    kb = InlineKeyboardBuilder()
    buttons = [
        (2, "⚡ Халтурка"),
        (1, "👍 Норм"),
        (0, "👎 Сміття"),
    ]
    for label_id, text in buttons:
        prefix = "✅ " if selected == label_id else ""
        kb.button(text=f"{prefix}{text}", callback_data=f"fb:{post_id}:{label_id}")
    kb.adjust(3)
    return kb.as_markup()


def format_card(
    chat_username: str,
    msg_id: int,
    raw_text: str,
    pred_class: int,
    probs: Any,
    clf_mode: str,
    is_scan: bool = False,
) -> tuple[str, bool]:
    """Повертає (html_text, disable_notification)."""
    tag = "📦 [Історія] " if is_scan else ""
    if pred_class == 2:
        header = f"{tag}⚡⚡ <b>РАЗОВА ХАЛТУРКА</b> ({probs[2]:.0%}) | @{html.escape(chat_username)}"
        silent = False
    else:
        header = f"{tag}📅 <b>Підробіток на вихідні</b> ({probs[1]:.0%}) | @{html.escape(chat_username)}"
        silent = True

    contacts = extract_contacts(raw_text)
    contacts_line = (
        f"📞 <b>Контакти:</b> {html.escape(', '.join(contacts))}\n" if contacts else ""
    )
    post_link = f'<a href="https://t.me/{chat_username}/{msg_id}">🔗 Відкрити оригінал</a>'
    meta = f"<i>[{clf_mode} | T:{probs[0]:.0%} R:{probs[1]:.0%} G:{probs[2]:.0%}]</i>"

    safe_body = html.escape(raw_text[:3100])
    if len(raw_text) > 3100:
        safe_body += "…"

    message_html = (
        f"{header}\n"
        f"{contacts_line}"
        f"{post_link} • {meta}\n"
        f"{'—' * 24}\n"
        f"{safe_body}"
    )
    return message_html, silent


# --- Ядро обробки постів ---


async def process_post(
    ctx: AppContext,
    chat_username: str,
    msg_id: int,
    raw_text: str,
    is_edit: bool = False,
    is_scan: bool = False,
    send_now: bool = True,
) -> Optional[dict]:
    """
    Повний пайплайн: Regex -> Ембедінг -> Дедуплікація -> Класифікатор -> Надсилання.
    Повертає True, якщо пост надіслано користувачу.
    """
    raw_text = (raw_text or "").strip()
    if len(raw_text) < 25:
        return None

    existing = await ctx.db.get_post(chat_username, msg_id)
    if existing and not is_edit:
        return None
    if existing and is_edit and existing["sent_to_user"]:
        # Пост вже відправлявся раніше — не дублюємо сповіщення при дрібній правці
        return None

    mode = await ctx.db.get_state("mode", "ACTIVE")
    effective_mode = "ACTIVE" if (is_scan and mode == "OFF") else mode
    clf_mode = await ctx.db.get_state("classifier_mode", "ENSEMBLE")

    # Етап 1: швидкий Regex-каскад
    stage, is_gig_trigger = ctx.ml.regex_stage(raw_text)
    cleaned = clean_text(raw_text)
    t_hash = text_fingerprint(cleaned)
    if not is_edit and await ctx.db.has_recent_hash(t_hash, hours=config.DEDUP_HOURS):
        return None
    if stage == "REJECT" or len(cleaned) < 15:
        await ctx.db.save_post(
            chat_username=chat_username,
            msg_id=msg_id,
            raw_text=raw_text,
            clean_text=cleaned,
            text_hash=t_hash,
            embedding_bytes=None,
            pred_class=0,
            confidence=1.0,
        )
        return None

    # Етап 2: ембедінг у фоновому потоці (щоб не блокувати asyncio)
    vec = await asyncio.to_thread(ctx.ml.encode, cleaned)

    # Етап 3: дедуплікація за останні 48 годин
    recent_vecs = await ctx.db.get_recent_embeddings(
        hours=config.DEDUP_HOURS,
        exclude_chat_msg=(chat_username, msg_id),
    )
    if ctx.ml.is_duplicate(vec, recent_vecs):
        logger.info("Дублікат пропущено: @%s/%s", chat_username, msg_id)
        return None

    # Етап 4: прогноз моделі
    pred_class, probs = ctx.ml.predict(vec, clf_mode, is_gig_trigger)
    confidence = float(probs[pred_class])

    post_id = await ctx.db.save_post(
        chat_username=chat_username,
        msg_id=msg_id,
        raw_text=raw_text,
        clean_text=cleaned,
        text_hash=t_hash,
        embedding_bytes=vec.tobytes(),
        pred_class=pred_class,
        confidence=confidence,
    )

    # У режимі OFF (не при ручному скані) просто зберігаємо в БД без сповіщень
    if effective_mode == "OFF":
        return None

    # Рішення про надсилання за режимом
    should_send = False
    if effective_mode == "ACTIVE":
        if pred_class == 2 or (pred_class == 1 and (probs[1] + probs[2]) >= config.ACTIVE_THRESHOLD):
            should_send = True
    elif effective_mode == "PASSIVE":
        if pred_class == 2 and (probs[2] >= config.PASSIVE_GIG_THRESHOLD or is_gig_trigger):
            should_send = True

    if not should_send:
        return None

    candidate = {
        "post_id": post_id,
        "chat_username": chat_username,
        "msg_id": msg_id,
        "raw_text": raw_text,
        "pred_class": pred_class,
        "probs": probs,
        "clf_mode": clf_mode,
        "confidence": confidence,
    }

    if not send_now:
        return candidate

    admin_id = await ctx.db.get_state("ADMIN_ID")
    if not admin_id:
        logger.warning("ADMIN_ID ще не встановлено — напиши /start боту.")
        return None

    card_html, silent = format_card(
        chat_username, msg_id, raw_text, pred_class, probs, clf_mode, is_scan=is_scan
    )
    await ctx.bot.send_message(
        chat_id=int(admin_id),
        text=card_html,
        parse_mode=ParseMode.HTML,
        disable_notification=silent,
        disable_web_page_preview=True,
        reply_markup=feedback_kb(post_id),
    )
    await ctx.db.mark_sent(post_id)
    return candidate


# --- Ініціалізація стартового датасету та моделі ---


async def bootstrap_ml(ctx: AppContext) -> None:
    if not await ctx.db.has_seed_data() and config.SEED_PATH.exists():
        logger.info("Заливаю стартовий seed_dataset.json у SQLite...")
        items = json.loads(config.SEED_PATH.read_text(encoding="utf-8"))
        cleaned_list = [clean_text(it["text"]) for it in items]
        vecs = await asyncio.to_thread(ctx.ml.encode_batch, cleaned_list)

        for idx, (item, cln, vec) in enumerate(zip(items, cleaned_list, vecs), start=1):
            await ctx.db.save_post(
                chat_username="__seed__",
                msg_id=idx,
                raw_text=item["text"],
                clean_text=cln,
                embedding_bytes=vec.tobytes(),
                pred_class=int(item["label"]),
                confidence=1.0,
                user_label=int(item["label"]),
                is_synthetic=1,
                sent_to_user=0,
            )
        logger.info("Додано %d стартових прикладів.", len(items))

    dataset = await ctx.db.get_labeled_dataset()
    ctx.ml.rebuild_centroids(dataset)

    if not ctx.ml.load_weights_if_exists():
        logger.info("Ваги MLP не знайдено — запускаю перше навчання...")
        res = await asyncio.to_thread(ctx.ml.train_model, dataset)
        if res.get("mlp_trained"):
            info = f"Acc: {res['val_acc']:.0%} | F1: {res['val_f1']:.2f} ({res['total']} шт.)"
            await ctx.db.set_state("last_train_info", info)
            logger.info("MLP навчено: %s", info)
        else:
            logger.info(res.get("message", "Працюємо на центроїдах."))


# --- Допоміжні функції дій бота ---


async def render_menu_text(ctx: AppContext) -> tuple[str, types.InlineKeyboardMarkup]:
    mode = await ctx.db.get_state("mode", "ACTIVE")
    clf_mode = await ctx.db.get_state("classifier_mode", "ENSEMBLE")
    channels_cnt = len(ctx.active_channels)
    text = (
        f"<b>Фух Халтурка — Панель керування</b>\n\n"
        f"• Режим: <b>{MODE_LABELS.get(mode, mode)}</b>\n"
        f"• Класифікатор: <b>{CLF_LABELS.get(clf_mode, clf_mode)}</b>\n"
        f"• Активних каналів: <b>{channels_cnt}</b>\n\n"
        f"<i>Щоб додати канал — просто перешли сюди будь-який його пост або напиши /add @channel</i>"
    )
    return text, main_menu_kb(mode, clf_mode)


async def run_scan(ctx: AppContext, chat_id: int) -> None:
    if ctx.is_scanning:
        await ctx.bot.send_message(chat_id, "⏳ Скан уже запущено, зачекай завершення.")
        return

    await ctx.refresh_channels()
    if not ctx.active_channels:
        await ctx.bot.send_message(
            chat_id,
            "📭 Список каналів порожній. Перешли мені пост із львівського каналу роботи або напиши <code>/add @channel</code>.",
            parse_mode=ParseMode.HTML,
        )
        return

    ctx.is_scanning = True
    mode = await ctx.db.get_state("mode", "ACTIVE")
    note = " (тимчасово як 🟢 Шукаю)" if mode == "OFF" else ""
    status_msg = await ctx.bot.send_message(
        chat_id,
        f"🔍 Сканую останні {config.SCAN_LIMIT} постів у {len(ctx.active_channels)} каналах{note}...",
    )

    candidates: list[dict] = []
    errors: list[str] = []
    try:
        for ch in sorted(ctx.active_channels):
            try:
                max_id = 0
                async for msg in ctx.userbot.iter_messages(ch, limit=config.SCAN_LIMIT):
                    if msg.id > max_id:
                        max_id = msg.id
                    if not msg.raw_text:
                        continue
                    cand = await process_post(
                        ctx, ch, msg.id, msg.raw_text,
                        is_edit=False, is_scan=True, send_now=False
                    )
                    if cand:
                        candidates.append(cand)
                if max_id:
                    await ctx.db.update_last_scanned(ch, max_id)
                await asyncio.sleep(1.0)
            except Exception as exc:
                logger.exception("Помилка скану @%s", ch)
                errors.append(f"@{ch}: {exc}")

        # Сортуємо: спершу разові халтурки (pred_class == 2), потім за впевненістю
        candidates.sort(key=lambda x: (x["pred_class"] == 2, x["confidence"]), reverse=True)
        to_send = candidates[:config.SCAN_MAX_SEND]

        for item in to_send:
            card_html, silent = format_card(
                item["chat_username"],
                item["msg_id"],
                item["raw_text"],
                item["pred_class"],
                item["probs"],
                item["clf_mode"],
                is_scan=True,
            )
            await ctx.bot.send_message(
                chat_id=chat_id,
                text=card_html,
                parse_mode=ParseMode.HTML,
                disable_notification=silent,
                disable_web_page_preview=True,
                reply_markup=feedback_kb(item["post_id"]),
            )
            await ctx.db.mark_sent(item["post_id"])
            await asyncio.sleep(0.35)
    finally:
        ctx.is_scanning = False

    hidden_cnt = max(0, len(candidates) - len(to_send))
    err_block = f"\n\n⚠️ Помилки:\n" + "\n".join(errors) if errors else ""
    await status_msg.edit_text(
        f"✅ Скан завершено!\n"
        f"• Знайдено підходящих: <b>{len(candidates)}</b>\n"
        f"• Надіслано топ: <b>{len(to_send)}</b> (ще <b>{hidden_cnt}</b> збережено в БД)"
        f"{html.escape(err_block)}",
        parse_mode=ParseMode.HTML,
    )


async def run_train(ctx: AppContext, chat_id: int) -> None:
    if ctx.is_training:
        await ctx.bot.send_message(chat_id, "⏳ Навчання вже триває...")
        return

    ctx.is_training = True
    msg = await ctx.bot.send_message(chat_id, "🧠 Перенавчаю MLP та оновлюю центроїди...")
    try:
        dataset = await ctx.db.get_labeled_dataset()
        res = await asyncio.to_thread(ctx.ml.train_model, dataset)
        c = res["counts"]
        if res.get("mlp_trained"):
            info = f"Acc: {res['val_acc']:.0%} | F1: {res['val_f1']:.2f} ({res['total']} шт.)"
            await ctx.db.set_state("last_train_info", info)
            await msg.edit_text(
                f"✅ <b>Модель оновлено!</b>\n"
                f"• Всього прикладів: <b>{res['total']}</b> (🗑 {c[0]} | 📅 {c[1]} | ⚡ {c[2]})\n"
                f"• Val Accuracy: <b>{res['val_acc']:.1%}</b>\n"
                f"• Val Macro-F1: <b>{res['val_f1']:.2f}</b>",
                parse_mode=ParseMode.HTML,
            )
        else:
            await msg.edit_text(f"ℹ️ {html.escape(res['message'])}", parse_mode=ParseMode.HTML)
    finally:
        ctx.is_training = False


async def format_stats_text(ctx: AppContext) -> str:
    st = await ctx.db.get_stats()
    rl = st["real_labels"]
    sl = st["synth_labels"]
    return (
        f"<b>📊 Статистика бази</b>\n\n"
        f"• Активних каналів: <b>{st['channels']}</b>\n"
        f"• Оброблено постів: <b>{st['real_posts']}</b> (надіслано тобі: <b>{st['sent_posts']}</b>)\n\n"
        f"<b>Твої живі оцінки (вага {config.REAL_SAMPLE_WEIGHT}):</b>\n"
        f"  ⚡ Халтурка: <b>{rl[2]}</b> | 👍 Норм: <b>{rl[1]}</b> | 👎 Сміття: <b>{rl[0]}</b>\n\n"
        f"<b>Стартовий датасет (вага {config.SYNTHETIC_SAMPLE_WEIGHT}):</b>\n"
        f"  ⚡ {sl[2]} | 👍 {sl[1]} | 👎 {sl[0]}\n\n"
        f"• Останнє навчання: <code>{html.escape(st['last_train'])}</code>"
    )


# --- Реєстрація хендлерів ---


def register_handlers(dp: Dispatcher, ctx: AppContext) -> None:
    @dp.message(Command("start", "menu"))
    async def cmd_start(msg: Message, first_time_owner: bool = False):
        text, kb = await render_menu_text(ctx)
        if first_time_owner:
            text = "🔐 <b>Твій ID збережено як єдиного власника бота.</b>\n\n" + text
        await msg.answer(text, reply_markup=kb, parse_mode=ParseMode.HTML)

    @dp.message(Command("scan"))
    async def cmd_scan(msg: Message):
        asyncio.create_task(run_scan(ctx, msg.chat.id))

    @dp.message(Command("train"))
    async def cmd_train(msg: Message):
        asyncio.create_task(run_train(ctx, msg.chat.id))

    @dp.message(Command("stats"))
    async def cmd_stats(msg: Message):
        await msg.answer(await format_stats_text(ctx), parse_mode=ParseMode.HTML)

    @dp.message(Command("fix", "relabel"))
    async def cmd_fix(msg: Message):
        parts = (msg.text or "").split(maxsplit=2)
        if len(parts) != 3 or parts[2] not in {"0", "1", "2"}:
            await msg.answer(
                "Використання:\n"
                "<code>/fix https://t.me/joblviv/63226 0</code>\n"
                "<code>/fix 123 0</code> (ID поста в базі)\n"
                "де: <b>0</b> = Сміття, <b>1</b> = Норм, <b>2</b> = Халтурка",
                parse_mode=ParseMode.HTML,
            )
            return

        target = parts[1].strip()
        new_label = int(parts[2])
        label_names = {0: "👎 Сміття", 1: "👍 Норм", 2: "⚡ Халтурка"}
        post = None

        if target.isdigit():
            post = await ctx.db.get_post_by_id(int(target))
        else:
            cleaned_target = (
                target.replace("https://", "")
                .replace("http://", "")
                .replace("t.me/", "")
                .rstrip("/")
            )
            chunks = [chunk for chunk in cleaned_target.split("/") if chunk]
            if len(chunks) == 2 and chunks[1].isdigit():
                post = await ctx.db.get_post_by_msg(chunks[0], int(chunks[1]))

        if not post:
            await msg.answer("⚠️ Пост не знайдено в базі.")
            return

        old_label = post.get("user_label")
        await ctx.db.set_user_label(int(post["id"]), new_label)
        old_name = label_names.get(old_label, "не було")
        preview = html.escape((post.get("raw_text") or "").strip().replace("\n", " ")[:90])

        await msg.answer(
            f"✅ Мітку оновлено: <b>{old_name}</b> → <b>{label_names[new_label]}</b>\n"
            f"<i>{preview}…</i>\n\n"
            f"Не забудь натиснути <b>🔄 Перенавчити MLP</b>, щоб модель врахувала правку.",
            parse_mode=ParseMode.HTML,
        )

    @dp.message(Command("add"))
    async def cmd_add(msg: Message):
        parts = (msg.text or "").split(maxsplit=1)
        if len(parts) < 2:
            await msg.answer("Використання: <code>/add @channel_username</code>", parse_mode=ParseMode.HTML)
            return
        raw = parts[1].strip().replace("https://t.me/", "").replace("t.me/", "").split("/")[0]
        uname = await ctx.db.add_channel(raw)
        await ctx.refresh_channels()
        await msg.answer(
            f"✅ Канал <b>@{html.escape(uname)}</b> додано.\n"
            f"<i>Переконайся, що ти підписаний на нього зі свого основного Telegram-акаунту, щоб ловити пости в реальному часі.</i>",
            parse_mode=ParseMode.HTML,
        )

    @dp.message(Command("del"))
    async def cmd_del(msg: Message):
        parts = (msg.text or "").split(maxsplit=1)
        if len(parts) < 2:
            await msg.answer("Використання: <code>/del @channel_username</code>", parse_mode=ParseMode.HTML)
            return
        ok = await ctx.db.remove_channel(parts[1])
        await ctx.refresh_channels()
        await msg.answer("🗑 Канал вимкнено." if ok else "Канал не знайдено.")

    # Додавання каналу простим пересиланням поста
    @dp.message(F.forward_origin)
    async def on_forwarded_channel(msg: Message):
        origin = msg.forward_origin
        if isinstance(origin, MessageOriginChannel) and origin.chat.username:
            uname = await ctx.db.add_channel(origin.chat.username, origin.chat.title or "")
            await ctx.refresh_channels()
            await msg.answer(
                f"✅ Додано канал <b>@{html.escape(uname)}</b> ({html.escape(origin.chat.title or '')}).\n"
                f"<i>Якщо ти підписаний на нього у своєму Telegram, нові пости вже відстежуються.</i>",
                parse_mode=ParseMode.HTML,
            )
        else:
            await msg.answer("⚠️ У цього каналу немає публічного @username або це не пост із каналу.")

    # Інлайн-кнопки головного меню
    @dp.callback_query(F.data.startswith("mode:"))
    async def cb_mode(cb: CallbackQuery):
        new_mode = cb.data.split(":")[1]
        await ctx.db.set_state("mode", new_mode)
        text, kb = await render_menu_text(ctx)
        await cb.message.edit_text(text, reply_markup=kb, parse_mode=ParseMode.HTML)
        await cb.answer(f"Режим: {MODE_LABELS.get(new_mode, new_mode)}")

    @dp.callback_query(F.data == "clf:cycle")
    async def cb_clf_cycle(cb: CallbackQuery):
        cur = await ctx.db.get_state("classifier_mode", "ENSEMBLE")
        nxt = CLF_CYCLE[(CLF_CYCLE.index(cur) + 1) % len(CLF_CYCLE)] if cur in CLF_CYCLE else "ENSEMBLE"
        await ctx.db.set_state("classifier_mode", nxt)
        text, kb = await render_menu_text(ctx)
        await cb.message.edit_text(text, reply_markup=kb, parse_mode=ParseMode.HTML)
        await cb.answer(f"Модель: {CLF_LABELS[nxt]}")

    @dp.callback_query(F.data == "action:scan")
    async def cb_scan(cb: CallbackQuery):
        await cb.answer("Запускаю сканування...")
        asyncio.create_task(run_scan(ctx, cb.message.chat.id))

    @dp.callback_query(F.data == "action:train")
    async def cb_train(cb: CallbackQuery):
        await cb.answer("Запускаю навчання...")
        asyncio.create_task(run_train(ctx, cb.message.chat.id))

    @dp.callback_query(F.data == "action:stats")
    async def cb_stats(cb: CallbackQuery):
        await cb.answer()
        await cb.message.answer(await format_stats_text(ctx), parse_mode=ParseMode.HTML)

    @dp.callback_query(F.data == "action:channels")
    async def cb_channels(cb: CallbackQuery):
        await cb.answer()
        rows = await ctx.db.get_active_channels()
        if not rows:
            await cb.message.answer(
                "📭 Активних каналів немає. Перешли сюди пост із каналу або напиши <code>/add @channel</code>.",
                parse_mode=ParseMode.HTML,
            )
            return
        lines = [f"• @{r['username']} {('— ' + html.escape(r['title'])) if r['title'] else ''}" for r in rows]
        await cb.message.answer(
            "<b>📢 Канали на моніторингу:</b>\n" + "\n".join(lines) + "\n\n<i>Видалити: /del @username</i>",
            parse_mode=ParseMode.HTML,
        )

    # Кнопки оцінки під карткою вакансії
    @dp.callback_query(F.data.startswith("fb:"))
    async def cb_feedback(cb: CallbackQuery):
        parts = (cb.data or "").split(":")
        if len(parts) != 3 or not parts[1].isdigit() or not parts[2].isdigit():
            await cb.answer("⚠️ Стара кнопка (неактуальна після перезапуску).", show_alert=True)
            return

        post_id, label = int(parts[1]), int(parts[2])

        current_label = await ctx.db.get_user_label(post_id)
        if current_label is not None:
            await cb.answer("Цей пост уже розмічено", show_alert=False)
            return

        await ctx.db.set_user_label(post_id, label)
        label_names = {0: "👎 Сміття", 1: "👍 Норм", 2: "⚡ Халтурка"}
        chosen = label_names.get(label, str(label))

        base_html = cb.message.html_text or cb.message.text or ""
        updated_html = f"{base_html}\n\n<b>📌 Збережено: {chosen}</b>"
        await cb.message.edit_text(
            updated_html,
            parse_mode=ParseMode.HTML,
            disable_web_page_preview=True,
            reply_markup=None,
        )
        await cb.answer(f"Збережено: {chosen}")


# --- Точка входу ---


async def main() -> None:
    db = Database(config.DB_PATH)
    await db.connect()

    logger.info("Завантажую ембедінг-модель %s...", config.EMBEDDING_MODEL)
    ml = await asyncio.to_thread(MLEngine)

    bot = Bot(token=config.BOT_TOKEN)
    dp = Dispatcher()
    dp.update.outer_middleware(AdminOnlyMiddleware(db))

    userbot = TelegramClient(config.SESSION_NAME, config.API_ID, config.API_HASH)
    ctx = AppContext(db=db, ml=ml, bot=bot, userbot=userbot)

    await bootstrap_ml(ctx)
    await ctx.refresh_channels()
    register_handlers(dp, ctx)

    # Динамічні обробники Telethon (підхоплюють нові канали без перезапуску)
    async def on_new_post(event: events.NewMessage.Event):
        chat = await event.get_chat()
        username = getattr(chat, "username", None)
        if not username or username.lower() not in ctx.active_channels:
            return
        await process_post(ctx, username.lower(), event.message.id, event.raw_text or "")

    async def on_edited_post(event: events.MessageEdited.Event):
        chat = await event.get_chat()
        username = getattr(chat, "username", None)
        if not username or username.lower() not in ctx.active_channels:
            return
        msg_date = event.message.date
        if msg_date and (datetime.now(timezone.utc) - msg_date).total_seconds() <= config.EDIT_WINDOW_SECONDS:
            await process_post(
                ctx, username.lower(), event.message.id, event.raw_text or "", is_edit=True
            )

    userbot.add_event_handler(on_new_post, events.NewMessage())
    userbot.add_event_handler(on_edited_post, events.MessageEdited())

    logger.info("Запускаю Telethon userbot...")
    await userbot.start()
    logger.info("Бот і слухач готові до роботи!")

    try:
        await dp.start_polling(bot)
    finally:
        logger.info("Зупиняю сервіси...")
        await userbot.disconnect()
        await bot.session.close()
        await db.close()


if __name__ == "__main__":
    asyncio.run(main())