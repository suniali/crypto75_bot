"""Outbox Pattern: ارسال مطمئن سیگنال‌ها به تلگرام با Retry خودکار."""
import logging
from datetime import timedelta

from django.db import close_old_connections, transaction
from django.utils import timezone
from decouple import config

from bot_app.models import TradeDecisionLog
from bot_app.services.telegram_service import try_send_signal, try_send_nds_signal

logger = logging.getLogger(__name__)


def _parse_env_bool(value) -> bool:
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"1", "true", "yes", "on", "y"}


SEND_TELEGRAM_SIGNALS = config("SEND_TELEGRAM_SIGNALS", default=True, cast=_parse_env_bool)

MAX_ATTEMPTS = 10
RETRY_WINDOW_MINUTES = 180
BATCH_SIZE = 10


def enqueue_signal_for_notification(log_id: int):
    TradeDecisionLog.objects.filter(id=log_id).update(
        notification_status="pending",
        notification_attempts=0,
        last_notification_error=None,
    )
    logger.info(f"📤 Signal #{log_id} enqueued for notification.")


def _compute_backoff_seconds(attempts: int) -> int:
    return min(2 ** attempts, 300)


def process_pending_notifications():
    if not SEND_TELEGRAM_SIGNALS:
        return
    close_old_connections()
    cutoff = timezone.now() - timedelta(minutes=RETRY_WINDOW_MINUTES)
    pending = (
        TradeDecisionLog.objects.filter(
            notification_status="pending",
            notification_attempts__lt=MAX_ATTEMPTS,
            timestamp__gte=cutoff,
        )
        .order_by("timestamp")[:BATCH_SIZE]
    )

    for log in pending:
        if log.notification_attempts > 0:
            wait_seconds = _compute_backoff_seconds(log.notification_attempts)
            last_try = log.notification_sent_at or getattr(log, "created_at", None) or log.timestamp
            if timezone.now() < last_try + timedelta(seconds=wait_seconds):
                continue

        snapshot = dict(log.features_snapshot or {})
        strategy_type = str(snapshot.get("strategy_type") or "").upper()
        chart_image_path = snapshot.get("chart_image_path") or (
            (snapshot.get("chart_annotations") or {}).get("chart_image_path")
        )
        signal_data = {
            "log_id": log.id,
            "symbol": log.symbol,
            "action": log.action,
            "timeframe": snapshot.get("timeframe", "M30"),
            "features": snapshot,
            "chart_image_path": chart_image_path,
            "calculated_volume": snapshot.get("calculated_volume", 0),
            "risk_amount_usd": snapshot.get("risk_amount_usd", 0),
        }
        if strategy_type in ("M30_3NODE", "M30_M1_123FLAG", "SUPER_SCALP", "NDS"):
            success, msg_id, error = try_send_nds_signal(signal_data)
        else:
            success, msg_id, error = try_send_signal(signal_data)

        try:
            with transaction.atomic():
                log.refresh_from_db()
                log.notification_attempts += 1
                log.notification_sent_at = timezone.now()
                if success:
                    log.notification_status = "sent"
                    log.telegram_message_id = msg_id
                    log.last_notification_error = None
                else:
                    log.last_notification_error = str(error)[:500]
                    if log.notification_attempts >= MAX_ATTEMPTS:
                        log.notification_status = "failed"
                log.save(
                    update_fields=[
                        "notification_status",
                        "notification_attempts",
                        "last_notification_error",
                        "notification_sent_at",
                        "telegram_message_id",
                    ]
                )
        except Exception as e:
            logger.exception(f"Failed to update notification status for log {log.id}: {e}")