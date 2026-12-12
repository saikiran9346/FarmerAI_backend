"""Autonomous background worker polling live weather per district and generating farmer alerts."""

import asyncio
import json
import logging
import os
from typing import Any, Callable, Dict, List, Optional

from agents.notification_service import NotificationService
from services.database import DurableMemoryStore
from services.email_service import EmailAlertService
from utils.tool_utils import _open_meteo_weather

logger = logging.getLogger(__name__)


def _summarize_weather_event(district: str, weather_json: Dict[str, Any]) -> tuple[bool, str]:
    """Evaluate Open-Meteo payload and build a concise event description + trigger flag."""
    current = weather_json.get("current") or {}
    daily = weather_json.get("daily_3day_forecast") or {}

    temp = current.get("temperature_2m")
    humidity = current.get("relative_humidity_2m")
    wind = current.get("wind_speed_10m")
    precip_now = current.get("precipitation") or 0.0
    code = current.get("weather_code") or 0

    rain_probs = daily.get("precipitation_probability_max") or []
    rain_sums = daily.get("precipitation_sum") or []
    temp_maxs = daily.get("temperature_2m_max") or []
    temp_mins = daily.get("temperature_2m_min") or []

    max_prob = max([p for p in rain_probs if p is not None], default=0)
    total_rain = sum([r for r in rain_sums if r is not None])
    peak_temp = max([t for t in temp_maxs if t is not None], default=temp or 25)
    low_temp = min([t for t in temp_mins if t is not None], default=temp or 15)

    warrant_alert = (
        precip_now > 0
        or code >= 51
        or max_prob >= 40
        or total_rain >= 5.0
        or (wind is not None and wind >= 25)
        or peak_temp >= 38
        or low_temp <= 8
    )

    summary = (
        f"Live Open-Meteo weather report for {district}: "
        f"Current temperature {temp}°C, humidity {humidity}%, wind {wind} km/h. "
        f"3-day forecast: peak {peak_temp}°C, low {low_temp}°C, "
        f"max rain probability {max_prob}%, expected 3-day rainfall {round(total_rain, 1)} mm."
    )
    return warrant_alert, summary


class WeatherAlertWorker:
    """Periodic background service generating proactive alerts from live weather + stored profiles."""

    def __init__(
        self,
        db_store: DurableMemoryStore,
        notification_service: NotificationService,
        weather_fetcher: Optional[Callable[[Dict[str, Any]], Any]] = None,
        email_service: Optional[EmailAlertService] = None,
        poll_interval_seconds: Optional[int] = None,
    ):
        self.db_store = db_store
        self.notification_service = notification_service
        self.weather_fetcher = weather_fetcher or _open_meteo_weather
        self.email_service = email_service
        self.poll_interval_seconds = poll_interval_seconds or int(
            os.getenv("ALERT_POLL_INTERVAL_SECONDS", "1800")
        )
        self._task: Optional[asyncio.Task] = None
        self._running = False

    def start(self) -> None:
        if self._task is not None and not self._task.done():
            return
        self._running = True
        self._task = asyncio.create_task(self._loop())
        logger.info("WeatherAlertWorker started (interval=%ss)", self.poll_interval_seconds)

    async def stop(self) -> None:
        self._running = False
        if self._task is not None:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
            self._task = None
        logger.info("WeatherAlertWorker stopped")

    async def _loop(self) -> None:
        while self._running:
            try:
                await self.run_once(force=False)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.error("WeatherAlertWorker cycle error: %s", exc)
            await asyncio.sleep(self.poll_interval_seconds)

    async def run_once(
        self,
        target_user_id: Optional[str] = None,
        force: bool = False,
    ) -> List[Dict[str, Any]]:
        """Poll weather once per unique district and generate alerts for matching farmers."""
        if target_user_id:
            prof = await self.db_store.get_farmer_profile(target_user_id)
            farmers = [prof] if (prof and prof.get("district")) else []
        else:
            farmers = await self.db_store.list_farmers_with_location()

        if not farmers:
            return []

        # Deduplicate weather API calls per unique normalized district
        by_district: Dict[str, List[Dict[str, Any]]] = {}
        for farmer in farmers:
            district = (farmer.get("district") or "").strip()
            if district:
                by_district.setdefault(district, []).append(farmer)

        created_alerts: List[Dict[str, Any]] = []

        for district, group in by_district.items():
            try:
                raw_weather = await self.weather_fetcher({"location": district})
                weather_json = json.loads(raw_weather) if isinstance(raw_weather, str) else raw_weather
                if not isinstance(weather_json, dict) or weather_json.get("error"):
                    continue
            except Exception as exc:
                logger.warning("Weather fetch failed for district '%s': %s", district, exc)
                continue

            warrant_alert, weather_summary = _summarize_weather_event(district, weather_json)
            if not warrant_alert and not force:
                continue

            for farmer in group:
                uid = farmer["user_id"]
                if not force and await self.db_store.has_recent_alert(uid, district, within_hours=6):
                    continue

                artefacts = farmer.get("artefacts") or [
                    {"artefact_name": "User_District", "value": district}
                ]
                try:
                    msg = await self.notification_service.aget_notification(artefacts, weather_summary)
                    if msg and msg.strip():
                        saved = await self.db_store.create_alert(
                            user_id=uid,
                            district=district,
                            alert_message=msg.strip(),
                            weather_summary=weather_summary,
                        )
                        email_status = {"sent": False, "provider": None, "reason": "disabled"}
                        if (
                            self.email_service is not None
                            and farmer.get("email")
                            and farmer.get("email_alerts_enabled", True)
                        ):
                            email_status = await self.email_service.send_weather_alert(
                                to_email=farmer["email"],
                                district=district,
                                alert_message=msg.strip(),
                                weather_summary=weather_summary,
                                crops=farmer.get("crops"),
                            )
                        saved["email_sent"] = email_status.get("sent", False)
                        saved["email_provider"] = email_status.get("provider")
                        saved["email_reason"] = email_status.get("reason")
                        created_alerts.append(saved)
                except Exception as exc:
                    logger.error("Failed generating proactive alert for user %s: %s", uid, exc)

        return created_alerts
