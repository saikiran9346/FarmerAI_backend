"""Async email alert delivery supporting Resend HTTPS API and standard SMTP TLS."""

from email.message import EmailMessage
import html
import logging
import os
import smtplib
from typing import Any, Dict, Optional
import asyncio

import httpx

logger = logging.getLogger(__name__)


class EmailAlertService:
    """Sends real weather/agronomic alert emails via Resend API or SMTP TLS."""

    def __init__(self):
        self.resend_api_key = os.getenv("RESEND_API_KEY", "").strip()
        self.smtp_host = os.getenv("SMTP_HOST", "smtp.gmail.com").strip()
        self.smtp_port = int(os.getenv("SMTP_PORT", "587"))
        self.smtp_user = os.getenv("SMTP_USER", "").strip()
        self.smtp_password = os.getenv("SMTP_PASSWORD", "").strip()
        self.email_from = (
            os.getenv("EMAIL_FROM", "").strip()
            or self.smtp_user
            or "FarmerAI Alerts <onboarding@resend.dev>"
        )

    @property
    def is_configured(self) -> bool:
        return bool(self.resend_api_key or (self.smtp_user and self.smtp_password))

    @property
    def active_provider(self) -> Optional[str]:
        if self.resend_api_key:
            return "resend"
        if self.smtp_user and self.smtp_password:
            return "smtp"
        return None

    def _build_email_bodies(
        self,
        district: str,
        alert_message: str,
        weather_summary: str,
        crops: Optional[str] = None,
    ) -> tuple[str, str, str]:
        subject = f"FarmerAI Weather Advisory — {district}"
        crop_line = f"Crops: {crops}\n" if crops else ""
        plain_text = (
            f"FarmerAI Proactive Weather Alert ({district})\n"
            f"{crop_line}\n"
            f"Advisory:\n{alert_message}\n\n"
            f"Weather Details:\n{weather_summary}\n\n"
            "— FarmerAI Assistant"
        )

        safe_district = html.escape(district)
        safe_alert = html.escape(alert_message)
        safe_weather = html.escape(weather_summary)
        safe_crops = html.escape(crops) if crops else None
        crop_html = f"<p style='margin:6px 0;color:#4b5563;'><strong>Crop(s):</strong> {safe_crops}</p>" if safe_crops else ""

        html_body = f"""
        <div style="font-family:Arial,sans-serif;max-width:560px;margin:0 auto;padding:20px;background:#0a0f0d;color:#f3f4f6;border-radius:12px;border:1px solid #1f3b2c;">
          <h2 style="color:#22c55e;margin-top:0;">🌱 FarmerAI Weather Advisory</h2>
          <p style="margin:6px 0;color:#d1d5db;"><strong>District:</strong> {safe_district}</p>
          {crop_html}
          <div style="margin:16px 0;padding:14px;background:#13251b;border-left:4px solid #22c55e;border-radius:6px;">
            <div style="font-size:12px;color:#86efac;font-weight:bold;text-transform:uppercase;margin-bottom:6px;">Tailored Precaution</div>
            <div style="font-size:15px;line-height:1.5;color:#ffffff;">{safe_alert}</div>
          </div>
          <p style="font-size:13px;color:#9ca3af;line-height:1.5;">{safe_weather}</p>
          <hr style="border:none;border-top:1px solid #1f3b2c;margin:16px 0;" />
          <p style="font-size:11px;color:#6b7280;">You received this alert because Email Weather Alerts are enabled on your FarmerAI profile.</p>
        </div>
        """
        return subject, plain_text, html_body

    async def send_weather_alert(
        self,
        to_email: str,
        district: str,
        alert_message: str,
        weather_summary: str,
        crops: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Send an alert email via Resend or SMTP. Never raises on transient errors."""
        if not to_email or "@" not in to_email:
            return {"sent": False, "provider": None, "reason": "No valid recipient email"}

        if not self.is_configured:
            return {
                "sent": False,
                "provider": None,
                "reason": "Email provider not configured (set RESEND_API_KEY or SMTP_USER/SMTP_PASSWORD)",
            }

        subject, plain_text, html_body = self._build_email_bodies(
            district=district,
            alert_message=alert_message,
            weather_summary=weather_summary,
            crops=crops,
        )

        if self.resend_api_key:
            try:
                async with httpx.AsyncClient(timeout=10.0) as client:
                    resp = await client.post(
                        "https://api.resend.com/emails",
                        headers={
                            "Authorization": f"Bearer {self.resend_api_key}",
                            "Content-Type": "application/json",
                        },
                        json={
                            "from": self.email_from,
                            "to": [to_email],
                            "subject": subject,
                            "text": plain_text,
                            "html": html_body,
                        },
                    )
                    if resp.status_code in (200, 201):
                        logger.info("Sent Resend alert email to %s (%s)", to_email, district)
                        return {"sent": True, "provider": "resend", "reason": "delivered"}
                    logger.warning("Resend API error %s: %s", resp.status_code, resp.text)
                    return {"sent": False, "provider": "resend", "reason": f"HTTP {resp.status_code}: {resp.text[:200]}"}
            except Exception as exc:
                logger.warning("Resend send failed: %s", exc)
                return {"sent": False, "provider": "resend", "reason": str(exc)}

        # Fallback to SMTP TLS
        try:
            await asyncio.to_thread(
                self._send_smtp_sync,
                to_email,
                subject,
                plain_text,
                html_body,
            )
            logger.info("Sent SMTP alert email to %s (%s)", to_email, district)
            return {"sent": True, "provider": "smtp", "reason": "delivered"}
        except Exception as exc:
            logger.warning("SMTP send failed: %s", exc)
            return {"sent": False, "provider": "smtp", "reason": str(exc)}

    def _send_smtp_sync(self, to_email: str, subject: str, plain_text: str, html_body: str) -> None:
        msg = EmailMessage()
        msg["Subject"] = subject
        msg["From"] = self.email_from
        msg["To"] = to_email
        msg.set_content(plain_text)
        msg.add_alternative(html_body, subtype="html")

        with smtplib.SMTP(self.smtp_host, self.smtp_port, timeout=12) as server:
            server.ehlo()
            server.starttls()
            server.login(self.smtp_user, self.smtp_password)
            server.send_message(msg)
