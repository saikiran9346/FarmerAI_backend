"""Async SQLAlchemy 2.0 durable persistence for conversations, farmer profiles, and alerts."""

from datetime import datetime, timedelta, timezone
import json
import logging
import os
from typing import Any, Dict, List, Optional, Tuple

from sqlalchemy import (
    Boolean,
    DateTime,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
    delete,
    desc,
    select,
    text,
)
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

logger = logging.getLogger(__name__)


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


class Base(DeclarativeBase):
    """Declarative base for FarmerAI ORM models."""


class ConversationRecord(Base):
    __tablename__ = "conversations"
    __table_args__ = (UniqueConstraint("user_id", "conversation_id", name="uq_user_conv"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    user_id: Mapped[str] = mapped_column(String(128), index=True)
    conversation_id: Mapped[str] = mapped_column(String(128), index=True)
    title: Mapped[Optional[str]] = mapped_column(String(256), nullable=True)
    description: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    summary: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, onupdate=_utcnow)


class MessageRecord(Base):
    __tablename__ = "messages"
    __table_args__ = (Index("ix_msg_user_conv_id", "user_id", "conversation_id", "id"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    user_id: Mapped[str] = mapped_column(String(128), index=True)
    conversation_id: Mapped[str] = mapped_column(String(128), index=True)
    role: Mapped[str] = mapped_column(String(32))
    content: Mapped[str] = mapped_column(Text)
    agent_used: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    timestamp: Mapped[str] = mapped_column(String(64), default=lambda: datetime.now().isoformat())


class FarmerProfileRecord(Base):
    __tablename__ = "farmer_profiles"

    user_id: Mapped[str] = mapped_column(String(128), primary_key=True)
    email: Mapped[Optional[str]] = mapped_column(String(256), nullable=True)
    email_alerts_enabled: Mapped[bool] = mapped_column(Boolean, default=True)
    crops: Mapped[Optional[str]] = mapped_column(String(256), nullable=True)
    land_size: Mapped[Optional[str]] = mapped_column(String(128), nullable=True)
    district: Mapped[Optional[str]] = mapped_column(String(128), nullable=True, index=True)
    loan_amount: Mapped[Optional[str]] = mapped_column(String(128), nullable=True)
    loan_emi: Mapped[Optional[str]] = mapped_column(String(128), nullable=True)
    artefacts_json: Mapped[str] = mapped_column(Text, default="[]")
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, onupdate=_utcnow)


class ProactiveAlertRecord(Base):
    __tablename__ = "proactive_alerts"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    user_id: Mapped[str] = mapped_column(String(128), index=True)
    district: Mapped[str] = mapped_column(String(128), index=True)
    alert_message: Mapped[str] = mapped_column(Text)
    weather_summary: Mapped[str] = mapped_column(Text)
    is_read: Mapped[bool] = mapped_column(Boolean, default=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, index=True)


def _normalize_database_url(raw_url: str) -> str:
    """Convert standard postgres:// URLs into SQLAlchemy asyncpg driver URLs if needed."""
    if raw_url.startswith("postgres://"):
        return raw_url.replace("postgres://", "postgresql+asyncpg://", 1)
    if raw_url.startswith("postgresql://"):
        return raw_url.replace("postgresql://", "postgresql+asyncpg://", 1)
    return raw_url


def _map_artefacts_to_profile_fields(artefacts: List[Dict[str, Any]]) -> Dict[str, Optional[str]]:
    fields: Dict[str, Optional[str]] = {
        "crops": None,
        "land_size": None,
        "district": None,
        "loan_amount": None,
        "loan_emi": None,
    }
    for art in artefacts:
        name = str(art.get("artefact_name", "")).lower()
        val = str(art.get("value", "")).strip()
        if not val or val.lower() in {"none", "unknown", "n/a"}:
            continue
        if "crop" in name:
            fields["crops"] = val
        elif "land" in name or "size" in name or "acre" in name:
            fields["land_size"] = val
        elif "district" in name or "location" in name or "city" in name:
            fields["district"] = val
        elif "emi" in name:
            fields["loan_emi"] = val
        elif "loan" in name and "type" not in name and "has_" not in name:
            fields["loan_amount"] = val
    return fields


class DurableMemoryStore:
    """Durable SQLite/PostgreSQL store backing Redis hot cache and persistent user profiles."""

    def __init__(self, database_url: Optional[str] = None):
        raw_url = database_url or os.getenv("DATABASE_URL", "sqlite+aiosqlite:///./farmerai.db")
        self.database_url = _normalize_database_url(raw_url)
        self.engine: AsyncEngine = create_async_engine(self.database_url, echo=False, future=True)
        self.session_factory: async_sessionmaker[AsyncSession] = async_sessionmaker(
            self.engine, expire_on_commit=False
        )

    async def init_db(self) -> None:
        async with self.engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)
            await self._ensure_profile_email_columns(conn)
        logger.info("Durable database initialized (%s)", self.database_url.split("://")[0])

    async def _ensure_profile_email_columns(self, conn) -> None:
        """Safely migrate existing SQLite/Postgres farmer_profiles tables with email columns."""
        if self.database_url.startswith("sqlite"):
            res = await conn.execute(text("PRAGMA table_info(farmer_profiles)"))
            cols = {row[1] for row in res.fetchall()}
            if "email" not in cols:
                await conn.execute(text("ALTER TABLE farmer_profiles ADD COLUMN email VARCHAR(256)"))
            if "email_alerts_enabled" not in cols:
                await conn.execute(text("ALTER TABLE farmer_profiles ADD COLUMN email_alerts_enabled BOOLEAN DEFAULT 1"))
        else:
            await conn.execute(text("ALTER TABLE farmer_profiles ADD COLUMN IF NOT EXISTS email VARCHAR(256)"))
            await conn.execute(
                text("ALTER TABLE farmer_profiles ADD COLUMN IF NOT EXISTS email_alerts_enabled BOOLEAN DEFAULT TRUE")
            )

    async def close(self) -> None:
        await self.engine.dispose()

    async def save_turn(
        self,
        user_id: str,
        conversation_id: str,
        new_messages: List[Dict[str, Any]],
        title: Optional[str] = None,
        description: Optional[str] = None,
        agent_used: Optional[str] = None,
    ) -> None:
        async with self.session_factory() as session:
            stmt = select(ConversationRecord).where(
                ConversationRecord.user_id == user_id,
                ConversationRecord.conversation_id == conversation_id,
            )
            conv = (await session.execute(stmt)).scalar_one_or_none()
            if conv is None:
                conv = ConversationRecord(
                    user_id=user_id,
                    conversation_id=conversation_id,
                    title=title,
                    description=description,
                    updated_at=_utcnow(),
                )
                session.add(conv)
            else:
                if title and not conv.title:
                    conv.title = title
                if description and not conv.description:
                    conv.description = description
                conv.updated_at = _utcnow()

            for msg in new_messages:
                role = msg.get("role", "user")
                session.add(
                    MessageRecord(
                        user_id=user_id,
                        conversation_id=conversation_id,
                        role=role,
                        content=msg.get("content", ""),
                        agent_used=agent_used if role == "assistant" else None,
                        timestamp=msg.get("timestamp", datetime.now().isoformat()),
                    )
                )

            await session.commit()

    async def get_conversation_context(
        self, user_id: str, conversation_id: str, limit: int = 10
    ) -> Tuple[List[Dict[str, str]], Optional[str]]:
        async with self.session_factory() as session:
            conv_stmt = select(ConversationRecord).where(
                ConversationRecord.user_id == user_id,
                ConversationRecord.conversation_id == conversation_id,
            )
            conv = (await session.execute(conv_stmt)).scalar_one_or_none()
            summary = conv.summary if conv else None

            msg_stmt = (
                select(MessageRecord)
                .where(
                    MessageRecord.user_id == user_id,
                    MessageRecord.conversation_id == conversation_id,
                )
                .order_by(desc(MessageRecord.id))
                .limit(limit)
            )
            rows = list((await session.execute(msg_stmt)).scalars().all())
            rows.reverse()

            messages = [
                {
                    "role": r.role,
                    "content": r.content,
                    "timestamp": r.timestamp,
                }
                for r in rows
            ]
            return messages, summary

    async def update_summary(self, user_id: str, conversation_id: str, summary: str) -> None:
        async with self.session_factory() as session:
            stmt = select(ConversationRecord).where(
                ConversationRecord.user_id == user_id,
                ConversationRecord.conversation_id == conversation_id,
            )
            conv = (await session.execute(stmt)).scalar_one_or_none()
            if conv is None:
                conv = ConversationRecord(
                    user_id=user_id,
                    conversation_id=conversation_id,
                    summary=summary,
                    updated_at=_utcnow(),
                )
                session.add(conv)
            else:
                conv.summary = summary
                conv.updated_at = _utcnow()
            await session.commit()

    async def list_user_conversations(self, user_id: str) -> List[str]:
        async with self.session_factory() as session:
            stmt = (
                select(ConversationRecord.conversation_id)
                .where(ConversationRecord.user_id == user_id)
                .order_by(desc(ConversationRecord.updated_at))
            )
            return list((await session.execute(stmt)).scalars().all())

    async def delete_conversation(self, user_id: str, conversation_id: str) -> bool:
        async with self.session_factory() as session:
            msg_del = await session.execute(
                delete(MessageRecord).where(
                    MessageRecord.user_id == user_id,
                    MessageRecord.conversation_id == conversation_id,
                )
            )
            conv_del = await session.execute(
                delete(ConversationRecord).where(
                    ConversationRecord.user_id == user_id,
                    ConversationRecord.conversation_id == conversation_id,
                )
            )
            await session.commit()
            return (msg_del.rowcount or 0) > 0 or (conv_del.rowcount or 0) > 0

    async def upsert_farmer_profile(
        self,
        user_id: str,
        artefacts: List[Dict[str, Any]],
        email: Optional[str] = None,
    ) -> Dict[str, Any]:
        mapped = _map_artefacts_to_profile_fields(artefacts)
        async with self.session_factory() as session:
            profile = await session.get(FarmerProfileRecord, user_id)
            if profile is None:
                profile = FarmerProfileRecord(
                    user_id=user_id,
                    email=email,
                    email_alerts_enabled=True,
                    crops=mapped["crops"],
                    land_size=mapped["land_size"],
                    district=mapped["district"],
                    loan_amount=mapped["loan_amount"],
                    loan_emi=mapped["loan_emi"],
                    artefacts_json=json.dumps(artefacts, ensure_ascii=False),
                    updated_at=_utcnow(),
                )
                session.add(profile)
            else:
                if email and not profile.email:
                    profile.email = email
                if mapped["crops"]:
                    profile.crops = mapped["crops"]
                if mapped["land_size"]:
                    profile.land_size = mapped["land_size"]
                if mapped["district"]:
                    profile.district = mapped["district"]
                if mapped["loan_amount"]:
                    profile.loan_amount = mapped["loan_amount"]
                if mapped["loan_emi"]:
                    profile.loan_emi = mapped["loan_emi"]

                # Merge artefacts by artefact_name so prior facts across chats survive
                try:
                    existing = json.loads(profile.artefacts_json or "[]")
                except json.JSONDecodeError:
                    existing = []
                by_name = {
                    a.get("artefact_name"): a
                    for a in existing
                    if isinstance(a, dict) and a.get("artefact_name")
                }
                for a in artefacts:
                    if isinstance(a, dict) and a.get("artefact_name"):
                        by_name[a["artefact_name"]] = a
                profile.artefacts_json = json.dumps(list(by_name.values()), ensure_ascii=False)
                profile.updated_at = _utcnow()

            await session.commit()
            await session.refresh(profile)
            return self._profile_to_dict(profile)

    async def set_email_alert_preferences(
        self,
        user_id: str,
        email: Optional[str] = None,
        enabled: Optional[bool] = None,
    ) -> Dict[str, Any]:
        async with self.session_factory() as session:
            profile = await session.get(FarmerProfileRecord, user_id)
            if profile is None:
                profile = FarmerProfileRecord(
                    user_id=user_id,
                    email=email,
                    email_alerts_enabled=True if enabled is None else enabled,
                    artefacts_json="[]",
                    updated_at=_utcnow(),
                )
                session.add(profile)
            else:
                if email is not None:
                    profile.email = email.strip() or None
                if enabled is not None:
                    profile.email_alerts_enabled = enabled
                profile.updated_at = _utcnow()
            await session.commit()
            await session.refresh(profile)
            return self._profile_to_dict(profile)

    async def get_farmer_profile(self, user_id: str) -> Optional[Dict[str, Any]]:
        async with self.session_factory() as session:
            profile = await session.get(FarmerProfileRecord, user_id)
            return self._profile_to_dict(profile) if profile else None

    async def list_farmers_with_location(self) -> List[Dict[str, Any]]:
        async with self.session_factory() as session:
            stmt = select(FarmerProfileRecord).where(
                FarmerProfileRecord.district.is_not(None),
                FarmerProfileRecord.district != "",
            )
            rows = (await session.execute(stmt)).scalars().all()
            return [self._profile_to_dict(r) for r in rows]

    async def has_recent_alert(self, user_id: str, district: str, within_hours: int = 6) -> bool:
        cutoff = _utcnow() - timedelta(hours=within_hours)
        async with self.session_factory() as session:
            stmt = (
                select(ProactiveAlertRecord.id)
                .where(
                    ProactiveAlertRecord.user_id == user_id,
                    ProactiveAlertRecord.district == district,
                    ProactiveAlertRecord.created_at >= cutoff,
                )
                .limit(1)
            )
            return (await session.execute(stmt)).scalar_one_or_none() is not None

    async def create_alert(
        self,
        user_id: str,
        district: str,
        alert_message: str,
        weather_summary: str,
    ) -> Dict[str, Any]:
        async with self.session_factory() as session:
            rec = ProactiveAlertRecord(
                user_id=user_id,
                district=district,
                alert_message=alert_message,
                weather_summary=weather_summary,
                is_read=False,
                created_at=_utcnow(),
            )
            session.add(rec)
            await session.commit()
            await session.refresh(rec)
            return self._alert_to_dict(rec)

    async def get_user_alerts(
        self, user_id: str, unread_only: bool = False, limit: int = 20
    ) -> List[Dict[str, Any]]:
        async with self.session_factory() as session:
            stmt = select(ProactiveAlertRecord).where(ProactiveAlertRecord.user_id == user_id)
            if unread_only:
                stmt = stmt.where(ProactiveAlertRecord.is_read.is_(False))
            stmt = stmt.order_by(desc(ProactiveAlertRecord.created_at)).limit(limit)
            rows = (await session.execute(stmt)).scalars().all()
            return [self._alert_to_dict(r) for r in rows]

    async def mark_alert_read(self, user_id: str, alert_id: int) -> bool:
        async with self.session_factory() as session:
            rec = await session.get(ProactiveAlertRecord, alert_id)
            if rec is None or rec.user_id != user_id:
                return False
            rec.is_read = True
            await session.commit()
            return True

    @staticmethod
    def _profile_to_dict(profile: FarmerProfileRecord) -> Dict[str, Any]:
        try:
            artefacts = json.loads(profile.artefacts_json or "[]")
        except json.JSONDecodeError:
            artefacts = []
        return {
            "user_id": profile.user_id,
            "email": profile.email,
            "email_alerts_enabled": True if profile.email_alerts_enabled is None else bool(profile.email_alerts_enabled),
            "crops": profile.crops,
            "land_size": profile.land_size,
            "district": profile.district,
            "loan_amount": profile.loan_amount,
            "loan_emi": profile.loan_emi,
            "artefacts": artefacts,
            "updated_at": profile.updated_at.isoformat() if profile.updated_at else None,
        }

    @staticmethod
    def _alert_to_dict(rec: ProactiveAlertRecord) -> Dict[str, Any]:
        return {
            "id": rec.id,
            "user_id": rec.user_id,
            "district": rec.district,
            "alert_message": rec.alert_message,
            "weather_summary": rec.weather_summary,
            "is_read": rec.is_read,
            "created_at": rec.created_at.isoformat() if rec.created_at else None,
        }
