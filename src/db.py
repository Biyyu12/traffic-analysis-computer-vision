"""
Layer database SQLite + SQLAlchemy 2.0 untuk menyimpan Passage dan Violation.

Mengikuti istilah domain di GLOSSARY.md: Passage, Violation, Evidence Snapshot.
"""

from datetime import datetime, timedelta, timezone
import os
from typing import Any

from sqlalchemy import DateTime, Float, Integer, String, create_engine, func, select
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column, sessionmaker

from src.analytics import Passage, Violation

DEFAULT_DATABASE_URL = os.getenv("TRAFFIC_DB_URL", "sqlite:///traffic.db")

RANGE_DELTAS: dict[str, timedelta] = {
    "5m": timedelta(minutes=5),
    "15m": timedelta(minutes=15),
    "1h": timedelta(hours=1),
    "6h": timedelta(hours=6),
    "24h": timedelta(hours=24),
    "7d": timedelta(days=7),
}


def utc_now() -> datetime:
    """Mengembalikan waktu UTC saat ini (naive agar konsisten di SQLite)."""
    return datetime.now(timezone.utc).replace(tzinfo=None)


def parse_time_range(time_range: str = "all") -> datetime | None:
    """Konversi filter rentang waktu ('all', '5m', '15m', '1h', '6h', '24h', '7d') ke batas awal UTC."""
    key = (time_range or "all").strip().lower()
    if key == "all":
        return None
    delta = RANGE_DELTAS.get(key)
    if delta is None:
        valid = ", ".join(["all", *RANGE_DELTAS.keys()])
        raise ValueError(f"Rentang waktu tidak valid: '{time_range}'. Pilihan: {valid}.")
    return utc_now() - delta


class Base(DeclarativeBase):
    pass


class PassageRecord(Base):
    """Catatan satu kejadian Vehicle melintasi Counting Line."""

    __tablename__ = "passages"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    camera_id: Mapped[str] = mapped_column(String(64), index=True)
    track_id: Mapped[int] = mapped_column(Integer, index=True)
    class_name: Mapped[str] = mapped_column(String(32), index=True)
    direction: Mapped[str] = mapped_column(String(16))  # "allowed" | "wrong_way"
    speed_kmh: Mapped[float] = mapped_column(Float, default=0.0)
    video_timestamp_s: Mapped[float] = mapped_column(Float, default=0.0)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utc_now, index=True)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "camera_id": self.camera_id,
            "track_id": self.track_id,
            "class_name": self.class_name,
            "direction": self.direction,
            "speed_kmh": round(self.speed_kmh, 2),
            "video_timestamp_s": round(self.video_timestamp_s, 2),
            "created_at": self.created_at.isoformat() + "Z",
        }


class ViolationRecord(Base):
    """Catatan satu pelanggaran (Overspeed / Wrong-Way) beserta path Evidence Snapshot."""

    __tablename__ = "violations"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    camera_id: Mapped[str] = mapped_column(String(64), index=True)
    track_id: Mapped[int] = mapped_column(Integer, index=True)
    class_name: Mapped[str] = mapped_column(String(32), index=True)
    violation_type: Mapped[str] = mapped_column(String(32), index=True)  # "overspeed" | "wrong_way"
    speed_kmh: Mapped[float] = mapped_column(Float, default=0.0)
    speed_limit_kmh: Mapped[float] = mapped_column(Float, default=0.0)
    video_timestamp_s: Mapped[float] = mapped_column(Float, default=0.0)
    snapshot_path: Mapped[str | None] = mapped_column(String(255), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utc_now, index=True)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "camera_id": self.camera_id,
            "track_id": self.track_id,
            "class_name": self.class_name,
            "violation_type": self.violation_type,
            "speed_kmh": round(self.speed_kmh, 2),
            "speed_limit_kmh": round(self.speed_limit_kmh, 2),
            "video_timestamp_s": round(self.video_timestamp_s, 2),
            "snapshot_path": self.snapshot_path,
            "created_at": self.created_at.isoformat() + "Z",
        }


class Database:
    """Wrapper ringan untuk engine dan session factory SQLAlchemy."""

    def __init__(self, database_url: str = DEFAULT_DATABASE_URL) -> None:
        connect_args = {"check_same_thread": False} if database_url.startswith("sqlite") else {}
        self.engine = create_engine(database_url, connect_args=connect_args, future=True)
        self.SessionLocal = sessionmaker(bind=self.engine, expire_on_commit=False, future=True)

    def init_tables(self) -> None:
        Base.metadata.create_all(self.engine)

    def session(self) -> Session:
        return self.SessionLocal()


def save_passage(session: Session, passage: Passage) -> PassageRecord:
    record = PassageRecord(
        camera_id=passage.camera_id,
        track_id=passage.track_id,
        class_name=passage.class_name,
        direction=passage.direction,
        speed_kmh=float(passage.speed_kmh),
        video_timestamp_s=float(passage.timestamp_s),
    )
    session.add(record)
    session.commit()
    session.refresh(record)
    return record


def save_violation(
    session: Session,
    violation: Violation,
    snapshot_path: str | None = None,
) -> ViolationRecord:
    record = ViolationRecord(
        camera_id=violation.camera_id,
        track_id=violation.track_id,
        class_name=violation.class_name,
        violation_type=violation.violation_type,
        speed_kmh=float(violation.speed_kmh),
        speed_limit_kmh=float(violation.speed_limit_kmh),
        video_timestamp_s=float(violation.timestamp_s),
        snapshot_path=snapshot_path,
    )
    session.add(record)
    session.commit()
    session.refresh(record)
    return record


def get_stats(
    session: Session,
    camera_id: str | None = None,
    time_range: str = "all",
) -> dict[str, Any]:
    """Menghitung ringkasan jumlah Passage, Violation, dan rata-rata kecepatan."""
    since = parse_time_range(time_range)

    p_filters = []
    v_filters = []
    if camera_id:
        p_filters.append(PassageRecord.camera_id == camera_id)
        v_filters.append(ViolationRecord.camera_id == camera_id)
    if since is not None:
        p_filters.append(PassageRecord.created_at >= since)
        v_filters.append(ViolationRecord.created_at >= since)

    total_passages = session.scalar(select(func.count(PassageRecord.id)).where(*p_filters)) or 0
    avg_speed = session.scalar(
        select(func.avg(PassageRecord.speed_kmh)).where(*p_filters, PassageRecord.speed_kmh > 0)
    )
    class_rows = session.execute(
        select(PassageRecord.class_name, func.count(PassageRecord.id))
        .where(*p_filters)
        .group_by(PassageRecord.class_name)
    ).all()
    by_class = {cls_name: count for cls_name, count in class_rows}

    total_violations = session.scalar(select(func.count(ViolationRecord.id)).where(*v_filters)) or 0
    viol_rows = session.execute(
        select(ViolationRecord.violation_type, func.count(ViolationRecord.id))
        .where(*v_filters)
        .group_by(ViolationRecord.violation_type)
    ).all()
    by_violation_type = {v_type: count for v_type, count in viol_rows}

    return {
        "camera_id": camera_id or "all",
        "range": time_range,
        "total_passages": int(total_passages),
        "avg_speed_kmh": round(float(avg_speed), 2) if avg_speed is not None else 0.0,
        "passages_by_class": by_class,
        "total_violations": int(total_violations),
        "violations_by_type": by_violation_type,
    }


def list_passages(
    session: Session,
    camera_id: str | None = None,
    class_name: str | None = None,
    time_range: str = "all",
    limit: int = 50,
    offset: int = 0,
) -> list[dict[str, Any]]:
    since = parse_time_range(time_range)
    filters = []
    if camera_id:
        filters.append(PassageRecord.camera_id == camera_id)
    if class_name:
        filters.append(PassageRecord.class_name == class_name)
    if since is not None:
        filters.append(PassageRecord.created_at >= since)

    stmt = (
        select(PassageRecord)
        .where(*filters)
        .order_by(PassageRecord.id.desc())
        .limit(limit)
        .offset(offset)
    )
    return [row.to_dict() for row in session.scalars(stmt).all()]


def list_violations(
    session: Session,
    camera_id: str | None = None,
    violation_type: str | None = None,
    time_range: str = "all",
    limit: int = 50,
    offset: int = 0,
) -> list[dict[str, Any]]:
    since = parse_time_range(time_range)
    filters = []
    if camera_id:
        filters.append(ViolationRecord.camera_id == camera_id)
    if violation_type:
        filters.append(ViolationRecord.violation_type == violation_type)
    if since is not None:
        filters.append(ViolationRecord.created_at >= since)

    stmt = (
        select(ViolationRecord)
        .where(*filters)
        .order_by(ViolationRecord.id.desc())
        .limit(limit)
        .offset(offset)
    )
    return [row.to_dict() for row in session.scalars(stmt).all()]
