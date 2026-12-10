"""FastAPI server. Owner: Duy. Changing the API needs the team leader's review.

Run:  uvicorn server.app:app --reload
DB:   SQLite by default; set DATABASE_URL for PostgreSQL (see docker-compose.yml).
"""

import os
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from typing import Annotated

from fastapi import Depends, FastAPI, HTTPException, Query, Response
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from sqlalchemy import create_engine, func, select
from sqlalchemy.orm import Session, sessionmaker

from faceguard.core.events import DecisionName, Event
from server.database import AccessEvent, Base, User


class UserIn(BaseModel):
    user_id: str
    name: str


class UserOut(UserIn):
    created_at: datetime


class EventPage(BaseModel):
    total: int
    items: list[Event]


def _utc(dt: datetime) -> datetime:
    """SQLite returns naive datetimes; everything we store is UTC."""
    return dt.replace(tzinfo=timezone.utc) if dt.tzinfo is None else dt.astimezone(timezone.utc)


def _to_event(row: AccessEvent) -> Event:
    return Event(
        event_id=uuid.UUID(row.event_id),
        device_id=row.device_id,
        timestamp=_utc(row.timestamp),
        decision=row.decision,
        user_id=row.user_id,
        s_liveness=row.s_liveness,
        s_identity=row.s_identity,
        needs_review=row.needs_review,
        latency_ms=row.latency_ms or {},
        model_versions=row.model_versions or {},
    )


def create_app(database_url: str | None = None) -> FastAPI:
    url = database_url or os.environ.get("DATABASE_URL", "sqlite:///./faceguard.db")
    sqlite_args = {"check_same_thread": False} if url.startswith("sqlite") else {}
    engine = create_engine(url, connect_args=sqlite_args)
    session_factory = sessionmaker(engine, expire_on_commit=False)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        Base.metadata.create_all(engine)  # TODO(Duy): switch to Alembic migrations
        yield

    app = FastAPI(title="FaceGuard server", lifespan=lifespan)
    app.add_middleware(  # the Vite dev server of web/
        CORSMiddleware,
        allow_origins=["http://localhost:5173"],
        allow_methods=["*"],
        allow_headers=["*"],
    )

    def get_db():
        with session_factory() as session:
            yield session

    Db = Annotated[Session, Depends(get_db)]  # noqa: N806

    @app.get("/health")
    def health():
        return {"status": "ok"}

    @app.post("/events", response_model=Event, status_code=201)
    def post_event(event: Event, response: Response, db: Db):
        """Idempotent: re-sending the same event_id returns the stored event with 200."""
        existing = db.get(AccessEvent, str(event.event_id))
        if existing is not None:
            response.status_code = 200
            return _to_event(existing)
        data = event.model_dump(mode="python")
        data["event_id"] = str(event.event_id)
        data["timestamp"] = _utc(event.timestamp)
        row = AccessEvent(**data)
        db.add(row)
        db.commit()
        return _to_event(row)

    @app.get("/events", response_model=EventPage)
    def list_events(
        db: Db,
        since: datetime | None = None,
        until: datetime | None = None,
        decision: DecisionName | None = None,
        limit: Annotated[int, Query(ge=1, le=500)] = 50,
        offset: Annotated[int, Query(ge=0)] = 0,
    ):
        query = select(AccessEvent)
        if since is not None:
            query = query.where(AccessEvent.timestamp >= _utc(since))
        if until is not None:
            query = query.where(AccessEvent.timestamp <= _utc(until))
        if decision is not None:
            query = query.where(AccessEvent.decision == decision)
        total = db.scalar(select(func.count()).select_from(query.subquery()))
        rows = db.scalars(
            query.order_by(AccessEvent.timestamp.desc()).limit(limit).offset(offset)
        ).all()
        return EventPage(total=total or 0, items=[_to_event(r) for r in rows])

    @app.post("/users", response_model=UserOut, status_code=201)
    def create_user(body: UserIn, db: Db):
        if db.get(User, body.user_id) is not None:
            raise HTTPException(409, "user_id already exists")
        user = User(user_id=body.user_id, name=body.name)
        db.add(user)
        db.commit()
        return UserOut(user_id=user.user_id, name=user.name, created_at=_utc(user.created_at))

    @app.get("/users", response_model=list[UserOut])
    def list_users(db: Db):
        users = db.scalars(select(User).order_by(User.user_id)).all()
        return [
            UserOut(user_id=u.user_id, name=u.name, created_at=_utc(u.created_at)) for u in users
        ]

    @app.post("/users/{user_id}/faces", status_code=501)
    def add_face(user_id: str):
        # TODO(Duy): accept a 512-d embedding (+ model_version), store it as float32 bytes in
        # `face_templates`, and return the template id. Later: pgvector search for 1:N on server.
        raise HTTPException(501, "not implemented yet (TODO Duy)")

    return app


app = create_app()
