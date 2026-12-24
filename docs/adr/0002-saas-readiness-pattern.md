# ADR 0002: SaaS-readiness pattern (auth no-op + job log streaming)

**Status:** Accepted — 2026-12-17

## Context

ADR 0001 settled the web UI stack as React + Vite, Celery + Redis, deferred auth. That combination creates two concrete implementation questions that are not separate "decisions" in `decisions-needed.md` but do need a resolved design before `job_runner.py` and `deps.py` are written:

1. **React (WEB-1) + Celery (WEB-4):** a Celery worker runs in a separate process from FastAPI. How do job logs and status reach the browser in near-real-time?
2. **No-auth-now / SaaS-later (WEB-2):** what does "schema ready, auth deferred" look like concretely, so the later swap is a one-file change, not a refactor?

## Decision 1: Log/status streaming path

```
Celery worker  --publish-->  Redis pub/sub channel (job:<id>)
                                      |
                              FastAPI SSE endpoint  --subscribe-->  Redis
                                      |
                              GET /api/jobs/{id}/stream  (Server-Sent Events)
                                      |
                              React: EventSource, appends to a log view
```

- **SSE, not WebSocket.** Job logs are one-directional (server → client); the browser never needs to send data back over the same channel. SSE needs no extra client library, reconnects automatically, and works through the same HTTP infra as the rest of the API.
- Celery tasks publish structured log lines (`{"ts", "level", "message"}`) and state transitions (`queued → running → done | failed`) to a per-job Redis pub/sub channel named `job:<job_id>`.
- The FastAPI SSE endpoint subscribes to that channel for the duration of the request and forwards each message as an SSE event.
- The `Job` table (Sprint 02 DB) is updated on every state transition **in the same Celery task**, independent of whether anyone is listening on the pub/sub channel. This means a client that connects *after* a job starts still gets the correct current status from the DB (via a normal `GET /api/jobs/{id}`) and only misses historical log lines, not state.
- Historical log lines are not required to be replayable; the DB holds authoritative final state, Redis holds the live stream. If replay turns out to be needed later, log lines move to a DB table — this ADR does not block that.

## Decision 2: No-op auth, concretely

```python
# deps.py
async def get_current_user(db: Session = Depends(get_db)) -> User:
    # TODO(saas): replace with JWT verification. Until then, every
    # request is the single seeded demo user — see ADR 0002.
    return db.query(User).filter(User.username == "demo").one()
```

- Every router that needs the current user depends on `get_current_user`, never on a raw session, cookie, or header.
- The demo user is seeded in `main.py`'s `lifespan` startup if it does not already exist (idempotent).
- `Project.user_id` is a required FK (`nullable=False`) from the first migration. No endpoint ever creates a `Project` without going through `get_current_user()` to populate it.
- The swap to real auth touches exactly `deps.py` (the function body) and adds a login/token-issuance router; it does not touch `projects.py`, `jobs.py`, `exports.py`, or any Pydantic schema.

## Consequences

- Redis is load-bearing for both the job queue (ADR 0001, WEB-4) and now the log-streaming channel — a single Redis instance serves both roles unless load testing later says otherwise.
- The SSE endpoint holds a connection open per active viewer per job; this is fine at single-user/demo scale and should be revisited (connection limits, a dedicated pub/sub fan-out) before the SaaS phase's expected concurrency is known.
- Anyone reading `deps.py` should treat the `get_current_user` docstring/TODO as the one place the SaaS auth work starts.

## Related

- ADR 0001 — web UI stack
- `icm/roadmap/01_web-ui/CONTEXT.md` — Layer 3 (FastAPI application structure)
- `icm/roadmap/02_database/CONTEXT.md` — `Job` and `User` table ownership
