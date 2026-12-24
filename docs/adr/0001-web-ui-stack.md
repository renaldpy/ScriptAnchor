# ADR 0001: Web UI stack

**Status:** Accepted — 2026-12-17

## Context

Sprint `icm/roadmap/01_web-ui` wraps the existing pipeline (`engine/`, `run_phase1.py`, `run_chain_timeline.py`) in a server-side web application. Five decisions blocked the first line of code (`icm/roadmap/01_web-ui/decisions-needed.md`, WEB-1 through WEB-5). All five are resolved here.

## Decisions

| # | Area | Choice |
|---|---|---|
| WEB-1 | Front end | **React + Vite** |
| WEB-2 | Authentication | **No auth now; schema ready for multi-tenant SaaS later** |
| WEB-3 | WhisperX model storage | **HuggingFace default cache** (`~/.cache/whisperx`) |
| WEB-4 | Job execution | **Celery + Redis** |
| WEB-5 | Project storage layout | **One directory per project** (`projects/<id>/`) |

### WEB-1: React + Vite

Chosen over HTMX (the original recommendation) because the correction-review UI (replacing `review_corrections.py`) needs rich interactivity, and the project has a stated future direction toward a SaaS product where UI investment pays off sooner rather than later.

FastAPI serves API routes only (`/api/...`). The React app is built by Vite and served as static assets in production; in development, the Vite dev server proxies `/api` to FastAPI on a separate port.

### WEB-2: Deferred auth, SaaS-ready schema

The near-term goal is a local demo; the stated long-term goal is a hosted SaaS. To avoid a schema migration at that transition:

- A `User` table exists from day one.
- A single hardcoded "demo" user row is seeded at startup and owns every project created in the no-auth phase.
- `Project.user_id` is a required FK from day one — never nullable, never added later.
- `deps.py` exposes a `get_current_user()` FastAPI dependency that today always returns the demo user. Every router depends on it instead of reading a session or token directly.

When the SaaS phase starts, only `get_current_user()` changes (to real JWT verification); no table, column, or router signature changes.

### WEB-3: HuggingFace default cache

Models download automatically to `~/.cache/whisperx` on first use. Simpler than a pre-downloaded fixed path; the trade-off (needing internet on first run) is acceptable for both the local-demo and SaaS deployment targets, which both have internet access.

### WEB-4: Celery + Redis

Chosen over `ThreadPoolExecutor` despite the sprint being single-user today, to avoid migrating the job-execution model mid-flight when SaaS multi-user support lands (WEB-2's stated trajectory). Redis is both the Celery broker and result backend.

Job status is mirrored into the `Job` table (Sprint 02 database layer) on every state transition, so the API layer queries the DB for status, never Celery directly. This keeps `jobs.py` decoupled from Celery's internals and makes status queries fast regardless of worker load.

See ADR 0002 for how job logs stream from a Celery worker back to the React UI.

### WEB-5: One directory per project

`projects/<id>/` on disk, with the `Project.path` DB column holding the absolute path. Matches the existing pipeline's expectation of a working directory per run; trivial to isolate, back up, or delete a project.

## Consequences

- A Node/npm toolchain is now a build-time dependency (Vite), in addition to the existing Python/GPU requirements.
- Redis becomes a required runtime dependency, not just an optional cache — the app will not start job processing without it.
- The demo-user seed row must exist before any router that depends on `get_current_user()` can serve a request; this is a `lifespan` startup-check concern in `main.py`.
- Celery worker(s) must be deployed and started alongside the FastAPI process (two processes minimum, three with Redis).

## Related

- `icm/roadmap/01_web-ui/CONTEXT.md` — sprint identity and architecture
- `icm/roadmap/01_web-ui/decisions-needed.md` — the original trade-off tables
- ADR 0002 — SaaS-readiness pattern (auth no-op + job log streaming)
