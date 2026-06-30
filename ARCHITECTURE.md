# MNIST Dashboard Rebuild Architecture

## Scope
The previous Gradio dashboard features were rebuilt as a web app stack:

- Backend API: `FastAPI` + `SSE` training stream
- Frontend: `React` + `Tailwind` + `shadcn-style UI components`
- Structure: feature-based frontend modules and service-oriented backend modules

## Feature Mapping (Old -> New)
1. Train (live progress, logs, pause/resume, stop/save, checkpoints, early stop)
   - Old: Gradio generator queue in `app_ui.py`
   - New:
     - API: `POST /api/train/start`, `POST /api/train/pause`, `POST /api/train/stop`
     - Live events: `GET /api/train/events` (SSE)
     - State: `GET /api/train/state`
     - Frontend feature: `src/features/train/*`

2. Evaluate saved model
   - Old: Gradio evaluate tab
   - New:
     - API: `POST /api/evaluate`
     - Frontend feature: `src/features/evaluate/*`

3. Draw digit prediction
   - Old: Gradio sketchpad/image input
   - New:
     - API: `POST /api/predict`
     - Custom responsive canvas component
     - Frontend feature: `src/features/predict/*`

4. Checkpoint browser
   - Old: dropdown + refresh
   - New:
     - API: `GET /api/checkpoints`
     - Shared model-path selection card
     - Frontend feature: `src/features/checkpoints/*`

## Backend Design
`apps/api/`

- `main.py`
  - API routes + CORS + SSE transport
- `schemas.py`
  - Pydantic request/response contracts
- `services/mnist_service.py`
  - Model loading/cache, checkpoint listing, evaluate/predict helpers
- `services/training_manager.py`
  - Threaded training lifecycle manager with:
    - in-memory session state
    - pause/resume/stop flags
    - checkpoint persistence via existing `model_io.py`
    - SSE event queue with replay by event id

## Frontend Design
`apps/web/src/`

- `app/`
  - app entry and providers
- `pages/`
  - dashboard composition page
- `features/train/`
  - API client, SSE hook, train section UI
- `features/evaluate/`
  - evaluate API + section UI
- `features/predict/`
  - predict API + drawing canvas + section UI
- `features/checkpoints/`
  - checkpoint API + shared picker section
- `shared/ui/`
  - shadcn-style reusable primitives (`Button`, `Card`, `Input`, etc.)
- `shared/lib/`
  - HTTP client and shared types

## UI/UX Decisions
1. Single dashboard page with clear feature cards
2. Shared active model path across all features
3. SSE-backed live train status with progressive logs and metrics
4. Large touch-friendly drawing canvas with pointer events
5. Mobile-first layouts:
   - stacked cards on narrow screens
   - 2/3-column responsive grids on large screens
6. Visual system:
   - neutral + teal palette
   - non-default typography
   - subtle gradient backdrop

## Run Strategy
- Backend serves ML operations and live training events.
- Frontend consumes backend over HTTP/SSE (`VITE_API_BASE_URL`).
- This separates UI concerns from model/training compute concerns.
