# ZENVIA — Beyond the Canopy

**Multimodal AI for Biodiversity Discovery & Unknown Species Recognition**  
Built for **Ooty Hacks 2026 — Mission 02: Beyond the Canopy**

---

## Quick Start

```bash
npm install
npm run dev
```

To create a production build and run type-checking:

```bash
npm run build
npm run preview
```

---

## Backend Integration

Copy `.env.example` to `.env` and configure your ML inference server:

```env
VITE_API_BASE_URL=https://your-backend.example.com
VITE_API_PREDICT_ENDPOINT=/api/v1/predict
VITE_API_STATUS_ENDPOINT=/api/v1/jobs
VITE_API_REPORT_ENDPOINT=/api/v1/reports
VITE_API_HEALTH_ENDPOINT=/api/v1/health
VITE_DEMO_MODE=false
```

### API Contract (`src/services/predictionApi.ts`)

- **`POST {VITE_API_BASE_URL}{VITE_API_PREDICT_ENDPOINT}`** (`multipart/form-data`)
  - `files`: one or more uploaded audio, image, or structured data files
  - `file_manifest`: JSON metadata entry per file (`id`, `name`, `modality`, `extension`, `size`)
  - `observation_note`: optional text note
  - `metadata`: JSON object (`note`, `location`, `recordedAt`, `habitat`, `weather`, `submittedAt`)
- Supports both:
  - **Synchronous response** returning a `PredictionResult` JSON payload (or `{ mode: "sync", result: ... }`)
  - **Asynchronous job polling** returning `{ mode: "async", jobId: "..." }`, polled via `GET {VITE_API_STATUS_ENDPOINT}/:jobId`
- **Demo Mode**: When `VITE_API_BASE_URL` is unset (or `VITE_DEMO_MODE=true`), the frontend runs in clearly labelled **DEMO MODE** without fabricating species identifications or confidence scores.

---

## Team Photographs

Replace the neutral placeholders in the white **Creators** section by placing actual photographs in:

- `public/images/creators/pruthivika.jpg`
- `public/images/creators/sarvajith-sri-ram.jpg`
- `public/images/creators/naveenya.jpg`
- `public/images/creators/naveena.jpg`

(Or update `photoPath` in `src/data/creators.ts`.)

---

## Project Structure

```
src/
  components/
    SplashScreen.tsx          # Session-aware 2–3s cinematic intro
    Navbar.tsx                # Sticky navigation with scroll tracking & mobile menu
    HomeSection.tsx           # Hero + RECOGNISE / DISCOVER / UNDERSTAND
    MissionSection.tsx        # Guided evidence exploration
    EvidenceSelector.tsx      # Left selector (Audio / Images / Mixed)
    AnalysisRoute.tsx         # Connected dynamic analysis pathway
    PredictionsSection.tsx    # Observation workspace wrapper + connection badge
    ChatWorkspace.tsx         # Persistent assistant workspace & session history
    FileUpload.tsx            # Drag-and-drop multi-file uploader + '+' trigger
    FilePreview.tsx           # Validated file previews, inline audio, progress
    ProcessingStatus.tsx      # Stage-by-stage progress indicator
    AudioWaveformPreview.tsx  # Real Web Audio API waveform & playback
    EvidencePreview.tsx       # Source evidence viewer (image, audio, CSV/XLSX/JSON)
    ResultReport.tsx          # Minimal warm-white modal report
    CreatorSection.tsx        # All-white section with 4 distinct team profiles
  data/
    missionRoutes.ts
    creators.ts
  hooks/
    useActiveSection.ts
  services/
    predictionApi.ts          # Modular live API + clearly labelled Demo Mode adapter
  styles/
    theme.css                 # Design tokens, typography, motion preferences
  types/
    prediction.ts             # Strongly typed prediction & evidence contracts
  utils/
    fileHelpers.ts            # Validation, CSV/JSON/XLS/XLSX preview parsing, stages
public/
  images/
    forest/                   # Canopy hero & mist photography
    creators/                 # Drop team member photos here
```
