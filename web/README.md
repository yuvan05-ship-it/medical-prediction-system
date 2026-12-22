# Medical Prediction System — Frontend

React + Vite + TypeScript + Tailwind CSS frontend for the Medical Prediction System.

## Features

- **Multi-modal prediction**: Chest X-ray (CheXpert 14), Retinopathy, Kidney, ECG
- **Image enhancement pipeline**: NLM/DnCNN/U-Net denoising → CLAHE → Unsharp masking
- **Explainability**: Grad-CAM overlay with adjustable opacity
- **Real-time before/after comparison** slider
- **Interactive probability charts** (Recharts)
- **PDF report generation** (jsPDF + html2canvas)
- **Local history** with thumbnails (IndexedDB via localStorage)
- **Dark/light/system theme** with persistence
- **Responsive design** (mobile-first)
- **Accessible** (ARIA labels, keyboard navigation, focus management)

## Tech Stack

- **React 18** with TypeScript
- **Vite 5** for fast dev/build
- **Tailwind CSS 3** for styling
- **TanStack Query v5** for server state
- **React Router v6** for routing
- **Recharts** for visualizations
- **Lucide React** for icons
- **jsPDF + html2canvas** for PDF export

## Project Structure

```
web/
├── public/
│   └── favicon.svg
├── src/
│   ├── api/
│   │   └── client.ts          # API client with error mapping
│   ├── components/
│   │   ├── ui/                # Base UI components (Button, Input, Select, Card, Slider, Modal)
│   │   ├── BeforeAfterSlider.tsx
│   │   ├── DisclaimerBanner.tsx
│   │   ├── GradCAMOverlay.tsx
│   │   ├── HealthIndicator.tsx
│   │   ├── HistoryDrawer.tsx
│   │   ├── ImageUpload.tsx
│   │   ├── PredictionTable.tsx
│   │   ├── ProbabilityChart.tsx
│   │   ├── SettingsPanel.tsx
│   │   └── TimingBadges.tsx
│   ├── hooks/
│   │   ├── useApi.ts          # TanStack Query hooks
│   │   ├── useHistory.ts      # localStorage history management
│   │   └── useTheme.ts        # Theme context & persistence
│   ├── pages/
│   │   ├── PredictPage.tsx
│   │   ├── EnhancePage.tsx
│   │   └── ReportModal.tsx
│   ├── types/
│   │   └── api.ts             # TypeScript interfaces matching backend Pydantic schemas
│   ├── utils/
│   │   ├── base64.ts
│   │   └── format.ts
│   ├── App.tsx                # Main app with routing, header, modals
│   ├── main.tsx               # Entry point
│   ├── index.css              # Tailwind imports + custom styles
│   └── vite-env.d.ts
├── index.html
├── package.json
├── tsconfig.json
├── tsconfig.node.json
├── vite.config.ts
├── tailwind.config.js
├── postcss.config.js
└── eslint.config.js
```

## Getting Started

### Prerequisites

- Node.js 18+
- npm or pnpm

### Installation

```bash
cd web
npm install
```

### Development

```bash
npm run dev
```

Open http://localhost:5173

The frontend proxies API requests to `http://localhost:8000` by default. Configure `VITE_API_BASE` in `.env` to point to your backend.

### Production Build

```bash
npm run build
```

Output in `dist/` — deploy to any static host (Netlify, Vercel, Cloudflare Pages, etc.).

### Preview Production Build

```bash
npm run preview
```

## Environment Variables

Create `.env` file in `web/`:

```env
# Backend API base URL (default: http://localhost:8000)
VITE_API_BASE=http://localhost:8000
```

## API Contract

The frontend uses exact TypeScript interfaces matching the backend Pydantic schemas defined in `src/types/api.ts`.

### Key Endpoints Used

| Method | Path | Description |
|--------|------|-------------|
| GET | `/health` | Health check & model status |
| GET | `/modules` | Available prediction modules |
| POST | `/predict` | Run prediction with enhancement |
| POST | `/enhance` | Image enhancement only |

## Pages

### `/predict` — Main Prediction Page
- Image upload with drag & drop
- Module selector (Chest X-ray, Retinopathy, Kidney, ECG)
- Enhancement settings panel
- Before/After comparison slider
- Grad-CAM overlay toggle
- Interactive probability bar chart
- Sortable predictions table
- Processing time badges
- PDF report generation

### `/enhance` — Enhancement Only
- Same upload & settings as Predict
- Runs enhancement pipeline without model inference
- Shows pipeline visualization with presets
- Download enhanced image

### History (Drawer)
- Persistent local history with thumbnails
- Load previous results
- Delete individual entries
- Clear all history

## Components

### UI Components (`components/ui/`)
- `Button` — Multiple variants (primary, secondary, outline, ghost, destructive) with loading state
- `Input` — With label, error, helper text
- `Select` — Accessible native select wrapper
- `Card` — Header, Content, Footer subcomponents
- `Slider` — With value display and marks
- `Modal` — Portal-based with focus trap, ESC close, backdrop click close

### Feature Components
- `ImageUpload` — Drag & drop, preview, validation (10MB, image/*)
- `SettingsPanel` — Module selector + enhancement sliders
- `BeforeAfterSlider` — Draggable comparison with keyboard support
- `GradCAMOverlay` — Opacity slider, toggle
- `PredictionTable` — Sortable by name/probability/prediction
- `ProbabilityChart` — Horizontal bars colored by prediction
- `TimingBadges` — Color-coded timing pills
- `HistoryDrawer` — Slide-over panel with thumbnails
- `DisclaimerBanner` — Persistent top banner with modal
- `HealthIndicator` — Live API status with model count

## Hooks

- `useApi` — `useHealth`, `useModules`, `usePredict`, `useEnhance`
- `useHistory` — `history`, `addEntry`, `removeEntry`, `clearHistory`
- `useTheme` — `theme`, `setTheme`, `toggleTheme` (persists to localStorage)

## Utilities

- `base64.ts` — `base64ToDataUrl`, `dataUrlToBase64`, `fileToBase64`
- `format.ts` — `formatProbability`, `formatTime`, `formatTimestamp`, `getPredictionLabel`, `sortPredictions`

## Accessibility

- Semantic HTML5
- ARIA labels & roles
- Focus management (modals trap focus)
- Keyboard navigation (sliders, buttons, links)
- Color contrast (WCAG AA)
- Reduced motion respect
- Screen reader announcements for status changes

## Theming

Tailwind CSS with CSS variables for colors. Dark mode via `class` strategy.

```css
/* Light (default) */
:root { --color-primary: 37 99 235; ... }

/* Dark */
.dark { --color-primary: 96 165 250; ... }
```

Toggle via `useTheme` hook — persists to localStorage, respects `prefers-color-scheme`.

## Deployment

### Static Hosting (Netlify, Vercel, Cloudflare Pages)

1. Build: `npm run build`
2. Deploy `dist/` folder
3. Configure redirect for SPA routing (`/* → /index.html`)

### Docker

```dockerfile
FROM node:20-alpine AS builder
WORKDIR /app
COPY package*.json ./
RUN npm ci
COPY . .
RUN npm run build

FROM nginx:alpine
COPY --from=builder /app/dist /usr/share/nginx/html
COPY nginx.conf /etc/nginx/conf.d/default.conf
EXPOSE 80
```

`nginx.conf`:
```nginx
server {
    listen 80;
    root /usr/share/nginx/html;
    index index.html;
    location / {
        try_files $uri $uri/ /index.html;
    }
}
```

## Backend Integration

The frontend expects the backend at `VITE_API_BASE` (default `http://localhost:8000`).

### CORS

Backend must allow the frontend origin:
```python
# FastAPI
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "https://your-domain.com"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
```

### API Response Format

All endpoints return JSON matching `src/types/api.ts` interfaces.

## Scripts

| Command | Description |
|---------|-------------|
| `npm run dev` | Start dev server |
| `npm run build` | Production build |
| `npm run preview` | Preview production build |
| `npm run lint` | Run ESLint |
| `npm run typecheck` | Run TypeScript check |

## License

MIT — Final Year Project