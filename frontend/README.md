# Evidentara Frontend

Modern React + TypeScript + Vite + Tailwind CSS frontend application for **Evidentara** (Medical & Biomedical AI Research Assistant).

---

## 1. Directory Structure

```text
frontend/
├── public/                  # Static assets
├── src/
│   ├── assets/              # Icons and images
│   ├── components/
│   │   ├── layout/          # Sidebar, Header, MainLayout
│   │   ├── chat/            # ChatWindow, ChatInput, MessageBubble, DomainSelector, SourcePanel
│   │   ├── dashboard/       # StatusCard, DomainCard, ResearchOverview
│   │   └── common/          # Button, Loader, ErrorMessage
│   ├── pages/               # Dashboard, AIChat, MedicalAI, BiomedicalAI, ResearchAnalytics, SystemStatus
│   ├── services/            # api.ts (Typed Axios client)
│   ├── hooks/               # useChat.ts, useSystemStatus.ts
│   ├── context/             # AppContext.tsx
│   ├── types/               # chat.ts, system.ts
│   ├── App.tsx              # React Router setup
│   ├── main.tsx             # Entry point
│   ├── index.css            # Tailwind directives
│   └── vite-env.d.ts        # Environment typings
├── legacy/                  # Archived frontend notes and migration history
├── package.json             # NPM dependencies & scripts
├── tsconfig.json            # TypeScript configuration
├── vite.config.ts           # Vite build config
├── tailwind.config.js       # Tailwind CSS design system
└── README.md
```

---

## 2. Environment Configuration

Create or update `.env` in `frontend/`:
```ini
VITE_API_BASE_URL=http://127.0.0.1:8000/api/v1
```

For production deployment, update `VITE_API_BASE_URL` to point to the deployed FastAPI backend endpoint.

---

## 3. Development Server

From the `frontend/` directory:
```powershell
cd frontend
npm run dev
```
Open [http://localhost:5173](http://localhost:5173) in your browser.

---

## 4. Production Build

To compile TypeScript and produce an optimized static production bundle:
```powershell
cd frontend
npm run build
```
Output files will be generated in `frontend/dist/`.

To preview the production build locally:
```powershell
npm run preview
```
