# FireSight AI — Frontend

React + Vite + react-leaflet + Tailwind dashboard UI for the FireSight AI wildfire
disaster-intelligence platform.

## Run locally
```
npm install
npm run dev
```
Open http://localhost:5173

## Build for deployment
```
npm run build
```
Output goes to `dist/` — deploy to Vercel, Netlify, or any static host.

## IMPORTANT: sample data
`src/data/sampleData.js` contains illustrative placeholder data (fire locations,
risk scores, SHAP-style factor weights) used only to build and demo this UI.
None of it is real model output. Replace this file with a real API client
pointed at your FastAPI backend once Phase 3 training is complete — the shape
of the data (see the exported objects) is what each component expects, so the
swap should be a drop-in replacement.

## Structure
- `src/components/TelemetryStrip.jsx` — live status bar (signature element)
- `src/components/LayerRail.jsx` — map layer toggles
- `src/components/MapView.jsx` — the Leaflet map with all data layers
- `src/components/VillagePanel.jsx` — slide-in risk detail + explanation chart
- `src/components/ResponsibleAIBand.jsx` — persistent disclaimer band
- `src/data/sampleData.js` — placeholder data (see above)

## Design tokens
Colors, fonts, and the FSI five-tier danger scale are defined in
`tailwind.config.js` — keep risk-badge colors consistent with that file if you
extend the UI.
