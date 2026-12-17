import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
import "maplibre-gl/dist/maplibre-gl.css";
import "./index.css";
import App from "./app/App";
import { DemoBanner } from "./shared/DemoBanner";

createRoot(document.getElementById("root")!).render(
  <StrictMode>
    <App />
    <DemoBanner />
  </StrictMode>,
);
