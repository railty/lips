import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
import { App } from "./App";
import { OverlayView } from "./components/OverlayView";
import "./index.css";

const params = new URLSearchParams(window.location.search);
const isOverlay = params.get("window") === "overlay";

createRoot(document.getElementById("root")!).render(
  <StrictMode>{isOverlay ? <OverlayView /> : <App />}</StrictMode>
);
