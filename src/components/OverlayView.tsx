import { useEffect, useState } from "react";
import { listen } from "@tauri-apps/api/event";
import type { EngineEvent, HotkeyEvent } from "../types";

export function OverlayView() {
  const [active, setActive] = useState(false);
  const [handsFree, setHandsFree] = useState(false);
  const [caption, setCaption] = useState("");

  useEffect(() => {
    document.body.classList.add("overlay-mode");

    const unlistenHotkey = listen<HotkeyEvent>("hotkey-event", (e) => {
      if (e.payload.action === "start") {
        setActive(true);
        setHandsFree(e.payload.handsFree);
        setCaption("");
      } else if (e.payload.action === "stop") {
        setActive(false);
        setHandsFree(false);
      } else if (e.payload.action === "cancel") {
        setActive(false);
        setHandsFree(false);
        setCaption("");
      }
    });

    const unlistenEngine = listen<EngineEvent>("engine-event", (e) => {
      const ev = e.payload;
      if (ev.event === "partial" && ev.text) {
        setCaption(ev.text);
      } else if (ev.event === "final") {
        setCaption(ev.text ?? "");
      } else if (ev.event === "formatted" && ev.text) {
        setCaption(ev.text);
      }
    });

    return () => {
      document.body.classList.remove("overlay-mode");
      unlistenHotkey.then((f) => f());
      unlistenEngine.then((f) => f());
    };
  }, []);

  return (
    <div className="flex h-full w-full items-start justify-center pt-1.5">
      <div className="flex max-w-[420px] items-center gap-3 rounded-full border border-white/15 bg-zinc-950/90 px-4 py-2.5 shadow-2xl backdrop-blur-md">
        <span
          className={`h-2.5 w-2.5 shrink-0 rounded-full transition-colors ${
            active
              ? handsFree
                ? "animate-pulse bg-indigo-400"
                : "animate-pulse bg-rose-500"
              : "bg-zinc-400"
          }`}
        />
        <span className="truncate text-sm font-medium text-white">
          {caption || (active ? (handsFree ? "Hands-free listening..." : "Listening...") : "Processing...")}
        </span>
      </div>
    </div>
  );
}
