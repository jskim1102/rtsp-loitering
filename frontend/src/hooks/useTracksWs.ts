import { useEffect, useState } from "react";
import { sameOriginWsUrl } from "../utils/sameOriginWs.ts";
import type { LoiteringStatus, Track } from "../utils/tracking";

const RECONNECT_DELAY = 2000;
const TRACK_FPS_WINDOW_MS = 2000;

interface TracksFrame {
  type: "tracks";
  timestamp: number;
  frame: { w: number; h: number };
  items: Track[];
  loitering: LoiteringStatus | null;
}

export function parseTracksMessage(data: string): TracksFrame | { type: "tracker_reset" } | null {
  let message;
  try {
    message = JSON.parse(data);
  } catch {
    return null;
  }
  if (message?.type === "tracker_reset") return { type: "tracker_reset" };
  if (message?.type !== "tracks" || !Number.isFinite(message.timestamp) || !Array.isArray(message.items)) return null;
  const status = message.loitering;
  return {
    type: "tracks", timestamp: message.timestamp, frame: message.frame ?? { w: 0, h: 0 }, items: message.items,
    loitering: typeof status?.active === "boolean" && status.dwell && typeof status.dwell === "object"
      ? status : null,
  };
}

export function useTracksWs(streamKey: string, active: boolean) {
  const [frame, setFrame] = useState<TracksFrame | null>(null);
  const [trackFps, setTrackFps] = useState(0);

  useEffect(() => {
    let arrivals: number[] = [];
    function clear() {
      arrivals = [];
      setFrame(null);
      setTrackFps(0);
    }
    clear();
    if (!active) return;

    let unmounted = false;
    let reconnectTimer: number | null = null;
    let ws: WebSocket | null = null;
    const fpsTimer = window.setInterval(() => {
      if (unmounted) return;
      const cutoff = performance.now() - TRACK_FPS_WINDOW_MS;
      arrivals = arrivals.filter((time) => time >= cutoff);
      setTrackFps(arrivals.length / (TRACK_FPS_WINDOW_MS / 1000));
    }, 1000);
    // 같은 출처의 프록시로 붙는다 — 스킴은 화면 주소를 따른다(https → wss, http → ws).
    const wsUrl = sameOriginWsUrl(`/api/ipcams/${streamKey}/ws`);

    const connect = () => {
      if (unmounted) return;
      ws = new WebSocket(wsUrl);
      ws.onmessage = (message: MessageEvent) => {
        if (unmounted || typeof message.data !== "string") return;
        const payload = parseTracksMessage(message.data);
        if (payload?.type === "tracks") {
          arrivals.push(performance.now());
          setFrame(payload);
        } else if (payload?.type === "tracker_reset") {
          clear();
        }
      };
      ws.onclose = () => {
        if (!unmounted) {
          clear();
          reconnectTimer = window.setTimeout(connect, RECONNECT_DELAY);
        }
      };
      ws.onerror = () => ws?.close();
    };

    connect();
    return () => {
      unmounted = true;
      if (reconnectTimer !== null) window.clearTimeout(reconnectTimer);
      window.clearInterval(fpsTimer);
      ws?.close();
    };
  }, [active, streamKey]);

  function clearLoitering() {
    setFrame((current) => current?.loitering ? { ...current, loitering: null } : current);
  }
  return { frame: active ? frame : null, trackFps, clearLoitering };
}
