import { useEffect, useState } from "react";
import type { Point, Zone } from "../utils/tracking";

async function requestZone(id: number, init: RequestInit): Promise<Zone> {
  const response = await fetch(`/api/ipcams/${id}/zone`, init);
  if (!response.ok) throw new Error(`HTTP ${response.status}`);
  if (init.method === "DELETE") return null;
  const body = await response.json();
  if (init.method === "GET" && body === null) return null;
  const points = body?.points;
  if (!Array.isArray(points) || points.length < 3 || !points.every((p): p is Point =>
    Array.isArray(p) && p.length === 2 && p.every((n) => Number.isFinite(n) && n >= 0 && n <= 1)
  )) throw new Error("영역 좌표를 읽을 수 없습니다.");
  return points;
}

export function getZone(id: number, signal?: AbortSignal) {
  return requestZone(id, { method: "GET", signal });
}

export function saveZone(id: number, zone: Zone) {
  if (zone === null) return requestZone(id, { method: "DELETE" });
  return requestZone(id, {
    method: "PUT", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ points: zone }),
  });
}

export function useZoneApi(id: number) {
  const [zone, setZone] = useState<Zone>();
  const [loadFailed, setLoadFailed] = useState(false);
  const [attempt, setAttempt] = useState(0);

  useEffect(() => {
    const controller = new AbortController();
    const { signal } = controller;
    setZone(undefined);
    setLoadFailed(false);
    getZone(id, signal).then((points) => {
      if (!signal.aborted) setZone(points);
    }).catch(() => {
      if (!signal.aborted) setLoadFailed(true);
    });
    return () => controller.abort();
  }, [id, attempt]);

  return {
    zone,
    retryLoad: loadFailed ? () => setAttempt((n) => n + 1) : undefined,
    save: async (next: Zone) => setZone(await saveZone(id, next)),
  };
}
