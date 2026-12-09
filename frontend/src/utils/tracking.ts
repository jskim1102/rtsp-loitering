export type Point = [number, number];
export type Zone = Point[] | null;
export type Box = [number, number, number, number];

export interface Track {
  track_id: number;
  bbox: Box;
  polygon: Point[] | null;
  score: number;
  is_new: boolean;
}

export interface LoiteringStatus {
  active: boolean;
  started_at: number | null;
  track_id: number | null;
  dwell: Record<string, number>;
}

export function zoneStatusText(state: LoiteringStatus, timestamp: number, loiterSeconds: number | null): string {
  const dwell = Object.values(state.dwell);
  const count = `영역 안 ${dwell.length}명`;
  if (state.active) {
    if (state.started_at === null) return `배회 중 · ${count}`;
    const seconds = Math.max(0, Math.floor(timestamp - state.started_at));
    const elapsed = `${Math.floor(seconds / 60)}:${String(seconds % 60).padStart(2, "0")}`;
    return `배회 중 ${elapsed} · ${count}`;
  }
  if (!dwell.length) return "";
  if (loiterSeconds === null) return count;
  const remaining = Math.max(0, Math.ceil(loiterSeconds - Math.min(...dwell)));
  return `${count} · 판정까지 ${remaining}초`;
}
