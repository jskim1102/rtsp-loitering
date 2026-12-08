import { trackColor } from "../utils/colors";
import type { Box, Loitering, Point, Zone } from "../utils/loitering";

export interface Track {
  track_id: number;
  bbox: Box;
  polygon: Point[] | null;
  score: number;
  is_new: boolean;
}

export interface OverlayProps {
  tracks: Track[];
  frameW: number;
  frameH: number;
  zone: Zone;
  loitering?: Loitering;
}

export function ZoneOutline({ points, mode }: {
  points: Point[];
  mode: "idle" | "active" | "edit" | "draw";
}) {
  const Shape = mode === "draw" ? "polyline" : "polygon";
  const coords = points.join(" ");
  return (
    <svg className={`zone-outline zone-${mode}`} viewBox="0 0 1 1" preserveAspectRatio="none" aria-hidden="true">
      <Shape points={coords} className="zone-keyline" />
      <Shape points={coords} />
    </svg>
  );
}

export default function TrackingOverlay({ tracks, frameW, frameH, zone, loitering }: OverlayProps) {
  const shapes = tracks.map(({ track_id, polygon, bbox: [x1, y1, x2, y2] }) => {
    const color = trackColor(track_id);
    return polygon && polygon.length >= 3
      ? <polygon key={track_id} color={color} points={polygon.join(" ")} />
      : <rect key={track_id} color={color} fill="none" x={x1} y={y1} width={x2 - x1} height={y2 - y1} />;
  });
  const active = loitering?.startedAt != null;
  return (
    <>
      <svg className="track-masks" viewBox={`0 0 ${frameW} ${frameH}`} preserveAspectRatio="none" aria-hidden="true">
        <g fill="currentColor" fillOpacity={0.35}>{shapes}</g>
        <g fill="none" stroke="currentColor" strokeWidth={2}>{shapes}</g>
      </svg>
      {zone && <ZoneOutline points={zone} mode={active ? "active" : "idle"} />}
      {tracks.map(({ track_id, bbox: [x, y] }) => {
        const entry = loitering?.enteredAt.get(track_id);
        return (
          <span key={track_id} className="track-label" style={{
            left: `${100 * x / frameW}%`,
            top: `max(0px, calc(${100 * y / frameH}% - 1em - 4px))`,
            backgroundColor: active && loitering.refId === track_id ? "#dc2626" : trackColor(track_id),
          }}>
            #{track_id}{entry != null && loitering && ` · ${Math.floor(loitering.now - entry)}초`}
          </span>
        );
      })}
    </>
  );
}
