import { useLayoutEffect, useRef, useState } from "react";
import CameraFormModal from "../components/CameraFormModal";
import { CameraTile, GridLayout } from "../components/CameraGrid";
import type { Point, Track, Zone } from "../utils/tracking";
import { CameraDashboard, type Cam, type CameraRow } from "../pages/CamerasPage";
import { emptyLoitering, LOITER_SECONDS, maskCoverage, stepLoitering } from "../utils/loitering";

interface Scene {
  name: string;
  height: number;
  lines: string;
  zone: Zone;
  people: { id: number; path: [seconds: number, x: number, footY: number][] }[];
}

// V2 목업의 40초 장면. 사람의 위치와 영역은 모두 영상 크기에 대한 비율이다.
const scenes: Scene[] = [
  {
    name: "정문 앞", height: 0.46,
    lines: "M0 .42H1 M.16 .42V.1H.84V.42 M.5 .1V.42 M.3 .42L.08 1 M.7 .42L.92 1",
    zone: [[0.28, 0.22], [0.72, 0.2], [0.8, 0.98], [0.2, 0.98]],
    people: [
      { id: 7, path: [[1, -0.08, 0.86], [4, 0.36, 0.88], [10, 0.42, 0.86], [18, 0.36, 0.9], [26, 0.4, 0.86], [29, 0.7, 0.84], [31, 1.08, 0.82]] },
      { id: 9, path: [[6, 1.08, 0.8], [9, 0.6, 0.82], [16, 0.56, 0.84], [24, 0.62, 0.8], [30, 0.56, 0.86], [33, 0.2, 0.9], [35.5, -0.08, 0.92]] },
      { id: 12, path: [[21, -0.08, 0.76], [24, 0.46, 0.78], [28, 0.48, 0.8], [31, -0.08, 0.8]] },
    ],
  },
  {
    name: "로비", height: 0.4,
    lines: "M0 .38H1 M.18 .04V.7 M.25 .04V.7 M.4 .04V.5 M.45 .04V.5 M.66 .38V.3H.9V.38",
    zone: [[0.56, 0.2], [0.94, 0.2], [0.94, 0.96], [0.56, 0.96]],
    people: [
      { id: 13, path: [[2, -0.08, 0.8], [13, 1.08, 0.8]] },
      { id: 15, path: [[12, -0.08, 0.74], [16, 0.565, 0.74], [35, 0.575, 0.74], [38, -0.08, 0.74]] },
      { id: 10, path: [[20, 1.08, 0.86], [22, 0.78, 0.86], [28, 0.74, 0.88], [30, 1.08, 0.88]] },
    ],
  },
  {
    name: "주차장 입구", height: 0.34,
    lines: "M0 .3H1 M.08 1L.3 .3 M.4 1L.46 .3 M.72 1L.62 .3 M.98 1L.78 .3 M.62 .5L.98 .44",
    zone: [[0.08, 0.4], [0.46, 0.3], [0.58, 0.9], [0.12, 0.96]],
    people: [
      { id: 21, path: [[0, -0.08, 0.8], [2.5, 0.28, 0.8], [12, 0.33, 0.76], [22, 0.27, 0.84], [32, 0.33, 0.78], [35, 0.7, 0.8], [37, 1.08, 0.8]] },
      { id: 11, path: [[5, 1.08, 0.7], [15, 0.68, 0.66], [25, 1.08, 0.62]] },
    ],
  },
  {
    name: "복도", height: 0.52,
    lines: "M0 0L.4 .3H.6L1 0 M0 1L.4 .46H.6L1 1 M.4 .3V.46 M.6 .3V.46 M.14 .12V.72 M.86 .12V.72",
    zone: null,
    people: [
      { id: 6, path: [[1, 1.08, 0.9], [4, 0.62, 0.88], [20, 0.58, 0.9], [30, 0.62, 0.88], [39, 0.6, 0.88]] },
      { id: 19, path: [[10, -0.08, 0.92], [22, 1.08, 0.9]] },
    ],
  },
];

const ellipse = Array.from({ length: 40 }, (_, i): Point => {
  const angle = i * 2 * Math.PI / 40;
  return [Math.cos(angle), Math.sin(angle)];
});

function tracksAt(scene: Scene, time: number): Track[] {
  const tracks: Track[] = [];
  for (const { id, path } of scene.people) {
    const end = path.findIndex(([t]) => t >= time);
    if (end < 0 || time < path[0][0]) continue;
    const [t0, x0, y0] = path[Math.max(0, end - 1)];
    const [t1, x1, y1] = path[end];
    const fraction = t1 === t0 ? 0 : (time - t0) / (t1 - t0);
    const x = x0 + (x1 - x0) * fraction;
    const y = y0 + (y1 - y0) * fraction - scene.height / 2;
    const rx = scene.height * 0.118;
    const ry = scene.height * 0.52;
    tracks.push({
      track_id: id, bbox: [x - rx, y - ry, x + rx, y + ry],
      polygon: ellipse.map(([u, v]) => [x + u * rx, y + v * ry]),
      score: 1, is_new: false,
    });
  }
  return tracks;
}

function MockPicture({ scene, cam, tracks }: { scene: Scene; cam: Cam; tracks: Track[] }) {
  const h = scene.height;
  return (
    <>
      <svg className="mock-video" viewBox="0 0 1 1" preserveAspectRatio="none" aria-hidden="true">
        <path d={scene.lines} fill="none" stroke="rgba(255,255,255,0.14)" vectorEffect="non-scaling-stroke" />
        {tracks.map(({ track_id, bbox: [left, top, right] }) => {
          const cx = (left + right) / 2;
          const head = h * 0.11;
          const width = h * 0.34 * 9 / 16;
          return (
            <g key={track_id} fill="#9ca3af">
              <ellipse cx={cx} cy={top + head} rx={head * 9 / 16} ry={head} />
              <rect x={cx - width / 2} y={top + 2 * head} width={width} height={h - 2 * head}
                rx={h * 0.08 * 9 / 16} ry={h * 0.08} />
            </g>
          );
        })}
      </svg>
      <span className="mock-camera-name">CAM-{String(cam.id).padStart(2, "0")}　{cam.name}</span>
    </>
  );
}

function MockCell({ cam, origin }: { cam: CameraRow; origin: number }) {
  const scene = scenes[cam.id - 1];
  const [zone, setZone] = useState<Zone>(scene?.zone ?? null);
  const [frame, setFrame] = useState({ tracks: [] as Track[], loitering: emptyLoitering });
  useLayoutEffect(() => {
    if (!scene) return;
    let state = emptyLoitering;
    let cycle = -1;
    function tick() {
      const elapsed = (performance.now() - origin) / 1000;
      const nextCycle = Math.floor(elapsed / 40);
      if (nextCycle !== cycle) state = emptyLoitering;
      cycle = nextCycle;
      const now = elapsed % 40;
      const tracks = tracksAt(scene, now);
      const seen = zone && cam.enabled
        ? tracks.map((track) => ({ id: track.track_id, coverage: maskCoverage(zone, track.bbox) })) : [];
      state = stepLoitering(state, now, seen);
      setFrame({ tracks, loitering: state });
    }
    tick();
    const timer = window.setInterval(tick, 100);
    return () => window.clearInterval(timer);
  }, [scene, cam.enabled, origin, zone]);

  const { now, enteredAt, refId, startedAt } = frame.loitering;
  return (
    <CameraTile name={cam.name} tracks={cam.enabled ? frame.tracks : []} frameW={1} frameH={1}
      zone={zone} onZoneChange={setZone} timestamp={now} loiterSeconds={LOITER_SECONDS}
      loitering={zone ? {
        active: startedAt !== null, started_at: startedAt, track_id: startedAt !== null ? refId : null,
        dwell: Object.fromEntries(Array.from(enteredAt, ([id, since]) => [id, now - since])),
      } : null}
      picture={scene ? <MockPicture scene={scene} cam={cam} tracks={frame.tracks} />
        : <span className="grid-cell-nosignal">신호 없음</span>} />
  );
}

export default function MockTrackingPreview() {
  const [origin] = useState(() => performance.now());
  const [cams, setCams] = useState<CameraRow[]>(() => scenes.map((scene, i) => ({
    id: i + 1, stream_key: `mock-${i + 1}`, name: scene.name,
    rtsp_url: `rtsp://viewer:***@192.168.0.${21 + i}/stream1`, created_at: "", version: 1,
    online: true, enabled: true, fps: i === 2 ? 12 : 15, trackFps: [8.1, 8, 8, 7.9][i],
  })));
  const nextId = useRef(scenes.length + 1);
  const [form, setForm] = useState<Cam | null>();
  const [gpuTarget, setGpuTarget] = useState(85);
  return (
    <>
      <CameraDashboard cams={cams} atCap={cams.length >= 16} gpuTarget={gpuTarget} gpuDuty={62}
        onGpuChange={setGpuTarget} onEdit={setForm}
        onDelete={(cam) => {
          if (window.confirm(`${cam.name} 삭제?`)) setCams((rows) => rows.filter((row) => row.id !== cam.id));
        }}
        onToggle={(key, on) => setCams((rows) => rows.map((row) => row.stream_key === key ? { ...row, enabled: on } : row))}
      >
        <GridLayout count={cams.length}>
          {cams.map((cam) => <MockCell key={cam.id} cam={cam} origin={origin} />)}
        </GridLayout>
      </CameraDashboard>
      <CameraFormModal open={form !== undefined} editCam={form ?? null} onClose={() => setForm(undefined)}
        onSave={async (name, address) => {
          let url: URL;
          try { url = new URL(address); } catch { return "RTSP URL을 확인하세요."; }
          if (url.protocol !== "rtsp:" && url.protocol !== "rtsps:") return "RTSP URL을 확인하세요.";
          if (url.password) url.password = "***";
          const changes = { name, rtsp_url: url.href };
          if (form) setCams((rows) => rows.map((row) => row.id === form.id ? { ...row, ...changes } : row));
          else {
            const id = nextId.current++;
            setCams((rows) => [...rows, { ...changes, id, stream_key: `mock-${id}`, created_at: "",
              version: 1, online: false, enabled: false }]);
          }
          return null;
        }} />
    </>
  );
}
