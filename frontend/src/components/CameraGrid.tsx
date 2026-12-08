import { useEffect, useRef, useState } from "react";
import type { ReactNode } from "react";
import type { Cam } from "../pages/CamerasPage";
import { useTracksWs } from "../hooks/useTracksWs";
import { LOITER_SECONDS, type Loitering, type Zone } from "../utils/loitering";
import TrackingOverlay, { type OverlayProps } from "./TrackingOverlay";
import WhepPlayer from "./WhepPlayer";
import ZoneEditor from "./ZoneEditor";

export function GridLayout({ count, children }: { count: number; children: ReactNode }) {
  if (!count) return <p className="grid-empty">등록된 카메라가 없습니다.</p>;
  return <div className="grid" style={{ gridTemplateColumns: `repeat(${Math.min(count, 4)}, minmax(0, 1fr))` }}>{children}</div>;
}

function ZoneStatus({ state }: { state: Loitering }) {
  const count = state.enteredAt.size;
  if (!count || state.refId === null) return null;
  if (state.startedAt !== null) {
    const seconds = Math.floor(state.now - state.startedAt);
    const elapsed = `${Math.floor(seconds / 60)}:${String(seconds % 60).padStart(2, "0")}`;
    return <div className="zone-status is-loitering" role="status">배회 중 {elapsed} · 영역 안 {count}명</div>;
  }
  const remaining = Math.ceil(state.enteredAt.get(state.refId)! + LOITER_SECONDS - state.now);
  return <div className="zone-status" role="status">영역 안 {count}명 · 판정까지 {remaining}초</div>;
}

interface TileProps extends OverlayProps {
  name: string;
  aspect?: number;
  picture: ReactNode;
  editorPicture?: ReactNode;
  onZoneChange: (zone: Zone) => void;
}

export function CameraTile({
  name, aspect = 16 / 9, picture, editorPicture, zone, onZoneChange, ...overlay
}: TileProps) {
  const [editing, setEditing] = useState(false);

  function view(editor?: ReactNode) {
    // object-fit: contain 영상의 실제 사각형에 추적, 영역, 포인터 좌표를 함께 맞춘다.
    return (
      <div className="video-surface" style={{ width: `min(100%, ${aspect * 100}cqh)`, aspectRatio: aspect }}>
        {editor ? editorPicture ?? picture : picture}
        <TrackingOverlay {...overlay} zone={editor ? null : zone} />
        {editor}
      </div>
    );
  }
  return (
    <>
      <div className="grid-cell" role="group" aria-label={name}>
        {view()}
        <button className="video-btn" aria-haspopup="dialog" onClick={() => setEditing(true)}>
          {zone ? "영역 편집" : "영역 그리기"}
        </button>
        {zone && overlay.loitering && <ZoneStatus state={overlay.loitering} />}
      </div>
      {editing && <ZoneEditor name={name} zone={zone} renderView={view}
        onClose={() => setEditing(false)} onSave={(next) => {
          if (JSON.stringify(next) !== JSON.stringify(zone)) onZoneChange(next);
          setEditing(false);
        }} />}
    </>
  );
}

interface Props {
  cams: Cam[];
  onFps?: (streamKey: string, fps: number) => void;
  onTrackFps?: (streamKey: string, fps: number) => void;
  inferenceActive: Record<string, boolean>;
  epochs?: Record<number, number>;
}

function GridCell({ cam, onFps, onTrackFps, inferenceOn, zone, onZoneChange }: {
  cam: Cam;
  onFps: Props["onFps"];
  onTrackFps: Props["onTrackFps"];
  inferenceOn: boolean;
  zone: Zone;
  onZoneChange: (zone: Zone) => void;
}) {
  const videoRef = useRef<HTMLVideoElement>(null);
  const [video, setVideo] = useState({ w: 0, h: 0, stream: null as HTMLVideoElement["srcObject"] });
  const { items, frameW, frameH, trackFps } = useTracksWs(cam.stream_key, inferenceOn);

  useEffect(() => {
    const element = videoRef.current;
    if (!element) return;
    const update = () => setVideo({ w: element.videoWidth, h: element.videoHeight, stream: element.srcObject });
    element.addEventListener("loadedmetadata", update);
    element.addEventListener("resize", update);
    update();
    return () => {
      element.removeEventListener("loadedmetadata", update);
      element.removeEventListener("resize", update);
    };
  }, []);
  useEffect(() => { onTrackFps?.(cam.stream_key, trackFps); }, [cam.stream_key, onTrackFps, trackFps]);

  return (
    <CameraTile name={cam.name} zone={zone} onZoneChange={onZoneChange}
      aspect={video.h ? video.w / video.h : 16 / 9}
      tracks={inferenceOn && video.w ? items : []} frameW={frameW || video.w || 1} frameH={frameH || video.h || 1}
      picture={<WhepPlayer streamKey={cam.stream_key} videoRef={videoRef} onFps={(fps) => onFps?.(cam.stream_key, fps)} />}
      editorPicture={video.stream
        ? <video autoPlay muted playsInline className="grid-cell-video" ref={(el) => {
            if (el && el.srcObject !== video.stream) el.srcObject = video.stream;
          }} />
        : <span className="grid-cell-nosignal">신호 없음</span>}
    />
  );
}

export default function CameraGrid({ cams, onFps, onTrackFps, inferenceActive, epochs }: Props) {
  const [zones, setZones] = useState<Record<string, Zone>>({});
  return (
    <GridLayout count={cams.length}>
      {cams.map((cam) => (
        <GridCell key={`${cam.id}-${epochs?.[cam.id] ?? 0}`} cam={cam}
          onFps={onFps} onTrackFps={onTrackFps} inferenceOn={inferenceActive[cam.stream_key] ?? false}
          zone={zones[cam.stream_key] ?? null} onZoneChange={(zone) => setZones((prev) => ({ ...prev, [cam.stream_key]: zone }))} />
      ))}
    </GridLayout>
  );
}
