import { useEffect, useRef, useState } from "react";
import type { ReactNode } from "react";
import type { Cam } from "../pages/CamerasPage";
import { useTracksWs } from "../hooks/useTracksWs";
import { useZoneApi } from "../hooks/useZoneApi";
import { zoneStatusText, type Zone } from "../utils/tracking";
import TrackingOverlay, { type OverlayProps } from "./TrackingOverlay";
import WhepPlayer from "./WhepPlayer";
import ZoneEditor from "./ZoneEditor";

export function GridLayout({ count, children }: { count: number; children: ReactNode }) {
  if (!count) return <p className="grid-empty">등록된 카메라가 없습니다.</p>;
  return <div className="grid" style={{ gridTemplateColumns: `repeat(${Math.min(count, 4)}, minmax(0, 1fr))` }}>{children}</div>;
}

interface TileProps extends Omit<OverlayProps, "zone"> {
  name: string;
  zone: Zone | undefined;
  retryZoneLoad?: () => void;
  aspect?: number;
  picture: ReactNode;
  editorPicture?: ReactNode;
  timestamp: number;
  loiterSeconds: number | null;
  onZoneChange: (zone: Zone) => void | Promise<void>;
}

export function CameraTile({
  name, aspect = 16 / 9, picture, editorPicture, zone, retryZoneLoad, onZoneChange,
  timestamp, loiterSeconds, ...overlay
}: TileProps) {
  const [editing, setEditing] = useState(false);
  const status = overlay.loitering ? zoneStatusText(overlay.loitering, timestamp, loiterSeconds) : "";

  function view(editor?: ReactNode) {
    // object-fit: contain 영상의 실제 사각형에 추적, 영역, 포인터 좌표를 함께 맞춘다.
    return (
      <div className="video-surface" style={{ width: `min(100%, ${aspect * 100}cqh)`, aspectRatio: aspect }}>
        {editor ? editorPicture ?? picture : picture}
        <TrackingOverlay {...overlay} zone={editor ? null : zone ?? null} />
        {editor}
      </div>
    );
  }
  return (
    <>
      <div className="grid-cell" role="group" aria-label={name}>
        {view()}
        {zone === undefined
          ? <button className="video-btn" disabled={!retryZoneLoad} onClick={retryZoneLoad}>
              {retryZoneLoad ? "영역 불러오기 실패 · 재시도" : "영역 불러오는 중…"}
            </button>
          : <button className="video-btn" aria-haspopup="dialog" onClick={() => setEditing(true)}>
              {zone ? "영역 편집" : "영역 그리기"}
            </button>}
        {status && <div className={`zone-status${overlay.loitering?.active ? " is-loitering" : ""}`} role="status">{status}</div>}
      </div>
      {editing && zone !== undefined && <ZoneEditor name={name} zone={zone} renderView={view}
        onClose={() => setEditing(false)} onSave={onZoneChange} />}
    </>
  );
}

interface Props {
  cams: Cam[];
  onFps?: (streamKey: string, fps: number) => void;
  onTrackFps?: (streamKey: string, fps: number) => void;
  inferenceActive: Record<string, boolean>;
  loiterSeconds: number | null;
  epochs?: Record<number, number>;
}

function GridCell({ cam, onFps, onTrackFps, inferenceOn, loiterSeconds }: {
  cam: Cam;
  onFps: Props["onFps"];
  onTrackFps: Props["onTrackFps"];
  inferenceOn: boolean;
  loiterSeconds: number | null;
}) {
  const videoRef = useRef<HTMLVideoElement>(null);
  const [video, setVideo] = useState({ w: 0, h: 0, stream: null as HTMLVideoElement["srcObject"] });
  const { frame, trackFps, clearLoitering } = useTracksWs(cam.stream_key, inferenceOn);
  const { zone, retryLoad, save } = useZoneApi(cam.id);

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
    <CameraTile name={cam.name} zone={zone} retryZoneLoad={retryLoad}
      onZoneChange={async (next) => { await save(next); clearLoitering(); }}
      aspect={video.h ? video.w / video.h : 16 / 9}
      tracks={video.w && frame ? frame.items : []} frameW={frame?.frame.w || video.w || 1} frameH={frame?.frame.h || video.h || 1}
      loitering={frame?.loitering ?? null} timestamp={frame?.timestamp ?? 0} loiterSeconds={loiterSeconds}
      picture={<WhepPlayer streamKey={cam.stream_key} videoRef={videoRef} onFps={(fps) => onFps?.(cam.stream_key, fps)} />}
      editorPicture={video.stream
        ? <video autoPlay muted playsInline className="grid-cell-video" ref={(el) => {
            if (el && el.srcObject !== video.stream) el.srcObject = video.stream;
          }} />
        : <span className="grid-cell-nosignal">신호 없음</span>}
    />
  );
}

export default function CameraGrid({ cams, onFps, onTrackFps, inferenceActive, epochs, loiterSeconds }: Props) {
  return (
    <GridLayout count={cams.length}>
      {cams.map((cam) => (
        <GridCell key={`${cam.id}-${cam.stream_key}-${epochs?.[cam.id] ?? 0}`} cam={cam}
          onFps={onFps} onTrackFps={onTrackFps} inferenceOn={inferenceActive[cam.stream_key] ?? false}
          loiterSeconds={loiterSeconds} />
      ))}
    </GridLayout>
  );
}
