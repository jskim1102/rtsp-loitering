import { useId, useLayoutEffect, useRef, useState } from "react";
import type { PointerEvent, ReactNode } from "react";
import type { Point, Zone } from "../utils/tracking";
import { ZoneOutline } from "./TrackingOverlay";

interface Props {
  name: string;
  zone: Zone;
  renderView: (editor: ReactNode) => ReactNode;
  onSave: (zone: Zone) => void | Promise<void>;
  onClose: () => void;
}

function position(event: PointerEvent<HTMLDivElement>): Point {
  const rect = event.currentTarget.getBoundingClientRect();
  const clamp = (n: number) => Math.max(0, Math.min(1, n));
  return [clamp((event.clientX - rect.left) / rect.width), clamp((event.clientY - rect.top) / rect.height)];
}

export default function ZoneEditor({ name, zone, renderView, onSave, onClose }: Props) {
  const [draft, setDraft] = useState<Point[]>(zone ?? []);
  const [closed, setClosed] = useState(zone !== null);
  const [hover, setHover] = useState<Point | null>(null);
  const [saving, setSaving] = useState(false);
  const [error, setError] = useState("");
  const drag = useRef<number | null>(null);
  const dialog = useRef<HTMLDialogElement>(null);
  const surface = useRef<HTMLDivElement>(null);
  const titleId = useId();
  const hintId = useId();

  useLayoutEffect(() => {
    const element = dialog.current!;
    element.showModal();
    surface.current?.focus();
    return () => element.close();
  }, []);

  function move(index: number, point: Point) {
    setDraft((points) => points.map((old, i) => i === index ? point : old));
  }

  async function save(next: Zone) {
    if (saving) return;
    setSaving(true);
    setError("");
    try {
      if (JSON.stringify(next) !== JSON.stringify(zone)) await onSave(next);
      onClose();
    } catch {
      setError(next ? "영역을 저장하지 못했습니다. 다시 시도하세요." : "영역을 지우지 못했습니다. 다시 시도하세요.");
      setSaving(false);
    }
  }

  function pointerDown(event: PointerEvent<HTMLDivElement>) {
    if (!event.isPrimary || event.button !== 0) return;
    event.preventDefault();
    event.currentTarget.focus();
    const handle = (event.target as Element).closest<HTMLButtonElement>("[data-vertex]");
    if (handle) {
      const index = Number(handle.dataset.vertex);
      if (closed) {
        drag.current = index;
        event.currentTarget.setPointerCapture(event.pointerId);
      } else if (index === 0 && draft.length >= 3) {
        setClosed(true);
      }
    } else if (!closed) {
      const point = position(event);
      setDraft([...draft, point]);
      setHover(null);
    }
  }

  const hint = closed ? "꼭짓점을 끌어 옮기세요" : draft.length >= 3
    ? "첫 점을 누르거나 Enter 로 닫기" : "영상을 눌러 꼭짓점을 찍으세요";
  const editor = (
    <div
      ref={surface}
      className={`zone-input${closed ? "" : " drawing"}`}
      inert={saving}
      role="group"
      tabIndex={0}
      aria-label="영역 편집 화면"
      aria-describedby={hintId}
      onPointerDown={pointerDown}
      onPointerMove={(event) => {
        if (!event.isPrimary) return;
        if (drag.current !== null) move(drag.current, position(event));
        else if (!closed) setHover(position(event));
      }}
      onPointerUp={() => { drag.current = null; }}
      onLostPointerCapture={() => { drag.current = null; }}
      onPointerLeave={() => setHover(null)}
      onKeyDown={(event) => {
        if (closed) return;
        if (event.key === "Enter" && draft.length >= 3) setClosed(true);
        else if (event.key === "Backspace") setDraft(draft.slice(0, -1));
        else return;
        event.preventDefault();
      }}
    >
      {draft.length > 0 && (
        <ZoneOutline points={!closed && hover ? [...draft, hover] : draft} mode={closed ? "edit" : "draw"} />
      )}
      {draft.map(([x, y], i) => (
        <button key={i} type="button" data-vertex={i}
          className={`zone-handle${!closed && i === 0 && draft.length >= 3 ? " can-close" : ""}`}
          style={{ left: `${x * 100}%`, top: `${y * 100}%` }}
          aria-label={`꼭짓점 ${i + 1}`}
          onKeyDown={(event) => {
            if (!closed) return;
            const delta: Record<string, Point> = {
              ArrowLeft: [-0.005, 0], ArrowRight: [0.005, 0],
              ArrowUp: [0, -0.005], ArrowDown: [0, 0.005],
            };
            const step = delta[event.key];
            if (!step) return;
            event.preventDefault();
            move(i, [Math.max(0, Math.min(1, x + step[0])), Math.max(0, Math.min(1, y + step[1]))]);
          }}
        />
      ))}
    </div>
  );

  return (
    <dialog ref={dialog} className="modal zone-modal" aria-labelledby={titleId} aria-busy={saving}
      onCancel={(event) => { event.preventDefault(); if (!saving) onClose(); }}>
      <h2 id={titleId}>{name} — 배회 영역</h2>
      <div className="zone-modal-view">{renderView(editor)}</div>
      <p className="zone-modal-hint" id={hintId}>{hint} · Esc 취소</p>
      {error && <p className="form-error" role="alert">{error}</p>}
      <div className="modal-actions">
        {zone && <button className="danger" disabled={saving} onClick={() => {
          if (window.confirm(`${name} 영역을 지울까요?`)) void save(null);
        }}>영역 지우기</button>}
        <button disabled={saving} onClick={() => {
          setDraft([]);
          setClosed(false);
          setHover(null);
          surface.current?.focus();
        }}>새로 그리기</button>
        <button disabled={saving} onClick={onClose}>취소</button>
        <button className="primary" disabled={saving || !closed || draft.length < 3} onClick={() => void save(draft)}>
          {saving ? "처리 중…" : "저장"}
        </button>
      </div>
    </dialog>
  );
}
