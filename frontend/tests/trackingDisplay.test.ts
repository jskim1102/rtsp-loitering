import assert from "node:assert/strict";
import test from "node:test";
import { createElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { build } from "vite";
import { parseTracksMessage } from "../src/hooks/useTracksWs.ts";
import type { LoiteringStatus } from "../src/utils/tracking.ts";

test("WS 배회 상태가 바뀌면 V2 상태 줄, 영역 테두리, 기준 사람 이름표가 함께 바뀐다", async () => {
  // Node 시험에서도 화면이 쓰는 TSX를 그대로 렌더한다.
  const bundle = await build({
    configFile: false, logLevel: "silent",
    build: { ssr: "src/components/CameraGrid.tsx", write: false,
      rolldownOptions: { output: { paths: (id) => import.meta.resolve(id) } } },
  });
  assert.ok("output" in bundle);
  const [entry] = bundle.output;
  assert.equal(entry.type, "chunk");
  const { CameraTile } = await import(`data:text/javascript;base64,${Buffer.from(entry.code).toString("base64")}`);

  const timestamp = 1780000000.5;
  function display(loitering: LoiteringStatus | null) {
    const packet = parseTracksMessage(JSON.stringify({
      type: "tracks", timestamp, frame: { w: 100, h: 100 }, loitering,
      items: [7, 9].map((track_id) => ({ track_id, bbox: [5, 5, 20, 25], polygon: null, score: 1, is_new: false })),
    }));
    assert.ok(packet?.type === "tracks");
    return renderToStaticMarkup(createElement(CameraTile, {
      name: "정문", picture: null, zone: [[0, 0], [1, 0], [0, 1]], onZoneChange() {},
      tracks: packet.items, frameW: packet.frame.w, frameH: packet.frame.h,
      timestamp: packet.timestamp, loitering: packet.loitering, loiterSeconds: 12.5,
    }));
  }

  const waiting = display({ active: false, started_at: null, track_id: null, dwell: { "7": 9, "9": 3.5 } });
  assert.match(waiting, /영역 안 2명 · 판정까지 9초/);
  assert.match(waiting, /zone-outline zone-idle/);
  assert.doesNotMatch(waiting, /is-loitering|배회 중/);

  const active = display({ active: true, started_at: timestamp - 4, track_id: 9, dwell: { "7": 22, "9": 16.5 } });
  assert.match(active, /class="zone-status is-loitering"/);
  assert.match(active, /배회 중 0:04 · 영역 안 2명/);
  assert.match(active, /zone-outline zone-active/);
  assert.match(active, /background-color:#dc2626">#9 · 16초/);
  assert.match(active, />#7 · 22초/);

  const off = display({ active: false, started_at: null, track_id: null, dwell: { "7": 30 } });
  assert.match(off, /영역 안 1명 · 판정까지 0초/);
  assert.doesNotMatch(off, /is-loitering|zone-active|#dc2626|배회 중/);
  assert.doesNotMatch(display(null), /zone-status|배회 중| · \d+초/);
  assert.doesNotMatch(display({ active: false, started_at: null, track_id: null, dwell: {} }), /zone-status/);
});
