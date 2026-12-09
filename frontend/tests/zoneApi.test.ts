import assert from "node:assert/strict";
import test from "node:test";
import { getZone, saveZone } from "../src/hooks/useZoneApi.ts";
import type { Point } from "../src/utils/tracking.ts";

const triangle: Point[] = [[0, 0], [1, 0], [0, 1]];
const edited: Point[] = [[0.25, 0.25], [1, 0], [0, 1]];

test("카메라 영역을 GET으로 열고 PUT으로 그리거나 고친 뒤 다시 읽고 DELETE로 지운다", async (t) => {
  let stored: { points: Point[] } | null = null;
  const requests: string[] = [];
  t.mock.method(globalThis, "fetch", async (path: string, init: RequestInit) => {
    assert.equal(path, "/api/ipcams/42/zone");
    requests.push(init.method!);
    if (init.method === "PUT") {
      assert.equal(new Headers(init.headers).get("Content-Type"), "application/json");
      stored = JSON.parse(String(init.body));
    }
    if (init.method === "DELETE") {
      assert.equal(init.body, undefined);
      stored = null;
      return new Response(null, { status: 204 });
    }
    return Response.json(stored);
  });

  assert.equal(await getZone(42), null);
  assert.deepEqual(await saveZone(42, triangle), triangle);
  assert.deepEqual(await getZone(42), triangle);
  assert.deepEqual(await saveZone(42, edited), edited);
  assert.deepEqual(await getZone(42), edited);
  assert.equal(await saveZone(42, null), null);
  assert.equal(await getZone(42), null);
  assert.deepEqual(requests, ["GET", "PUT", "GET", "PUT", "GET", "DELETE", "GET"]);
});

test("영역 API의 조회·저장·삭제 실패를 편집 화면에 전달한다", async (t) => {
  t.mock.method(globalThis, "fetch", async () => new Response(null, { status: 503 }));
  await assert.rejects(getZone(42), /503/);
  await assert.rejects(saveZone(42, edited), /503/);
  await assert.rejects(saveZone(42, null), /503/);
});
