import assert from "node:assert/strict";
import test from "node:test";
import { emptyLoitering, maskCoverage, stepLoitering } from "../src/utils/loitering.ts";
import type { Point } from "../src/utils/tracking.ts";

const a = { id: 7, coverage: 1 };
const b = { id: 9, coverage: 1 };
const entered = stepLoitering(emptyLoitering, 0, [a]);

test("한 명이 들어와 9.9초에는 대기하고 10초에 배회가 시작된다", () => {
  const waiting = stepLoitering(entered, 9.9, [a]);
  assert.equal(waiting.startedAt, null);
  assert.equal(stepLoitering(waiting, 10, [a]).startedAt, 10);
  assert.equal(emptyLoitering.enteredAt.size, 0);
});

test("둘째 사람이 5초에 들어오면 15초가 기준이고 먼저 나가면 첫 사람 기준으로 돌아간다", () => {
  const both = stepLoitering(entered, 5, [a, b]);
  assert.equal(stepLoitering(both, 10, [a, b]).startedAt, null);
  const active = stepLoitering(both, 15, [a, b]);
  assert.equal(active.startedAt, 15);
  assert.equal(active.refId, b.id);
  const alone = stepLoitering(both, 8, [a]);
  assert.equal(stepLoitering(alone, 10, [a]).startedAt, 10);
  assert.equal(alone.refId, a.id);
});

test("몸 중심이 안에 있어도 마스크 일부만 걸친 사람은 진입하지 않는다", () => {
  const zone: Point[] = [[0.25, 0], [1, 0], [1, 1], [0.25, 1]];
  const coverage = maskCoverage(zone, [0, 0.2, 0.6, 0.8]);
  assert.ok(coverage > 0 && coverage < 0.95);
  assert.equal(maskCoverage(zone, [0.3, 0.2, 0.6, 0.8]), 1);
  assert.equal(maskCoverage(zone, [0.3, 0.2, 0.3, 0.8]), 0);
  const partial = [{ id: a.id, coverage }];
  const state = stepLoitering(stepLoitering(emptyLoitering, 0, partial), 12, partial);
  assert.equal(state.enteredAt.size, 0);
  assert.equal(state.startedAt, null);
});

test("마스크 95%에서 진입하고, 이미 들어온 사람은 일부가 겹쳐도 머문 시간을 잇는다", () => {
  const partial = stepLoitering(emptyLoitering, 0, [{ ...a, coverage: 0.94 }]);
  const inside = stepLoitering(partial, 1, [{ ...a, coverage: 0.95 }]);
  const active = stepLoitering(inside, 11, [{ ...a, coverage: 0.5 }]);
  assert.equal(partial.enteredAt.size, 0);
  assert.equal(active.startedAt, 11);
  assert.equal(active.enteredAt.get(a.id), 1);
});

test("켜진 뒤 들어온 사람은 새 이벤트를 만들지 않고, 모두 나가면 꺼진다", () => {
  const active = stepLoitering(entered, 10, [a]);
  const joined = stepLoitering(active, 12, [a, b]);
  const remaining = stepLoitering(joined, 13, [b]);
  assert.equal(remaining.startedAt, 10);
  assert.equal(remaining.refId, a.id);
  assert.equal(remaining.enteredAt.get(b.id), 12);
  const cleared = stepLoitering(remaining, 14, [{ ...b, coverage: 0 }]);
  assert.equal(cleared.startedAt, null);
  assert.equal(cleared.enteredAt.size, 0);
  assert.equal(stepLoitering(cleared, 15, [b]).startedAt, null);
});
