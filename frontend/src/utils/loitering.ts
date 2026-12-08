export type Point = [number, number];
export type Zone = Point[] | null;
export type Box = [number, number, number, number];

export const LOITER_SECONDS = 10;

export interface Loitering {
  now: number;
  enteredAt: ReadonlyMap<number, number>;
  refId: number | null;
  startedAt: number | null;
}

export const emptyLoitering: Loitering = {
  now: 0, enteredAt: new Map(), refId: null, startedAt: null,
};

function containsPoint(polygon: Point[], x: number, y: number): boolean {
  let inside = false;
  for (let i = 0, j = polygon.length - 1; i < polygon.length; j = i++) {
    const [xi, yi] = polygon[i];
    const [xj, yj] = polygon[j];
    if ((yi > y) !== (yj > y) && x < xi + (xj - xi) * (y - yi) / (yj - yi)) {
      inside = !inside;
    }
  }
  return inside;
}

// V2 목업과 같은 7×11 격자에서 타원 안의 표본만 가짜 사람의 마스크로 쓴다.
const mask: Point[] = [];
for (let row = 0; row < 11; row++) {
  for (let col = 0; col < 7; col++) {
    const u = (col + 0.5) / 7;
    const v = (row + 0.5) / 11;
    if ((2 * u - 1) ** 2 + (2 * v - 1) ** 2 <= 1) mask.push([u, v]);
  }
}

export function maskCoverage(zone: Point[], [left, top, right, bottom]: Box): number {
  if (left >= right || top >= bottom) return 0;
  let count = 0;
  for (const [u, v] of mask) {
    if (containsPoint(zone, left + u * (right - left), top + v * (bottom - top))) count++;
  }
  return count / mask.length;
}

export function stepLoitering(
  previous: Loitering,
  now: number,
  seen: ReadonlyArray<{ id: number; coverage: number }>,
): Loitering {
  const enteredAt = new Map<number, number>();
  let latest = -Infinity;
  let refId: number | null = null;
  for (const { id, coverage } of seen) {
    const since = previous.enteredAt.get(id);
    // 진입은 마스크 95% 이상, 진입 뒤에는 겹침이 사라진 프레임에서 나간다.
    if (since === undefined ? coverage < 0.95 : coverage <= 0) continue;
    const entry = since ?? now;
    enteredAt.set(id, entry);
    if (entry >= latest) {
      latest = entry;
      refId = id;
    }
  }
  if (refId === null) return { ...emptyLoitering, now };
  if (previous.startedAt !== null) return { ...previous, now, enteredAt };
  const due = latest + LOITER_SECONDS;
  return { now, enteredAt, refId, startedAt: now >= due ? due : null };
}
