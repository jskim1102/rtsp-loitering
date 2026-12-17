import { useEffect, useState } from "react";

interface TrackerInfo {
  name: string;
  available: string[];
  // false = 켜진 방식이 아직 모델을 내려받거나 올리는 중
  ready?: boolean;
}

// 사람을 찾고 따라가는 두 방식. name 은 backend registry 의 이름이다.
const SLOTS = [
  { name: "samurai", label: "Tracker", hint: "YOLO가 찾은 사람을 SAM2가 따라갑니다" },
  { name: "detector", label: "Detector", hint: "YOLO만으로 찾고 위치로 같은 사람을 잇습니다" },
];

export default function TrackerSwitchBar() {
  const [info, setInfo] = useState<TrackerInfo | null>(null);
  const [switching, setSwitching] = useState(false);
  const [error, setError] = useState("");

  // 모델 준비가 끝날 때까지 2초마다 다시 묻는다 (처음 켜면 모델을 내려받느라 몇 분 걸린다).
  const settled = info !== null && info.ready !== false;
  useEffect(() => {
    if (settled) return;
    let cancelled = false;
    const load = () =>
      fetch(`/api/tracker`)
        .then(async (response) => {
          if (!response.ok) throw new Error(`HTTP ${response.status}`);
          return (await response.json()) as TrackerInfo;
        })
        .then((next) => {
          if (cancelled) return;
          setInfo(next);
          setError("");
        })
        .catch((reason) => {
          if (!cancelled) setError(`방식 정보를 불러오지 못했습니다: ${reason}`);
        });
    void load();
    const timer = window.setInterval(load, 2000);
    return () => {
      cancelled = true;
      window.clearInterval(timer);
    };
  }, [settled]);

  const select = async (name: string, label: string) => {
    if (!window.confirm(
      `방식을 ${label}(으)로 바꿉니다. 모든 카메라의 추적이 다시 시작되어 ID와 머문 시간을 처음부터 셉니다. 계속할까요?`,
    )) {
      return;
    }
    setSwitching(true);
    setError("");
    try {
      const response = await fetch(`/api/tracker`, {
        method: "PUT",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ name }),
      });
      if (!response.ok) throw new Error(`HTTP ${response.status}`);
      setInfo((await response.json()) as TrackerInfo);
    } catch (reason) {
      setError(`방식 변경에 실패했습니다: ${reason}`);
    } finally {
      setSwitching(false);
    }
  };

  return (
    <>
      <div className="tracker-switch" aria-label="방식 선택">
        {SLOTS.map(({ name, label, hint }) => {
          const on = info?.name === name;
          return (
            <button
              key={name}
              type="button"
              className={`tracker-switch-item${on ? " on" : ""}`}
              disabled={on || switching || !info?.available.includes(name)}
              title={hint}
              aria-pressed={on}
              onClick={() => void select(name, label)}
            >
              {label}
            </button>
          );
        })}
      </div>
      {info?.ready === false && (
        <p className="tracker-switch-preparing" role="status">
          모델을 준비하는 중입니다. 처음 켤 때는 모델을 내려받느라 몇 분 걸립니다.
        </p>
      )}
      {error && <p className="form-error tracker-switch-error">{error}</p>}
    </>
  );
}
