"""item 13: 시간 공백·장면 변경 뒤에는 tracker session 과 그 카메라의 배회 타이머를 새로 시작해야 한다.

실제 StreamManager · TrackerRunner(프로세스 미기동) · _SessionRouter · LoiteringDetector 를 쓰고
캡처와 tracker adapter 만 가짜로 둔다. 모델·RTSP·스레드는 띄우지 않는다.
옛 session 을 이어 쓰면 공백 전에 구역에 들어온 사람의 체류 시작 시각이 그대로 남아, 다시 보이는
첫 프레임에서 체류 시간이 공백만큼 부풀고 배회 알림이 곧바로 켜진다.
session 을 새로 시작해도 카메라의 구역(zone)은 남아야 한다 — 구역은 PUT/DELETE 와 서버 시작 때만 다시 실린다.
"""

from __future__ import annotations

import numpy as np
import pytest

import app.streaming.capture as capture_mod
import app.streaming.manager as manager_mod
from app import config
from app.streaming.capture import VideoCaptureThread
from app.streaming.manager import StreamManager
from app.tracking.base import Track
from app.tracking.runner import TrackerRunner, _SessionRouter

SID = "ipcam-north"
SMALL = (12, 16, 3)
FULL_ZONE = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]
T0 = 1000.0
# 배회 기준 시간보다 긴 공백 — 옛 타이머를 이어 쓰면 다시 보이자마자 알림이 켜진다.
GAP = config.LOITER_SECONDS + 60.0


class _GhostSession:
    """session 마다 ID 를 1 부터 매긴다 (실제 adapter 들처럼 새 session = 새 번호)."""

    def __init__(self, camera_id: str) -> None:
        self.camera_id = camera_id
        self.updates = 0
        self.closed = False

    def update(self, frame, ts):
        self.updates += 1
        # 구역(전체 화면) 안에 완전히 들어온 사람 한 명.
        return [Track(track_id=1, bbox=(0, 0, 4, 4), polygon=None, score=0.9, is_new=self.updates == 1)]

    def reset(self) -> None:
        self.updates = 0

    def close(self) -> None:
        self.closed = True


class _Adapter:
    name = "samurai"
    device = "cpu"

    def __init__(self) -> None:
        self.created: list[_GhostSession] = []

    def create_session(self, camera_id, config):
        session = _GhostSession(camera_id)
        self.created.append(session)
        return session


class _FakeCapture:
    """VideoCaptureThread 대역 — 스레드 없이 ref-count 와 frame 콜백만 흉내 낸다."""

    def __init__(self, source_id, source, *, frame_callback=None, inference_interval=0.0):
        self.source_id = source_id
        self.source = source
        self._frame_cb = frame_callback
        self._ref = 0
        self._running = False
        self._dead = False

    def acquire_viewer(self):
        self._ref += 1

    def _ensure_running(self):
        if self._dead:
            return False
        if self._ref > 0:
            self._running = True
        return self._running

    def adopt_viewers(self, n):
        self._ref = max(0, n)

    def release_viewer(self):
        self._ref = max(0, self._ref - 1)
        if self._ref == 0:
            self._running = False
        return None

    def force_stop(self):
        self._dead = True
        self._running = False

    @property
    def is_running(self):
        return self._running

    @property
    def ref_count(self):
        return self._ref

    def set_inference_interval(self, interval):
        pass

    @property
    def source_fps(self):
        return 30.0

    def emit(self, frame, ts):
        if self._running:
            self._frame_cb(self.source_id, frame, ts)


class _Pipeline:
    """manager → runner pending → (child 대신) router → manager 결과 기록을 동기로 돌린다."""

    def __init__(self, monkeypatch, capture_cls=_FakeCapture) -> None:
        monkeypatch.setattr(manager_mod, "VideoCaptureThread", capture_cls)
        self.adapter = _Adapter()
        self.manager = StreamManager()
        self.manager._worker = TrackerRunner("samurai", adapter_factory=lambda _cfg: self.adapter)
        self.manager.set_zone(SID, FULL_ZONE)   # zone_api.restore_zones 와 같은 경로
        self.router = _SessionRouter(self.adapter, {})

    def pump(self) -> None:
        runner = self.manager._worker
        while runner._pending:
            _, envelope = runner._pending.popitem(last=False)
            result = self.router.process(envelope.request, generation=envelope.generation)
            self.manager._record_results([result])

    def frame(self, ts: float, shape=SMALL) -> None:
        self.manager._captures[SID].emit(np.zeros(shape, dtype=np.uint8), ts)
        self.pump()

    def loitering(self):
        result = self.manager.get_source_latest_tracks(SID)
        assert result is not None, "공백 뒤 프레임 결과가 기록되지 않았다"
        return result.loitering

    def events(self) -> list[dict]:
        return self.manager.drain_tracker_events(SID)


def _start_with_one_person(p: _Pipeline, source="rtsp://a", shape=SMALL) -> _GhostSession:
    assert p.manager.start_capture(SID, source) is True
    p.frame(T0, shape)
    assert p.loitering() == {"active": False, "started_at": None, "track_id": None, "dwell": {1: 0.0}}
    return p.adapter.created[0]


def _assert_fresh_session(p: _Pipeline, first: _GhostSession, reason: str) -> None:
    loitering = p.loitering()
    assert loitering is not None, "session 리셋과 함께 카메라 구역이 사라졌다"
    assert loitering["dwell"] == {1: 0.0}, "공백 전 체류 시간을 이어 셌다"
    assert loitering["active"] is False, "공백 뒤 첫 프레임에서 배회 알림이 켜졌다"
    assert len(p.adapter.created) == 2, "옛 tracker session 을 그대로 이어 썼다"
    assert first.closed is True
    assert p.events() == [{"type": "tracker_reset", "camera_id": SID, "reason": reason}]


# ── 뷰어 0 으로 캡처가 멈출 때 (manager.stop_capture) ──────────────────


def test_dupid_viewers_drop_to_zero_restarts_tracker_session(monkeypatch):
    p = _Pipeline(monkeypatch)
    first = _start_with_one_person(p)

    p.manager.stop_capture(SID)          # 마지막 뷰어 해제 → 캡처 멈춤
    assert p.manager.start_capture(SID, "rtsp://a") is True
    p.frame(T0 + GAP)

    _assert_fresh_session(p, first, "capture_stopped")


def test_dupid_viewer_left_but_others_remain_keeps_tracker_session(monkeypatch):
    p = _Pipeline(monkeypatch)
    first = _start_with_one_person(p)
    assert p.manager.start_capture(SID, "rtsp://a") is True   # 뷰어 2명

    p.manager.stop_capture(SID)          # 1명 남음 — 캡처는 계속 돈다
    p.frame(T0 + 1.0)

    assert p.loitering()["dwell"] == {1: 1.0}
    assert p.adapter.created == [first]
    assert first.closed is False
    assert p.events() == []


# ── URL 교체, 종횡비가 같아 해상도 fence 를 통과하는 경우 (replace_source) ──


def test_dupid_url_change_with_same_aspect_restarts_tracker_session(monkeypatch):
    p = _Pipeline(monkeypatch)
    first = _start_with_one_person(p, "rtsp://old", shape=(1080, 1920, 3))

    assert p.manager.replace_source(SID, "rtsp://new") is True
    p.frame(T0 + GAP, (720, 1280, 3))    # 축소 뒤 둘 다 315x560 → resolution_changed 없음

    assert p.router.resolutions[SID] == (315, 560)
    _assert_fresh_session(p, first, "source_changed")


# ── 추론 OFF → ON ───────────────────────────────────────────────────────


def test_dupid_global_inference_off_on_restarts_tracker_session(monkeypatch):
    p = _Pipeline(monkeypatch)
    first = _start_with_one_person(p)

    p.manager.set_inference_enabled(False)
    p.frame(T0 + 1.0)                    # OFF 동안은 제출 안 됨
    p.manager.set_inference_enabled(True)
    p.frame(T0 + GAP)

    _assert_fresh_session(p, first, "inference_resumed")


def test_dupid_global_inference_on_while_already_on_keeps_tracker_session(monkeypatch):
    p = _Pipeline(monkeypatch)
    first = _start_with_one_person(p)

    p.manager.set_inference_enabled(True)    # 이미 ON — 공백 없음
    p.frame(T0 + 1.0)

    assert p.loitering()["dwell"] == {1: 1.0}
    assert p.adapter.created == [first]
    assert p.events() == []


def test_dupid_camera_inference_off_on_restarts_tracker_session(monkeypatch):
    p = _Pipeline(monkeypatch)
    first = _start_with_one_person(p)

    p.manager.set_source_inference_enabled(SID, False)
    p.frame(T0 + 1.0)
    p.manager.set_source_inference_enabled(SID, True)
    p.frame(T0 + GAP)

    _assert_fresh_session(p, first, "inference_resumed")


# ── 카메라 삭제는 그대로 구역까지 지운다 (remove_capture) ───────────────


def test_dupid_camera_delete_still_drops_zone(monkeypatch):
    p = _Pipeline(monkeypatch)
    _start_with_one_person(p)

    p.manager.remove_capture(SID)

    assert SID not in p.manager._worker._zones


# ── 디코더 재연결 (capture._reconnect_capture) ──────────────────────────


class _SyncCapture(VideoCaptureThread):
    """실제 캡처 루프를 테스트 스레드에서 돌리려고 기동만 스레드 없이 한다."""

    def _ensure_running(self):
        with self._lock:
            if self._dead or self._ref_count <= 0:
                return self._running
            self._running = True
            self._generation += 1
        return True


class _ScriptedDecoder:
    """frames 장을 낸 뒤 read 가 계속 실패한다(stall). read 마다 앞 제출분을 처리한다."""

    def __init__(self, clock, frames, before_read, stop_after=None):
        self.clock = clock
        self.frames = frames
        self.before_read = before_read
        self.stop_after = stop_after
        self.released = False

    def isOpened(self):
        return True

    def grab(self):
        return False

    def read(self):
        self.before_read()
        if self.frames > 0:
            self.frames -= 1
            self.clock[0] += 0.1
            return True, np.zeros(SMALL, dtype=np.uint8)
        if self.stop_after is not None:
            self.stop_after._running = False
        self.clock[0] += 1.0
        return False, None

    def get(self, _prop):
        return 0.0

    def release(self):
        self.released = True


def test_dupid_decoder_reconnect_restarts_tracker_session(monkeypatch):
    clock = [T0]
    monkeypatch.setattr(capture_mod.time, "time", lambda: clock[0])
    monkeypatch.setattr(capture_mod.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(capture_mod.time, "sleep", lambda seconds: clock.__setitem__(0, clock[0] + seconds))
    p = _Pipeline(monkeypatch, capture_cls=_SyncCapture)
    assert p.manager.start_capture(SID, "rtsp://fake") is True
    cap = p.manager._captures[SID]
    cap.set_inference_interval(0.0)      # 매 프레임 제출
    stalled = _ScriptedDecoder(clock, frames=1, before_read=p.pump)
    recovered = _ScriptedDecoder(clock, frames=1, before_read=p.pump, stop_after=cap)
    decoders = [stalled, recovered]
    monkeypatch.setattr(cap, "_open_capture", lambda: decoders.pop(0))

    cap._capture_loop(cap._generation)   # 1장 → 5초 stall → 재연결 → 1장 → 종료
    p.pump()

    assert decoders == [] and stalled.released is True
    first = p.adapter.created[0]
    _assert_fresh_session(p, first, "decoder_reconnected")
    assert first.updates == 1            # 재연결 뒤 프레임은 옛 session 에 안 들어갔다


def test_dupid_superseded_reconnect_does_not_reset_tracker_session(monkeypatch):
    """재연결 중 세대가 바뀌어 새 decoder 를 버리면 reset hook 도 부르지 않는다."""
    monkeypatch.setattr(capture_mod.time, "sleep", lambda _seconds: None)
    t = VideoCaptureThread("src", "rtsp://fake")
    t._generation = 1
    t._running = True
    calls = []
    t.on_reconnect = calls.append
    old = _ScriptedDecoder([0.0], frames=0, before_read=lambda: None)
    new = _ScriptedDecoder([0.0], frames=0, before_read=lambda: None)

    def superseding_open():
        t._generation = 2
        return new

    monkeypatch.setattr(t, "_open_capture", superseding_open)

    assert t._reconnect_capture(old, 1) is None
    assert calls == []
    assert new.released is True


# ── 멈춘 캡처의 늦은 read() (L8) ────────────────────────────────────────


class _LateReadDecoder:
    """첫 read 는 바로 낸다. 둘째 read 가 막힌 사이 캡처가 멈추고(on_block), 그 뒤 늦게 한 장을 낸다."""

    def __init__(self, clock, before_read, on_block):
        self.clock = clock
        self.before_read = before_read
        self.on_block = on_block
        self.reads = 0

    def isOpened(self):
        return True

    def grab(self):
        return True

    def read(self):
        self.before_read()
        self.reads += 1
        self.clock[0] += 0.1
        if self.reads == 2:
            self.on_block()
        if self.reads > 2:
            raise AssertionError("멈춘 캡처가 계속 read 했다")
        return True, np.zeros(SMALL, dtype=np.uint8)

    def get(self, _prop):
        return 0.0

    def release(self):
        pass


@pytest.mark.parametrize("stop", ["last_viewer_left", "url_replaced"])
def test_dupid_late_read_after_capture_stop_never_reaches_tracker(monkeypatch, stop):
    clock = [T0]
    monkeypatch.setattr(capture_mod.time, "time", lambda: clock[0])
    monkeypatch.setattr(capture_mod.time, "monotonic", lambda: clock[0])
    p = _Pipeline(monkeypatch, capture_cls=_SyncCapture)
    assert p.manager.start_capture(SID, "rtsp://old") is True
    cap = p.manager._captures[SID]
    cap.set_inference_interval(0.0)

    def stop_while_read_blocks():
        if stop == "last_viewer_left":
            p.manager.stop_capture(SID)              # join(5s) 를 넘긴 read 와 같은 상태
        else:
            p.manager.replace_source(SID, "rtsp://new")  # force_stop join(3s) 을 넘긴 read

    decoder = _LateReadDecoder(clock, before_read=p.pump, on_block=stop_while_read_blocks)
    monkeypatch.setattr(cap, "_open_capture", lambda: decoder)

    cap._capture_loop(cap._generation)
    p.pump()

    assert p.adapter.created[0].updates == 1
    assert len(p.adapter.created) == 1, "멈춘 캡처의 늦은 프레임이 리셋된 새 session 에 들어갔다"


# ── URL 교체 중 옛 캡처 종료를 기다리는 사이 붙은 뷰어 (L7) ──────────────


class _SlowStopCapture(_FakeCapture):
    """force_stop 의 join 대기 동안 일이 일어나게 한다."""

    during_force_stop = None

    def force_stop(self):
        hook, self.during_force_stop = self.during_force_stop, None
        if hook is not None:
            hook()
        super().force_stop()


def test_dupid_viewer_joining_during_url_replace_never_feeds_old_session(monkeypatch):
    p = _Pipeline(monkeypatch, capture_cls=_SlowStopCapture)
    first = _start_with_one_person(p, "rtsp://old")
    attached_to = []

    def viewer_joins_while_old_capture_joins():
        assert p.manager.start_capture(SID, "rtsp://new") is True
        attached_to.append(p.manager._captures[SID].source)
        p.manager._captures[SID].emit(np.zeros(SMALL, dtype=np.uint8), T0 + GAP)  # 새 URL 프레임
        p.pump()

    p.manager._captures[SID].during_force_stop = viewer_joins_while_old_capture_joins
    assert p.manager.replace_source(SID, "rtsp://new") is True
    p.frame(T0 + GAP + 0.1)

    assert attached_to == ["rtsp://new"], "교체 중 붙은 뷰어가 새 캡처를 받지 못했다"
    assert first.updates == 1, "새 URL 프레임이 옛 tracker session 으로 판정됐다"
    _assert_fresh_session(p, first, "source_changed")


# ── 첫 뷰어가 옛 URL 을 여는 사이 URL 이 바뀌고 그 open 이 실패할 때 (L-U5) ──


class _FailingOldOpenCapture(_FakeCapture):
    """옛 URL open 이 막힌 사이 during_old_open 이 돌고, 그 open 은 실패한다 (새 URL 은 보통대로 연다)."""

    during_old_open = None

    def _ensure_running(self):
        hook = type(self).during_old_open
        if self.source != "rtsp://old" or hook is None:
            return super()._ensure_running()
        type(self).during_old_open = None
        hook()
        return False


def test_dupid_failed_open_rolled_back_to_zero_viewers_restarts_tracker_session(monkeypatch):
    p = _Pipeline(monkeypatch, capture_cls=_FailingOldOpenCapture)

    def url_edit_while_old_url_opens():
        assert p.manager.replace_source(SID, "rtsp://new") is True   # 뷰어 수 1 을 새 캡처가 넘겨받는다
        for k in range(11):              # 새 URL 이 약 10초 돌며 구역 안 사람을 센다
            p.frame(T0 + k)
        p.events()

    monkeypatch.setattr(_FailingOldOpenCapture, "during_old_open", url_edit_while_old_url_opens)
    assert p.manager.start_capture(SID, "rtsp://old") is False
    assert p.manager._captures[SID].ref_count == 0   # 되돌리기가 새 캡처를 뷰어 0 으로 멈췄다
    first = p.adapter.created[0]

    assert p.manager.start_capture(SID, "rtsp://new") is True
    p.frame(T0 + 10 + GAP)

    _assert_fresh_session(p, first, "capture_stopped")


# ── 뷰어가 남은 채 캡처 루프가 스스로 끝난 뒤 다음 뷰어가 다시 띄울 때 (L9) ──


class _DyingDecoder:
    """frames 장을 낸 뒤 스스로 닫힌다 (RTSP 끊김으로 루프가 끝난 경우)."""

    def __init__(self, clock, frames):
        self.clock = clock
        self.frames = frames

    def isOpened(self):
        return self.frames > 0

    def grab(self):
        return True

    def read(self):
        self.frames -= 1
        return True, np.zeros(SMALL, dtype=np.uint8)

    def get(self, _prop):
        return 0.0

    def release(self):
        pass


def test_dupid_capture_loop_restart_after_it_ended_by_itself_restarts_tracker_session(monkeypatch):
    clock = [T0]
    monkeypatch.setattr(capture_mod.time, "time", lambda: clock[0])
    monkeypatch.setattr(capture_mod.time, "monotonic", lambda: clock[0])
    p = _Pipeline(monkeypatch, capture_cls=_SyncCapture)
    assert p.manager.start_capture(SID, "rtsp://a") is True          # 뷰어 A 는 계속 붙어 있다
    cap = p.manager._captures[SID]
    cap.set_inference_interval(0.0)
    decoders = [_DyingDecoder(clock, 1), _DyingDecoder(clock, 1)]
    monkeypatch.setattr(cap, "_open_capture", lambda: decoders.pop(0))
    cap._capture_loop(cap._generation)
    p.pump()
    first = p.adapter.created[0]
    assert p.loitering()["dwell"] == {1: 0.0}
    assert cap.is_running is False and cap.ref_count == 1

    clock[0] += GAP                                                   # 아무도 다시 띄우지 않은 공백
    assert p.manager.start_capture(SID, "rtsp://a") is True          # 뷰어 B 가 루프를 다시 띄운다
    cap._capture_loop(cap._generation)
    p.pump()

    _assert_fresh_session(p, first, "capture_restarted")
