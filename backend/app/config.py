import logging
import math
import os
import sys
from pathlib import Path

from dotenv import load_dotenv

# backend/.env 를 로드
_env_path = Path(__file__).resolve().parent.parent / ".env"
load_dotenv(_env_path)

# 빈 문자열(set-but-empty)도 미설정으로 취급해 안전기본 폴백.
#   os.getenv(k, default) 는 k 가 "" 면 ""(빈값)을 그대로 돌려준다 → MAX_IPCAMS="" → int("") → ValueError(import 크래시).
#   `or` 로 빈값=거짓 → 기본값으로 폴백한다.
# CORS 기본값은 빈 값(다른 출처 허용 안 함)이다 — 화면과 API 가 같은 출처(frontend 프록시)라 열 필요가 없다.
CORS_ORIGINS: str = os.getenv("CORS_ORIGINS") or ""


def cors_origin_list(raw: str) -> list[str]:
    """CORS_ORIGINS 문자열 → 허용 출처 목록. "*" 는 전체, 빈 값은 [] (빈 항목이 [""] 로 남지 않게, codex #3)."""
    if raw == "*":
        return ["*"]
    return [origin.strip() for origin in raw.split(",") if origin.strip()]


_raw_max_ipcams = int(os.getenv("MAX_IPCAMS") or "16")
MAX_IPCAMS: int = max(1, min(64, _raw_max_ipcams))

# mediamtx API 주소 — 하드코딩 fallback 을 두지 않는다(빈 문자열 = 미설정).
# Docker compose 가 environment 블록으로 `http://mediamtx:9997` 를 주입하고,
# 로컬 실행 시에는 backend/.env 에 설정한다. 실제로 호출하는 app.mediamtx 가
# 미설정이면 명시 에러를 낸다(import 시점엔 raise 안 함 — 순수 import/테스트 허용).
MEDIAMTX_API: str = os.getenv("MEDIAMTX_API", "")

# mediamtx 인증(#100) — backend user 로 API 호출 시 Basic auth. 비번 비우면 무인증(로컬/테스트 하위호환).
MEDIAMTX_BACKEND_USER: str = os.getenv("MEDIAMTX_BACKEND_USER", "backend")
MEDIAMTX_BACKEND_PASS: str = os.getenv("MEDIAMTX_BACKEND_PASS", "")

# WebRTC 외부접속 광고 호스트(공인 IP). mediamtx.yml 의 webrtcAdditionalHosts 로
# 주입된다. 미설정이면 mediamtx 가 컨테이너 내부 주소만 광고 → 외부에서 영상 안 나옴.
MEDIAMTX_WEBRTC_HOST: str = os.getenv("MEDIAMTX_WEBRTC_HOST", "")

# ── tracker (SAMURAI, 별도 프로세스) ──


def _env_int(name: str, default: int, *, minimum: int, maximum: int) -> tuple[int, str | None]:
    """정수 env를 import-safe하게 파싱하고 운영상 안전 범위로 제한한다."""
    raw = os.getenv(name)
    if raw is None or raw == "":
        return default, None
    try:
        parsed = int(raw)
    except ValueError:
        return default, f"{name}={raw!r} 가 정수가 아니라 기본값 {default} 로 폴백"
    clamped = max(minimum, min(maximum, parsed))
    warning = None
    if clamped != parsed:
        warning = f"{name}={parsed} → {clamped} 로 보정됨 (허용 범위: {minimum}~{maximum})"
    return clamped, warning


def _env_float(name: str, default: float, *, minimum: float, maximum: float = math.inf) -> tuple[float, str | None]:
    """실수 env를 import-safe하게 파싱하고 허용 범위로 제한한다 (_env_int 와 같은 꼴)."""
    raw = os.getenv(name)
    if raw is None or raw == "":
        return default, None
    try:
        parsed = float(raw)
    except ValueError:
        return default, f"{name}={raw!r} 가 숫자가 아니라 기본값 {default} 로 폴백"
    if not math.isfinite(parsed):
        return default, f"{name}={raw!r} 가 유한한 수가 아니라 기본값 {default} 로 폴백"
    clamped = max(minimum, min(maximum, parsed))
    warning = None
    if clamped != parsed:
        warning = f"{name}={parsed} → {clamped} 로 보정됨 (허용 범위: {minimum}~{maximum})"
    return clamped, warning


def _env_bool(name: str, default: bool) -> tuple[bool, str | None]:
    raw = os.getenv(name)
    if raw is None or raw == "":
        return default, None
    normalized = raw.strip().lower()
    if normalized in {"1", "true", "yes", "on"}:
        return True, None
    if normalized in {"0", "false", "no", "off"}:
        return False, None
    return default, f"{name}={raw!r} 가 bool 이 아니라 기본값 {default} 로 폴백"


# 켤 때의 방식: samurai(YOLO가 찾고 SAM2가 따라감) · detector(YOLO만으로 찾고 위치로 같은 사람을 이음). 화면 탭으로 바꾼다.
TRACKER_DEFAULT = os.getenv("TRACKER_DEFAULT") if os.getenv("TRACKER_DEFAULT") in ("samurai", "detector") else "samurai"
TRACKER_DEVICE: str = os.getenv("TRACKER_DEVICE") or ""
TRACK_CONFIRM_FRAMES, _track_confirm_warn = _env_int(
    "TRACK_CONFIRM_FRAMES", 3, minimum=1, maximum=30
)
# 560은 공식 Transformers custom-resolution 예시이며 3090용 480~640 보수 구간 안이다.
TRACKER_INPUT_SIZE, _tracker_size_warn = _env_int(
    "TRACKER_INPUT_SIZE", 560, minimum=480, maximum=640
)
TRACKER_FP16, _tracker_fp16_warn = _env_bool("TRACKER_FP16", True)
# HF tracker_config.num_maskmem에 적용하고 session 저장소도 같은 길이로 prune한다.
TRACKER_MEMORY_BANK_SIZE, _tracker_memory_warn = _env_int(
    "TRACKER_MEMORY_BANK_SIZE", 7, minimum=1, maximum=64
)
TRACKER_MAX_VISION_FEATURES_CACHE_SIZE, _tracker_cache_warn = _env_int(
    "TRACKER_MAX_VISION_FEATURES_CACHE_SIZE", 1, minimum=1, maximum=16
)
TRACKER_PENDING_SOURCES_MAX, _tracker_pending_warn = _env_int(
    "TRACKER_PENDING_SOURCES_MAX", 64, minimum=1, maximum=64
)
# SAMURAI가 쓰는 YOLO 사람 감지기의 신뢰도 기준.
DETECTOR_CONF, _detector_conf_warn = _env_float("DETECTOR_CONF", 0.5, minimum=0.0, maximum=1.0)
# 직접 학습한 사람 감지기 가중치(.pt). YOLO_WEIGHTS_DIR 안의 파일 이름 또는 절대 경로. 비우면 공식 preset.
DETECTOR_WEIGHTS: str = os.getenv("DETECTOR_WEIGHTS") or ""
# detector 방식이 보는 프레임의 긴 변(픽셀). SAM2가 없어 TRACKER_INPUT_SIZE보다 크게 본다 — 멀리 있는 작은 사람용.
DETECTOR_INPUT_SIZE: int = 960
LOITER_SECONDS, _loiter_seconds_warn = _env_float("LOITER_SECONDS", 10.0, minimum=0.0)
LOITER_INSIDE_RATIO, _loiter_ratio_warn = _env_float("LOITER_INSIDE_RATIO", 0.95, minimum=0.0, maximum=1.0)
LOITER_EXIT_GRACE_SEC, _loiter_grace_warn = _env_float("LOITER_EXIT_GRACE_SEC", 2.0, minimum=0.0)


# cadence autotune 내부 정책. 더 이상 .env 수동 knob가 아니다. INFERENCE_INTERVAL은
# telemetry 수렴 전 초기값, MIN/MAX는 폭주 방지 경계다. CAPTURE_INTERVAL은 inference
# cadence와 독립인 detection WS edge polling 주기라 10ms 고정으로 aliasing을 피한다.
MIN_INFERENCE_INTERVAL: float = 0.01
MAX_INFERENCE_INTERVAL: float = 1.0
INFERENCE_INTERVAL: float = 0.033
CAPTURE_INTERVAL: float = 0.01

# 실제 budget은 worker infer_ms EWMA에서 매초 계산한다. MAX_INFER_PER_SEC=52는 더 이상
# 사용자 knob가 아니라 worker 표본이 생기기 전 몇 초만 쓰는 보수적 bootstrap 상한이다.
MAX_INFER_PER_SEC: float = 52.0
# source별 pending + model micro-batch가 burst/drop을 흡수하므로 단일 size-1 queue 시절의
# 15% 여유 대신 5%만 남겨 GPU를 더 채운다.
AUTOTUNE_HEADROOM: float = 0.95
AUTOTUNE_EWMA_ALPHA: float = 0.2
AUTOTUNE_MIN_SAMPLES: int = 5
AUTOTUNE_TARGET_FPS_MAX: float = MAX_INFER_PER_SEC

YOLO_WEIGHTS_DIR = Path(__file__).resolve().parents[1] / (os.getenv("YOLO_WEIGHTS_DIR") or "models")

LOG_LEVEL: str = os.getenv("LOG_LEVEL", "INFO").upper()


def setup_logging() -> logging.Logger:
    """애플리케이션 로거 설정"""
    logger = logging.getLogger("rtsp-loitering")
    logger.setLevel(getattr(logging, LOG_LEVEL, logging.INFO))

    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(
            logging.Formatter("[%(asctime)s] %(levelname)s  %(name)s — %(message)s",
                              datefmt="%Y-%m-%d %H:%M:%S")
        )
        logger.addHandler(handler)

    return logger


logger = setup_logging()

_configured_tracker = os.getenv("TRACKER_DEFAULT")
if _configured_tracker and _configured_tracker != TRACKER_DEFAULT:
    logger.warning("TRACKER_DEFAULT=%r 설정을 samurai로 대체합니다", _configured_tracker)

if _raw_max_ipcams != MAX_IPCAMS:
    logger.warning("MAX_IPCAMS=%d → %d 로 보정됨 (허용 범위: 1~64)", _raw_max_ipcams, MAX_IPCAMS)
for _w in (
    _track_confirm_warn,
    _tracker_size_warn,
    _tracker_fp16_warn,
    _tracker_memory_warn,
    _tracker_cache_warn,
    _tracker_pending_warn,
    _detector_conf_warn,
    _loiter_seconds_warn,
    _loiter_ratio_warn,
    _loiter_grace_warn,
):
    if _w:
        logger.warning("%s", _w)
