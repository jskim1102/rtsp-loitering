import threading
from contextlib import asynccontextmanager
from typing import AsyncIterator

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app import config
from app.config import CORS_ORIGINS, cors_origin_list, logger
from app.database import SessionLocal
from app.inference_api import inference_router
from app.ipcam import router as ipcam_router
from app.mediamtx import run_sync_loop
from app.stream_status import hook_router
from app.streaming.manager import manager as stream_manager
from app.tracks_api import tracks_router
from app.zone_api import restore_zones, router as zone_router


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """서버 시작/종료 시 리소스 관리."""
    # 단일 SAMURAI 프로세스가 카메라별 추적 세션을 관리한다.
    restore_zones()
    stream_manager.startup()

    # mediamtx path 동기화는 요청 처리와 분리된 스레드에서 서버 수명 동안 반복한다.
    # 첫 주기는 기동 직후 바로 돈다 — 빠진 path 만 등록하므로 백엔드만 재시작하면 등록 0건이다.
    # 세션 팩토리를 넘겨 주기마다 새 세션을 연다.
    stop_sync = threading.Event()
    threading.Thread(target=run_sync_loop, args=(stop_sync, SessionLocal), daemon=True).start()

    logger.info("RTSP Loitering API 서버 시작")
    yield
    # 대기 중인 루프를 바로 깨워 끝낸다.
    # 등록 도중이면 기다리지 않는다 — 데몬 스레드라 프로세스와 함께 끝난다.
    # 그때 못 한 등록은 다음 기동의 첫 주기가 채운다.
    stop_sync.set()
    logger.info("서버 종료 중 — 캡처/추론 리소스 정리")
    stream_manager.shutdown()
    logger.info("서버 종료 완료")


app = FastAPI(title="RTSP Loitering API", lifespan=lifespan)

# CORS — 기본은 다른 출처를 허용하지 않는다 (같은 출처 프록시). CORS_ORIGINS 로 열 수 있다.
app.add_middleware(
    CORSMiddleware,
    allow_origins=cors_origin_list(CORS_ORIGINS),
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(ipcam_router)
app.include_router(zone_router)
app.include_router(hook_router)
app.include_router(inference_router)
app.include_router(tracks_router)


@app.get("/api/health")
def health_check() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/api/config")
def get_config() -> dict[str, int | float]:
    """카메라 등록 한도와 배회 대기 시간 표시에 쓰는 설정."""
    return {"max_ipcams": config.MAX_IPCAMS, "loiter_seconds": config.LOITER_SECONDS}
