from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field, ValidationError, model_validator
from sqlalchemy import select, update
from sqlalchemy.orm import Session

from app.database import SessionLocal, get_db
from app.ipcam import _find_stream_key, _source_id
from app.mediamtx import camera_lock
from app.models import IpCam
from app.streaming.manager import manager as stream_manager

router = APIRouter(prefix="/api/ipcams", tags=["ipcam"])
Coordinate = Annotated[float, Field(strict=True, ge=0, le=1)]


class Zone(BaseModel):
    points: list[tuple[Coordinate, Coordinate]] = Field(min_length=3)

    @model_validator(mode="wrap")
    @classmethod
    def validate_zone(cls, value, handler):
        try:
            return handler(value)
        except ValidationError as exc:
            # An overflowing JSON number decodes to infinity, which a 422 response cannot echo.
            raise HTTPException(422, detail=exc.errors(include_input=False, include_url=False)) from exc


@router.get("/{id}/zone")
def get_zone(id: int, db: Session = Depends(get_db)) -> Zone | None:
    camera = db.get(IpCam, id)
    if camera is None:
        raise HTTPException(status_code=404, detail="IP CAM을 찾을 수 없습니다")
    return Zone(points=camera.zone_points) if camera.zone_points is not None else None


def restore_zones() -> None:
    with SessionLocal() as db:
        for stream_key, points in db.execute(select(IpCam.stream_key, IpCam.zone_points)):
            stream_manager.set_zone(_source_id(stream_key), points)


def _set_zone(db: Session, cam_id: int, zone: Zone | None) -> None:
    points = None if zone is None else zone.points
    stream_key = _find_stream_key(db, cam_id)
    # Publish in commit order for concurrent edits and deletion of this camera.
    with camera_lock(stream_key):
        result = db.execute(
            update(IpCam).where(IpCam.id == cam_id, IpCam.stream_key == stream_key).values(zone_points=points)
        )
        if result.rowcount == 0:
            raise HTTPException(status_code=404, detail="IP CAM을 찾을 수 없습니다")
        db.commit()
        stream_manager.set_zone(_source_id(stream_key), points)


@router.put("/{id}/zone")
def put_zone(id: int, zone: Zone, db: Session = Depends(get_db)) -> Zone:
    _set_zone(db, id, zone)
    return zone


@router.delete("/{id}/zone", status_code=204)
def delete_zone(id: int, db: Session = Depends(get_db)) -> None:
    _set_zone(db, id, None)
