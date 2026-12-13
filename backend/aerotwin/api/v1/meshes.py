"""CAD Mesh ingestion & 3D geometry retrieval endpoints (/api/v1/meshes)."""

from __future__ import annotations

from dataclasses import asdict
from typing import List

from fastapi import APIRouter, Depends, File, Form, Query, UploadFile

from aerotwin.api.dependencies import AppContainer, get_container, get_current_principal, rate_limit_guard
from aerotwin.api.schemas import MeshSummaryResponse
from aerotwin.core.security import AuthPrincipal, require_roles
from aerotwin.domain.enums import UserRole

router = APIRouter(prefix="/meshes", tags=["Meshes"])


@router.post("", response_model=MeshSummaryResponse, status_code=201)
async def upload_mesh(
    name: str = Form(...),
    file: UploadFile = File(...),
    principal: AuthPrincipal = Depends(get_current_principal),
    _: None = Depends(rate_limit_guard),
    container: AppContainer = Depends(get_container),
) -> MeshSummaryResponse:
    require_roles(principal, {UserRole.ENGINEER, UserRole.RESEARCHER, UserRole.ADMIN})
    raw = await file.read()
    meta = container.mesh_service.upload_mesh(name=name, filename=file.filename or "", raw_bytes=raw)
    return MeshSummaryResponse(**asdict(meta))


@router.get("", response_model=List[MeshSummaryResponse])
def list_meshes(
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    container: AppContainer = Depends(get_container),
) -> List[MeshSummaryResponse]:
    items = container.mesh_service.list_meshes(limit=limit, offset=offset)
    return [MeshSummaryResponse(**asdict(m)) for m in items]


@router.get("/{mesh_id}", response_model=MeshSummaryResponse)
def get_mesh(mesh_id: str, container: AppContainer = Depends(get_container)) -> MeshSummaryResponse:
    meta = container.mesh_service.get_mesh(mesh_id)
    return MeshSummaryResponse(**asdict(meta))


@router.get("/{mesh_id}/geometry")
def get_mesh_geometry(mesh_id: str, container: AppContainer = Depends(get_container)) -> dict[str, object]:
    return container.mesh_service.get_geometry_payload(mesh_id)
