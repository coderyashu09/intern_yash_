"""Pydantic v2 request and response schemas for AeroTwin REST API."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


class RegisterRequest(BaseModel):
    username: str = Field(min_length=3, max_length=64, pattern=r"^[A-Za-z0-9_.-]+$")
    email: str = Field(min_length=5, max_length=128)
    full_name: str = Field(default="", max_length=128)
    password: str = Field(min_length=8, max_length=128)


class LoginRequest(BaseModel):
    username: str = Field(min_length=1, max_length=64)
    password: str = Field(min_length=1, max_length=128)


class RefreshRequest(BaseModel):
    refresh_token: str


class SimulationRequest(BaseModel):
    airfoil_id: str = Field(default="n0012", max_length=80)
    alpha_deg: float = Field(default=5.0, ge=-20.0, le=30.0)
    reynolds: float = Field(default=4.0e6, ge=1.0e5, le=2.0e7)
    u_inf: float | None = Field(default=None, gt=0.1, le=250.0)
    chord: float = Field(default=1.0, gt=0.05, le=10.0)
    nu: float = Field(default=1.562e-5, gt=1e-7, le=1e-2)
    rho: float = Field(default=1.225, gt=0.1, le=10.0)
    model_name: str = Field(default="airfrans_rans_pinn", max_length=80)
    nx: int = Field(default=110, ge=40, le=200)
    ny: int = Field(default=70, ge=30, le=150)
    custom_dat_text: str | None = Field(default=None, max_length=250_000)


class ExperimentCreateRequest(BaseModel):
    title: str = Field(min_length=2, max_length=160)
    module_name: str = Field(default="airfrans_2d", max_length=64)
    airfoil_id: str = Field(default="", max_length=80)
    model_name: str = Field(default="", max_length=80)
    params: dict[str, Any] = Field(default_factory=dict)
    summary: dict[str, Any] = Field(default_factory=dict)
    simulation_job_id: int | None = None


class TrainingStartRequest(BaseModel):
    module_name: Literal["burgers_1d", "cylinder_wake_2d", "lid_driven_cavity_2d", "airfrans_2d"]
    model_tag: str = Field(min_length=2, max_length=80, pattern=r"^[A-Za-z0-9_.-]+$")
    mode: Literal["smoke", "standard"] = "smoke"
    epochs: int = Field(default=15, ge=1, le=10000)
    hidden_dim: int = Field(default=192, ge=16, le=512)
    num_layers: int = Field(default=5, ge=2, le=12)
    lr: float = Field(default=1e-3, gt=1e-6, le=1e-1)
    physics_weight: float = Field(default=0.05, ge=0.0, le=10.0)
    use_physics: bool = True
    arch: Literal["mlp_baseline", "rans_resnet"] = "rans_resnet"
    resume_checkpoint: str | None = None


class ReportCreateRequest(BaseModel):
    experiment_id: int
    format: Literal["pdf", "csv", "json", "vtk"] = "pdf"
    title: str | None = None


class RoleUpdateRequest(BaseModel):
    roles: list[Literal["admin", "researcher", "viewer"]]


class SystemSettingUpdate(BaseModel):
    key: str = Field(min_length=1, max_length=80)
    value: str = Field(max_length=512)
