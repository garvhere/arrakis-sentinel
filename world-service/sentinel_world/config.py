"""Parameter and preset loading.

All tunables live in ``config/params.yaml``. A preset (``config/presets/*.yaml``)
renames entity kinds for display and may override parameters with dotted keys.
The engine reads names, hazards and weights from here, never from code.
"""
from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict, Field

ROOT = Path(__file__).resolve().parent.parent
CONFIG_DIR = ROOT / "config"
ARTIFACTS = ROOT / "artifacts"
DATA_DIR = ROOT / "data"


class NS:
    """Frozen, recursive attribute namespace over a dict."""

    __slots__ = ("_d",)

    def __init__(self, d: dict[str, Any]):
        object.__setattr__(self, "_d", {k: NS(v) if isinstance(v, dict) else v for k, v in d.items()})

    def __getattr__(self, k: str) -> Any:
        try:
            return self._d[k]
        except KeyError as e:  # pragma: no cover - programming error
            raise AttributeError(k) from e

    def __setattr__(self, k: str, v: Any) -> None:
        raise AttributeError("parameters are read-only; use Params.with_overrides")

    def __getitem__(self, k: str) -> Any:
        return self._d[k]

    def to_dict(self) -> dict[str, Any]:
        return {k: v.to_dict() if isinstance(v, NS) else v for k, v in self._d.items()}


class Params(NS):
    """Root parameter object. ``Params.load()`` reads params.yaml."""

    @classmethod
    def load(cls, path: Path | None = None) -> Params:
        with open(path or CONFIG_DIR / "params.yaml") as f:
            raw = yaml.safe_load(f)
        _apply_climate_file(raw)
        return cls(raw)

    def with_overrides(self, overrides: dict[str, Any]) -> Params:
        d = copy.deepcopy(self.to_dict())
        for dotted, value in overrides.items():
            node = d
            keys = dotted.split(".")
            for k in keys[:-1]:
                if k not in node:
                    raise KeyError(f"unknown parameter section in override: {dotted}")
                node = node[k]
            if keys[-1] not in node:
                raise KeyError(f"unknown parameter in override: {dotted}")
            node[keys[-1]] = value
        return Params(d)


def _apply_climate_file(raw: dict[str, Any]) -> None:
    """If data/power_thar.csv exists (fetched once from NASA POWER), derive climate params."""
    csv = DATA_DIR / "power_thar.csv"
    if not csv.exists():
        return
    import numpy as np

    rows = [ln.strip().split(",") for ln in csv.read_text().splitlines() if ln and not ln.startswith("#")]
    header, body = rows[0], rows[1:]
    if not body:
        return
    col = {h: i for i, h in enumerate(header)}
    arr = lambda name: np.array([float(r[col[name]]) for r in body if float(r[col[name]]) > -900])  # noqa: E731
    try:
        tmax, tmin, rh = arr("T2M_MAX"), arr("T2M_MIN"), arr("RH2M")
    except KeyError:
        return
    raw["climate"].update(
        source="NASA POWER daily, data/power_thar.csv",
        temp_mean_c=float((tmax.mean() + tmin.mean()) / 2),
        temp_diurnal_range_c=float((tmax - tmin).mean()),
        humidity_mean=float(rh.mean() / 100.0),
        humidity_diurnal_range=float(min(0.4, 2 * rh.std() / 100.0)),
    )


class EntityLabel(BaseModel):
    model_config = ConfigDict(extra="forbid")
    label: str
    plural: str


class Hazard(BaseModel):
    model_config = ConfigDict(extra="forbid")
    label: str
    sensor_unit: str
    source_type: str


class Resource(BaseModel):
    model_config = ConfigDict(extra="forbid")
    label: str
    unit: str


class Thresholds(BaseModel):
    model_config = ConfigDict(extra="forbid")
    quarantine_below: float = Field(ge=0, le=1)
    water_shortage_fraction: float = Field(ge=0, le=1)
    route_risk_replan: float = Field(ge=0, le=1)


class Objective(BaseModel):
    model_config = ConfigDict(extra="forbid")
    profit_weight: float = Field(gt=0)
    risk_weight: float = Field(ge=0)
    water_weight: float = Field(ge=0)


class Modules(BaseModel):
    model_config = ConfigDict(extra="forbid")
    threat_oracle: bool = True
    harvest_planner: bool = True
    water_ledger: bool = True
    rescue_dispatch: bool = True
    thumpers: bool = True
    pareto: bool = True
    sensor_healing: bool = True


ENTITY_KINDS = ("outpost", "refinery", "depot", "vendor", "broker", "harvester", "carrier", "sensor", "rescuer", "thumper")


class Preset(BaseModel):
    """Validated preset file. Domain names come from here, never from engine code."""

    model_config = ConfigDict(extra="forbid")
    name: str
    title: str
    entities: dict[str, EntityLabel]
    hazard: Hazard
    resource: Resource
    currency: str
    thresholds: Thresholds
    objective: Objective
    modules: Modules
    roles: dict[str, list[str]]
    integrations: list[str]
    overrides: dict[str, Any] = {}

    def model_post_init(self, __context: Any) -> None:
        missing = set(ENTITY_KINDS) - set(self.entities)
        if missing:
            raise ValueError(f"preset {self.name} is missing entity kinds: {sorted(missing)}")

    def aliases(self) -> dict[str, str]:
        return {k: v.label for k, v in self.entities.items()}


def load_preset(name: str = "arrakis") -> Preset:
    with open(CONFIG_DIR / "presets" / f"{name}.yaml") as f:
        return Preset.model_validate(yaml.safe_load(f))


def list_presets() -> list[str]:
    return sorted(p.stem for p in (CONFIG_DIR / "presets").glob("*.yaml"))


def load_params_for_preset(preset: Preset, base: Params | None = None) -> Params:
    base = base or Params.load()
    ov = dict(preset.overrides)
    ov.setdefault("trust.quarantine_below", preset.thresholds.quarantine_below)
    ov.setdefault("water.shortage_fraction", preset.thresholds.water_shortage_fraction)
    ov.setdefault("harvest.replan_route_risk", preset.thresholds.route_risk_replan)
    return base.with_overrides(ov)


def load_entities() -> dict[str, Any]:
    with open(CONFIG_DIR / "entities.yaml") as f:
        return yaml.safe_load(f)


def seed_range(pair: list[int]) -> list[int]:
    return list(range(pair[0], pair[1] + 1))
