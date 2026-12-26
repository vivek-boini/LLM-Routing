"""Load a hardware profile (configs/profiles/<name>.yaml).

${VAR:-default} placeholders are replaced from the environment before the YAML is parsed, so
the same profile works on the laptop (with tunnel URLs in .env) and on the remote machine.
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field, replace
from pathlib import Path

import yaml

from llmroute.types import LatencyParams, ModelSpec

REPO_ROOT = Path(__file__).resolve().parent.parent
PROFILES_DIR = REPO_ROOT / "configs" / "profiles"

_ENV_PATTERN = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-([^}]*))?\}")


@dataclass
class UtilityConfig:
    alpha: float = 0.3
    beta: float = 1.0
    cost_ref: float = 0.001
    impact_weight: float = 0.05


@dataclass
class PrivacyConfig:
    mode: str = "hard"  # hard | soft | off
    sanitize_level1: bool = True
    use_presidio: bool = False
    soft_penalty: float = 0.5


@dataclass
class RouterConfig:
    profile: str
    hardware: str
    models: list[ModelSpec]
    slo_ms_per_token: float = 50.0
    slo_base_ms: float = 0.0
    utility: UtilityConfig = field(default_factory=UtilityConfig)
    privacy: PrivacyConfig = field(default_factory=PrivacyConfig)
    latency_file: str | None = None
    mock_speedup: float = 50.0

    def model(self, name: str) -> ModelSpec:
        for m in self.models:
            if m.name == name:
                return m
        raise KeyError(f"unknown model {name!r}; known: {[m.name for m in self.models]}")

    @property
    def names(self) -> list[str]:
        return [m.name for m in self.models]


def load_dotenv(path: str | Path = REPO_ROOT / ".env") -> None:
    """Minimal .env reader (KEY=VALUE lines); existing environment variables win."""
    p = Path(path)
    if not p.exists():
        return
    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


def substitute_env(text: str) -> str:
    def repl(match: re.Match) -> str:
        var, default = match.group(1), match.group(2)
        value = os.environ.get(var)
        if value is None:
            if default is None:
                raise KeyError(f"environment variable {var} is not set and has no default")
            return default
        return value

    return _ENV_PATTERN.sub(repl, text)


def _model_from_dict(d: dict) -> ModelSpec:
    d = dict(d)
    lat = LatencyParams(**(d.pop("latency", None) or {}))
    return ModelSpec(latency=lat, **d)


def load_latency_file(path: str | Path) -> dict[str, LatencyParams]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return {name: LatencyParams(**params) for name, params in data["models"].items()}


def load_profile(name_or_path: str | None = None, *, use_dotenv: bool = True) -> RouterConfig:
    if use_dotenv:
        load_dotenv()
    name_or_path = name_or_path or os.environ.get("ROUTER_PROFILE", "mock")
    path = Path(name_or_path)
    if not path.suffix:
        path = PROFILES_DIR / f"{name_or_path}.yaml"
    raw = yaml.safe_load(substitute_env(path.read_text(encoding="utf-8")))

    models = [_model_from_dict(m) for m in raw["models"]]
    cfg = RouterConfig(
        profile=raw.get("profile", path.stem),
        hardware=raw.get("hardware", "unknown"),
        models=models,
        slo_ms_per_token=float(raw.get("slo_ms_per_token", 50.0)),
        slo_base_ms=float(raw.get("slo_base_ms", 0.0)),
        utility=UtilityConfig(**(raw.get("utility") or {})),
        privacy=PrivacyConfig(**(raw.get("privacy") or {})),
        latency_file=raw.get("latency_file"),
        mock_speedup=float(raw.get("mock_speedup", 50.0)),
    )

    # Fitted latency constants (from profiling) override the defaults in the YAML.
    if cfg.latency_file:
        lat_path = Path(cfg.latency_file)
        if not lat_path.is_absolute():
            lat_path = REPO_ROOT / lat_path
        if lat_path.exists():
            fitted = load_latency_file(lat_path)
            cfg.models = [replace(m, latency=fitted.get(m.name, m.latency)) for m in cfg.models]
    return cfg
