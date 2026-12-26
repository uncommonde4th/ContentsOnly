"""Opt-in local TOML configuration for batch and desktop processing."""
from dataclasses import asdict
import json
import os
from pathlib import Path
import re
import tomllib

from .config import ProcessorConfig
from .exceptions import ConfigurationError


def config_path() -> Path:
    override = os.getenv("CONTENTSONLY_CONFIG")
    if override:
        return Path(override).expanduser()
    base = os.getenv("APPDATA" if os.name == "nt" else "XDG_CONFIG_HOME")
    return (Path(base) if base else Path.home() / ".config") / "contentsonly/config.toml"


def _read(path):
    try:
        with path.open("rb") as stream:
            return tomllib.load(stream)
    except (ValueError, UnicodeError) as exc:
        raise ConfigurationError(f"Invalid TOML in {path}: {exc}") from exc


class Profiles:
    """Read defaults, named tables and optional standalone profile files."""

    def __init__(self, path: str | Path | None = None):
        self.path = Path(path) if path else config_path()
        data = _read(self.path) if path or os.getenv("CONTENTSONLY_CONFIG") or self.path.exists() else {}
        self.defaults = data.pop("defaults", {})
        self.named = data.pop("profiles", {})
        if data or not isinstance(self.defaults, dict) or not isinstance(self.named, dict):
            raise ConfigurationError("Expected [defaults] and [profiles.NAME] tables")
        self.directory = self.path.with_suffix(".profiles")
        for file in sorted(self.directory.glob("*.toml")):
            if file.stem in self.named:
                raise ConfigurationError(f"Duplicate profile: {file.stem}")
            self.named[file.stem] = _read(file)

    def resolve(self, profile: str | None = None, **options) -> ProcessorConfig:
        """Explicit non-null options override the profile and user defaults."""
        if profile is not None and profile not in self.named:
            raise ConfigurationError(f"Unknown profile: {profile}")
        settings = {}
        for layer in (self.defaults, self.named.get(profile, {}), options):
            if not isinstance(layer, dict) or {"safe", "pose_dir"} & layer.keys():
                raise ConfigurationError("Invalid or unsafe profile settings")
            settings.update({key: value for key, value in layer.items() if value is not None})
        try:
            config = ProcessorConfig(**settings)
        except TypeError as exc:
            raise ConfigurationError(str(exc)) from exc
        if isinstance(config.model_dir, str) and not Path(config.model_dir).expanduser().is_absolute():
            raise ConfigurationError("Profile model_dir must be absolute")
        return config

    def save(self, name: str, config: ProcessorConfig) -> None:
        """Publish a new named profile without rewriting user-edited TOML."""
        from .io.safe_output import publish
        if not re.fullmatch(r"[\w-]+", name) or name in self.named or not config.safe:
            raise ConfigurationError("Choose a new profile name using letters, digits, _ or -")
        values = asdict(config)
        del values["safe"], values["pose_dir"]
        if config.model_dir:
            values["model_dir"] = str(Path(config.model_dir).expanduser().resolve())
        calibration = values.pop("calibration")
        lines = []
        for table in (values, calibration):
            if table is None:
                continue
            if table is calibration:
                lines.append("[calibration]")
            lines.extend(f"{k} = {json.dumps(v, ensure_ascii=False, allow_nan=False)}"
                         for k, v in table.items() if v is not None)
        path = self.directory / f"{name}.toml"
        publish(path, set(), False, lambda tmp: tmp.write_text("\n".join(lines) + "\n", encoding="utf-8"))
        self.named[name] = _read(path)
