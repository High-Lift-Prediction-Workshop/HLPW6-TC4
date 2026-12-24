from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from hlpw6_aiml.rebuilt_profiles import RebuiltProfiles
from hlpw6_aiml.support_pin import DISTRIBUTION_SHA256, open_profiles

from .profile_cache import CachedProfiles


@dataclass(frozen=True)
class Settings:
    runtime: Path
    web: Path
    maximum_upload_bytes: int = 512 * 1024 * 1024
    allow_demonstration: bool = False
    profile_support: Path | None = None
    offline: bool = False

    def __post_init__(self):
        runtime, web = self.runtime.resolve(), self.web.resolve()
        if runtime.is_relative_to(web) or web.is_relative_to(runtime):
            raise ValueError("runtime and web directories must be separate")
        if self.maximum_upload_bytes <= 0:
            raise ValueError("upload size limit must be positive")

    @classmethod
    def from_environment(cls) -> Settings:
        package = Path(__file__).resolve().parent
        root = package if (package / "web").is_dir() else package.parents[1]
        runtime = os.environ.get("HLPW6_DASHBOARD_RUNTIME", "~/.hlpw6-dashboard")
        profiles = os.environ.get("HLPW6_DASHBOARD_PROFILE_SUPPORT")
        return cls(
            runtime=Path(runtime).expanduser().resolve(),
            web=root / "web",
            maximum_upload_bytes=int(os.environ.get("HLPW6_DASHBOARD_MAX_UPLOAD_BYTES", 512 * 1024**2)),
            allow_demonstration=os.environ.get("HLPW6_DASHBOARD_ALLOW_DEMO") == "1",
            profile_support=Path(profiles).expanduser().absolute() if profiles else None,
            offline=os.environ.get("HLPW6_DASHBOARD_OFFLINE") == "1",
        )

    def open_profiles(self) -> RebuiltProfiles:
        if self.profile_support is not None:
            return open_profiles(self.profile_support)
        return CachedProfiles(self.runtime / "cache" / DISTRIBUTION_SHA256, self.offline)
