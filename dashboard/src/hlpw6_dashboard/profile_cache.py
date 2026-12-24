"""Fetch only the compact parts of the participant release, never full CFD fields."""

from __future__ import annotations

import io
import threading
import zipfile
from collections.abc import Mapping
from http.client import HTTPException
from pathlib import Path

from hlpw6_aiml import support_install as installer
from hlpw6_aiml.contracts import ContractError, official_splits
from hlpw6_aiml.jsonio import canonical_json_bytes
from hlpw6_aiml.rebuilt_profiles import RebuiltProfiles
from hlpw6_aiml.support_pin import (
    DEFAULT_SOURCE,
    DISTRIBUTION_SHA256,
    PROFILE_SHA256,
    open_profiles,
)


def _artifact(cid: str) -> str:
    return f"profiles/artifacts/{cid}/compact-profile-support.npz"


class CachedProfiles(RebuiltProfiles):
    """Lazy reader for verify_package and plotting, bound before opening any ZIP."""

    manifest_sha256 = PROFILE_SHA256

    def __init__(self, root: Path, offline: bool):
        self.root = root
        self.offline = offline
        self._ids = {cid for split in official_splits().values() for cid in split["case_ids"]}
        self._lock = threading.Lock()
        self._reader = None

    def _prepare(self):
        path = self.root / "distribution.json"
        if not installer._regular(path):
            dist = installer._distribution(DEFAULT_SOURCE, self.offline)
            data = canonical_json_bytes(dist)
            installer._install(path, io.BytesIO(data), len(data), DISTRIBUTION_SHA256)
        self._dist = installer._distribution(self.root, True)
        profiles = self.root / "profiles"
        if not installer._regular(profiles / "manifest.json"):
            # Install the manifest last so an interrupted extraction is resumable.
            names = [f"cases/{cid}.json" for cid in sorted(self._ids)]
            with (
                installer._archive(
                    DEFAULT_SOURCE, "metadata.zip", self._dist["metadata"], self.root, self.offline
                ) as stream,
                zipfile.ZipFile(stream) as archive,
            ):
                for name in [*names, "index.json", "manifest.json"]:
                    item = archive.getinfo(f"common/profiles/{name}")
                    with archive.open(item) as member:
                        installer._install(profiles / name, member, item.file_size)
        self._reader = open_profiles(profiles)

    def _fetch_shard(self, cid: str):
        records = self._dist["cases"]
        name = records[cid]["profile_shard"]
        wanted = {_artifact(c) for c in self._ids if records[c]["profile_shard"] == name}
        with installer._archive(
            DEFAULT_SOURCE, name, self._dist["profiles"][name], self.root, self.offline
        ) as stream:
            installer._zip_files(stream, self.root, wanted=wanted)

    def case(self, case_id: str, *, expected_sources: Mapping[str, str] | None = None):
        if case_id not in self._ids:
            raise ContractError("unknown reference case")
        try:
            with self._lock:
                if self._reader is None:
                    self._prepare()
                if not installer._regular(self.root / _artifact(case_id)):
                    self._fetch_shard(case_id)
            # Recheck the case record, source identities and NPZ even on a cache hit.
            return self._reader.case(case_id, expected_sources=expected_sources)
        except (OSError, HTTPException, zipfile.BadZipFile) as error:
            raise ContractError(f"Could not load compact references: {error}. Retry the request.") from error
