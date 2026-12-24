"""Small synthetic public distributions, with no scoring release or real HTTP requests."""

import io
import stat
import tarfile
import zipfile
from pathlib import Path
from types import SimpleNamespace

import pytest

from hlpw6_aiml import support_install as installer
from hlpw6_aiml.contracts import DATASET_REPOSITORY, DATASET_REVISION, ContractError
from hlpw6_aiml.jsonio import read_json, sha256_bytes, write_json

A, B = "geo_LHC001_AoA_4", "geo_LHC001_AoA_6"
ENTRY = {"split_id": "sample", "prediction_scope": "surface_only", "test_case_ids": [A, B]}
PROFILES = "profiles-001.zip"
STENCILS = "stencils-001.tar.gz"
STENCIL_BASE = "https://stencils.example.org/release"
AREA = f"boundary_dual_area_{A}.npy"
SURFACE = f"boundary_{A}.vtu"
VOLUME = f"volume_{A}.vtu"


def _profile(cid):
    return f"profiles/artifacts/{cid}/compact-profile-support.npz"


def _cp(cid):
    return f"surface-cp/native_cp_cut_stencil_{cid}.npz"


def _pin(payload):
    return {"size": len(payload), "sha256": sha256_bytes(payload)}


def _tar(path, members):
    with tarfile.open(path, "w:gz") as archive:
        for name, payload in members.items():
            info = tarfile.TarInfo(name)
            info.size = len(payload)
            archive.addfile(info, io.BytesIO(payload))
    return _pin(path.read_bytes())


def _publish(source, dist, monkeypatch):
    digest = write_json(source / "distribution.json", dist)["sha256"]
    monkeypatch.setattr(installer, "DISTRIBUTION_SHA256", digest)


@pytest.fixture
def local(tmp_path, monkeypatch):
    def no_network(*args, **kwargs):
        pytest.fail("unexpected network access")

    monkeypatch.setattr(installer, "build_opener", no_network)
    source, data, stencils = (tmp_path / name for name in ("release", "data", "stencils"))
    source.mkdir()
    cases, stencil_cases, members = {}, {}, {}
    with (
        zipfile.ZipFile(source / "metadata.zip", "w") as meta,
        zipfile.ZipFile(source / PROFILES, "w") as profiles,
    ):
        meta.writestr("common/normalization.json", b"{}")
        meta.writestr("common/profiles/manifest.json", b"{}")
        for scope in ("surface_only", "surface_and_volume"):
            view = f"views/sample--{scope}"
            meta.writestr(f"{view}/index.json", scope.encode())
            for cid in (A, B):
                meta.writestr(f"{view}/cases/{cid}/native-case.json", cid.encode())
        for cid in (A, B):
            meta.writestr(f"common/cases/{cid}/ref_values_{cid}.csv", b"csv")
            profiles.writestr(_profile(cid), cid.encode())
            cases[cid] = {
                "profile_shard": PROFILES,
                "surface": _pin(b"surface"),
                "volume": _pin(b"volume"),
                "dual_area": _pin(b"area"),
            }
            (data / cid).mkdir(parents=True)
            (data / cid / f"boundary_{cid}.vtu").write_bytes(b"surface")
            (data / f"boundary_dual_area_{cid}.npy").write_bytes(b"area")
            stencil_cases[cid] = {"shard": STENCILS, "files": {_cp(cid): _pin(b"cp")}}
            path = stencils / cid / _cp(cid)
            path.parent.mkdir(parents=True)
            path.write_bytes(b"cp")
            members[f"{cid}/{_cp(cid)}"] = b"cp"
    dist = {
        "metadata": _pin((source / "metadata.zip").read_bytes()),
        "profiles": {PROFILES: _pin((source / PROFILES).read_bytes())},
        "cases": cases,
        "stencils": {
            "github_base": STENCIL_BASE,
            "shards": {STENCILS: _tar(source / STENCILS, members)},
            "cases": stencil_cases,
        },
    }
    _publish(source, dist, monkeypatch)
    return dict(source=str(source), data=data, stencil_root=stencils, offline=True)


def test_full_dry_run_needs_only_distribution(tmp_path, local):
    source = Path(local["source"])
    for name in ("metadata.zip", PROFILES, STENCILS):
        (source / name).unlink()
    root = tmp_path / "out"
    local.update(data=tmp_path / "absent", stencil_root=None)
    plan = installer.fetch_support(ENTRY, root, dry_run=True, **local)
    assert plan["case_ids"] == [A, B]
    assert plan["profile_shards"] == [PROFILES]
    assert plan["stencil_shards"] == [STENCILS]
    assert plan["native_bytes"] == 2 * len(b"surface")
    assert not root.exists()


def test_partial_then_full_offline(tmp_path, local):
    root = tmp_path / "out"
    (Path(local["source"]) / STENCILS).unlink()
    plan = installer.fetch_support(ENTRY, root, cases=[A], **local)
    assert plan["case_count"] == 1
    assert (root / "index.json").read_bytes() == b"surface_only"
    assert (root / "profiles/manifest.json").is_file()
    assert (root / "cases" / B / "native-case.json").read_bytes() == B.encode()
    assert (root / "cases" / B / f"ref_values_{B}.csv").is_file()
    assert not (root / "views").exists() and not (root / "common").exists()
    assert (root / _profile(A)).read_bytes() == A.encode()
    assert not (root / _profile(B)).exists()
    assert not (root / "cases" / B / _cp(B)).exists()
    folder = root / "cases" / A
    assert (folder / _cp(A)).read_bytes() == b"cp"
    assert (folder / AREA).read_bytes() == b"area"
    assert (folder / SURFACE).read_bytes() == b"surface"
    assert not (folder / VOLUME).exists()
    before = (folder / SURFACE).stat().st_ino
    installer.fetch_support(ENTRY, root, **local)
    assert (folder / SURFACE).stat().st_ino == before
    assert (root / _profile(B)).read_bytes() == B.encode()
    assert (root / "cases" / B / _cp(B)).is_file()


@pytest.mark.parametrize("cases", [[], [A, A], ["../case"], ["geo_LHC002_AoA_4"]])
def test_reject_invalid_selection(tmp_path, local, cases):
    with pytest.raises(ContractError):
        installer.fetch_support(ENTRY, tmp_path / "out", cases=cases, **local)


@pytest.mark.parametrize("name", ["distribution.json", "metadata.zip", PROFILES, STENCILS])
def test_verify_before_unpacking(tmp_path, local, name):
    local["stencil_root"] = None
    path = Path(local["source"]) / name
    path.write_bytes(b"X" + path.read_bytes()[1:])
    with pytest.raises(ContractError, match="SHA-256"):
        installer.fetch_support(ENTRY, tmp_path / "out", **local)


@pytest.mark.parametrize(
    "relative", ["index.json", _profile(A), f"cases/{A}/{_cp(A)}", f"cases/{A}/{SURFACE}"]
)
def test_rerun_never_overwrites_mismatch(tmp_path, local, relative):
    root = tmp_path / "out"
    installer.fetch_support(ENTRY, root, **local)
    path = root / relative
    path.unlink()
    path.write_bytes(b"different")
    with pytest.raises(ContractError, match="mismatch"):
        installer.fetch_support(ENTRY, root, **local)
    assert path.read_bytes() == b"different"


@pytest.mark.parametrize("kind", ["area", "surface", "stencil", "missing"])
def test_offline_bad_staged_file(tmp_path, local, kind):
    path = {
        "area": local["data"] / AREA,
        "surface": local["data"] / A / SURFACE,
        "stencil": local["stencil_root"] / A / _cp(A),
        "missing": local["data"] / AREA,
    }[kind]
    if kind == "missing":
        path.unlink()
    else:
        path.write_bytes(b"x" * path.stat().st_size)
    with pytest.raises(ContractError, match="offline|SHA-256"):
        installer.fetch_support(ENTRY, tmp_path / "out", cases=[A], **local)


@pytest.mark.parametrize("name", ["common/../escape", "common/index.json", "common/link"])
def test_unsafe_zip(tmp_path, local, monkeypatch, name):
    source = Path(local["source"])
    dist = read_json(source / "distribution.json")
    with zipfile.ZipFile(source / "metadata.zip", "a") as archive:
        item = zipfile.ZipInfo(name)
        if name == "common/link":
            item.external_attr = stat.S_IFLNK << 16
        archive.writestr(item, b"bad")
    dist["metadata"] = _pin((source / "metadata.zip").read_bytes())
    _publish(source, dist, monkeypatch)
    with pytest.raises(ContractError):
        installer.fetch_support(ENTRY, tmp_path / "out", **local)
    assert not (tmp_path / "escape").exists()


def test_unsafe_stencil_tar(tmp_path, local, monkeypatch):
    local["stencil_root"] = None
    source = Path(local["source"])
    dist = read_json(source / "distribution.json")
    dist["stencils"]["shards"][STENCILS] = _tar(source / STENCILS, {"../../escape": b"bad"})
    _publish(source, dist, monkeypatch)
    with pytest.raises(ContractError, match="unsafe"):
        installer.fetch_support(ENTRY, tmp_path / "out", **local)
    assert not (tmp_path / "escape").exists()


def test_destination_symlink(tmp_path, local):
    root = tmp_path / "out"
    root.mkdir()
    outside = tmp_path / "other"
    outside.mkdir()
    (root / "cases").symlink_to(outside, target_is_directory=True)
    with pytest.raises(ContractError, match="unsafe"):
        installer.fetch_support(ENTRY, root, **local)
    assert not list(outside.iterdir())


@pytest.mark.parametrize("payload", [b"volume", b"forged"])
def test_native_archive_and_content_pin(tmp_path, local, monkeypatch, payload):
    archive = local["data"] / A / f"{VOLUME}.tgz"
    pin = _tar(archive, {VOLUME: payload})
    row = {
        "domain": "volume",
        "case_id": A,
        "path": f"{A}/{archive.name}",
        "size_bytes": pin["size"],
        "sha256": pin["sha256"],
        "member": {"path": VOLUME, "declared_size_bytes": len(payload)},
    }
    monkeypatch.setattr(installer, "data_plan", lambda ids, scope: [row])
    entry = {**ENTRY, "prediction_scope": "surface_and_volume"}
    root = tmp_path / "out"
    target = root / "cases" / A / VOLUME
    if payload == b"forged":
        with pytest.raises(ContractError, match="extracted native"):
            installer.fetch_support(entry, root, cases=[A], **local)
        assert not target.exists()
    else:
        installer.fetch_support(entry, root, cases=[A], **local)
        assert target.read_bytes() == payload
        assert (root / "index.json").read_bytes() == b"surface_and_volume"


def test_https_and_dual_area_fallback(tmp_path, local, monkeypatch):
    source = Path(local["source"])
    base = "https://release.example.org/support"
    hf = f"https://huggingface.co/datasets/{DATASET_REPOSITORY}/resolve/{DATASET_REVISION}"
    responses = {
        f"{base}/{name}": (source / name).read_bytes()
        for name in ("distribution.json", "metadata.zip", PROFILES)
    }
    responses[f"{STENCIL_BASE}/{STENCILS}"] = (source / STENCILS).read_bytes()
    responses[f"{hf}/{A}/{AREA}"] = b"area"
    (local["data"] / AREA).unlink()
    local.update(source=base + "/", stencil_root=None, offline=False)

    def get(url, timeout):
        return io.BytesIO(responses.pop(url))

    monkeypatch.setattr(installer, "build_opener", lambda handler: SimpleNamespace(open=get))
    root = tmp_path / "out"
    installer.fetch_support(ENTRY, root, cases=[A], **local)
    assert not responses
    assert (root / "cases" / A / AREA).read_bytes() == b"area"
    assert (root / "cases" / A / _cp(A)).read_bytes() == b"cp"
    assert not (root / "cases" / B / _cp(B)).exists()


@pytest.mark.parametrize("source", ["https://example.org", "http://example.org"])
def test_source_restrictions(tmp_path, local, source):
    local.update(source=source, offline=source.startswith("https:"))
    with pytest.raises(ContractError, match="offline|HTTPS"):
        installer.fetch_support(ENTRY, tmp_path / "out", dry_run=True, **local)
