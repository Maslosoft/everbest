"""Verify the source distribution and compare the direct and rebuilt wheels."""

import sys
import tomllib
from email import policy
from email.parser import BytesParser
from pathlib import Path
from zipfile import ZipFile


def check_archives(direct: Path, rebuilt: Path, source: Path) -> None:
    repo = Path(__file__).resolve().parents[1]
    project = tomllib.loads((repo / "pyproject.toml").read_text())["project"]
    package = "maslosoft_everbest"
    dist_info = f"{package}-{project['version']}.dist-info"
    package_files = {path.relative_to(repo / "src") for path in (repo / "src" / package).rglob("*.py")}
    package_files.add(Path(package, "py.typed"))
    guides = {path.relative_to(repo) for path in (repo / "docs").glob("*.md")}
    guides.add(Path("docs/instructions/API-CONTRACT.md"))
    examples = {path.relative_to(repo) for path in (repo / "examples").glob("*.py")}
    expected_source = guides | examples | {Path("src", path) for path in package_files} | {Path("LICENSE"), Path("README.md"), Path("pyproject.toml")}
    shipped = {path.relative_to(source) for path in source.rglob("*") if path.is_file()}
    # uv_build includes Core Metadata and may preserve the original project configuration.
    assert shipped - {Path("PKG-INFO"), Path("pyproject.toml.orig")} == expected_source, shipped ^ expected_source
    assert (source / "PKG-INFO").is_file()
    for path in expected_source - {Path("pyproject.toml")}:
        assert (source / path).read_bytes() == (repo / path).read_bytes(), path

    with ZipFile(direct) as wheel, ZipFile(rebuilt) as from_source:
        members = {member.filename for member in wheel.infolist() if not member.is_dir()}
        expected = {path.as_posix() for path in package_files} | {
            f"{dist_info}/{name}" for name in ("WHEEL", "METADATA", "RECORD", "licenses/LICENSE")
        }
        assert members == expected, members ^ expected
        rebuilt_members = {member.filename for member in from_source.infolist() if not member.is_dir()}
        assert rebuilt_members == members, rebuilt_members ^ members
        for name in members:
            assert wheel.read(name) == from_source.read(name), name
        assert wheel.read(f"{dist_info}/licenses/LICENSE") == (repo / "LICENSE").read_bytes()
        metadata = BytesParser(policy=policy.default).parsebytes(wheel.read(f"{dist_info}/METADATA"))
        assert (metadata["Name"], metadata["Version"]) == (project["name"], project["version"])
        assert metadata["License-Expression"] == project["license"] and metadata["License-File"] == "LICENSE"
        assert metadata["Description-Content-Type"] == "text/markdown"
        assert metadata.get_payload(decode=True) == (repo / "README.md").read_bytes()
    print(f"Verified {direct.name}, its source distribution and the wheel rebuilt from it.")


if __name__ == "__main__":
    direct_wheel, rebuilt_wheel, source_dir = map(Path, sys.argv[1:])
    check_archives(direct_wheel, rebuilt_wheel, source_dir)
