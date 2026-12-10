import os
import subprocess
import unittest
from importlib.util import find_spec
from pathlib import Path
from shutil import copytree
from tempfile import TemporaryDirectory
from textwrap import dedent
from venv import EnvBuilder


class CoreImportTests(unittest.TestCase):
    def test_import_in_a_framework_free_environment(self) -> None:
        package = find_spec("maslosoft_everbest")
        assert package is not None and package.origin is not None
        with TemporaryDirectory() as directory:
            root = Path(directory)
            # Copy just the installed core into a fresh environment without pip or system packages.
            builder = EnvBuilder()
            builder.create(root / "venv")
            env = builder.ensure_directories(root / "venv")
            copytree(Path(package.origin).parent, Path(env.lib_path) / "maslosoft_everbest")
            home = root / "home"
            home.mkdir()
            probe = dedent("""
                import importlib.util
                import os
                import sys
                from pathlib import Path

                for name in ("tensorflow", "keras"):
                    assert importlib.util.find_spec(name) is None, name
                before = os.environ.copy()
                import maslosoft_everbest
                for name in sys.modules:
                    assert name.partition(".")[0] not in {"tensorflow", "keras"}, name
                assert before == os.environ
                assert not list(Path.cwd().iterdir())
            """)
            environment = dict(
                os.environ, HOME=str(home), USERPROFILE=str(home), XDG_CACHE_HOME=str(home), XDG_CONFIG_HOME=str(home), KERAS_HOME=str(home)
            )
            subprocess.run([env.env_exec_cmd, "-IB", "-c", probe], cwd=home, env=environment, check=True)
