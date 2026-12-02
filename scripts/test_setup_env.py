"""서버 설치 중 오류를 성공으로 처리하거나 전역 환경을 수정하지 않는지 검증한다."""
from contextlib import redirect_stderr, redirect_stdout
import importlib.util
import io
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

SCRIPT = Path(__file__).resolve().parents[1] / "scripts/setup_env.py"
SPEC = importlib.util.spec_from_file_location("setup_env", SCRIPT)
setup_env = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(setup_env)


class SetupEnvironmentTests(unittest.TestCase):
    def test_failed_install_propagates_and_stops(self):
        with patch.object(setup_env.subprocess, "run") as execute:
            execute.side_effect = subprocess.CalledProcessError(1, ["pip"])
            with redirect_stdout(io.StringIO()), self.assertRaises(subprocess.CalledProcessError):
                setup_env.run(["pip", "install", "example"])
            self.assertEqual(execute.call_args.kwargs["cwd"], setup_env.ROOT)
            self.assertTrue(execute.call_args.kwargs["check"])

    def test_dry_run_never_runs_install_commands_or_creates_environment(self):
        with tempfile.TemporaryDirectory() as tmp:
            venv = Path(tmp) / ".venv"
            with patch.object(setup_env, "VENV", venv), \
                 patch.object(sys, "argv", [str(SCRIPT), "--dry-run", "--device", "cuda"]), \
                 patch.object(setup_env.subprocess, "run") as execute, \
                 redirect_stdout(io.StringIO()) as output:
                self.assertEqual(setup_env.main(), 0)
            execute.assert_not_called()
            self.assertFalse(venv.exists())
            self.assertIn("torch==2.9.1+cu128", output.getvalue())
            self.assertIn("els-abacus", output.getvalue())

    def test_check_missing_environment_does_not_install(self):
        with tempfile.TemporaryDirectory() as tmp:
            with patch.object(setup_env, "PYTHON", Path(tmp) / "missing-python"), \
                 patch.object(sys, "argv", [str(SCRIPT), "--check", "--device", "cpu"]), \
                 patch.object(setup_env, "run") as execute, \
                 redirect_stderr(io.StringIO()), \
                 redirect_stdout(io.StringIO()):
                with self.assertRaises(SystemExit) as result:
                    setup_env.main()
                self.assertEqual(result.exception.code, 2)
            execute.assert_not_called()

    @unittest.skipUnless(os.name == "nt", "Windows BAT wrapper")
    def test_bat_preserves_failure_exit_code_from_another_directory(self):
        with tempfile.TemporaryDirectory(prefix="els setup ") as tmp:
            result = subprocess.run(
                ["cmd.exe", "/d", "/c", str(SCRIPT.parents[1] / "setup.bat"), "--bad-option"],
                cwd=tmp, capture_output=True, text=True,
            )
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)


@unittest.skipUnless(os.name == "nt", "Windows bootstrap integration")
class BootstrapTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="els bootstrap ")
        self.addCleanup(self.temp.cleanup)
        self.repo = Path(self.temp.name)
        (self.repo / "scripts").mkdir()
        (self.repo / "requirements.txt").write_text("", encoding="utf-8")
        shutil.copyfile(SCRIPT.parent / "bootstrap.ps1", self.repo / "scripts/bootstrap.ps1")
        shutil.copyfile(SCRIPT.parents[1] / "setup.bat", self.repo / "setup.bat")
        self.log = self.repo / "calls.txt"
        self.state = self.repo / "installed.txt"
        self.fake_python = self.repo / "fake-python.cmd"
        self.fake_python.write_text(
            '@echo off\necho PYTHON %*>>"%~dp0calls.txt"\nexit /b 0\n', encoding="ascii"
        )
        self.fake_uv = self.repo / "uv.cmd"
        self.fake_uv.write_text(
            '@echo off\necho UV %*>>"%~dp0calls.txt"\n'
            'if "%2"=="install" goto install\n'
            'if not exist "%~dp0installed.txt" (echo Python missing 1>&2 & exit /b 1)\n'
            'echo %~dp0fake-python.cmd\nexit /b 0\n'
            ':install\necho installed>"%~dp0installed.txt"\nexit /b 0\n', encoding="ascii"
        )
        windows = Path(os.environ["SystemRoot"])
        self.environment = dict(os.environ)
        self.environment["PATH"] = os.pathsep.join([
            str(self.repo), str(windows / "System32"),
            str(windows / "System32/WindowsPowerShell/v1.0"),
        ])

    def launch(self, *arguments):
        return subprocess.run(
            ["powershell.exe", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File",
             str(self.repo / "scripts/bootstrap.ps1"), *arguments],
            env=self.environment, cwd=self.repo, capture_output=True, text=True, timeout=30,
        )

    def test_missing_python_installs_311_before_running_setup(self):
        result = self.launch("--device", "cuda")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        calls = self.log.read_text()
        self.assertIn("UV python install 3.11 --no-bin", calls)
        self.assertEqual(calls.count("UV python find"), 2)
        self.assertIn('setup_env.py" --device cuda', calls)
        self.assertTrue(self.state.exists())

    def test_existing_python_is_reused_without_installing(self):
        self.state.touch()
        result = self.launch("--device", "cpu")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        calls = self.log.read_text()
        self.assertNotIn("UV python install", calls)
        self.assertIn("sys.version_info[:2]", calls)

    def test_dry_run_with_no_python_or_uv_never_bootstraps(self):
        self.fake_uv.unlink()
        result = self.launch("--dry-run", "--device", "cuda")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("install it into .bootstrap/python", result.stdout)
        self.assertFalse(self.log.exists())
        self.assertFalse((self.repo / ".bootstrap").exists())

    def test_failed_python_install_stops_before_environment_setup(self):
        self.fake_uv.write_text('@echo off\nexit /b 23\n', encoding="ascii")
        result = self.launch()
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        self.assertIn("Python 3.11 installation failed", result.stderr)
        self.assertFalse(self.log.exists())

    def test_bat_supports_repository_path_with_spaces_without_python(self):
        result = subprocess.run(
            ["cmd.exe", "/d", "/c", "call", str(self.repo / "setup.bat"), "--dry-run"],
            cwd=self.repo, env=self.environment, capture_output=True, text=True, timeout=30,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("[DRY RUN]", result.stdout)

    def test_python_of_wrong_version_is_rejected(self):
        if sys.version_info[:2] == (3, 11):
            self.skipTest("This check needs a non-3.11 interpreter")
        self.fake_uv.write_text(
            '@echo off\necho ' + sys.executable + '\nexit /b 0\n', encoding="ascii"
        )
        result = self.launch()
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        self.assertIn("Python must be 64-bit version 3.11", result.stderr)
        self.assertFalse((self.repo / ".venv").exists())

    def test_missing_uv_download_failure_is_reported_without_running_python(self):
        script_path = str(self.repo / "scripts/bootstrap.ps1").replace("'", "''")
        command = (
            "function Get-Command { return $null }; "
            "function Invoke-WebRequest { param([switch]$UseBasicParsing, $Uri, $OutFile) "
            "throw ('MOCK DOWNLOAD: ' + $Uri) }; "
            "& '" + script_path + "'"
        )
        result = subprocess.run(
            ["powershell.exe", "-NoProfile", "-ExecutionPolicy", "Bypass", "-Command", command],
            cwd=self.repo, env=self.environment, capture_output=True, text=True, timeout=30,
        )
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        self.assertIn("https://astral.sh/uv/0.13.12/install.ps1", result.stderr)
        self.assertFalse(self.log.exists())


if __name__ == "__main__":
    unittest.main()
