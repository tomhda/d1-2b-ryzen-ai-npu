"""Use MSVC in a child process without changing the caller environment."""
import os
from pathlib import Path
import shutil
import subprocess


def compiler_environment():
    if os.environ.get("VSCMD_ARG_TGT_ARCH") == "x64" and shutil.which("cl.exe"):
        return dict(os.environ)
    finder = Path(os.environ["ProgramFiles(x86)"]) / "Microsoft Visual Studio/Installer/vswhere.exe"
    if not finder.is_file():
        raise RuntimeError("Install Visual Studio C++ x64 Build Tools with a Windows SDK")
    vs = subprocess.check_output(
        [finder, "-latest", "-products", "*", "-requires", "Microsoft.VisualStudio.Component.VC.Tools.x86.x64",
         "-property", "installationPath", "-utf8"], encoding="utf-8",
    ).strip()
    setup = Path(vs) / "VC/Auxiliary/Build/vcvars64.bat"
    if not vs or not setup.is_file():
        raise RuntimeError("Visual Studio x64 C++ tools not found")
    # Capture the compiler environment only for the build subprocess.
    out = subprocess.check_output(
        'cmd.exe /d /u /c call "%D1_VCVARS%" >nul && set',
        env=dict(os.environ, D1_VCVARS=str(setup)),
    ).decode("utf-16le")
    return dict(line.split("=", 1) for line in out.splitlines() if "=" in line and not line.startswith("="))
