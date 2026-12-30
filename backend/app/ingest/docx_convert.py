"""DOCX -> PDF with LibreOffice headless, or with Microsoft Word on Windows (plan section 6.2 step 3).

DOCX has no fixed pages, so we convert it to PDF and cite that PDF's pages. LibreOffice is used if
it is installed, else Word. With neither, the caller falls back to paragraph anchors and tells the user.
SAKSHYA_DOCX_CONVERTER=auto (default) | libreoffice | word | off.
"""

import os
import shutil
import subprocess
import sys
import tempfile
from functools import lru_cache
from pathlib import Path

WINDOWS_PATHS = [r"C:\Program Files\LibreOffice\program\soffice.exe",
                 r"C:\Program Files (x86)\LibreOffice\program\soffice.exe"]
MAC_PATH = "/Applications/LibreOffice.app/Contents/MacOS/soffice"
TIMEOUT_S = 180


@lru_cache(maxsize=1)
def soffice_path() -> str | None:
    configured = os.environ.get("SAKSHYA_LIBREOFFICE_CMD")
    if configured:
        return configured if Path(configured).exists() or shutil.which(configured) else None
    for name in ("soffice", "libreoffice"):
        found = shutil.which(name)
        if found:
            return found
    for path in WINDOWS_PATHS + [MAC_PATH]:
        if Path(path).exists():
            return path
    return None


@lru_cache(maxsize=1)
def word_path() -> str | None:
    """WINWORD.EXE, as registered by an installed Microsoft Word."""
    if sys.platform != "win32":
        return None
    import winreg

    key = r"SOFTWARE\Microsoft\Windows\CurrentVersion\App Paths\Winword.exe"
    for root in (winreg.HKEY_LOCAL_MACHINE, winreg.HKEY_CURRENT_USER):
        try:
            path = winreg.QueryValue(root, key).strip('"')
        except OSError:
            continue
        if Path(path).exists():
            return path
    return None


def converter() -> str | None:
    want = os.environ.get("SAKSHYA_DOCX_CONVERTER", "auto")
    if want in ("auto", "libreoffice") and soffice_path():
        return "libreoffice"
    if want in ("auto", "word") and word_path():
        return "word"
    return None


def status() -> dict:
    name = converter()
    return {"available": name is not None, "converter": name,
            "path": {"libreoffice": soffice_path, "word": word_path}[name]() if name else None}


# A separate, hidden Word: read-only, macros off (3 = msoAutomationSecurityForceDisable), no dialogs. The
# paths come from the environment, never from the command text. 17 = PDF.
_WORD_PS = """
$ErrorActionPreference = 'Stop'
$w = New-Object -ComObject Word.Application
try {
  $w.Visible = $false; $w.DisplayAlerts = 0; $w.AutomationSecurity = 3
  $d = $w.Documents.OpenNoRepairDialog($env:SAKSHYA_DOCX_IN, $false, $true, $false)
  $d.ExportAsFixedFormat($env:SAKSHYA_PDF_OUT, 17)
  $d.Close([ref]0)
} finally { $w.Quit([ref]0) }
"""


def _with_word(source: Path, out: Path) -> None:
    env = {**os.environ, "SAKSHYA_DOCX_IN": str(source), "SAKSHYA_PDF_OUT": str(out)}
    proc = subprocess.run(["powershell", "-NoProfile", "-NonInteractive", "-Command", _WORD_PS], capture_output=True,
                          text=True, timeout=TIMEOUT_S, env=env, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    if proc.returncode != 0 or not out.exists():
        raise RuntimeError(f"Word could not convert the file: {(proc.stderr or proc.stdout).strip()[:300]}")


def docx_to_pdf(src: Path, dest: Path) -> None:
    """Convert src (.docx) to dest (.pdf). Raises RuntimeError on failure."""
    name = converter()
    if name is None:
        raise RuntimeError("LibreOffice and Microsoft Word are not installed")
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        source = work / "input.docx"
        out = work / "input.pdf"
        shutil.copyfile(src, source)
        if name == "word":
            _with_word(source, out)
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(out), dest)
            return
        # A private profile directory lets several conversions run without clashing with an
        # open LibreOffice window.
        profile = (work / "profile").as_uri()
        cmd = [soffice_path(), f"-env:UserInstallation={profile}", "--headless", "--norestore",
               "--convert-to", "pdf", "--outdir", str(work), str(source)]
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=TIMEOUT_S)
        if proc.returncode != 0 or not out.exists():
            raise RuntimeError(f"LibreOffice could not convert the file: {(proc.stderr or proc.stdout).strip()[:300]}")
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(out), dest)
