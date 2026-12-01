"""Run an OpenFOAM case on another computer (a workstation, a lab server, a cloud VM) over SSH, then bring the
results back.

Uses the system's OpenSSH client (``ssh`` / ``scp``, built into Windows 10/11, macOS and Linux) with key-based
login (``BatchMode=yes``: no password prompts; set up a key with ``ssh-keygen`` and ``ssh-copy-id`` first). The case
folder is packed, copied to ``remote_dir/<case>``, run there with an ``Allrun`` script (mesh, then the solver in
``system/controlDict``) inside an OpenFOAM environment you name (e.g. ``source /opt/openfoam12/etc/bashrc``),
packed again and unpacked over the local case, where the normal result import reads it.
"""

from __future__ import annotations

import shlex
import subprocess
import tarfile
import tempfile
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

ALLRUN = """#!/bin/sh
cd "${0%/*}" || exit 1
blockMesh > log.blockMesh 2>&1 || exit 1
if command -v surfaceFeatureExtract >/dev/null 2>&1; then surfaceFeatureExtract > log.features 2>&1
else surfaceFeatures > log.features 2>&1; fi
snappyHexMesh -overwrite > log.snappyHexMesh 2>&1 || exit 1
app=$(foamDictionary -entry application -value system/controlDict 2>/dev/null || echo simpleFoam)
$app > log.solver 2>&1 || exit 1
foamToVTK -latestTime > log.foamToVTK 2>&1
exit 0
"""


@dataclass(frozen=True)
class RemoteHost:
    host: str
    user: str = ""
    port: int = 22
    remote_dir: str = "aeroflow_cases"
    environment: str = ""              # e.g. "source /opt/openfoam12/etc/bashrc"
    key_file: str = ""

    @property
    def target(self) -> str:
        return f"{self.user}@{self.host}" if self.user else self.host

    def _common(self) -> list[str]:
        opts = ["-o", "BatchMode=yes", "-o", "ConnectTimeout=15"]
        if self.key_file:
            opts += ["-i", self.key_file]
        return opts

    def ssh_cmd(self, command: str) -> list[str]:
        return ["ssh", *self._common(), "-p", str(self.port), self.target, command]

    def scp_cmd(self, src: str, dst: str) -> list[str]:
        return ["scp", *self._common(), "-P", str(self.port), "-q", src, dst]


class RemoteError(RuntimeError):
    pass


def _run(cmd: list[str], log: Callable[[str], None], timeout: Optional[float] = None,
         cancel: Optional[threading.Event] = None) -> str:
    log("$ " + " ".join(shlex.quote(c) for c in cmd))
    try:
        p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,   # noqa: S603 - fixed argv
                             creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    except FileNotFoundError as exc:
        raise RemoteError("OpenSSH (ssh / scp) was not found. On Windows: Settings ▸ Apps ▸ Optional features ▸ "
                          "OpenSSH Client.") from exc
    deadline = None if timeout is None else time.monotonic() + timeout
    while True:
        try:
            stdout, stderr = p.communicate(timeout=0.5)
            break
        except subprocess.TimeoutExpired:
            if cancel is not None and cancel.is_set():
                p.kill()
                p.communicate()
                raise RemoteError("Cancelled.") from None
            if deadline is not None and time.monotonic() > deadline:
                p.kill()
                p.communicate()
                raise RemoteError(f"Timed out: {cmd[0]}") from None
    out = (stdout or "") + (stderr or "")
    if out.strip():
        log(out.strip())
    if p.returncode != 0:
        raise RemoteError(f"{cmd[0]} failed (exit {p.returncode}): {out.strip()[-400:]}")
    return stdout


def test_connection(h: RemoteHost, log: Callable[[str], None] = print) -> str:
    env = f"{h.environment} >/dev/null 2>&1; " if h.environment else ""
    return _run(h.ssh_cmd(env + "uname -sn; command -v blockMesh || echo 'blockMesh NOT FOUND'"), log, 60).strip()


def run_case(case_dir: str | Path, h: RemoteHost, log: Callable[[str], None] = print,
             timeout: Optional[float] = None, cancel: Optional[threading.Event] = None) -> Path:
    """Copy ``case_dir`` to the remote host, run it there and unpack the results over the local case. Setting
    ``cancel`` stops the local ssh / scp; a run already started on the remote computer is ended by its hang-up."""
    case = Path(case_dir)
    if not (case / "system" / "controlDict").is_file():
        raise RemoteError(f"Not an OpenFOAM case (no system/controlDict): {case}")
    name = case.name
    (case / "Allrun").write_text(ALLRUN, encoding="utf-8", newline="\n")
    with tempfile.TemporaryDirectory() as tmp:
        pack = Path(tmp) / f"{name}.tar.gz"
        with tarfile.open(pack, "w:gz") as tf:
            tf.add(case, arcname=name)
        rdir = h.remote_dir.rstrip("/") or "."
        q = shlex.quote
        _run(h.ssh_cmd(f"mkdir -p {q(rdir)}"), log, 60, cancel)
        _run(h.scp_cmd(str(pack), f"{h.target}:{rdir}/{name}.tar.gz"), log, 3600, cancel)
        env = f"{h.environment} && " if h.environment else ""
        log("Running the case on the remote computer (this can take a long time)…")
        _run(h.ssh_cmd(f"cd {q(rdir)} && rm -rf {q(name)} && tar xzf {q(name)}.tar.gz && "
                       f"chmod +x {q(name)}/Allrun && {env}{q(name)}/Allrun; s=$?; "
                       f"tar czf {q(name)}-result.tar.gz {q(name)}; exit $s"), log, timeout, cancel)
        back = Path(tmp) / "result.tar.gz"
        _run(h.scp_cmd(f"{h.target}:{rdir}/{name}-result.tar.gz", str(back)), log, 3600, cancel)
        with tarfile.open(back, "r:gz") as tf:
            root = case.parent.resolve()
            for m in tf.getmembers():              # refuse paths that would land outside the case folder
                dest = (root / m.name).resolve()
                inside = dest == root / name or (root / name) in dest.parents
                if not inside or m.issym() or m.islnk():
                    raise RemoteError(f"Unsafe path in the result archive: {m.name}")
            tf.extractall(root)                    # noqa: S202 - members checked above
    log("Results copied back to " + str(case))
    return case
