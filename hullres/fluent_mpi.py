"""
fluent_mpi.py — the MPI processes a Fluent session leaves running when its exit is cut short.

Fluent starts its compute nodes through Intel MPI: an ``mpiexec.exe`` and a ``hydra_pmi_proxy.exe`` that starts the
nodes.  When Fluent ends normally it ends both.  When its exit is cut short, both keep running for good (a few MB each),
and Fluent's own clean-up script does not list them.  On this tool's record (17 November 2026), 7 of 34 Fluent Meshing
sessions ended that way: the transcript has no "Auto-Transcript Stop Time" line and the FM_<host>_<pid> folder stays in
the mesh folder.  Four such pairs were found still running, one to two days later, each tied to its own session.

Each session is identified by its transcript (``fluent-<date>-<time>-<pid>.trn`` in the folder Fluent ran in): the port
its host waits on for the nodes ("Host waiting for connection from Node 0 at 127.0.0.1:60023") and the process ids of
its host and nodes (the table Fluent prints at the start).  A leftover is:

- an ``mpiexec.exe`` whose command line carries that port (``-mport 127.0.0.1:127.0.0.1:60023:0``), started within
  three minutes of that transcript, while neither the session's host nor any of its nodes runs any more;
- the ``hydra_pmi_proxy.exe`` started with it (within 3 s) that has no process of its own running, provided the
  proxies of those seconds can be told apart: as many idle proxies as such leftovers, and a busy proxy (one running
  nodes) for every other ``mpiexec`` started in those seconds.  Otherwise (two designs launched at once) the proxies
  are left alone rather than risk a running session's.

Nothing else is ever ended.

    ended = sweep(run_folder)              # end what the run's finished sessions left (the pipeline does this itself)
    python -m hullres.fluent_mpi <run folder> [--dry-run]
"""

from __future__ import annotations

import json
import os
import re
import signal
import subprocess
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Union

TRN_RX = re.compile(r"^fluent-(\d{8})-(\d{6})-(\d+)\.trn$")
PORT_RX = re.compile(r"Host waiting for connection from Node 0 at \S*?:(\d+)\b")
ROW_RX = re.compile(r"^(n\d+\*?|host)\s+\S+\s+(?:\d+/\d+\s+)?\S+\s+(\d+)\s", re.M)
MPORT_RX = re.compile(r"-mport\s+(\S+)")
FLUENT_BIN_RX = re.compile(r"^(fl_mpi|fl\d|cx\d|fluent)", re.I)
LAUNCH_WINDOW_S = 180.0                     # mpiexec starts a few seconds after the transcript (2 to 6 s on record)
PAIR_WINDOW_S = 3.0                         # mpiexec and its proxy start in the same second on record
HEADER_BYTES = 64 * 1024                    # the port and the process table are in the transcript's first lines
TAIL_BYTES = 8 * 1024                       # "Auto-Transcript Stop Time" sits at the end of a clean transcript

_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)


def _mport_port(cmd: Optional[str]) -> Optional[int]:
    """The node-connection port in a command line's ``-mport host:host:port:n`` (mpiexec and the nodes carry it)."""
    m = MPORT_RX.search(cmd or "")
    if not m:
        return None
    parts = m.group(1).split(":")
    try:
        return int(parts[-2]) if len(parts) >= 2 else None
    except ValueError:
        return None


def _roots(folder: Union[Path, str, Iterable[Union[Path, str]]]) -> List[Path]:
    if isinstance(folder, (Path, str)):
        return [Path(folder)]
    return [Path(p) for p in folder]


def sessions(folder: Union[Path, str, Iterable[Union[Path, str]]]) -> List[Dict[str, Any]]:
    """The Fluent sessions that ran in ``folder`` (or ``roots``) or below: for each transcript, its start, the node port,
    the process ids of its host and nodes, its cortex pid, and whether the transcript completed normally.  A transcript
    without the port (a session that never started its nodes) is left out."""
    out = []
    seen = set()
    for root in _roots(folder):
        if not root.exists():
            continue
        for trn in sorted(root.rglob("fluent-*.trn")):
            key = str(trn.resolve()) if trn.exists() else str(trn)
            if key in seen:
                continue
            seen.add(key)
            m = TRN_RX.match(trn.name)
            if not m:
                continue
            try:
                size = trn.stat().st_size
                with open(trn, "rb") as fh:
                    head_b = fh.read(HEADER_BYTES)
                    head = head_b.decode("utf-8", errors="replace")
                    if size > HEADER_BYTES:
                        fh.seek(max(0, size - TAIL_BYTES))
                        tail = fh.read(TAIL_BYTES).decode("utf-8", errors="replace")
                    else:
                        tail = head
                started = datetime.strptime(m.group(1) + m.group(2), "%Y%m%d%H%M%S")
            except (OSError, ValueError):
                continue
            p = PORT_RX.search(head)
            if not p:
                continue
            pids = sorted({int(r.group(2)) for r in ROW_RX.finditer(head)})
            complete = "Auto-Transcript Stop Time" in tail
            out.append({"transcript": str(trn), "started": started, "port": int(p.group(1)), "pids": pids,
                        "cortex_pid": int(m.group(3)), "complete": complete})
    return out


def _posix_processes() -> List[Dict[str, Any]]:
    """Process table on Linux (``/proc``) or POSIX systems (``ps`` fallback)."""
    proc_root = Path("/proc")
    if proc_root.is_dir():
        try:
            btime = None
            stat_txt = (proc_root / "stat").read_text(encoding="utf-8", errors="replace")
            for line in stat_txt.splitlines():
                if line.startswith("btime "):
                    btime = float(line.split()[1])
                    break
            clk = float(os.sysconf("SC_CLK_TCK"))
            out = []
            for entry in proc_root.iterdir():
                if not entry.name.isdigit():
                    continue
                pid = int(entry.name)
                try:
                    raw = (entry / "stat").read_text(encoding="utf-8", errors="replace")
                    rparen = raw.rfind(")")
                    if rparen < 0:
                        continue
                    comm = raw[raw.find("(") + 1:rparen]
                    rest = raw[rparen + 2:].split()
                    if rest and rest[0] == "Z":
                        continue
                    ppid = int(rest[1])
                    ticks = int(rest[19])
                    started = datetime.fromtimestamp(btime + ticks / clk) if btime is not None and clk > 0 else None
                    cmd = None
                    low = comm.lower()
                    if low.startswith(("mpiexec", "hydra_pmi_proxy", "fl", "cx", "fluent")):
                        cb = (entry / "cmdline").read_bytes()
                        cmd = cb.replace(b"\x00", b" ").decode("utf-8", errors="replace").strip() or comm
                    out.append({"pid": pid, "ppid": ppid, "name": comm, "cmd": cmd, "started": started})
                except OSError:
                    continue
            if out:
                return out
        except Exception:
            pass
    try:
        env = dict(os.environ, LC_ALL="C")
        r = subprocess.run(["ps", "-eo", "pid=,ppid=,lstart=,comm=,args="], capture_output=True, text=True, timeout=15, env=env)
        if r.returncode != 0:
            return []
        out = []
        for line in r.stdout.splitlines():
            parts = line.split(None, 8)
            if len(parts) < 8:
                continue
            try:
                pid, ppid = int(parts[0]), int(parts[1])
                started = datetime.strptime(" ".join(parts[2:7]), "%a %b %d %H:%M:%S %Y")
            except ValueError:
                continue
            name = Path(parts[7]).name
            cmd = parts[8] if len(parts) > 8 else name
            out.append({"pid": pid, "ppid": ppid, "name": name, "cmd": cmd, "started": started})
        return out
    except Exception:
        return []


def processes() -> List[Dict[str, Any]]:
    """Every process: id, parent id, name, start (local time) and, for the MPI processes and Fluent's nodes, the
    command line."""
    if os.name != "nt":
        return _posix_processes()
    ps = ("[Console]::OutputEncoding=[Text.Encoding]::UTF8; "
          "Get-CimInstance Win32_Process -Property ProcessId,ParentProcessId,Name,CommandLine,CreationDate | ForEach-Object { "
          "[pscustomobject]@{p=$_.ProcessId; pp=$_.ParentProcessId; n=$_.Name; "
          "c=$(if ($_.Name -match '^(mpiexec|hydra_pmi_proxy|fl|cx|fluent)') { $_.CommandLine } else { $null }); "
          "t=$(if ($_.CreationDate) { $_.CreationDate.ToString('yyyy-MM-ddTHH:mm:ss.fff') } else { '' })} } | ConvertTo-Json -Compress")
    try:
        r = subprocess.run(["powershell", "-NoProfile", "-NonInteractive", "-Command", ps], capture_output=True, timeout=30,
                           creationflags=_NO_WINDOW)
        rows = json.loads(r.stdout.decode("utf-8", errors="replace") or "[]")
    except Exception:
        return []
    rows = [rows] if isinstance(rows, dict) else rows
    out = []
    for x in rows:
        try:
            t = datetime.fromisoformat(x["t"]) if x.get("t") else None
        except ValueError:
            t = None
        out.append({"pid": int(x["p"]), "ppid": int(x.get("pp") or 0), "name": str(x.get("n") or ""), "cmd": x.get("c"), "started": t})
    return out


def _mpiexec_running() -> bool:
    """A cheap look first: no mpiexec, nothing to find (the full query takes a second or two)."""
    if os.name != "nt":
        proc_root = Path("/proc")
        if proc_root.is_dir():
            try:
                for entry in proc_root.iterdir():
                    if entry.name.isdigit():
                        try:
                            c = (entry / "comm").read_text(encoding="utf-8", errors="replace").strip().lower()
                            if c.startswith(("mpiexec", "hydra_pmi_proxy")):
                                return True
                        except OSError:
                            continue
                return False
            except Exception:
                pass
        try:
            r = subprocess.run(["ps", "-eo", "comm="], capture_output=True, text=True, timeout=10)
            low = r.stdout.lower()
            return "mpiexec" in low or "hydra_pmi_proxy" in low
        except Exception:
            return False
    try:
        r = subprocess.run(["tasklist", "/FI", "IMAGENAME eq mpiexec.exe", "/FO", "CSV", "/NH"], capture_output=True, text=True,
                           timeout=15, creationflags=_NO_WINDOW)
        return "mpiexec.exe" in r.stdout.lower()
    except Exception:
        return False


def _base_exe(name: str) -> str:
    low = (name or "").lower()
    return low[:-4] if low.endswith(".exe") else low


def leftovers(found: List[Dict[str, Any]], procs: List[Dict[str, Any]],
              include_hung_nodes: bool = False) -> Dict[str, List[Dict[str, Any]]]:
    """What the sessions ``found`` (:func:`sessions`) left running, among the processes ``procs`` (:func:`processes`).
    Returns ``{"end": [...], "running": [...], "unsure": [...]}``: the processes to end, the mpiexec of sessions that
    still run (or are still ending), and proxies left alone because they could be a running session's.  With
    ``include_hung_nodes=True`` (forced Terminate), orphaned ``fl_mpi*`` / ``cx*`` / ``fluent*`` processes tied to the
    terminated run's transcript are also included in ``end``."""
    by_pid = {p["pid"]: p for p in procs}
    started_at = {p["pid"]: p.get("started") for p in procs}
    kids: Dict[int, List[int]] = {}
    for p in procs:
        kids.setdefault(p["ppid"], []).append(p["pid"])

    def still_runs(pid: int, s: Dict[str, Any]) -> bool:
        """The session's host or node ``pid`` runs: a process of that id started with the session (an id reused
        later by another program does not count)."""
        if pid not in started_at:
            return False
        t = started_at[pid]
        return t is None or -120.0 <= (t - s["started"]).total_seconds() <= LAUNCH_WINDOW_S

    mpi = [p for p in procs if _base_exe(p["name"]) == "mpiexec" and p.get("started") is not None]
    mends, running, hung = [], [], []
    hung_ids = set()
    for s in found:
        if include_hung_nodes:
            # Also gather any orphaned fl_mpi* / cx* / fluent* processes tied to this session's port or transcript PIDs
            cand_pids = set(s.get("pids") or [])
            if s.get("cortex_pid"):
                cand_pids.add(int(s["cortex_pid"]))
            for pid in sorted(cand_pids):
                p = by_pid.get(pid)
                if p and still_runs(pid, s) and FLUENT_BIN_RX.match(_base_exe(p["name"])) and pid not in hung_ids:
                    hung_ids.add(pid)
                    hung.append(dict(p, transcript=s["transcript"]))
            for p in procs:
                if p["pid"] in hung_ids or _base_exe(p["name"]) == "mpiexec":
                    continue
                if _mport_port(p.get("cmd")) == s["port"] and FLUENT_BIN_RX.match(_base_exe(p["name"])):
                    t = p.get("started")
                    if t is None or -120.0 <= (t - s["started"]).total_seconds() <= LAUNCH_WINDOW_S:
                        hung_ids.add(p["pid"])
                        hung.append(dict(p, transcript=s["transcript"]))
        for m in mpi:
            if _mport_port(m.get("cmd")) != s["port"]:
                continue
            dt = (m["started"] - s["started"]).total_seconds()
            if not (-2.0 <= dt <= LAUNCH_WINDOW_S):          # the same port in another session, at another time
                continue
            arg = MPORT_RX.search(m["cmd"]).group(1)
            nodes = [p for p in procs if p["pid"] != m["pid"] and arg in (p.get("cmd") or "")]
            if include_hung_nodes:
                for np_ in nodes:
                    if np_["pid"] not in hung_ids and FLUENT_BIN_RX.match(_base_exe(np_["name"])):
                        hung_ids.add(np_["pid"])
                        hung.append(dict(np_, transcript=s["transcript"]))
                if all(e["pid"] != m["pid"] for e in mends):
                    mends.append(dict(m, transcript=s["transcript"]))
            elif nodes or any(still_runs(pid, s) for pid in s["pids"]):
                running.append(dict(m, transcript=s["transcript"]))
            elif all(e["pid"] != m["pid"] for e in mends):
                mends.append(dict(m, transcript=s["transcript"]))
    ended_ids = {e["pid"] for e in mends}
    other_mpi = [m for m in mpi if m["pid"] not in ended_ids]       # sessions still running, or not this folder's
    hydras = [p for p in procs if _base_exe(p["name"]) == "hydra_pmi_proxy" and p.get("started") is not None]

    def _hydra_busy(hpid: int) -> bool:
        ch = kids.get(hpid) or []
        return any(cid not in hung_ids for cid in ch) if include_hung_nodes else bool(ch)

    hends, unsure, taken = [], [], set()
    for e in mends:
        def near(p, e=e):
            return abs((p["started"] - e["started"]).total_seconds()) <= PAIR_WINDOW_S
        cands = [h for h in hydras if near(h) and not _hydra_busy(h["pid"]) and h["pid"] not in taken]
        twins = [x for x in mends if near(x)]
        busy = [h for h in hydras if near(h) and _hydra_busy(h["pid"])]   # a running session's proxy runs its nodes
        if len(cands) != len(twins) or len(busy) < sum(1 for m in other_mpi if near(m)):
            unsure += [dict(h, transcript=e["transcript"]) for h in cands if all(u["pid"] != h["pid"] for u in unsure)]
            continue
        for h in cands:
            taken.add(h["pid"])
            hends.append(dict(h, transcript=e["transcript"]))
    return {"end": mends + hends + hung, "running": running, "unsure": unsure}


def _end(pid: int) -> bool:
    try:
        if os.name == "nt":
            r = subprocess.run(["taskkill", "/PID", str(int(pid)), "/F"], capture_output=True, text=True, timeout=30, creationflags=_NO_WINDOW)
            return r.returncode == 0
        os.kill(int(pid), signal.SIGTERM)
        for _ in range(10):
            try:
                os.kill(int(pid), 0)
            except ProcessLookupError:
                return True
            except PermissionError:
                return False
            time.sleep(0.05)
        try:
            os.kill(int(pid), getattr(signal, "SIGKILL", signal.SIGTERM))
            return True
        except ProcessLookupError:
            return True
    except Exception:
        return False


def sweep(folder: Union[Path, str, Sequence[Union[Path, str]]], wait_s: float = 0.0, log: Callable[[str], None] = print,
          dry_run: bool = False, lister: Callable[[], List[Dict[str, Any]]] = processes, ender: Callable[[int], bool] = _end,
          gate: Callable[[], bool] = _mpiexec_running, include_hung_nodes: bool = False) -> List[Dict[str, Any]]:
    """End what the finished Fluent sessions of ``folder`` (or ``roots``) left running.  ``wait_s``: how long to give
    sessions of ``folder`` that are still ending before deciding; returns immediately (0.0 s) when ``folder`` has no
    incomplete transcripts or no matching PIDs, even if unrelated Fluent sessions are running elsewhere on the PC.
    ``include_hung_nodes``: also terminate orphaned ``fl_mpi*`` / ``cx*`` / ``fluent*`` nodes tied to ``folder``'s
    transcripts (for forced Terminate).  Never raises."""
    try:
        if not include_hung_nodes and not gate():
            return []
        found = sessions(folder)
        active = [s for s in found if include_hung_nodes or not s.get("complete")]
        if not active:
            return []
        t0 = time.time()
        while True:
            res = leftovers(active, lister(), include_hung_nodes=include_hung_nodes)
            if not res["running"] or time.time() - t0 >= wait_s:
                break
            time.sleep(min(2.0, max(0.05, wait_s - (time.time() - t0))))
        out = []
        for p in res["end"]:
            started_str = f"{p['started']:%d %b %H:%M:%S}" if p.get("started") else "unknown time"
            what = f"{p['name']} {p['pid']} (started {started_str}; {Path(p['transcript']).name})"
            if dry_run:
                log(f"[fluent] would end {what}")
                out.append(p)
            elif ender(p["pid"]):
                log(f"[fluent] ended {what}: left running after its Fluent session had ended")
                out.append(p)
        for p in res["unsure"]:
            started_str = f"{p['started']:%d %b %H:%M:%S}" if p.get("started") else "unknown time"
            log(f"[fluent] left alone: {p['name']} {p['pid']} (started {started_str}): another session started "
                f"in the same seconds, so it may be that one's")
        return out
    except Exception as exc:                       # a clean-up must never stop a run
        try:
            log(f"[fluent] the look for processes left by Fluent failed: {exc}")
        except Exception:
            pass
        return []


def main(argv=None) -> int:
    import argparse

    ap = argparse.ArgumentParser(description="End the MPI processes that finished Fluent sessions of a run folder left running")
    ap.add_argument("folder")
    ap.add_argument("--dry-run", action="store_true", help="only say what would be ended")
    ap.add_argument("--wait", type=float, default=0.0, help="seconds to give sessions that are still ending")
    ap.add_argument("--include-hung-nodes", action="store_true", help="also end hung Fluent node/cortex processes of the folder")
    a = ap.parse_args(argv)
    done = sweep(Path(a.folder), wait_s=a.wait, dry_run=a.dry_run, include_hung_nodes=a.include_hung_nodes)
    print(f"{len(done)} process(es) {'would be ' if a.dry_run else ''}ended")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
