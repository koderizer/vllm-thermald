# Copyright 2026 koderizer
# SPDX-License-Identifier: Apache-2.0
"""The thermal control loop.

Pausing is the normal response to heat: `docker pause` removes GPU load within
seconds, keeps the model loaded, and in-flight requests resume afterwards.
Killing is the last resort, because a restart reloads the model and runs
autotune, which is the hottest phase of the container's life.

    running --(hot)--> paused --(cool)--> running
       |                  |
       | (critical)       | (critical, or will not cool)
       v                  v
     killed --(cooldown elapsed or skipped, and cold)--> running

It fails safe: a missing sensor is unknown rather than cool, and an invalid
config falls back to default limits rather than leaving the container unprotected.
"""

from __future__ import annotations

import dataclasses
import fcntl
import glob
import json
import logging
import os
import re
import signal
import socket
import subprocess
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Optional
from urllib.parse import urlsplit

log = logging.getLogger("vllm-thermald")

STATE_DIR = Path(os.environ.get("XDG_STATE_HOME", Path.home() / ".local/state")) / "vllm-thermald"
CONFIG_DIR = Path(os.environ.get("XDG_CONFIG_HOME", Path.home() / ".config")) / "vllm-thermald"
CONFIG_PATH = CONFIG_DIR / "config.json"
START_REQUEST = "start-request.json"

PAUSE, UNPAUSE, KILL, START = "pause", "unpause", "kill", "start"
ACTION_TIMEOUT_S = {PAUSE: 10, UNPAUSE: 10, KILL: 10, START: 30}
STALE_AFTER_S = 30  # longer than the worst-case loop: sensor + inspect + action timeouts
KILL_ATTRIBUTION_S = 30  # an exit this soon after a kill request is attributed to it
START_REQUEST_TTL_S = 60  # an older manual start request is ignored, so it cannot fire by surprise later
EVENT_REPEAT_S = 60  # identical events are written at most this often
HOT_LOG_GPU_C, HOT_LOG_BOARD_C = 75, 85  # above these, log every reading rather than every 5s
CSV_MAX_BYTES, EVENT_LOG_MAX_BYTES = 20_000_000, 1_000_000
UP_STATUSES = ("running", "paused")
STARTABLE_STATUSES = ("exited", "created")
UNCERTAIN_STATUSES = ("unknown", "restarting", "removing")  # say nothing about whether it exited
CONTAINER_NAME = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9_.-]*$")


@dataclass(frozen=True)
class Config:
    """The default limits come from one DGX Spark that died at GPU 89C / board 96C."""

    container: str = "vllm"
    vllm_url: str = "http://127.0.0.1:8000"
    poll_s: float = 1.0
    pause_gpu: int = 85  # pause when either sensor reaches its limit
    pause_board: int = 92
    resume_gpu: int = 70  # unpause when both sensors are at or below these
    resume_board: int = 75
    kill_gpu: int = 90  # kill when either sensor reaches its limit
    kill_board: int = 96
    start_gpu: int = 60  # start a stopped container when both are at or below these
    start_board: int = 65
    hw_slowdown_samples: int = 3  # consecutive hardware-slowdown readings before pausing
    min_pause_s: float = 30  # avoids rapid pause/unpause cycling
    max_pause_s: float = 600  # still hot after this long means pausing is not working
    pause_grace_s: float = 5  # sensors lag; do not kill on the reading right after a pause
    sensor_loss_s: float = 30  # a sensor missing this long is treated as unsafe
    cooldown_s: float = 300  # wait after a kill or a failed run; doubles each time
    max_cooldown_s: float = 3600
    cool_max_cooldown_s: float = 900  # caps the wait after a kill instead, once well below the start limits
    cool_margin: int = 10  # "well below" means both sensors are at least this many degrees under them
    early_exit_s: float = 600  # exiting sooner than this counts as a failed run
    stable_s: float = 3600  # running this long resets the cooldown

    def __post_init__(self) -> None:
        for field in dataclasses.fields(self):
            value = getattr(self, field.name)
            if field.name in ("container", "vllm_url"):
                if not isinstance(value, str):
                    raise ValueError(f"{field.name} must be a string")
            elif isinstance(value, bool) or not isinstance(value, (int, float)) or value < 0:
                raise ValueError(f"{field.name} must be a non-negative number")
        if self.poll_s <= 0 or self.hw_slowdown_samples < 1 or self.cooldown_s > self.max_cooldown_s:
            raise ValueError("need poll_s > 0, hw_slowdown_samples >= 1, cooldown_s <= max_cooldown_s")
        if not CONTAINER_NAME.match(self.container):
            raise ValueError(f"invalid container name: {self.container!r}")
        url = urlsplit(self.vllm_url)
        if url.scheme != "http" or url.hostname not in ("127.0.0.1", "localhost", "::1"):
            raise ValueError("vllm_url must be an http:// loopback address")
        if not (
            self.start_gpu <= self.resume_gpu < self.pause_gpu < self.kill_gpu
            and self.start_board <= self.resume_board < self.pause_board < self.kill_board
        ):
            raise ValueError("thresholds must satisfy start <= resume < pause < kill")


@dataclass(frozen=True)
class Reading:
    gpu: Optional[int] = None
    board: Optional[int] = None
    hw_slowdown: bool = False
    sw_slowdown: bool = False
    power: str = ""
    util: str = ""


@dataclass(frozen=True)
class Decision:
    action: str
    reason: str


class Controller:
    """Decides what to do from sensors and container status. Performs no I/O.

    State is derived from observed status rather than from requested actions,
    so a failed docker command is simply retried.
    """

    def __init__(self, cfg: Config) -> None:
        self.cfg = cfg
        self.was_up = False
        self.paused_since: Optional[float] = None
        self.running_since: Optional[float] = None
        self.not_before = 0.0
        self.cool_not_before = 0.0  # used instead of not_before when well below the start limits
        self.cooldown = cfg.cooldown_s
        self.hw_count = 0
        self.sensor_missing_since: Optional[float] = None
        self.last_kill_at: Optional[float] = None
        self.start_pending = False

    def _at_or_above(self, r: Reading, gpu: int, board: int) -> bool:
        return (r.gpu is not None and r.gpu >= gpu) or (r.board is not None and r.board >= board)

    def at_or_below(self, r: Reading, gpu: int, board: int) -> bool:
        """True only when both sensors confirm it. A missing sensor is never treated as cool."""
        return r.gpu is not None and r.board is not None and r.gpu <= gpu and r.board <= board

    def _observe(self, status: str, now: float) -> None:
        if status in UNCERTAIN_STATUSES:
            return  # keep every timer: a transient Docker failure must not erase a backoff
        up = status in UP_STATUSES
        if up:
            self.start_pending = False
            if self.running_since is None:
                self.running_since = now
        if status == "running" and now - self.running_since >= self.cfg.stable_s:
            self.cooldown = self.cfg.cooldown_s
        if status != "paused":
            self.paused_since = None
        elif self.paused_since is None:
            self.paused_since = now
        if not up and (self.was_up or self.start_pending):
            ran_for = now - self.running_since if self.running_since is not None else 0.0
            killed = self.last_kill_at is not None and now - self.last_kill_at <= KILL_ATTRIBUTION_S
            if killed or self.start_pending or ran_for < self.cfg.early_exit_s:
                self.not_before, self.cool_not_before, self.cooldown = self._next_backoff(now, killed)
            self.start_pending = False
        if not up:
            self.running_since = None
        self.was_up = up

    def snapshot(self, now: float) -> dict:
        """Elapsed-time state as durations, since monotonic timestamps mean nothing to readers."""
        since = lambda t: None if t is None else round(now - t, 1)
        return {
            "paused_for_s": since(self.paused_since),
            "running_for_s": since(self.running_since),
            "restart_wait_s": round(max(0.0, self.not_before - now), 1),
            "restart_wait_if_cool_s": round(max(0.0, self.cool_not_before - now), 1),
        }

    def _next_backoff(self, now: float, killed: bool) -> tuple:
        """The (not_before, cool_not_before, cooldown) that follow a kill or failed run at `now`."""
        # Cooling well says nothing about why a run crashed, so only a kill gets the shorter wait.
        cool_wait = self._cool_wait(self.cooldown) if killed else self.cooldown
        return now + self.cooldown, now + cool_wait, min(self.cooldown * 2, self.cfg.max_cooldown_s)

    def backoff_to_save(self, now: float) -> tuple:
        """The current backoff, or the one a kill just requested will cause.

        The wait only starts once the container is seen to exit, and the daemon may stop before that.
        """
        if self.was_up and self.last_kill_at is not None and now - self.last_kill_at <= KILL_ATTRIBUTION_S:
            return self._next_backoff(self.last_kill_at, killed=True)
        return self.not_before, self.cool_not_before, self.cooldown

    def _cool_wait(self, wait_s: float) -> float:
        """The part of a wait that still applies when cooling well. Never below cooldown_s."""
        return min(wait_s, max(self.cfg.cooldown_s, self.cfg.cool_max_cooldown_s))

    def restore_backoff(
        self, remaining_s: float, cooldown_s: float, now: float, cool_remaining_s: Optional[float] = None
    ) -> None:
        """Reinstates a persisted backoff, clamped so a damaged file cannot disable vLLM for long."""
        remaining_s = max(0.0, min(remaining_s, self.cfg.max_cooldown_s))
        if cool_remaining_s is None:  # saved by a version without the shorter wait
            cool_remaining_s = self._cool_wait(remaining_s)
        self.not_before = now + remaining_s
        self.cool_not_before = now + max(0.0, min(cool_remaining_s, remaining_s))
        self.cooldown = max(self.cfg.cooldown_s, min(cooldown_s, self.cfg.max_cooldown_s))

    def _kill(self, reason: str, now: float) -> Decision:
        self.last_kill_at = now
        return Decision(KILL, reason)

    def start_refusal(self, r: Reading, status: str, hold: bool) -> Optional[str]:
        """Why a manual start cannot go ahead, or None. Only the restart wait may be skipped, never a limit."""
        if hold:
            return "hold is on; run `vllm-thermald release` first"
        if status == "paused":
            return "vLLM is paused to cool down and will resume by itself"
        if status == "missing":
            return "the container does not exist"
        if status not in STARTABLE_STATUSES:
            return f"the container status is {status}"
        if r.gpu is None or r.board is None:
            return f"a temperature sensor is unavailable (gpu={r.gpu} board={r.board})"
        if not self.at_or_below(r, self.cfg.start_gpu, self.cfg.start_board):
            return (f"too hot: gpu={r.gpu}C board={r.board}C, "
                    f"must be at or below gpu={self.cfg.start_gpu}C board={self.cfg.start_board}C")
        return None

    def step(
        self, r: Reading, status: str, now: float, hold: bool = False, start_requested: bool = False
    ) -> Optional[Decision]:
        self._observe(status, now)
        self.hw_count = self.hw_count + 1 if r.hw_slowdown else 0
        cfg = self.cfg

        missing = r.gpu is None or r.board is None
        if not missing:
            self.sensor_missing_since = None
        elif self.sensor_missing_since is None:
            self.sensor_missing_since = now
        sensors_lost = missing and now - self.sensor_missing_since >= cfg.sensor_loss_s

        if status == "unknown":
            return None  # Docker cannot act right now either
        if r.gpu is None and r.board is None:
            if sensors_lost and status in ("running", "paused", "restarting"):
                return self._kill(f"no temperature sensors for {cfg.sensor_loss_s:.0f}s", now)
            return None

        temps = f"gpu={r.gpu}C board={r.board}C"
        critical = self._at_or_above(r, cfg.kill_gpu, cfg.kill_board)

        if status == "restarting":
            return self._kill(f"critical {temps}", now) if critical else None

        if status == "running":
            if critical:
                return self._kill(f"critical {temps}", now)
            if self._at_or_above(r, cfg.pause_gpu, cfg.pause_board):
                return Decision(PAUSE, f"hot {temps}")
            if self.hw_count >= cfg.hw_slowdown_samples:
                return Decision(PAUSE, f"hardware thermal slowdown {temps}")
            if sensors_lost:
                return Decision(PAUSE, f"sensor unavailable for {cfg.sensor_loss_s:.0f}s {temps}")
            return None

        if status == "paused":
            paused_for = now - self.paused_since
            if paused_for >= cfg.pause_grace_s and critical:
                return self._kill(f"critical while paused {temps}", now)
            cool = self.at_or_below(r, cfg.resume_gpu, cfg.resume_board) and not r.hw_slowdown
            if paused_for >= cfg.max_pause_s and not cool:
                return self._kill(f"not cooling after {paused_for:.0f}s paused {temps}", now)
            if cool and paused_for >= cfg.min_pause_s and not hold:
                return Decision(UNPAUSE, f"cooled {temps}")
            return None

        if status in STARTABLE_STATUSES and not hold:
            cooled_well = now >= self.cool_not_before and self.at_or_below(
                r, cfg.start_gpu - cfg.cool_margin, cfg.start_board - cfg.cool_margin
            )
            waited = start_requested or cooled_well or now >= self.not_before
            if waited and self.at_or_below(r, cfg.start_gpu, cfg.start_board):
                reason = f"cool {temps}"
                if start_requested:
                    reason = f"requested by user, {reason}"
                elif now < self.not_before:
                    reason = f"cooled well, {(self.not_before - now) / 60:.0f} min early {temps}"
                self.start_pending = True
                # Only this wait is skipped: self.cooldown is kept, so another kill still waits longer.
                self.not_before = min(self.not_before, now)
                self.cool_not_before = min(self.cool_not_before, now)
                return Decision(START, reason)
        return None


def _valid_temp(value: int) -> Optional[int]:
    return value if -20 <= value <= 150 else None


def parse_nvidia(out: str) -> dict:
    lines = out.splitlines()
    parts = [p.strip() for p in lines[0].split(",")] if lines else []
    if len(parts) < 5:
        return {}
    return {
        "gpu": _valid_temp(int(parts[0])) if parts[0].lstrip("-").isdigit() else None,
        "hw_slowdown": parts[1] == "Active",
        "sw_slowdown": parts[2] == "Active",
        "power": parts[3],
        "util": parts[4],
    }


def read_board_temp() -> Optional[int]:
    temps = []
    for path in glob.glob("/sys/class/thermal/thermal_zone*/temp"):
        try:
            temp = _valid_temp(int(Path(path).read_text()) // 1000)
        except (OSError, ValueError):
            continue
        if temp is not None:
            temps.append(temp)
    return max(temps) if temps else None


def read_sensors() -> Reading:
    query = (
        "temperature.gpu,clocks_event_reasons.hw_thermal_slowdown,"
        "clocks_event_reasons.sw_thermal_slowdown,power.draw,utilization.gpu"
    )
    fields: dict = {"board": read_board_temp()}
    try:
        out = subprocess.run(
            ["nvidia-smi", f"--query-gpu={query}", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=5, check=True,
        ).stdout
        fields.update(parse_nvidia(out))
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        log.debug("nvidia-smi failed: %s", exc)
    return Reading(**fields)


class Docker:
    def __init__(self, container: str) -> None:
        self.container = container

    def status(self) -> str:
        """Container status, `missing` if absent, or `unknown` if Docker cannot answer."""
        try:
            p = subprocess.run(
                ["docker", "inspect", "-f", "{{.State.Status}}", self.container],
                capture_output=True, text=True, timeout=5,
            )
        except (OSError, subprocess.SubprocessError):
            return "unknown"
        if p.returncode == 0:
            return p.stdout.strip() or "unknown"
        return "missing" if "no such" in p.stderr.lower() else "unknown"

    def act(self, action: str) -> tuple:
        """Returns (succeeded, error text)."""
        try:
            p = subprocess.run(
                ["docker", action, self.container],
                capture_output=True, text=True, timeout=ACTION_TIMEOUT_S[action],
            )
        except (OSError, subprocess.SubprocessError) as exc:
            return False, str(exc)
        return p.returncode == 0, p.stderr.strip()


def _append_synced(path: Path, line: str, max_bytes: int) -> None:
    """Synced so the readings just before a sudden power loss survive it."""
    if path.exists() and path.stat().st_size > max_bytes:
        path.replace(path.with_name(path.name + ".1"))
    with open(path, "a") as f:
        f.write(line)
        f.flush()
        os.fsync(f.fileno())


def _stamp(t: float) -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(t))


class EventLog:
    """Synced JSONL of daemon actions. A write failure must never affect protection."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.last_key: Optional[tuple] = None
        self.last_time = 0.0

    def write(self, event: str, r: Optional[Reading] = None, **fields) -> None:
        now = time.time()
        key = (event, fields.get("ok"), fields.get("reason"))
        if key == self.last_key and now - self.last_time < EVENT_REPEAT_S:
            return  # a retrying action must not push older events out of the log
        self.last_key, self.last_time = key, now
        record = {"ts": _stamp(now), "event": event, **fields}
        if r is not None:
            record.update(gpu_c=r.gpu, board_c=r.board, power=r.power, util=r.util)
        try:
            _append_synced(self.path, json.dumps(record) + "\n", EVENT_LOG_MAX_BYTES)
        except OSError as exc:
            log.error("cannot write event: %s", exc)


def _write_json(path: Path, data: dict) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data))
    tmp.replace(path)


def load_config(path: Path = CONFIG_PATH) -> Config:
    """Raises ValueError on any invalid config."""
    try:
        if not path.exists():
            return Config()
        data = json.loads(path.read_text())
        if not isinstance(data, dict):
            raise ValueError("config must be a JSON object")
        return Config(**data)
    except (OSError, TypeError, ValueError) as exc:
        raise ValueError(f"{path}: {exc}") from exc


def load_config_or_defaults(path: Path = CONFIG_PATH) -> tuple:
    """A bad config must not leave vLLM unprotected. Returns (config, error or None)."""
    try:
        return load_config(path), None
    except ValueError as exc:
        error = str(exc)
    try:  # default limits, but still the configured container
        return Config(container=json.loads(path.read_text())["container"]), error
    except (OSError, ValueError, KeyError, TypeError):
        return Config(), error


def save_backoff(state_dir: Path, ctl: Controller, mono_now: float, wall_now: float) -> None:
    not_before, cool_not_before, cooldown = ctl.backoff_to_save(mono_now)
    _write_json(state_dir / "backoff.json", {
        "restart_at": wall_now + max(0.0, not_before - mono_now),
        "cool_restart_at": wall_now + max(0.0, cool_not_before - mono_now),
        "cooldown": cooldown,
    })


def restore_backoff(state_dir: Path, ctl: Controller, mono_now: float, wall_now: float) -> None:
    """Keeps a pending backoff across daemon restarts and reboots."""
    try:
        data = json.loads((state_dir / "backoff.json").read_text())
        cool_restart_at = data.get("cool_restart_at")
        ctl.restore_backoff(
            float(data["restart_at"]) - wall_now, float(data["cooldown"]), mono_now,
            None if cool_restart_at is None else float(cool_restart_at) - wall_now,
        )
    except FileNotFoundError:
        pass
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
        log.warning("ignoring damaged backoff state: %s", exc)


def write_start_request(state_dir: Path, wall_now: float) -> str:
    """Asks the running daemon to start vLLM. Returns an id to match against `start_result`."""
    request_id = uuid.uuid4().hex
    _write_json(state_dir / START_REQUEST, {"id": request_id, "requested_at": wall_now})
    return request_id


def withdraw_start_request(state_dir: Path, request_id: str) -> bool:
    """Removes our own unanswered request, but never one that a later command wrote. Returns whether it did."""
    path = state_dir / START_REQUEST
    try:
        if json.loads(path.read_bytes())["id"] != request_id:
            return False
        path.unlink()
        return True
    except (OSError, ValueError, KeyError, TypeError):
        return False


def take_start_request(state_dir: Path, wall_now: float) -> Optional[str]:
    """Removes a pending request and returns its id, or None if there is none worth acting on."""
    path = state_dir / START_REQUEST
    try:
        raw = path.read_bytes()
        path.unlink()  # before acting, so one request can never start vLLM twice
        data = json.loads(raw)
        age = wall_now - float(data["requested_at"])
        request_id = str(data["id"])
    except FileNotFoundError:
        return None
    except (OSError, ValueError, KeyError, TypeError) as exc:
        log.warning("ignoring unusable start request: %s", exc)
        return None
    if abs(age) > START_REQUEST_TTL_S:
        log.warning("ignoring start request from %.0fs ago", age)
        return None
    return request_id


def acquire_lock(state_dir: Path):
    """Two daemons would fight over the container. Returns the open lock file, or None if held."""
    lock = open(state_dir / "daemon.lock", "w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        lock.close()
        return None
    return lock


def sd_notify(message: str) -> None:
    """Tells systemd the daemon is alive, so a hung loop gets restarted. No-op outside systemd."""
    address = os.environ.get("NOTIFY_SOCKET")
    if not address:
        return
    if address.startswith("@"):
        address = "\0" + address[1:]
    try:
        with socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM) as sock:
            sock.sendto(message.encode(), address)
    except OSError as exc:
        log.debug("sd_notify failed: %s", exc)


def prepare_state_dir(state_dir: Path) -> None:
    state_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
    state_dir.chmod(0o700)


class Daemon:
    def __init__(self, cfg: Config, state_dir: Path) -> None:
        self.cfg = cfg
        self.state_dir = state_dir
        self.docker = Docker(cfg.container)
        self.ctl = Controller(cfg)
        self.events = EventLog(state_dir / "events.jsonl")
        self.hold_file = state_dir / "hold"
        self.counts = {PAUSE: 0, UNPAUSE: 0, KILL: 0, START: 0}
        self.started = time.time()
        self.last_status: Optional[str] = None
        self.last_sensors: Optional[tuple] = None
        self.last_backoff: Optional[tuple] = None
        self.last_csv = 0.0
        self.start_result: Optional[dict] = None

    def _note_changes(self, r: Reading, status: str) -> None:
        if status != self.last_status:
            log.info("container status: %s -> %s", self.last_status, status)
            if status == "missing":
                log.error("container %s does not exist", self.cfg.container)
            self.events.write("container_status", r, previous=self.last_status, status=status)
            self.last_status = status
        sensors = (r.gpu is not None, r.board is not None)
        if sensors != self.last_sensors:
            if not all(sensors):
                log.error("temperature sensor unavailable: gpu=%s board=%s", r.gpu, r.board)
            if self.last_sensors is not None or not all(sensors):
                self.events.write("sensors", r, gpu_ok=sensors[0], board_ok=sensors[1])
            self.last_sensors = sensors

    def _persist(self, r: Reading, status: str, hold: bool, now: float) -> None:
        wall = time.time()
        hot = (r.gpu or 0) >= HOT_LOG_GPU_C or (r.board or 0) >= HOT_LOG_BOARD_C
        try:
            if hot or wall - self.last_csv >= 5:
                self.last_csv = wall
                _append_synced(
                    self.state_dir / "thermal.csv",
                    f"{_stamp(wall)},{r.gpu},{r.board},{r.power},{r.util},{r.hw_slowdown},{r.sw_slowdown},{status}\n",
                    CSV_MAX_BYTES,
                )
            _write_json(self.state_dir / "status.json", {
                "updated": wall,
                "daemon_started": self.started,
                "container": self.cfg.container,
                "container_status": status,
                "gpu_c": r.gpu,
                "board_c": r.board,
                "power": r.power,
                "util": r.util,
                "hw_slowdown": r.hw_slowdown,
                "sw_slowdown": r.sw_slowdown,
                "hold": hold,
                "counts": self.counts,
                "start_result": self.start_result,
                "controller": self.ctl.snapshot(now),
                "config": dataclasses.asdict(self.cfg),
            })
            backoff = self.ctl.backoff_to_save(now)
            if backoff != self.last_backoff:
                save_backoff(self.state_dir, self.ctl, now, wall)
                self.last_backoff = backoff
        except OSError as exc:
            log.error("cannot write state: %s", exc)

    def tick(self) -> None:
        now = time.monotonic()
        r = read_sensors()
        status = self.docker.status()
        hold = self.hold_file.exists()
        self._note_changes(r, status)
        request_id = take_start_request(self.state_dir, time.time())
        decision = self.ctl.step(r, status, now, hold, start_requested=request_id is not None)
        ok, error = False, ""
        if decision:
            ok, error = self.docker.act(decision.action)
            if ok:
                self.counts[decision.action] += 1
            log.log(logging.WARNING if ok else logging.ERROR, "%s %s: %s (%s %s) %s", decision.action.upper(),
                    "ok" if ok else "FAILED", decision.reason, r.power, r.util, error)
            self.events.write(decision.action, r, reason=decision.reason, ok=ok)
        if request_id is not None:
            self._answer_start_request(request_id, r, status, hold, decision, ok, error)
        self._persist(r, status, hold, now)

    def _answer_start_request(
        self, request_id: str, r: Reading, status: str, hold: bool,
        decision: Optional[Decision], ok: bool, error: str,
    ) -> None:
        if decision and decision.action == START:
            message = "vLLM is starting; the model still has to load" if ok else f"docker start failed: {error}"
        elif decision and decision.action == KILL:
            ok, message = False, f"vLLM had to be killed: {decision.reason}"
        elif status == "running":
            ok, message = True, "vLLM is already running"
        else:
            ok, message = False, self.ctl.start_refusal(r, status, hold) or "not possible right now"
        if not ok:
            log.warning("manual start refused: %s", message)
            self.events.write("start_refused", r, reason=message)
        self.start_result = {"id": request_id, "ok": ok, "message": message}

    def shutdown(self) -> None:
        """Nothing else would unfreeze the container, unless it is hot or held: then leave it to the next daemon."""
        r = read_sensors()
        if self.docker.status() == "paused" and not self.hold_file.exists() and self.ctl.at_or_below(
            r, self.cfg.resume_gpu, self.cfg.resume_board
        ):
            self.docker.act(UNPAUSE)
        log.warning("exiting: vLLM has no thermal protection until the daemon runs again")
        self.events.write("daemon_stopped", r)


def run(state_dir: Path = STATE_DIR, config_path: Path = CONFIG_PATH) -> int:
    os.umask(0o077)
    prepare_state_dir(state_dir)
    lock = acquire_lock(state_dir)
    if lock is None:
        log.error("another vllm-thermald is already running")
        return 1
    cfg, error = load_config_or_defaults(config_path)
    daemon = Daemon(cfg, state_dir)
    restore_backoff(state_dir, daemon.ctl, time.monotonic(), time.time())
    stopping = []
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, lambda *_: stopping.append(True))
    log.info("started: %s", dataclasses.asdict(cfg))
    daemon.events.write("daemon_started")
    if error:
        log.error("invalid config, using default limits: %s", error)
        daemon.events.write("config_error", reason=error)
    sd_notify("READY=1")
    while not stopping:
        try:
            daemon.tick()
        except Exception:  # one bad iteration must never end the protection loop
            log.exception("tick failed")
        sd_notify("WATCHDOG=1")
        time.sleep(cfg.poll_s)
    sd_notify("STOPPING=1")
    daemon.shutdown()
    lock.close()
    return 0
