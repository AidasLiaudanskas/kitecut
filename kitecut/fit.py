"""Garmin FIT activity recorded with the Surfr watch app -> Jump list.

Surfr stores developer fields on every `record` message: `jump` (height m, airtime s, distance m,
speed m/s), `gps` (takeoff lat, lon, landing lat, lon) and `timestamps` (unix seconds). They are
all zero until the first jump, then hold the LATEST jump and repeat unchanged until the next one.
A new jump is therefore a change of `timestamps` to a new non-zero value. The `session` message
carries the app's own `jumpcount`, which the CLI compares with what was found.
"""

import io
import zipfile
from datetime import datetime, timezone
from pathlib import Path

from .types import Jump

JUMP_FIELDS = ("jump", "gps", "timestamps")  # a file without these was not recorded with Surfr
TAKEOFF_INDEX = 1  # timestamps = (index 0 is takeoff +-1 s, takeoff, landing-ish); matches the log's utc_time


def _messages(data: bytes):
    """Yield (message name, {field name: value}) for every data message. The only fitdecode user."""
    import fitdecode  # lazy: the rest of the CLI works without it

    try:
        with fitdecode.FitReader(io.BytesIO(data)) as reader:
            for frame in reader:
                if isinstance(frame, fitdecode.FitDataMessage):
                    yield frame.name, {f.name: f.value for f in frame.fields}
    except fitdecode.FitError as err:
        raise ValueError(f"not a FIT file ({err})") from err


def _fit_bytes(path: Path) -> bytes:
    data = Path(path).read_bytes()  # read only: never write next to the input
    if not data.startswith(b"PK"):
        return data
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            members = [n for n in z.namelist() if n.lower().endswith(".fit")]
            if len(members) != 1:
                raise ValueError(f"expected one .fit file inside the zip, found {len(members)}")
            return z.read(members[0])
    except zipfile.BadZipFile as err:
        raise ValueError(f"not a FIT file or a zip containing one ({err})") from err


def _utc(epoch: int) -> str:
    return datetime.fromtimestamp(epoch, timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def read_jumps(path: Path) -> tuple[list[Jump], int | None]:
    """Jumps in takeoff order, and the session's own jump count (None when the file has none)."""
    jumps: list[Jump] = []
    count: int | None = None
    last: tuple | None = None
    surfr_seen = False
    for name, f in _messages(_fit_bytes(path)):
        if name == "session" and f.get("jumpcount") is not None:
            count = int(f["jumpcount"])
        if name != "record" or any(f.get(k) is None for k in JUMP_FIELDS):
            continue
        surfr_seen = True
        ts = tuple(f["timestamps"])
        if ts == last or not any(ts):
            continue
        last = ts
        height, airtime = f["jump"][0], f["jump"][1]
        lat, lon = f["gps"][0], f["gps"][1]
        has_pos = (lat, lon) != (0.0, 0.0)
        jumps.append(Jump(_utc(ts[TAKEOFF_INDEX]), float(height), float(airtime),
                          float(lat) if has_pos else None, float(lon) if has_pos else None))
    if not surfr_seen:
        raise ValueError("no Surfr jump data in this FIT file (not recorded with the Surfr app?)")
    return jumps, count


def load_jumps(path: Path) -> list[Jump]:
    return read_jumps(path)[0]
