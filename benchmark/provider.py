from __future__ import annotations
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from typing import Iterable

ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class ProtocolConfig:
    """Immutable protocol contract used by standalone neural baselines."""

    protocol_id: str
    train: tuple[str, str]
    validation: tuple[str, str]
    test: tuple[str, str]
    target: str = "Ref(CLOSE,-20)/CLOSE-1"
    label_days: int = 20
    max_backtrack_days: int = 100
    max_future_days: int = 30

    def as_dict(self) -> dict:
        return {
            "protocol_id": self.protocol_id,
            "train": list(self.train),
            "validation": list(self.validation),
            "test": list(self.test),
            "target": self.target,
            "label_days": self.label_days,
            "max_backtrack_days": self.max_backtrack_days,
            "max_future_days": self.max_future_days,
        }

    @property
    def fingerprint(self) -> str:
        encoded = json.dumps(
            self.as_dict(), sort_keys=True, separators=(",", ":")
        ).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()


CONTROLLED_PROTOCOL = ProtocolConfig(
    protocol_id="alphasage-controlled-2010-2024-v1",
    train=("2010-01-01", "2020-12-31"),
    validation=("2021-01-01", "2021-12-31"),
    test=("2022-01-01", "2024-12-31"),
)
SUPPORTED_UNIVERSES = ("csi300", "csi500", "csi800", "csi1000")
_ACTIVE_PROTOCOLS = {
    universe: CONTROLLED_PROTOCOL for universe in SUPPORTED_UNIVERSES
}
_INITIALIZED_QLIB_SIGNATURE: tuple[str, str, str, int | None] | None = None


def get_protocol(universe: str) -> ProtocolConfig:
    """Return the process-local protocol for a supported universe.

    The stored default is always H=20. Long-horizon launchers replace one entry
    in memory before importing a training runner; no source default is edited.
    """

    return _ACTIVE_PROTOCOLS[validate_universe(universe)]


def set_runtime_horizon(universe: str, label_days: int) -> ProtocolConfig:
    """Install a process-local forecasting horizon and return its protocol."""

    universe = validate_universe(universe)
    label_days = int(label_days)
    if label_days <= 0:
        raise ValueError("label_days must be positive")
    base = CONTROLLED_PROTOCOL
    protocol = ProtocolConfig(
        protocol_id=f"alphasage-controlled-2010-2024-h{label_days}-v1",
        train=base.train,
        validation=base.validation,
        test=base.test,
        target=f"Ref(CLOSE,-{label_days})/CLOSE-1",
        label_days=label_days,
        max_backtrack_days=base.max_backtrack_days,
        max_future_days=label_days + 10,
    )
    _ACTIVE_PROTOCOLS[universe] = protocol
    return protocol


def initialize_qlib(
    provider: str | Path,
    universe: str,
    *,
    kernels: int | None = None,
) -> dict:
    """Initialize Qlib explicitly for one controlled run per process.

    ``kernels`` must be supplied to ``qlib.init`` itself. Assigning ``C.kernels``
    before initialization is ineffective because Qlib resets its configuration
    while loading the selected default profile.
    """

    global _INITIALIZED_QLIB_SIGNATURE
    universe = validate_universe(universe)
    provider = Path(provider).expanduser().resolve()
    normalized_kernels = None if kernels is None else int(kernels)
    if normalized_kernels is not None and normalized_kernels < 1:
        raise ValueError("kernels must be at least one")
    signature = (str(provider), universe, "cn", normalized_kernels)
    if _INITIALIZED_QLIB_SIGNATURE is not None:
        if _INITIALIZED_QLIB_SIGNATURE != signature:
            raise RuntimeError(
                "Qlib is process-global and is already initialized for "
                f"{_INITIALIZED_QLIB_SIGNATURE}; refusing to switch to {signature}."
            )
        return {
            "provider_uri": str(provider),
            "region": "cn",
            "qlib_kernels": normalized_kernels,
        }

    from alphagen_qlib.stock_data import StockData
    try:
        from src.alphagen_qlib.stock_data import StockData as SrcStockData
    except ImportError:
        SrcStockData = None

    if StockData._qlib_initialized or (
        SrcStockData is not None and SrcStockData._qlib_initialized
    ):
        raise RuntimeError(
            "StockData initialized Qlib before the controlled neural baseline. "
            "Start a fresh process."
        )

    import qlib

    init_kwargs = {"provider_uri": str(provider), "region": "cn"}
    if normalized_kernels is not None:
        init_kwargs["kernels"] = normalized_kernels
    qlib.init(**init_kwargs)

    if normalized_kernels is not None:
        from qlib.config import C

        active_kernels = int(C.get_kernels("day"))
        if active_kernels != normalized_kernels:
            raise RuntimeError(
                "Qlib ignored the requested data-loader worker count: "
                f"requested={normalized_kernels}, active={active_kernels}"
            )

    StockData._qlib_initialized = True
    if SrcStockData is not None:
        SrcStockData._qlib_initialized = True
    _INITIALIZED_QLIB_SIGNATURE = signature
    return {
        "provider_uri": str(provider),
        "region": "cn",
        "qlib_kernels": normalized_kernels,
    }


def run_metadata(provider: str | Path, universe: str) -> dict:
    """Return immutable data/protocol identity for a neural result artifact."""

    universe = validate_universe(universe)
    provider = Path(provider).expanduser().resolve()
    data_fingerprint = fingerprint_provider(provider, universe)
    protocol = get_protocol(universe)
    identity = {
        "provider_uri": str(provider),
        "universe": universe,
        "qlib_region": "cn",
        "calendar_sha256": data_fingerprint["calendar_sha256"],
        "instruments_sha256": data_fingerprint[f"{universe}_sha256"],
        "protocol_fingerprint": protocol.fingerprint,
    }
    provider_fingerprint = hashlib.sha256(
        json.dumps(identity, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    return {
        "universe": universe,
        "provider_uri": str(provider),
        "qlib_region": "cn",
        "provider_fingerprint": provider_fingerprint,
        "protocol_fingerprint": protocol.fingerprint,
        "protocol_metadata": protocol.as_dict(),
        "data_fingerprint": data_fingerprint,
    }


def validate_universe(universe: str) -> str:
    universe = str(universe).strip().lower()
    if universe not in SUPPORTED_UNIVERSES:
        raise ValueError(f"Unsupported universe {universe!r}; choose csi300, csi500, csi800, or csi1000")
    return universe


def is_provider_root(path: Path, universe: str = "csi300") -> bool:
    universe = validate_universe(universe)
    return (
        (path / "calendars" / "day.txt").is_file()
        and (path / "instruments" / f"{universe}.txt").is_file()
        and (path / "features").is_dir()
    )


def discover_provider(extra_roots: Iterable[Path] = (), universe: str = "csi300") -> list[Path]:
    universe = validate_universe(universe)
    roots = [
        Path.home() / "Desktop" / "AlphaSAGE-main",
        Path.home() / "Desktop" / "AlphaSAGE_RJM",
        ROOT,
        *extra_roots,
    ]
    found: list[Path] = []
    seen = set()
    for root in roots:
        root = root.expanduser()
        if not root.exists():
            continue
        if is_provider_root(root, universe):
            rp = root.resolve()
            if rp not in seen:
                found.append(rp)
                seen.add(rp)
        # Bound recursion to likely Qlib provider names/metadata to avoid scanning the whole home dir.
        for cal in root.glob("**/calendars/day.txt"):
            provider = cal.parent.parent
            if is_provider_root(provider, universe):
                rp = provider.resolve()
                if rp not in seen:
                    found.append(rp)
                    seen.add(rp)
    return found


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def fingerprint_provider(provider: Path, universe: str = "csi300") -> dict:
    universe = validate_universe(universe)
    protocol = get_protocol(universe)
    provider = provider.resolve()
    calendar = provider / "calendars" / "day.txt"
    instruments = provider / "instruments" / f"{universe}.txt"
    dates = [x.strip() for x in calendar.read_text().splitlines() if x.strip()]
    test_end = protocol.test[1]
    # StockData requests future context beyond the requested end date so the
    # configured forward-return target is evaluable for the final sessions.
    test_idx = max((i for i, d in enumerate(dates) if d <= test_end), default=-1)
    future_sessions_after_test = max(0, len(dates) - test_idx - 1) if test_idx >= 0 else 0
    train_start = protocol.train[0]
    train_idx = next((i for i, d in enumerate(dates) if d >= train_start), -1)
    backtrack_sessions_before_train = max(0, train_idx) if train_idx >= 0 else 0
    return {
        "provider_uri": str(provider),
        "universe": universe,
        "calendar_first": dates[0],
        "calendar_last": dates[-1],
        "calendar_sessions": len(dates),
        "backtrack_sessions_before_train": backtrack_sessions_before_train,
        "future_sessions_after_test": future_sessions_after_test,
        "paper_stockdata_coverage_ok": bool(
            backtrack_sessions_before_train >= protocol.max_backtrack_days
            and future_sessions_after_test >= protocol.max_future_days
        ),
        "calendar_sha256": _sha256(calendar),
        f"{universe}_sha256": _sha256(instruments),
        f"{universe}_lines": sum(1 for _ in instruments.open()),
    }


def resolve_provider(explicit: str | None = None, universe: str = "csi300") -> Path:
    universe = validate_universe(universe)
    if explicit:
        p = Path(explicit).expanduser().resolve()
        if not is_provider_root(p, universe):
            raise RuntimeError(
                f"Not a valid {universe.upper()} Qlib provider: {p}\n"
                f"Required: calendars/day.txt, instruments/{universe}.txt, features/"
            )
        return p
    linked = ROOT / "data" / "cn_data_rolling"
    if is_provider_root(linked, universe):
        return linked.resolve()
    candidates = discover_provider(universe=universe)
    if len(candidates) == 1:
        return candidates[0]
    if not candidates:
        raise RuntimeError(
            f"No existing {universe.upper()} Qlib provider found. Pass --provider-uri explicitly."
        )
    msg = f"Multiple {universe.upper()} providers found; pass --provider-uri explicitly:\n" + "\n".join(map(str, candidates))
    raise RuntimeError(msg)


def write_fingerprint(
    provider: Path,
    universe: str = "csi300",
    output_path: Path | None = None,
) -> Path:
    universe = validate_universe(universe)
    if output_path is not None:
        out = Path(output_path)
    elif universe == "csi300":
        out = ROOT / "results" / "data_fingerprint.json"
    else:
        out = ROOT / "results" / f"{universe}_data_fingerprint.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(fingerprint_provider(provider, universe), indent=2))
    return out
