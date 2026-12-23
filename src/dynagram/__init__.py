"""
Dynagram — Local, Zero-Context-Rot `.dgram` Knowledge Cartridges
================================================================
Quickstart:
    from dynagram import Dgram, DynagramEngine

    engine = DynagramEngine("fast")
    kb = Dgram.build("./docs", "company.dgram", engine=engine)
    res = kb.ask(engine, "Can I prescribe Velorixin-4 for pediatric migraine?")
    print(res["answer"], res["support_citations"])
"""
from .dgram import Dgram, DGRAM_EXT
from .engine import DynagramEngine
from .ingest import load_file, load_path, preprocess_batch
from .query import route_query

__version__ = "0.6.0"
__all__ = [
    "__version__",
    "DGRAM_EXT",
    "Dgram",
    "DynagramEngine",
    "load_file",
    "load_path",
    "preprocess_batch",
    "route_query",
    "build",
    "ask",
]

_DEFAULT_ENGINE: DynagramEngine | None = None


def _get_engine(arm: str = "fast") -> DynagramEngine:
    global _DEFAULT_ENGINE
    norm = "dual" if "dual" in arm else ("flagship" if "flagship" in arm else "fast")
    if _DEFAULT_ENGINE is None or _DEFAULT_ENGINE.arm != norm:
        _DEFAULT_ENGINE = DynagramEngine(arm=norm)
    return _DEFAULT_ENGINE


def build(sources, out_path, *, arm: str = "fast", rules=None, name: str = "") -> Dgram:
    """One-line helper to build a `.dgram` cartridge from files, directories, or text."""
    return Dgram.build(sources, out_path, engine=_get_engine(arm), rules=rules, name=name)


def ask(dgram_path, query: str, *, arm: str = "fast") -> dict:
    """One-line helper to query any `.dgram` cartridge file."""
    with Dgram.open(dgram_path, read_only=True) as kb:
        return kb.ask(_get_engine(arm), query)
