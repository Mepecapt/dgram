"""
Dynagram Vivid — Local, Zero-Context-Rot `.dgram` Knowledge Cartridges
======================================================================
Quickstart:
    from dynagram import Dgram, VividEngine

    engine = VividEngine("fast")
    kb = Dgram.build("./docs", "company.dgram", engine=engine)
    res = kb.ask(engine, "Can I prescribe Velorixin-4 for pediatric migraine?")
    print(res["answer"], res["support_citations"])
"""
from .dgram import Dgram, DGRAM_EXT
from .engine import VividEngine
from .ingest import load_file, load_path, preprocess_batch
from .query import route_query

__version__ = "0.6.0"
__all__ = [
    "__version__",
    "DGRAM_EXT",
    "Dgram",
    "VividEngine",
    "load_file",
    "load_path",
    "preprocess_batch",
    "route_query",
    "build",
    "ask",
]

_DEFAULT_ENGINE: VividEngine | None = None


def _get_engine(arm: str = "fast") -> VividEngine:
    global _DEFAULT_ENGINE
    norm = "vivid_dual" if "dual" in arm else ("vivid_flagship" if "flagship" in arm else "vivid_fast")
    if _DEFAULT_ENGINE is None or _DEFAULT_ENGINE.arm != norm:
        _DEFAULT_ENGINE = VividEngine(arm=norm)
    return _DEFAULT_ENGINE


def build(sources, out_path, *, arm: str = "fast", rules=None, name: str = "") -> Dgram:
    """One-line helper to build a `.dgram` cartridge from files, directories, or text."""
    return Dgram.build(sources, out_path, engine=_get_engine(arm), rules=rules, name=name)


def ask(dgram_path, query: str, *, arm: str = "fast") -> dict:
    """One-line helper to query any `.dgram` cartridge file."""
    with Dgram.open(dgram_path, read_only=True) as kb:
        return kb.ask(_get_engine(arm), query)
