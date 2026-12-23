"""Quickstart demo for Dynagram (.dgram) cartridges.

Run from the repository root:
    python examples/quickstart.py
"""
from pathlib import Path
from dynagram import Dgram, DynagramEngine

ROOT = Path(__file__).resolve().parent
CARTRIDGE = ROOT / "demo.dgram"

engine = DynagramEngine("fast")
kb = Dgram.build(ROOT / "sample_policy.md", CARTRIDGE, engine=engine, name="Demo Policy")

queries = [
    ("Current policy (bi-temporal update)", "The production API request timeout is 15 seconds."),
    ("Outdated policy (superseded)", "The production API request timeout is 30 seconds."),
    ("Contradictory sources (Both)", "Neurovexa reduced 30-day seizure recurrence."),
    ("Table row isolation (No)", "Velorixin-4 is approved for pediatric use."),
    ("Out-of-corpus claim (Unknown)", "Project Orion launches on Mars next Tuesday."),
]

for label, q in queries:
    res = kb.ask(engine, q)
    print(f"[{label}]")
    print(f"  Q: {q}")
    print(f"  Verdict: {res['answer']}  (reason={res.get('reason')}, {res['total_ms']:.0f} ms)")
    for c in res.get("support_citations", [])[:2]:
        print(f"    + {c.get('text', '')[:110]}")
    for c in res.get("oppose_citations", [])[:2]:
        print(f"    - {c.get('text', '')[:110]}")
    print()

kb.close()
CARTRIDGE.unlink(missing_ok=True)
