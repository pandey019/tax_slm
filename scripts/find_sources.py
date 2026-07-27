"""Find real corpus sources on the Hugging Face Hub, and check their LICENCES.

Why this script exists: nobody should pick training data from memory.
Dataset IDs go stale, licences change, and building an Apache-2.0 model on
CC-BY-NC data is a mistake you cannot undo after you publish.

This asks the Hub what actually exists, right now, and prints the licence tag.

Usage:
    pip install huggingface_hub
    python scripts/find_sources.py
    python scripts/find_sources.py --query "indian legal"
"""

from __future__ import annotations

import argparse

from huggingface_hub import HfApi

# Licences that are safe for an Apache-2.0 model.
# NC = non-commercial. SA = share-alike (viral). Both are disqualifying for us.
PERMISSIVE = {
    "apache-2.0", "mit", "bsd", "bsd-3-clause", "cc0-1.0", "odc-by",
    "cc-by-4.0", "cc-by-sa-4.0", "cdla-sharing-1.0", "cdla-permissive-2.0",
    "unlicense", "pddl",
}
BLOCKED = {"cc-by-nc-4.0", "cc-by-nc-sa-4.0", "cc-by-nc-nd-4.0", "other", "unknown"}

# Candidates worth checking. The point is to VERIFY these, not to trust them.
GENERAL = [
    "HuggingFaceFW/fineweb-edu",
    "allenai/c4",
    "allenai/dolma",
    "roneneldan/TinyStories",
    "wikimedia/wikipedia",
]
QUERIES = ["indian legal", "indian law", "income tax india", "indian supreme court"]


def verdict(lic: str | None) -> str:
    if lic is None:
        return "?? NO LICENCE TAG - must check the dataset card by hand"
    lic = lic.lower()
    if lic in PERMISSIVE:
        return "OK  usable for an Apache-2.0 model"
    if lic in BLOCKED or "nc" in lic.split("-"):
        return "NO  non-commercial or unclear - DO NOT USE"
    return "??  unrecognised - read the dataset card"


def show(api: HfApi, repo_id: str) -> None:
    try:
        info = api.dataset_info(repo_id)
    except Exception as e:
        print(f"  {repo_id:<45} MISSING ({type(e).__name__})")
        return

    lic = None
    for t in info.tags or []:
        if t.startswith("license:"):
            lic = t.split(":", 1)[1]
            break

    dls = getattr(info, "downloads", 0) or 0
    print(f"  {repo_id:<45} {str(lic):<18} {dls:>9,} dl   {verdict(lic)}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--query", action="append", default=None)
    ap.add_argument("--limit", type=int, default=12)
    args = ap.parse_args()

    api = HfApi()

    print("\n=== GENERAL ENGLISH (teaches the model to speak) ===")
    print(f"  {'dataset':<45} {'licence':<18} {'downloads':>9}")
    print("  " + "-" * 92)
    for d in GENERAL:
        show(api, d)

    print("\n=== INDIAN LEGAL (teaches the model your domain) ===")
    for q in (args.query or QUERIES):
        print(f"\n  search: {q!r}")
        print("  " + "-" * 92)
        try:
            hits = list(api.list_datasets(search=q, limit=args.limit, sort="downloads"))
        except Exception as e:
            print(f"    search failed: {e}")
            continue
        if not hits:
            print("    (nothing found)")
        for h in hits:
            show(api, h.id)

    print("\n" + "=" * 96)
    print("RULES")
    print("  - anything marked NO is out. Non-commercial data cannot make an Apache-2.0 model.")
    print("  - anything marked ?? needs you to OPEN THE DATASET CARD and read it. No shortcuts.")
    print("  - the underlying TEXT of Acts/judgments is free under s.52(1)(q) of the")
    print("    Copyright Act - but a curated DATASET built on top of it can still be NC.")
    print("    The licence covers the compilation, not the law itself.")
    print("  - record every source you use in MODEL_CARD.md. Provenance is not optional.")


if __name__ == "__main__":
    main()
