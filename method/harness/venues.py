"""Read the awesome-AIGC-detection list as a venue and provenance source.

The knowledge base records ``paper`` as free text and has no venue field, so
"is this peer-reviewed" was unanswerable. This module parses the community list
checked into ``knowledge/_external/`` and gives back, per arXiv id, the venue
string that list records.

It is a *cross-check*, not an authority: the list covers 131 papers and the
field is much larger, so "not listed here" means unverified, never unpublished.
That distinction matters because the collector has been caught writing arXiv ids
that belong to a different paper — ``2304.12771`` was filed as DIRE when DIRE is
``2303.09295`` — and an id nobody can check is exactly where that hides.
"""

from __future__ import annotations

import os
import re

ROOT = os.path.abspath(os.path.dirname(os.path.dirname(__file__)))
AWESOME = os.path.join(ROOT, "knowledge", "_external", "awesome-aigc-detection.md")

# Venues treated as peer-reviewed. Deliberately explicit: a regex for "anything
# that is not the word arxiv" would silently promote workshop tracks and
# whatever string a future edit puts in that column.
PEER_REVIEWED = (
    "CVPR", "ICCV", "ECCV", "NeurIPS", "NIPS", "ICML", "ICLR", "AAAI",
    "ACM MM", "IJCAI", "TPAMI", "TIFS", "TMM", "IJCV", "WACV", "BMVC",
    "ACL", "EMNLP", "SIGGRAPH", "TCSVT", "ICASSP", "ICDL", "KDD", "MICCAI",
)

_VENUE_RE = re.compile(
    r"\b(" + "|".join(re.escape(v) for v in PEER_REVIEWED) + r"|Arxiv|arXiv|Preprint)\b",
    re.I,
)


def venue_map(path: str = AWESOME) -> dict[str, str]:
    """arXiv id -> the venue string the list records for it."""
    if not os.path.exists(path):
        return {}
    out: dict[str, str] = {}
    for line in open(path):
        if not line.startswith("|"):
            continue
        ids = re.findall(r"arxiv\.org/(?:abs|pdf|html)/(\d{4}\.\d{4,5})", line)
        if not ids:
            continue
        venue = ""
        for cell in (c.strip() for c in line.strip().strip("|").split("|")):
            # URLs are stripped first: every paper cell contains
            # "arxiv.org/...", and matching the bare word `arXiv` inside that
            # host name picks the title cell as the venue for every row. The
            # symptom was silent — a NeurIPS Spotlight came back as its own
            # title and scored as not peer-reviewed.
            bare = re.sub(r"\(https?://[^)]*\)|https?://\S+", " ", cell)
            if _VENUE_RE.search(bare):
                venue = bare.strip()
                break
        for i in ids:
            out.setdefault(i, venue)
    return out


def is_peer_reviewed(venue: str) -> bool:
    if not venue:
        return False
    return any(re.search(rf"\b{re.escape(v)}\b", venue, re.I) for v in PEER_REVIEWED)


def entry_arxiv_ids(entry) -> set[str]:
    return set(re.findall(r"\b(\d{4}\.\d{4,5})\b", entry.paper or ""))


def provenance(entry, venues: dict[str, str]) -> tuple[str, str]:
    """(tier, detail) describing how far an entry's sourcing can be trusted.

    Three tiers, in descending order of how much a number in the entry can be
    relied on:

      code-audited   read out of a checkout sitting on this disk, so it can be
                     re-checked line by line and needs no citation at all;
      venue-verified the cited arXiv id appears in the community list with a
                     peer-reviewed venue;
      unverified     a bare arXiv id nobody has cross-checked, or none at all.
    """
    paper = entry.paper or ""
    if re.search(r"local (checkout|repo|code)|[A-Za-z0-9]+-(?:main|master)", paper, re.I):
        return "code-audited", "read from a local checkout"
    ids = entry_arxiv_ids(entry)
    for i in ids:
        v = venues.get(i, "")
        if v and is_peer_reviewed(v):
            return "venue-verified", f"{i} — {v}"
    for i in ids:
        if i in venues:
            return "unverified", f"{i} — {venues[i]} (listed, not peer-reviewed)"
    if ids:
        return "unverified", f"{', '.join(sorted(ids))} — not cross-checkable"
    return "unverified", "no paper id"
