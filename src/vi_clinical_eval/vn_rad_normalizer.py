"""Vietnamese radiology report normalizer (handles all 6 real ViX-Ray Val bugs).

Pipeline:
  1. Unicode NFC + old/new tone unification ("vôi hoá" == "vôi hóa")
  2. Typo, abbreviation & glued-word repair ("hoànhhai" -> "hoành hai", "thưỡng" -> "thương")
  3. Orphan bullet stitching ("- gãy cung trước xương sườn 7.\n- 8.\n- 9 bên phải." -> 1 bullet)
  4. Shared-subject '+' expansion ("quai động mạch chủ vồng + vôi hóa" -> 2 complete clauses)
"""

from __future__ import annotations

import re
import unicodedata
from pathlib import Path
from typing import Any

from .contracts import default_config_dir, load_json

ORPHAN_NUM_RE = re.compile(
    r"^\s*(?:[ivxlc]+|\d+)(?:\s*(?:,|và|đến|-|->)\s*(?:[ivxlc]+|\d+))*"
    r"(?:\s+(?:và\s+)?cung\s+(?:trước|sau|bên)\s+xương\s+sườn\s+(?:[ivxlc]+|\d+)(?:\s*(?:,|và)\s*(?:[ivxlc]+|\d+))*)?"
    r"(?:\s+(?:bên\s+)?(?:phải|trái|hai\s+bên))?\s*\.?\s*$",
    flags=re.IGNORECASE,
)

ORPHAN_LAT_ONLY_RE = re.compile(
    r"^\s*(?:bên\s+)?(?:phải|trái|hai\s+bên)\s*\.?\s*$",
    flags=re.IGNORECASE,
)

ORPHAN_RIB_CONT_RE = re.compile(
    r"^\s*(?:và\s+)?(?:(?:cung\s+(?:trước|sau|bên)\s+)?xương\s+sườn\s+"
    r"(?:[ivxlc]+|\d+)(?:\s*(?:,|và|đến|-)\s*(?:[ivxlc]+|\d+))*)"
    r"(?:\s+(?:bên\s+)?(?:phải|trái|hai\s+bên))?\s*\.?\s*$",
    flags=re.IGNORECASE,
)

_NON_ORPHAN_START_WORDS = ("gãy", "tiêu xương", "bất thường", "không", "nghi")

_DEFAULT_TYPO_MAP: dict[str, Any] | None = None


def load_typo_map(path: str | Path | None = None) -> dict[str, Any]:
    global _DEFAULT_TYPO_MAP
    if path is None:
        if _DEFAULT_TYPO_MAP is None:
            _DEFAULT_TYPO_MAP = load_json(default_config_dir() / "vixray_typo_map.json")
        return _DEFAULT_TYPO_MAP
    return load_json(path)


def normalize_text(text: str, typo_map: dict[str, Any] | None = None) -> str:
    """Apply NFC, tone canonicalization, glued-word/typo repair, and spacing cleanup."""
    if not text:
        return ""
    cfg = typo_map or load_typo_map()
    s = unicodedata.normalize("NFC", text).lower()

    # Tone unification ONLY on open syllables (avoid corrupting "hoành" -> "hòanh", "hoàng" -> "hòang")
    for old_tone, new_tone in cfg.get("tone_normalization", {}).items():
        if old_tone in s:
            s = re.sub(
                re.escape(old_tone) + r"(?![a-zà-ỹ])",
                new_tone,
                s,
            )

    # Exact typo / glued-word / abbreviation replacements
    for src, dst in cfg.get("exact_replacements", {}).items():
        if src in s:
            s = s.replace(src, dst)

    # Regex normalization (glued "hai bên", arrows, operators, spaces)
    for rule in cfg.get("regex_replacements", []):
        s = re.sub(rule["pattern"], rule["replacement"], s, flags=re.IGNORECASE)

    # Collapse spaces around punctuation
    s = re.sub(r"\s+([.,;:])", r"\1", s)
    s = re.sub(r"\s{2,}", " ", s).strip()
    return s


def is_orphan_bullet(line: str) -> bool:
    """Detect broken continuation bullets such as '- VI.', '- 8.', '- 9 bên phải.', '- V phải.', '- xương sườn 6.'"""
    stripped = line.strip()
    if not stripped:
        return False
    low = stripped.lower()
    if ORPHAN_NUM_RE.match(stripped) or ORPHAN_LAT_ONLY_RE.match(stripped):
        return True
    if not low.startswith(_NON_ORPHAN_START_WORDS) and ORPHAN_RIB_CONT_RE.match(stripped):
        return True
    return False


def split_and_stitch_bullets(raw_text: str, typo_map: dict[str, Any] | None = None) -> list[str]:
    """Split a report into bullet items and stitch orphan continuation lines to their parent."""
    if not raw_text:
        return []
    cfg = typo_map or load_typo_map()
    # Normalize CRLF and split by newline bullets
    raw_lines = re.split(r"\r?\n+", raw_text.strip())
    cleaned: list[str] = []
    for ln in raw_lines:
        ln_strip = re.sub(r"^\s*[-•*]\s*", "", ln.strip())
        if not ln_strip:
            continue
        norm_ln = normalize_text(ln_strip, cfg)
        if not norm_ln:
            continue
        if cleaned and is_orphan_bullet(norm_ln):
            # Merge back to parent bullet, preserving laterality at end
            parent = cleaned[-1].rstrip(".")
            cleaned[-1] = f"{parent}, {norm_ln}"
        elif (
            cleaned
            and cleaned[-1].rstrip(".") == "tràn khí"
            and norm_ln.startswith("tràn dịch")
        ):
            # Compound hydropneumothorax split across bullets (e.g., Val #502)
            cleaned[-1] = f"tràn khí, {norm_ln}"
        elif (
            cleaned
            and "tràn khí dưới da" in cleaned[-1]
            and norm_ln.startswith("phần mềm thành ngực")
            and not any(k in norm_ln for k in ("tràn khí", "vôi hóa", "dị vật"))
        ):
            # Continuation of subcutaneous emphysema location (e.g., Val #419)
            parent = cleaned[-1].rstrip(".")
            cleaned[-1] = f"{parent}, {norm_ln}"
        else:
            cleaned.append(norm_ln)
    return cleaned


def expand_shared_subject_plus(line: str) -> list[str]:
    """Expand shared-subject '+' / '/' conjunctions into independent clinical clauses.

    Examples:
      'quai động mạch chủ vồng + vôi hóa.' ->
          ['quai động mạch chủ vồng', 'quai động mạch chủ vôi hóa']
      'tràn dịch + dày dính màng phổi phải.' ->
          ['tràn dịch màng phổi phải', 'dày dính màng phổi phải']
      'dày thành phế quản + dày tổ chức kẽ rải rác hai phổi.' ->
          ['dày thành phế quản rải rác hai phổi', 'dày tổ chức kẽ rải rác hai phổi']
    """
    s = line.strip().rstrip(".")
    # Expand compound hydropneumothorax ("tràn khí, tràn dịch màng phổi phải" / "tràn dịch - tràn khí")
    m_hp = re.match(
        r"^(.*?)(tràn\s+(?:khí|dịch))\s*(?:,|-)\s*(tràn\s+(?:khí|dịch))(\s+màng\s+phổi(?:\s+(?:phải|trái|hai\s+bên))?)?(.*)$",
        s,
        flags=re.IGNORECASE,
    )
    if m_hp and m_hp.group(2).lower() != m_hp.group(3).lower():
        prefix, p1, p2, mp_tail, suffix = m_hp.groups()
        tail = mp_tail or ""
        return [f"{prefix}{p1}{tail}".strip(), f"{p2}{tail}{suffix}".strip()]

    if " + " not in s and " / " not in s:
        return [s] if s else []

    # Handle '+' first
    if " + " in s:
        parts = [p.strip() for p in s.split(" + ") if p.strip()]
        if len(parts) == 2:
            left, right = parts[0], parts[1]
            # Pattern 1: "quai động mạch chủ vồng" + "vôi hóa"
            m_ao = re.search(r"(quai\s+động\s+mạch\s+chủ)", left)
            if m_ao and right in {"vôi hóa", "vồng", "giãn", "phồng"} and m_ao.group(1) not in right:
                return [left, f"{m_ao.group(1)} {right}"]
            # Pattern 2: "tràn dịch" + "dày dính màng phổi phải"
            m_pleura = re.search(r"(màng\s+phổi(?:\s+(?:phải|trái|hai\s+bên))?)$", right)
            if m_pleura and "màng phổi" not in left and "tràn dịch" in left:
                return [f"{left} {m_pleura.group(1)}", right]
            # Pattern 3: "dày thành phế quản" + "dày tổ chức kẽ rải rác hai phổi"
            m_loc = re.search(
                r"((?:rải\s+rác\s+)?(?:hai\s+phổi|phổi\s+hai\s+bên|hai\s+bên|phổi\s+phải|phổi\s+trái))$",
                right,
            )
            if m_loc and not re.search(r"(hai\s+phổi|hai\s+bên|phổi\s+phải|phổi\s+trái)", left):
                return [f"{left} {m_loc.group(1)}", right]
            return parts

    # Handle '/' separating two findings (e.g., "tổn thương phổi kẽ / tim to")
    if " / " in s:
        # Avoid breaking fractions like "1/3" (already no spaces around '/')
        parts = [p.strip() for p in s.split(" / ") if p.strip()]
        return parts

    return [s] if s else []


def normalize_report(raw_text: str, typo_map: dict[str, Any] | None = None) -> str:
    """Return a clean, stitched, single-string normalized report."""
    bullets = split_and_stitch_bullets(raw_text, typo_map)
    expanded: list[str] = []
    for b in bullets:
        for sub in b.split("."):
            sub = sub.strip()
            if not sub:
                continue
            expanded.extend(expand_shared_subject_plus(sub))
    return ". ".join(expanded)
