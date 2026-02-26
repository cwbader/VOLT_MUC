#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Robust PDF parser for Munich Stadtrat candidate lists (08.03.2026).

Fixes vs previous version:
- Party blocks detected by "Wahlvorschlag Nr." markers (not fragile Kennwort-line).
- Kennwort may span multiple lines; we capture until "folgende Bewerberinnen..."
- Candidate rows may wrap across lines; we parse statefully until a birth year (YYYY) appears.

Install:
  pip install pdfplumber pandas numpy openpyxl matplotlib

Run:
  python analyze_kandidaten_alter.py KommW2026_Bek_zugelassene_WV_StR-Wahl.pdf --out out --plots --strict-80
"""

from __future__ import annotations

import argparse
import re
from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple, Dict, Optional

import numpy as np
import pandas as pd

# ---------- Regexes ----------
# Split parties by the marker "Wahlvorschlag Nr. X"
PARTY_SPLIT_RE = re.compile(
    r"Für die Wahl des Stadtrats wurden beim Wahlvorschlag Nr\.\s*(\d+)",
    re.IGNORECASE
)

# Capture Kennwort text robustly until the standard line introducing the table
# This handles multi-line party names/kennworts.
KENNWORT_RE = re.compile(
    r"Kennwort\s*(.*?)\s*folgende Bewerberinnen und Bewerber zugelassen:",
    re.IGNORECASE | re.DOTALL
)

# Candidate start: line begins with list position number (Lfd.-Nr.)
POS_START_RE = re.compile(r"^\s*(\d{1,3})\s+(.*)$")

# Birth year: a 4-digit year token (usually at end of a line)
YEAR_TOKEN_RE = re.compile(r"\b(19\d{2}|20\d{2})\b")

# Fix hyphenation across line breaks, e.g. "Dipl.\n-Ingenieur" or "BA\n-Mitglied"
HYPHEN_LINEBREAK_RE = re.compile(r"(\w)\s*-\s*\n\s*(\w)")

def normalize_text(txt: str) -> str:
    txt = txt.replace("\r\n", "\n").replace("\r", "\n")
    txt = HYPHEN_LINEBREAK_RE.sub(r"\1\2", txt)
    # keep line structure but normalize spaces
    txt = re.sub(r"[ \t]+", " ", txt)
    return txt

@dataclass
class Candidate:
    party_no: int
    party: str
    pos: int
    raw: str
    birth_year: int

def extract_text_pdfplumber(pdf_path: Path) -> str:
    try:
        import pdfplumber  # type: ignore
    except ImportError as e:
        raise SystemExit("Missing pdfplumber. Install via: pip install pdfplumber") from e

    parts: List[str] = []
    with pdfplumber.open(str(pdf_path)) as pdf:
        for page in pdf.pages:
            parts.append(page.extract_text() or "")
    return "\n".join(parts)

def split_party_blocks(full_text: str) -> List[Tuple[int, str]]:
    """
    Returns list of (party_no, block_text_without_the_leading_marker).
    """
    matches = list(PARTY_SPLIT_RE.finditer(full_text))
    if not matches:
        return []

    blocks: List[Tuple[int, str]] = []
    for i, m in enumerate(matches):
        party_no = int(m.group(1))
        start = m.end()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(full_text)
        blocks.append((party_no, full_text[start:end]))
    return blocks

def extract_party_name(block_text: str) -> str:
    """
    Extracts the Kennwort text (party label) even if it spans multiple lines.
    Fallback: "UNKNOWN".
    """
    m = KENNWORT_RE.search(block_text)
    if not m:
        return "UNKNOWN"
    # Clean up whitespace/newlines
    name = re.sub(r"\s+", " ", m.group(1)).strip()
    return name

def parse_candidates_stateful(party_no: int, party_name: str, block_text: str) -> List[Candidate]:
    """
    Stateful parse:
    - detect start of a candidate at a line beginning with pos number
    - accumulate text lines until a year appears
    """
    lines = block_text.splitlines()

    cands: List[Candidate] = []
    cur_pos: Optional[int] = None
    cur_buf: List[str] = []

    def flush_if_complete():
        nonlocal cur_pos, cur_buf
        if cur_pos is None:
            return

        joined = " ".join([x.strip() for x in cur_buf if x.strip()])
        # Find last year token in the buffered text
        years = YEAR_TOKEN_RE.findall(joined)
        if not years:
            return  # not complete yet

        birth_year = int(years[-1])

        # Remove the year token from the end-ish for readability (optional)
        # But keep "raw" as the full text for traceability.
        raw = joined.strip()

        cands.append(Candidate(
            party_no=party_no,
            party=party_name,
            pos=cur_pos,
            raw=raw,
            birth_year=birth_year
        ))
        cur_pos = None
        cur_buf = []

    for line in lines:
        line = line.strip()
        if not line:
            continue

        m = POS_START_RE.match(line)
        if m:
            # Start of a new candidate. Flush previous if complete.
            flush_if_complete()

            cur_pos = int(m.group(1))
            cur_buf = [m.group(2)]
            # Maybe the year is already on the same line/buffer
            flush_if_complete()
        else:
            # Continuation line
            if cur_pos is not None:
                cur_buf.append(line)
                flush_if_complete()

    # final flush attempt
    flush_if_complete()

    # Deduplicate by (party_no, pos)
    seen = set()
    uniq: List[Candidate] = []
    for c in sorted(cands, key=lambda x: x.pos):
        key = (c.party_no, c.pos)
        if key in seen:
            continue
        seen.add(key)
        uniq.append(c)
    return uniq

def build_dataframe(cands: List[Candidate], election_year: int) -> pd.DataFrame:
    df = pd.DataFrame([{
        "party_no": c.party_no,
        "party": c.party,
        "pos": c.pos,
        "birth_year": c.birth_year,
        "raw": c.raw
    } for c in cands])

    if df.empty:
        return df

    df["age_approx"] = election_year - df["birth_year"]
    df["age_min"] = df["age_approx"] - 1
    df["age_max"] = df["age_approx"]
    df = df.sort_values(["party_no", "pos"]).reset_index(drop=True)
    return df

def party_summary(df: pd.DataFrame, top_n: int) -> pd.DataFrame:
    def agg(sub: pd.DataFrame) -> pd.Series:
        a = sub["age_approx"].to_numpy()
        return pd.Series({
            "n": len(sub),
            "mean": float(np.mean(a)) if len(a) else np.nan,
            "median": float(np.median(a)) if len(a) else np.nan,
            "std": float(np.std(a, ddof=1)) if len(a) > 1 else np.nan,
            "min": int(np.min(a)) if len(a) else np.nan,
            "max": int(np.max(a)) if len(a) else np.nan,
        })

    rows = []
    for (pno, pname), g in df.groupby(["party_no", "party"], sort=True):
        all_s = agg(g)
        top_s = agg(g[g["pos"] <= top_n])

        rows.append({
            "party_no": pno,
            "party": pname,
            "all_n": int(all_s["n"]),
            "all_mean": all_s["mean"],
            "all_median": all_s["median"],
            "all_std": all_s["std"],
            "all_min": all_s["min"],
            "all_max": all_s["max"],
            f"top{top_n}_n": int(top_s["n"]),
            f"top{top_n}_mean": top_s["mean"],
            f"top{top_n}_median": top_s["median"],
            f"top{top_n}_std": top_s["std"],
            f"top{top_n}_min": top_s["min"],
            f"top{top_n}_max": top_s["max"],
        })

    return pd.DataFrame(rows).sort_values("party_no").reset_index(drop=True)

def extremes(df: pd.DataFrame, top_n: int) -> Tuple[pd.DataFrame, pd.DataFrame]:
    def per_party(sub: pd.DataFrame) -> pd.Series:
        y = sub.loc[sub["age_approx"].idxmin()]
        o = sub.loc[sub["age_approx"].idxmax()]
        return pd.Series({
            "youngest_pos": int(y["pos"]),
            "youngest_age": int(y["age_approx"]),
            "youngest_raw": y["raw"],
            "oldest_pos": int(o["pos"]),
            "oldest_age": int(o["age_approx"]),
            "oldest_raw": o["raw"],
        })

    all_ext = df.groupby(["party_no", "party"], sort=True).apply(per_party).reset_index()
    top_ext = df[df["pos"] <= top_n].groupby(["party_no", "party"], sort=True).apply(per_party).reset_index()
    return all_ext, top_ext

def correlation_pos_age(df: pd.DataFrame) -> pd.DataFrame:
    def corr(sub: pd.DataFrame) -> float:
        if len(sub) < 3:
            return np.nan
        return float(np.corrcoef(sub["pos"], sub["age_approx"])[0, 1])

    rows = []
    for (pno, pname), g in df.groupby(["party_no", "party"], sort=True):
        rows.append({
            "party_no": pno,
            "party": pname,
            "n": len(g),
            "pearson_corr_pos_age": corr(g),
        })
    rows.append({"party_no": 0, "party": "OVERALL", "n": len(df), "pearson_corr_pos_age": corr(df)})
    return pd.DataFrame(rows).sort_values("party_no").reset_index(drop=True)

def make_plots(df: pd.DataFrame, out_dir: Path, top_n: int) -> None:
    import matplotlib.pyplot as plt

    out_dir.mkdir(parents=True, exist_ok=True)

    plt.figure()
    plt.hist(df["age_approx"].dropna(), bins=range(int(df["age_approx"].min()), int(df["age_approx"].max()) + 2))
    plt.xlabel("Alter (approx, Jahre)")
    plt.ylabel("Anzahl")
    plt.title("Altersverteilung (alle Parteien)")
    plt.tight_layout()
    plt.savefig(out_dir / "hist_all_ages.png", dpi=200)
    plt.close()

    # boxplot by party (can get wide)
    parties = df.sort_values("party_no")["party"].unique().tolist()
    data = [df[df["party"] == p]["age_approx"].dropna().to_numpy() for p in parties]
    plt.figure(figsize=(max(10, len(parties) * 0.6), 6))
    plt.boxplot(data, labels=parties, showfliers=False)
    plt.xticks(rotation=60, ha="right")
    plt.ylabel("Alter (approx, Jahre)")
    plt.title("Alter nach Partei (Boxplot)")
    plt.tight_layout()
    plt.savefig(out_dir / "boxplot_age_by_party.png", dpi=200)
    plt.close()

    # top vs rest mean
    rows = []
    for (pno, pname), g in df.groupby(["party_no", "party"], sort=True):
        top_mean = float(g[g["pos"] <= top_n]["age_approx"].mean())
        rest_mean = float(g[g["pos"] > top_n]["age_approx"].mean())
        rows.append((pno, pname, top_mean, rest_mean))
    rows.sort(key=lambda x: x[0])

    labels = [r[1] for r in rows]
    top_means = [r[2] for r in rows]
    rest_means = [r[3] for r in rows]
    x = np.arange(len(labels))
    width = 0.4

    plt.figure(figsize=(max(10, len(labels) * 0.6), 6))
    plt.bar(x - width/2, top_means, width, label=f"Top {top_n}")
    plt.bar(x + width/2, rest_means, width, label=f"Rest (>{top_n})")
    plt.xticks(x, labels, rotation=60, ha="right")
    plt.ylabel("Ø Alter (approx)")
    plt.title(f"Ø Alter: Top {top_n} vs Rest")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_dir / "bar_top_vs_rest_mean_age.png", dpi=200)
    plt.close()

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("pdf", type=Path)
    ap.add_argument("--out", type=Path, default=Path("results"))
    ap.add_argument("--topn", type=int, default=6)
    ap.add_argument("--election-year", type=int, default=2026)
    ap.add_argument("--plots", action="store_true")
    ap.add_argument("--strict-80", action="store_true")
    args = ap.parse_args()

    text = normalize_text(extract_text_pdfplumber(args.pdf))
    party_blocks = split_party_blocks(text)

    if not party_blocks:
        raise SystemExit("No party blocks found. PDF structure unexpected.")

    all_candidates = []
    counts: Dict[int, int] = {}
    names: Dict[int, str] = {}

    for party_no, block in party_blocks:
        party_name = extract_party_name(block)
        names[party_no] = party_name
        cands = parse_candidates_stateful(party_no, party_name, block)
        counts[party_no] = len(cands)
        all_candidates.extend(cands)

    # Debug print: how many parties detected?
    print(f"Detected party blocks: {len(party_blocks)}")
    for pno in sorted(counts):
        print(f"  Party {pno:>2}: {names.get(pno,'?')[:60]} ...  -> candidates parsed: {counts[pno]}")

    if args.strict_80:
        for pno in sorted(counts):
            if counts[pno] != 80:
                print(f"WARNING: Party {pno} parsed {counts[pno]} candidates (expected 80)")

    df = build_dataframe(all_candidates, election_year=args.election_year)
    out_dir = args.out
    out_dir.mkdir(parents=True, exist_ok=True)

    summary = party_summary(df, top_n=args.topn)
    all_ext, top_ext = extremes(df, top_n=args.topn)
    corr = correlation_pos_age(df)

    df.to_csv(out_dir / "candidates_raw.csv", index=False, encoding="utf-8")
    summary.to_csv(out_dir / "summary_by_party.csv", index=False, encoding="utf-8")
    all_ext.to_csv(out_dir / "extremes_all.csv", index=False, encoding="utf-8")
    top_ext.to_csv(out_dir / f"extremes_top{args.topn}.csv", index=False, encoding="utf-8")
    corr.to_csv(out_dir / "correlation_pos_age.csv", index=False, encoding="utf-8")

    xlsx_path = out_dir / "analysis.xlsx"
    with pd.ExcelWriter(xlsx_path, engine="openpyxl") as xw:
        df.to_excel(xw, sheet_name="candidates_raw", index=False)
        summary.to_excel(xw, sheet_name="summary_by_party", index=False)
        all_ext.to_excel(xw, sheet_name="extremes_all", index=False)
        top_ext.to_excel(xw, sheet_name=f"extremes_top{args.topn}", index=False)
        corr.to_excel(xw, sheet_name="correlation_pos_age", index=False)

    if args.plots:
        make_plots(df, out_dir / "plots", top_n=args.topn)

    print("\n=== Summary (Top vs All) ===")
    print(summary.to_string(index=False))
    print(f"\nDone. Results in: {out_dir.resolve()}")
    print(f"Excel: {xlsx_path.resolve()}")

if __name__ == "__main__":
    main()