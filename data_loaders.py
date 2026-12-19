"""Dataset loaders for language_validation_datasets.xlsx, IE-CoR v1.2,
CogNet benchmarks, modern national censuses, and historical priors.

Uses Python stdlib (csv, json, zipfile, xml.etree.ElementTree) as the primary
backend so everything runs cleanly without optional pandas/openpyxl installs.
"""

from __future__ import annotations

import csv
import json
import re
import zipfile
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

try:
    import pandas as pd  # noqa: F401
    HAS_PANDAS = True
except ImportError:
    HAS_PANDAS = False

ROOT_DIR = Path(__file__).resolve().parent
DATA_DIR = ROOT_DIR / "data"
DEFAULT_XLSX = ROOT_DIR / "language_validation_datasets.xlsx"
DEFAULT_BENCHMARKS = ROOT_DIR / "dataset_benchmarks.json"
DEFAULT_COGNET_TSV = ROOT_DIR / "similarities_1.0.tsv"

# Deterministic crosswalk aliases mapping report/census names to IE-CoR entries
_LANGUAGE_ALIASES: dict[str, str] = {
    "sanskrit": "105",
    "early vedic": "105",
    "early vedic sanskrit": "105",
    "vedic": "105",
    "vedic: early": "105",
    "latin": "112",
    "classical latin": "112",
    "italian": "39",
    "rome": "39",
    "french": "25",
    "gaul": "25",
    "romanian": "59",
    "dacia": "59",
    "spanish": "68",
    "castilian": "68",
    "portuguese": "56",
    "catalan": "17",
    "welsh": "236",
    "welsh: north": "236",
    "scottish gaelic": "115",
    "scottishgaelic": "115",
    "gaelic": "115",
    "gaelic: scottish": "115",
    "irish": "38",
    "gaelic: irish": "38",
    "english": "22",
    "old english": "298",
    "german": "27",
    "swiss german": "263",
    "swedish": "69",
    "hindi": "35",
    "urdu": "119",
    "punjabi": "266",
    "punjabi_saraiki": "266",
    "bengali": "10",
    "marathi": "50",
    "pali": "162",
    "sinhala": "65",
    "sinhalese": "65",
}


def _col_letters_to_index(cell_ref: str) -> int:
    letters = "".join(ch for ch in cell_ref if ch.isalpha())
    idx = 0
    for ch in letters:
        idx = idx * 26 + (ord(ch.upper()) - ord("A") + 1)
    return idx - 1


def _parse_xlsx_sheets(xlsx_path: Path) -> dict[str, list[dict[int, str]]]:
    """Read all visible sheets from an .xlsx archive using stdlib zipfile + XML."""
    ns = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
    sheets_out: dict[str, list[dict[int, str]]] = {}

    with zipfile.ZipFile(xlsx_path, "r") as zf:
        shared: list[str] = []
        if "xl/sharedStrings.xml" in zf.namelist():
            ss_root = ET.fromstring(zf.read("xl/sharedStrings.xml"))
            for si in ss_root.findall("m:si", ns):
                shared.append("".join(t.text or "" for t in si.findall(".//m:t", ns)))

        wb_root = ET.fromstring(zf.read("xl/workbook.xml"))
        rels_root = ET.fromstring(zf.read("xl/_rels/workbook.xml.rels"))
        rel_map = {r.attrib["Id"]: r.attrib["Target"] for r in rels_root}

        for sheet_el in wb_root.findall(".//m:sheet", ns):
            name = sheet_el.attrib["name"]
            rid = sheet_el.attrib["{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id"]
            target = rel_map[rid].lstrip("/")
            if not target.startswith("xl/"):
                target = "xl/" + target

            ws_root = ET.fromstring(zf.read(target))
            rows: list[dict[int, str]] = []
            for row_el in ws_root.findall(".//m:sheetData/m:row", ns):
                row_map: dict[int, str] = {}
                for cell in row_el.findall("m:c", ns):
                    ref = cell.attrib.get("r", "")
                    if not ref:
                        continue
                    cidx = _col_letters_to_index(ref)
                    ctype = cell.attrib.get("t")
                    v_el = cell.find("m:v", ns)
                    is_el = cell.find("m:is", ns)
                    val = ""
                    if ctype == "s" and v_el is not None and v_el.text is not None:
                        val = shared[int(v_el.text)]
                    elif ctype == "inlineStr" and is_el is not None:
                        val = "".join(t.text or "" for t in is_el.findall(".//m:t", ns))
                    elif v_el is not None and v_el.text is not None:
                        val = v_el.text
                    if val != "":
                        row_map[cidx] = val.strip()
                if row_map:
                    rows.append(row_map)
            sheets_out[name] = rows
    return sheets_out


def load_validation_xlsx(path: str | Path | None = None) -> dict[str, Any]:
    """Load all 3 sheets of ``language_validation_datasets.xlsx`` and compute dashboard counts."""
    xlsx_path = Path(path) if path is not None else DEFAULT_XLSX
    if not xlsx_path.exists():
        raise FileNotFoundError(f"Validation workbook not found: {xlsx_path}")

    sheets = _parse_xlsx_sheets(xlsx_path)

    # Sheet 1: Validation Datasets (header at row index 2 -> row 3 in Excel)
    ds_rows = sheets["Validation Datasets"]
    header_idx = next(i for i, r in enumerate(ds_rows) if r.get(0) == "ID")
    headers = ds_rows[header_idx]
    col_keys = {cidx: headers[cidx] for cidx in sorted(headers)}

    catalog: list[dict[str, str]] = []
    catalog_by_id: dict[str, dict[str, str]] = {}
    for row_map in ds_rows[header_idx + 1 :]:
        ds_id = row_map.get(0, "")
        if not re.match(r"^DS-\d+$", ds_id):
            continue
        rec = {col_keys[cidx]: row_map.get(cidx, "") for cidx in col_keys}
        catalog.append(rec)
        catalog_by_id[ds_id] = rec

    # Sheet 2: Compute dashboard aggregates directly (Excel formulas have no cached values)
    tier_counts = {
        "Tier 1": sum(1 for r in catalog if r["Validation Tier"].startswith("Tier 1")),
        "Tier 2": sum(1 for r in catalog if r["Validation Tier"].startswith("Tier 2")),
        "Tier 3": sum(1 for r in catalog if r["Validation Tier"].startswith("Tier 3")),
    }
    region_counts = dict(Counter(r["Region"] for r in catalog))

    def _cap_count(pred) -> int:
        return sum(1 for r in catalog if pred(r))

    capability_counts = {
        "Minority Decline / Extinction (a > 1)": _cap_count(
            lambda r: "a > 1" in r["Specific Validation Targets (What It Validates)"]
        ),
        "Stable Coexistence (a < 1)": _cap_count(
            lambda r: "a < 1" in r["Specific Validation Targets (What It Validates)"]
        ),
        "Prestige & Policy Shocks (s_i / Δs)": _cap_count(
            lambda r: "s_i" in r["Model Parameters Tested"] or "Δs" in r["Model Parameters Tested"]
        ),
        "Out-of-IE Unrelated Controls (S_AB ≈ 0)": _cap_count(
            lambda r: "Out-of-IE" in r["Specific Validation Targets (What It Validates)"]
        ),
        "Monolingual / Bilingual Audits": _cap_count(
            lambda r: "Bilingual" in r["Specific Validation Targets (What It Validates)"]
            or "L2" in r["Specific Validation Targets (What It Validates)"]
        ),
        "Vital Rates & Mortality Shocks (d_i)": _cap_count(
            lambda r: "d_i" in r["Model Parameters Tested"]
        ),
        "Ancient Scales & Branching (P_i(0), P_split)": _cap_count(
            lambda r: "P_i(0)" in r["Model Parameters Tested"] or "P_split" in r["Model Parameters Tested"]
        ),
        "Lexical Drift & Borrowing (rho, S_AB)": _cap_count(
            lambda r: "rho" in r["Model Parameters Tested"] or "S_AB" in r["Model Parameters Tested"]
        ),
    }

    # Sheet 3: Validation Protocol (Tests 1-6)
    prot_rows = sheets["Validation Protocol"]
    p_header_idx = next(i for i, r in enumerate(prot_rows) if r.get(0) == "Validation Test")
    p_headers = prot_rows[p_header_idx]
    p_keys = {cidx: p_headers[cidx] for cidx in sorted(p_headers)}
    protocol: list[dict[str, str]] = []
    for row_map in prot_rows[p_header_idx + 1 :]:
        if not row_map.get(0):
            continue
        protocol.append({p_keys[cidx]: row_map.get(cidx, "") for cidx in p_keys})

    return {
        "source_path": str(xlsx_path),
        "sheets": list(sheets.keys()),
        "catalog": catalog,
        "catalog_by_id": catalog_by_id,
        "dashboard": {
            "total_datasets": len(catalog),
            "tier_counts": tier_counts,
            "region_counts": region_counts,
            "capability_counts": capability_counts,
        },
        "protocol": protocol,
    }


def load_iecor_data(data_dir: str | Path | None = None) -> dict[str, Any]:
    """Load derived IE-CoR v1.2 CSVs from ``data/``."""
    ddir = Path(data_dir) if data_dir is not None else DATA_DIR

    languages: list[dict[str, Any]] = []
    languages_by_id: dict[str, dict[str, Any]] = {}
    with (ddir / "iecor_languages.csv").open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            rec = dict(row)
            rec["historical"] = row["historical"].lower() == "true"
            rec["age_bp"] = float(row["age_bp"]) if row["age_bp"] else None
            rec["latitude"] = float(row["latitude"]) if row["latitude"] else None
            rec["longitude"] = float(row["longitude"]) if row["longitude"] else None
            languages.append(rec)
            languages_by_id[rec["id"]] = rec

    pairs: list[dict[str, Any]] = []
    pair_lookup: dict[tuple[str, str], dict[str, Any]] = {}
    with (ddir / "iecor_pairwise_similarities.csv").open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            rec = {
                "lang1_id": row["lang1_id"],
                "lang1_name": row["lang1_name"],
                "lang2_id": row["lang2_id"],
                "lang2_name": row["lang2_name"],
                "matches_all": int(row["matches_all"]),
                "shared_meanings_all": int(row["shared_meanings_all"]),
                "similarity_all": float(row["similarity_all"]),
                "matches_noloan": int(row["matches_noloan"]),
                "shared_meanings_noloan": int(row["shared_meanings_noloan"]),
                "similarity_noloan": float(row["similarity_noloan"]),
            }
            pairs.append(rec)
            pair_lookup[(rec["lang1_id"], rec["lang2_id"])] = rec
            pair_lookup[(rec["lang2_id"], rec["lang1_id"])] = rec

    ancestral_rates: dict[str, dict[str, Any]] = {}
    with (ddir / "iecor_ancestral_rates.csv").open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            ancestral_rates[row["branch"]] = {
                "branch": row["branch"],
                "n_pairs": int(row["n_pairs"]),
                "r10": float(row["r10"]),
                "rho_25yr": float(row["rho_25yr"]),
                "loss_10yr_pct": float(row["loss_10yr_pct"]),
                "source_pairs": row["source_pairs"],
                "notes": row["notes"],
            }

    return {
        "languages": languages,
        "languages_by_id": languages_by_id,
        "pairs": pairs,
        "pair_lookup": pair_lookup,
        "ancestral_rates": ancestral_rates,
    }


def match_language_id(query: str, iecor_data: dict[str, Any] | None = None) -> dict[str, Any] | None:
    """Resolve a language name, alias, IE-CoR ID, Glottocode, or ISO-639-3 code."""
    data = iecor_data if iecor_data is not None else load_iecor_data()
    q = str(query).strip()
    ql = q.lower()

    if q in data["languages_by_id"]:
        return data["languages_by_id"][q]
    if ql in _LANGUAGE_ALIASES:
        return data["languages_by_id"].get(_LANGUAGE_ALIASES[ql])

    for rec in data["languages"]:
        if (
            rec["name"].lower() == ql
            or rec["glottocode"].lower() == ql
            or rec["iso639p3"].lower() == ql
        ):
            return rec
    return None


def get_iecor_similarity(
    lang1: str,
    lang2: str,
    non_loan: bool = False,
    iecor_data: dict[str, Any] | None = None,
) -> float:
    """Return pairwise IE-CoR cognate similarity in ``[0, 1]`` for two varieties."""
    data = iecor_data if iecor_data is not None else load_iecor_data()
    r1 = match_language_id(lang1, data)
    r2 = match_language_id(lang2, data)
    if r1 is None:
        raise KeyError(f"Language not found in IE-CoR subset: {lang1!r}")
    if r2 is None:
        raise KeyError(f"Language not found in IE-CoR subset: {lang2!r}")
    if r1["id"] == r2["id"]:
        return 1.0
    pair = data["pair_lookup"][(r1["id"], r2["id"])]
    return float(pair["similarity_noloan"] if non_loan else pair["similarity_all"])


def load_cognet_benchmarks(path: str | Path | None = None) -> dict[str, Any]:
    """Load CogNet whole-lexicon benchmark JSON derived from ``similarities_1.0.tsv``."""
    bpath = Path(path) if path is not None else DEFAULT_BENCHMARKS
    if not bpath.exists():
        raise FileNotFoundError(f"Benchmarks file not found: {bpath}")
    return json.loads(bpath.read_text(encoding="utf-8"))


def load_cognet_pair(iso1: str, iso2: str, path: str | Path | None = None) -> float | None:
    """Look up a single CogNet similarity (scaled to [0, 1]) directly in similarities_1.0.tsv."""
    tpath = Path(path) if path is not None else DEFAULT_COGNET_TSV
    if not tpath.exists():
        return None
    a, b = sorted((iso1.lower(), iso2.lower()))
    with tpath.open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            if row["ISO_1"].lower() == a and row["ISO_2"].lower() == b:
                return float(row["Similarity"]) / 100.0
    return None


def load_census_series(
    case_name: str | None = None,
    data_dir: str | Path | None = None,
) -> dict[str, list[dict[str, Any]]] | list[dict[str, Any]]:
    """Load modern census validation time series from ``data/census_series.csv``."""
    ddir = Path(data_dir) if data_dir is not None else DATA_DIR
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)

    with (ddir / "census_series.csv").open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            ca = float(row["count_a"])
            cb = float(row["count_b"])
            ptot = ca + cb
            rec = {
                "case_name": row["case_name"],
                "dataset_id": row["dataset_id"],
                "lang_a": row["lang_a"],
                "lang_b": row["lang_b"],
                "glottocode_a": row["glottocode_a"],
                "glottocode_b": row["glottocode_b"],
                "s0_iecor": float(row["s0_iecor"]),
                "year": float(row["year"]),
                "count_a": ca,
                "count_b": cb,
                "pair_total": ptot,
                "share_a": ca / ptot if ptot > 0 else 0.0,
                "share_b": cb / ptot if ptot > 0 else 0.0,
                "context_total": float(row["context_total"]),
                "split": row["split"],
                "regime": row["regime"],
                "flag": row["flag"],
                "source_note": row["source_note"],
            }
            grouped[rec["case_name"]].append(rec)

    for cname in grouped:
        grouped[cname].sort(key=lambda r: r["year"])

    if case_name is not None:
        if case_name not in grouped:
            raise KeyError(f"Unknown census case_name={case_name!r}; available={sorted(grouped)}")
        return grouped[case_name]
    return dict(grouped)


def load_swiss_4lang(data_dir: str | Path | None = None) -> list[dict[str, Any]]:
    """Load the pre-2010 4-language Swiss BFS census table (1850-2000)."""
    ddir = Path(data_dir) if data_dir is not None else DATA_DIR
    rows: list[dict[str, Any]] = []
    with (ddir / "swiss_4lang_census.csv").open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            rows.append(
                {
                    "year": float(row["year"]),
                    "total_pop": float(row["total_pop"]),
                    "german_pct": float(row["german_pct"]),
                    "french_pct": float(row["french_pct"]),
                    "italian_pct": float(row["italian_pct"]),
                    "romansh_pct": float(row["romansh_pct"]),
                    "german_count": float(row["german_count"]),
                    "french_count": float(row["french_count"]),
                    "italian_count": float(row["italian_count"]),
                    "romansh_count": float(row["romansh_count"]),
                    "split": row["split"],
                }
            )
    rows.sort(key=lambda r: r["year"])
    return rows


def load_historical_priors(data_dir: str | Path | None = None) -> dict[str, Any]:
    """Load historical demographic priors JSON (Wrigley & Schofield, HMD, Roman, South Asia)."""
    ddir = Path(data_dir) if data_dir is not None else DATA_DIR
    return json.loads((ddir / "historical_priors.json").read_text(encoding="utf-8"))
