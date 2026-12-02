"""Fast per-DSO loader and grid-level lookup for Step 2 DH vs. HP building assignments.

Reads `<DSO>_buildings_DH_HP_assignment.{csv,csv.gz,h5,xlsx}` produced by
`Inference/2.Assing_building_to_DHxHP/assign_dh_hp.py` and extracts ONLY the minimal
columns needed for Step 3 (`grid_filename`, `grid_index`, `bus`, `heat_source_assignment`),
indexing them by grid so each grid lookup is O(1).

Because DSO `.xlsx` files can be hundreds of MB (e.g., nVNB = 373 MB), this loader:
1. Prefers fast formats (`.csv`, `.csv.gz`, `.h5`) when present alongside `.xlsx`.
2. Streams `.xlsx` files via `openpyxl(..., read_only=True)` reading only the 4 needed
   columns (or falls back to pure-Python stdlib XML streaming if `openpyxl` is absent).
3. Loads a DSO table ONCE per DSO batch run instead of once per grid.
"""

import os
from pathlib import Path
import re
import xml.etree.ElementTree as ET
import zipfile

import pandas as pd

import pipeline_config as cfg


REQUIRED_COLS = ("grid_filename", "grid_index", "bus", "heat_source_assignment")


def _normalize_grid_index(val):
    """Normalize grid IDs ('02086', '2086', 2086) to canonical unpadded string."""
    s = str(val).strip()
    if not s or s.lower() == "nan":
        return ""
    try:
        return str(int(float(s)))
    except ValueError:
        return s.lstrip("0") or "0"


def _normalize_bus(val):
    """Normalize bus IDs to integer (returns None if invalid)."""
    try:
        return int(float(val))
    except (TypeError, ValueError):
        return None


def find_dh_assignment_file(dh_dir, dso_short):
    """Locate the DH/HP assignment table for `dso_short` in `dh_dir`.

    Prefers faster formats over `.xlsx` if multiple formats exist for the same DSO.
    """
    dh_path = Path(dh_dir)
    if not dh_path.is_dir():
        raise FileNotFoundError(f"DH assignment directory does not exist: '{dh_dir}'")

    base = f"{dso_short}_buildings_DH_HP_assignment"
    candidates = [
        dh_path / f"{base}.csv",
        dh_path / f"{base}.csv.gz",
        dh_path / f"{base}.h5",
        dh_path / f"{base}.xlsx",
    ]
    for cand in candidates:
        if cand.is_file():
            return cand

    raise FileNotFoundError(
        f"No DH/HP assignment table found for DSO '{dso_short}' in '{dh_dir}'. "
        f"Expected one of: {[c.name for c in candidates]}"
    )


def _read_xlsx_minimal_openpyxl(xlsx_path):
    """Stream ONLY the 4 required columns across ALL worksheets of an `.xlsx` file.

    Large DSOs (>1,000,000 buildings, e.g., nVNB and ByWrk) are split by Step 2
    across multiple sheets (`Buildings_Part1`, `Buildings_Part2`, ...) inside a
    single workbook, so every worksheet must be read.
    """
    import openpyxl

    wb = openpyxl.load_workbook(str(xlsx_path), read_only=True, data_only=True)
    try:
        records = []
        valid_sheets = 0

        for sheet_name in wb.sheetnames:
            ws = wb[sheet_name]
            rows_iter = ws.iter_rows(values_only=True)
            header = next(rows_iter, None)
            if header is None:
                continue

            col_idx = {str(name).strip(): idx for idx, name in enumerate(header) if name is not None}
            missing = [c for c in ("bus", "heat_source_assignment") if c not in col_idx]
            if missing:
                continue

            valid_sheets += 1
            i_fname = col_idx.get("grid_filename")
            i_gid = col_idx.get("grid_index")
            i_bus = col_idx["bus"]
            i_status = col_idx["heat_source_assignment"]

            for row in rows_iter:
                if row is None:
                    continue
                fname = row[i_fname] if i_fname is not None and i_fname < len(row) else ""
                gid = row[i_gid] if i_gid is not None and i_gid < len(row) else ""
                bus = row[i_bus] if i_bus < len(row) else None
                status = row[i_status] if i_status < len(row) else ""
                records.append((fname, gid, bus, status))

        if valid_sheets == 0:
            raise ValueError(
                f"No worksheet with required columns ('bus', 'heat_source_assignment') found in '{xlsx_path}'."
            )

        return pd.DataFrame(records, columns=list(REQUIRED_COLS))
    finally:
        wb.close()


def _col_letters_to_index(ref):
    """Convert Excel cell reference like 'AB12' -> 0-based column index."""
    idx = 0
    for ch in ref:
        if ch.isalpha():
            idx = idx * 26 + (ord(ch.upper()) - ord("A") + 1)
        else:
            break
    return idx - 1


def _sheet_sort_key(xml_name):
    """Sort `xl/worksheets/sheet1.xml`, `sheet2.xml`, ..., `sheet10.xml` numerically."""
    m = re.search(r"sheet(\d+)\.xml$", xml_name)
    return (0, int(m.group(1))) if m else (1, xml_name)


def _read_xlsx_minimal_stdlib(xlsx_path):
    """Fallback stdlib streaming `.xlsx` reader across ALL worksheets when `openpyxl` is absent."""
    ns = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
    with zipfile.ZipFile(str(xlsx_path), "r") as zf:
        shared_strings = []
        if "xl/sharedStrings.xml" in zf.namelist():
            with zf.open("xl/sharedStrings.xml") as ss_f:
                for _, elem in ET.iterparse(ss_f, events=("end",)):
                    if elem.tag == f"{ns}si":
                        text = "".join(t.text or "" for t in elem.iter(f"{ns}t"))
                        shared_strings.append(text)
                        elem.clear()

        sheets = sorted(
            (n for n in zf.namelist() if n.startswith("xl/worksheets/sheet") and n.endswith(".xml")),
            key=_sheet_sort_key,
        )
        if not sheets:
            raise ValueError(f"No worksheet XML found in '{xlsx_path}'.")

        records = []
        valid_sheets = 0

        for sheet_name in sheets:
            header_map = {}
            wanted_indices = {}
            is_header = True
            sheet_valid = False

            with zf.open(sheet_name) as sf:
                for _, elem in ET.iterparse(sf, events=("end",)):
                    if elem.tag != f"{ns}row":
                        continue
                    row_vals = {}
                    for cell in elem.findall(f"{ns}c"):
                        ref = cell.attrib.get("r", "")
                        c_idx = _col_letters_to_index(ref) if ref else len(row_vals)
                        if not is_header and c_idx not in wanted_indices:
                            continue
                        c_type = cell.attrib.get("t", "")
                        if c_type == "inlineStr":
                            val = "".join(t.text or "" for t in cell.iter(f"{ns}t"))
                        else:
                            v_elem = cell.find(f"{ns}v")
                            if v_elem is None or v_elem.text is None:
                                val = ""
                            elif c_type == "s":
                                val = shared_strings[int(v_elem.text)]
                            else:
                                val = v_elem.text
                        row_vals[c_idx] = val

                    if is_header:
                        header_map = {str(v).strip(): k for k, v in row_vals.items()}
                        if "bus" not in header_map or "heat_source_assignment" not in header_map:
                            elem.clear()
                            break
                        sheet_valid = True
                        valid_sheets += 1
                        for col in REQUIRED_COLS:
                            if col in header_map:
                                wanted_indices[header_map[col]] = col
                        is_header = False
                    else:
                        rec = {col: "" for col in REQUIRED_COLS}
                        for c_idx, col_name in wanted_indices.items():
                            rec[col_name] = row_vals.get(c_idx, "")
                        records.append(
                            (
                                rec["grid_filename"],
                                rec["grid_index"],
                                rec["bus"],
                                rec["heat_source_assignment"],
                            )
                        )
                    elem.clear()

            if not sheet_valid:
                continue

        if valid_sheets == 0:
            raise ValueError(
                f"No worksheet with required columns ('bus', 'heat_source_assignment') found in '{xlsx_path}'."
            )

    return pd.DataFrame(records, columns=list(REQUIRED_COLS))


def _load_minimal_dh_dataframe(table_path):
    """Read ONLY `(grid_filename, grid_index, bus, heat_source_assignment)` from any supported table."""
    path = Path(table_path)
    name_lower = path.name.lower()

    if name_lower.endswith(".csv") or name_lower.endswith(".csv.gz"):
        df = pd.read_csv(
            path,
            usecols=lambda c: c in set(REQUIRED_COLS),
            dtype={"grid_filename": str, "grid_index": str, "heat_source_assignment": str},
            low_memory=False,
        )
    elif name_lower.endswith(".h5"):
        df = pd.read_hdf(path, key="buildings")
        keep = [c for c in REQUIRED_COLS if c in df.columns]
        df = df[keep].copy()
    elif name_lower.endswith(".xlsx"):
        try:
            import openpyxl  # noqa: F401
            df = _read_xlsx_minimal_openpyxl(path)
        except ImportError:
            df = _read_xlsx_minimal_stdlib(path)
    else:
        raise ValueError(f"Unsupported DH assignment file format: '{path}'")

    for col in REQUIRED_COLS:
        if col not in df.columns:
            df[col] = ""

    return df


class DsoDhLookup:
    """In-memory per-grid lookup of HP / DH / MV building buses for one DSO."""

    def __init__(self, dso_short, source_path, by_filename, by_grid_index):
        self.dso_short = dso_short
        self.source_path = str(source_path)
        self._by_filename = by_filename
        self._by_grid_index = by_grid_index

    @classmethod
    def from_dso_dir(cls, dh_dir, dso_short):
        table_path = find_dh_assignment_file(dh_dir, dso_short)
        return cls.from_file(table_path, dso_short=dso_short)

    @classmethod
    def from_file(cls, table_path, dso_short=""):
        df = _load_minimal_dh_dataframe(table_path)

        by_filename = {}
        by_grid_index = {}

        fnames = df["grid_filename"].astype(str).tolist()
        gids = df["grid_index"].tolist()
        buses = df["bus"].tolist()
        statuses = df["heat_source_assignment"].astype(str).str.strip().tolist()

        for fn, gid, b_raw, status in zip(fnames, gids, buses, statuses):
            b_int = _normalize_bus(b_raw)
            if b_int is None:
                continue

            fn_clean = os.path.basename(fn.strip()) if fn and fn.lower() != "nan" else ""
            gid_norm = _normalize_grid_index(gid)

            if fn_clean:
                entry = by_filename.setdefault(fn_clean, {"hp": set(), "dh": set(), "mv": set()})
                cls._add_bus(entry, b_int, status)

            if gid_norm:
                entry = by_grid_index.setdefault(gid_norm, {"hp": set(), "dh": set(), "mv": set()})
                cls._add_bus(entry, b_int, status)

        return cls(
            dso_short=dso_short,
            source_path=table_path,
            by_filename=by_filename,
            by_grid_index=by_grid_index,
        )

    @staticmethod
    def _add_bus(entry, bus_int, status):
        if status in cfg.HP_ACTIVE_STATUSES:
            entry["hp"].add(bus_int)
        elif status in cfg.DH_CONNECTED_STATUSES:
            entry["dh"].add(bus_int)
        elif status == cfg.MV_STATUS:
            entry["mv"].add(bus_int)

    def get_grid_assignment(self, grid_filename, grid_index=None):
        """Return dict `{'hp': set, 'dh': set, 'mv': set}` for one grid, or `None` if missing."""
        fn_clean = os.path.basename(str(grid_filename).strip())
        if fn_clean in self._by_filename:
            return self._by_filename[fn_clean]

        if grid_index is not None:
            gid_norm = _normalize_grid_index(grid_index)
            if gid_norm in self._by_grid_index:
                return self._by_grid_index[gid_norm]

        # Fallback: extract leading ID token from filename
        lead = fn_clean.split("_", 1)[0]
        gid_lead = _normalize_grid_index(lead)
        if gid_lead in self._by_grid_index:
            return self._by_grid_index[gid_lead]

        return None

    def __len__(self):
        return len(self._by_filename) or len(self._by_grid_index)
