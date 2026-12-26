"""Protein preparation: clean PDB files before analysis."""
from io import BytesIO
import zipfile

import pandas as pd
import streamlit as st

WATER = {"HOH", "WAT", "DOD"}
HEADER = ("HEADER", "TITLE ", "COMPND", "SOURCE", "CRYST1")


class PreparedFile(BytesIO):
    """Behaves like an uploaded file (has .name and .getvalue())."""
    def __init__(self, name, data):
        super().__init__(data)
        self.name = name


def _residue_id(line):
    return line[21], line[22:26].strip(), line[26].strip()


def prepare_pdb(data, remove_water=True, keep_ligands=True, renumber=False):
    """Return (clean_bytes, mapping_rows, missing_rows)."""
    lines = data.decode("utf-8", errors="replace").splitlines()
    header, ss, atoms, missing = [], [], [], []
    in_465 = False

    for line in lines:
        record = line[:6]
        if record == "ENDMDL":          # keep the first model only
            break
        if record in HEADER:
            header.append(line)
        elif record in ("HELIX ", "SHEET "):
            ss.append(line.ljust(80))
        elif line.startswith("REMARK 465"):
            parts = line[10:].split()
            if parts[:3] == ["M", "RES", "C"]:
                in_465 = True
            elif in_465 and len(parts) >= 3:
                missing.append({"chain": parts[-2], "residue": parts[-3],
                                "original_number": parts[-1]})
        elif record in ("ATOM  ", "HETATM") and len(line) >= 54:
            line = line.ljust(80)
            res = line[17:20].strip()
            if res == "MSE":            # selenomethionine -> methionine
                if line[12:16].strip() == "SE":
                    line = line[:12] + " SD " + line[16:76] + " S" + line[78:]
                line = "ATOM  " + line[6:17] + "MET" + line[20:]
            elif line[:6] == "HETATM":
                if res in WATER and remove_water:
                    continue
                if res not in WATER and not keep_ligands:
                    continue
            atoms.append(line)

    # Alternate locations: keep the one with the highest occupancy.
    occupancy = {}
    for line in atoms:
        if line[16] != " ":
            try:
                occ = float(line[54:60])
            except ValueError:
                occ = 0.0
            alts = occupancy.setdefault(_residue_id(line), {})
            alts[line[16]] = alts.get(line[16], 0.0) + occ
    best = {key: max(sorted(alts), key=alts.get)
            for key, alts in occupancy.items()}
    atoms = [a[:16] + " " + a[17:] for a in atoms
             if a[16] == " " or a[16] == best[_residue_id(a)]]

    # Number protein residues first, then ligands, separately per chain.
    new_id, last, mapping = {}, {}, []
    for wanted in ("ATOM  ", "HETATM"):
        for line in atoms:
            key = _residue_id(line)
            if line[:6] != wanted or key in new_id:
                continue
            chain = key[0]
            if renumber:
                last[chain] = last.get(chain, 0) + 1
                new_id[key] = (str(last[chain]), "")
            else:
                new_id[key] = (key[1], key[2])
            mapping.append({
                "chain": chain,
                "new_number": new_id[key][0] + new_id[key][1],
                "original_number": key[1] + key[2],
                "residue": line[17:20].strip(),
                "type": "polymer" if wanted == "ATOM  " else "ligand/other",
            })

    def rewrite(line, chain_col, num_col):
        key = (line[chain_col], line[num_col:num_col + 4].strip(),
               line[num_col + 4].strip())
        if key not in new_id:
            return None
        num, icode = new_id[key]
        return (line[:num_col] + num.rjust(4) + (icode or " ")
                + line[num_col + 5:])

    new_ss = []
    for line in ss:
        cols = (((19, 21), (31, 33)) if line[:6] == "HELIX "
                else ((21, 22), (32, 33)))
        for chain_col, num_col in cols:
            line = rewrite(line, chain_col, num_col) if line else None
        if line:
            new_ss.append(line)

    body = [rewrite(a, 21, 22) for a in atoms]
    text = "\n".join(header + new_ss + body + ["END"]) + "\n"
    return text.encode("utf-8"), mapping, missing


def preparation_step(files):
    """Streamlit panel. Returns the original or the cleaned files."""
    if not files:
        return files
    with st.expander("🧹 Protein preparation (optional)"):
        if not st.checkbox("Clean the PDB files before analysis"):
            return files
        water = st.checkbox("Remove water", value=True)
        ligands = st.checkbox("Keep ligands and ions", value=True)
        renumber = st.checkbox(
            "Renumber residues from 1 in each chain", value=False,
            help="This does not match equivalent residues between files."
        )

        prepared, summary = [], []
        buf = BytesIO()
        with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
            for f in files:
                data, mapping, missing = prepare_pdb(
                    f.getvalue(), water, ligands, renumber)
                prepared.append(PreparedFile(f.name, data))
                stem = f.name.rsplit(".", 1)[0]
                z.writestr(f"{stem}_clean.pdb", data)
                z.writestr(f"{stem}_numbering.csv",
                           pd.DataFrame(mapping).to_csv(index=False))
                if missing:
                    z.writestr(f"{stem}_missing.csv",
                               pd.DataFrame(missing).to_csv(index=False))
                summary.append({
                    "File": f.name,
                    "Residues kept": len(mapping),
                    "Missing residues (REMARK 465)": len(missing)
                })
        st.dataframe(pd.DataFrame(summary), hide_index=True)
        st.download_button(
            "Download cleaned files and numbering (ZIP)",
            buf.getvalue(), "prepared_structures.zip", "application/zip"
        )
    return prepared
