"""Residue correspondence: match equivalent residues across structures."""
import pandas as pd
import streamlit as st

from msa_tools import align_sequences

AA = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
    "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I",
    "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P",
    "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
    "MSE": "M"
}


def chain_residue_list(data, chain):
    """[(number incl. insertion code, residue name)] for one chain."""
    out, seen = [], set()
    for line in data.decode("utf-8", errors="replace").splitlines():
        if line.startswith("ENDMDL"):
            break
        is_atom = line.startswith("ATOM  ")
        is_mse = line.startswith("HETATM") and line[17:20] == "MSE"
        if not (is_atom or is_mse) or len(line) < 54 or line[21] != chain:
            continue
        number = line[22:27].strip()
        if number not in seen:
            seen.add(number)
            out.append((number, line[17:20].strip()))
    return out


def build_mapping(residues):
    """residues: {name: [(number, resname)]}. One row per alignment column."""
    seqs = {n: "".join(AA.get(r, "X") for _, r in res)
            for n, res in residues.items()}
    aligned, method = align_sequences(seqs)

    for name, res in residues.items():
        if len(aligned[name].replace("-", "")) != len(res):
            raise ValueError(f"Alignment changed the length of {name}.")

    position = {name: 0 for name in residues}
    rows = []
    for column in range(len(next(iter(aligned.values())))):
        row, letters = {"column": column + 1}, []
        for name in residues:
            letter = aligned[name][column]
            letters.append(letter)
            if letter == "-":
                row[name] = "-"
            else:
                number, resname = residues[name][position[name]]
                row[name] = f"{resname} {number}"
                position[name] += 1
        if "-" in letters:
            row["status"] = "gap or not observed"
        elif "X" in letters:
            row["status"] = "unknown residue"
        elif len(set(letters)) == 1:
            row["status"] = "identical"
        else:
            row["status"] = "substituted"
        rows.append(row)
    return pd.DataFrame(rows), method


def mapping_step(files, file_infos):
    """Streamlit panel for residue correspondence."""
    st.subheader("Residue correspondence")
    if not files or len(files) < 2:
        st.info("Upload at least two structures to match their residues.")
        return

    residues = {}
    for i, f in enumerate(files):
        chains = sorted(file_infos.get(f.name, {}))
        if not chains:
            continue
        chain = st.selectbox(
            f"Chain to match in {f.name}", chains,
            key=f"map_chain_{i}_{f.name}"
        )
        name = f"{f.name.rsplit('.', 1)[0]}_{chain}"
        residues[name] = chain_residue_list(f.getvalue(), chain)

    if len(residues) < 2:
        st.warning("Fewer than two chains with residues were found.")
        return

    if st.button("Match residues"):
        try:
            st.session_state["residue_map"] = (
                build_mapping(residues), residues
            )
        except Exception as error:
            st.error(f"Residue matching failed: {error}")

    saved = st.session_state.get("residue_map")
    if not saved or saved[1] != residues:
        return
    table, method = saved[0]
    counts = table["status"].value_counts()
    st.success(
        f"{len(table)} positions ({method}): "
        + ", ".join(f"{v} {k}" for k, v in counts.items())
    )
    if st.checkbox("Show only positions that differ"):
        table_view = table[table["status"] != "identical"]
    else:
        table_view = table
    st.dataframe(table_view, hide_index=True)
    st.download_button(
        "Download residue correspondence (CSV)",
        table.to_csv(index=False),
        "residue_correspondence.csv",
        "text/csv"
    )
