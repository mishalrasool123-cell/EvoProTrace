"""Superimpose two structures and show them in one 3D view."""
import re

import numpy as np
import py3Dmol
import streamlit as st
import streamlit.components.v1 as components

from msa_tools import align_sequences
from residue_mapping import AA, chain_residue_list


def ca_coordinates(data, chain):
    """{residue number: xyz} of the alpha carbons in one chain."""
    out = {}
    for line in data.decode("utf-8", errors="replace").splitlines():
        if line.startswith("ENDMDL"):
            break
        if (line.startswith(("ATOM  ", "HETATM")) and len(line) >= 54
                and line[21] == chain and line[12:16].strip() == "CA"
                and line[16] in (" ", "A", "1")):
            out.setdefault(line[22:27].strip(), [
                float(line[30:38]), float(line[38:46]), float(line[46:54])])
    return out


def matched_residues(ref, chain_ref, other, chain_other):
    """[((number, name), (number, name))] for aligned positions."""
    a = chain_residue_list(ref, chain_ref)
    b = chain_residue_list(other, chain_other)
    aligned, _ = align_sequences({
        "ref": "".join(AA.get(r, "X") for _, r in a),
        "other": "".join(AA.get(r, "X") for _, r in b),
    })
    i = j = 0
    pairs = []
    for x, y in zip(aligned["ref"], aligned["other"]):
        if x != "-" and y != "-":
            pairs.append((a[i], b[j]))
        i += x != "-"
        j += y != "-"
    return pairs


def fit(moving, target):
    """Kabsch fit. Returns (rotation, moving centre, target centre, RMSD)."""
    cm, ct = moving.mean(axis=0), target.mean(axis=0)
    u, _, vt = np.linalg.svd((moving - cm).T @ (target - ct))
    d = np.sign(np.linalg.det(u @ vt))
    rotation = u @ np.diag([1.0, 1.0, d]) @ vt
    diff = (moving - cm) @ rotation - (target - ct)
    return rotation, cm, ct, float(np.sqrt((diff ** 2).sum(axis=1).mean()))


def superimpose(ref, chain_ref, other, chain_other):
    """Move `other` onto `ref`. Returns (pdb text, pairs, RMSD, n atoms)."""
    pairs = matched_residues(ref, chain_ref, other, chain_other)
    ca_ref = ca_coordinates(ref, chain_ref)
    ca_other = ca_coordinates(other, chain_other)
    used = [(ca_other[b[0]], ca_ref[a[0]]) for a, b in pairs
            if a[0] in ca_ref and b[0] in ca_other]
    if len(used) < 3:
        raise ValueError("Fewer than 3 matched alpha carbons.")
    moving, target = (np.array(v) for v in zip(*used))
    rotation, cm, ct, rmsd = fit(moving, target)

    lines = []
    for line in other.decode("utf-8", errors="replace").splitlines():
        if line.startswith("ENDMDL"):
            break
        if (line.startswith(("ATOM  ", "HETATM")) and len(line) >= 54
                and line[17:20] != "HOH"):
            xyz = np.array([float(line[30:38]), float(line[38:46]),
                            float(line[46:54])])
            x, y, z = (xyz - cm) @ rotation + ct
            lines.append(f"{line[:30]}{x:8.3f}{y:8.3f}{z:8.3f}{line[54:]}")
    return "\n".join(lines), pairs, rmsd, len(used)


COLORS = ["#648FFF", "#FFB000", "#785EF0", "#FE6100", "#2E8B57", "#8C8C8C"]


def superpose_step(files, file_infos):
    """Streamlit panel: overlay any number of structures on a reference."""
    st.subheader("Superimposed 3D view")
    if not files or len(files) < 2:
        st.info("Upload at least two structures to superimpose them.")
        return

    def file_name(i):
        return files[i].name

    chosen = st.multiselect(
        "Structures to show", list(range(len(files))),
        default=list(range(len(files))), format_func=file_name,
        key="sup_files_" + "|".join(f.name for f in files))
    if len(chosen) < 2:
        st.info("Select at least two structures.")
        return

    ref_i = st.selectbox(
        "Reference structure", chosen, format_func=file_name,
        key="sup_reference")

    chains = {}
    for i in chosen:
        name = files[i].name
        options = sorted(file_infos.get(name, {}))
        if not options:
            st.warning(f"No protein chain found in {name}.")
            return
        chains[i] = st.selectbox(
            f"Chain used to align {name}", options,
            key=f"sup_chain_{i}_{name}")

    show_diff = st.checkbox("Highlight residues that differ", value=True)
    if not st.checkbox("Show superimposed structures"):
        return

    ref_data = files[ref_i].getvalue()
    ref_text = "\n".join(
        line for line in ref_data.decode("utf-8", errors="replace")
        .split("ENDMDL")[0].splitlines()
        if line.startswith(("ATOM  ", "HETATM")) and line[17:20] != "HOH")

    viewer = py3Dmol.view(width=900, height=600)
    viewer.addModel(ref_text, "pdb")
    viewer.setStyle({"model": -1}, {"cartoon": {"color": COLORS[0]}})

    def highlight(model, chain, number):
        resi = int(re.match(r"-?\d+", number).group())
        viewer.addStyle({"model": model, "chain": chain, "resi": resi},
                        {"stick": {"color": "#DC267F"}})

    rows = [{"Structure": files[ref_i].name, "Chain": chains[ref_i],
             "Colour": COLORS[0], "RMSD (Å)": "reference",
             "Matched residues": "-", "Differing positions": "-"}]
    model = 0
    for i in chosen:
        if i == ref_i:
            continue
        try:
            moved, pairs, rmsd, n = superimpose(
                ref_data, chains[ref_i], files[i].getvalue(), chains[i])
        except Exception as error:
            st.error(f"{files[i].name}: superposition failed: {error}")
            continue
        model += 1
        color = COLORS[model % len(COLORS)]
        viewer.addModel(moved, "pdb")
        viewer.setStyle({"model": -1}, {"cartoon": {"color": color}})
        changed = [(a, b) for a, b in pairs if a[1] != b[1]]
        if show_diff:
            for a, b in changed:
                highlight(0, chains[ref_i], a[0])
                highlight(model, chains[i], b[0])
        rows.append({
            "Structure": files[i].name, "Chain": chains[i], "Colour": color,
            "RMSD (Å)": f"{rmsd:.2f}", "Matched residues": str(n),
            "Differing positions": str(len(changed))})

    table = "| " + " | ".join(rows[0]) + " |\n"
    table += "|" + " --- |" * len(rows[0]) + "\n"
    for row in rows:
        row["Colour"] = (f"<span style='color:{row['Colour']};"
                         "font-size:22px'>■</span>")
        table += "| " + " | ".join(str(v) for v in row.values()) + " |\n"
    st.markdown(table, unsafe_allow_html=True)

    viewer.zoomTo()
    components.html(viewer._make_html(), height=620, scrolling=False)
    st.caption("Each structure has the colour shown in the table. Magenta "
               "sticks = residues that differ from the reference.")
