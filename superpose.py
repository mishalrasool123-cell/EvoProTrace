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


def superpose_step(files, file_infos):
    """Streamlit panel: two structures in one view."""
    st.subheader("Superimposed 3D view")
    if not files or len(files) < 2:
        st.info("Upload at least two structures to superimpose them.")
        return

    picks = []
    for title, default, col in zip(
            ("Fixed", "Moved"), (0, 1), st.columns(2)):
        with col:
            i = st.selectbox(
                f"{title} structure", range(len(files)), index=default,
                format_func=lambda n: files[n].name, key=f"sup_file_{title}")
            f = files[i]
            chain = st.selectbox(
                f"{title}: chain used to align",
                sorted(file_infos.get(f.name, {})),
                key=f"sup_chain_{title}_{f.name}")
            picks.append((f, chain))

    if not st.checkbox("Show superimposed structures"):
        return
    (ref, c1), (other, c2) = picks
    try:
        moved, pairs, rmsd, n = superimpose(
            ref.getvalue(), c1, other.getvalue(), c2)
    except Exception as error:
        st.error(f"Superposition failed: {error}")
        return

    changed = [(a, b) for a, b in pairs if a[1] != b[1]]
    st.success(f"C-alpha RMSD: {rmsd:.2f} Å over {n} matched residues. "
               f"{len(changed)} positions differ.")

    viewer = py3Dmol.view(width=900, height=600)
    ref_text = ref.getvalue().decode("utf-8", errors="replace")
    for text, color in ((ref_text, "#648FFF"), (moved, "#FFB000")):
        viewer.addModel(text, "pdb")
        viewer.setStyle({"model": -1}, {"cartoon": {"color": color}})

    for a, b in changed:
        for model, chain, number in ((0, c1, a[0]), (1, c2, b[0])):
            resi = int(re.match(r"-?\d+", number).group())
            viewer.addStyle(
                {"model": model, "chain": chain, "resi": resi},
                {"stick": {"color": "#DC267F"}})

    viewer.zoomTo()
    components.html(viewer._make_html(), height=620, scrolling=False)
    st.caption("Blue = fixed, yellow = moved, magenta sticks = "
               "positions where the residue differs.")
