"""Compare interactions at equivalent positions of two structures."""
import pandas as pd
import streamlit as st

from interaction_map import Side, measure, TYPES
from msa_tools import align_sequences
from residue_mapping import AA, chain_residue_list


def load_side(data, chain):
    """Return (Side, residues). Residues are numbered 1..N internally,
    so insertion codes and different numbering cannot collide."""
    residues = chain_residue_list(data, chain)
    index = {number: i for i, (number, _) in enumerate(residues, 1)}
    atoms = []
    for line in data.decode("utf-8", errors="replace").splitlines():
        if line.startswith("ENDMDL"):
            break
        is_atom = line.startswith("ATOM  ")
        is_mse = line.startswith("HETATM") and line[17:20] == "MSE"
        if not (is_atom or is_mse) or len(line) < 54 or line[21] != chain:
            continue
        if line[16] not in (" ", "A", "1"):
            continue
        name = line[12:16].strip()
        elem = line[76:78].strip().upper()
        if not elem:
            elem = name.lstrip("0123456789")[:1].upper()
        if elem in ("H", "D"):
            continue
        resname = line[17:20].strip()
        atoms.append((
            index[line[22:27].strip()],
            "MET" if resname == "MSE" else resname, name, elem,
            float(line[30:38]), float(line[38:46]), float(line[46:54])))
    if not atoms:
        raise ValueError(f"No protein atoms found in chain {chain}.")
    return Side(atoms), residues


def column_map(res_ref, res_other):
    """Align two chains. Return two dicts: column -> residue index."""
    seqs = {
        key: "".join(AA.get(r, "X") for _, r in res)
        for key, res in (("ref", res_ref), ("other", res_other))
    }
    aligned, _ = align_sequences(seqs)
    out = []
    for key in ("ref", "other"):
        columns, i = {}, 0
        for column, letter in enumerate(aligned[key]):
            if letter != "-":
                i += 1
                columns[column] = i
        if i != len(seqs[key]):
            raise ValueError("Alignment changed a sequence length.")
        out.append(columns)
    return out


def compare(ref, other, chains_ref, chains_other, thresholds,
            require_contact=False):
    """ref, other: PDB bytes. chains_*: (first chain, second chain)."""
    sides, residues, maps = [[], []], [[], []], []
    for s, (data, chains) in enumerate(
            ((ref, chains_ref), (other, chains_other))):
        for chain in chains:
            side, res = load_side(data, chain)
            sides[s].append(side)
            residues[s].append(res)
    for p in (0, 1):
        maps.append(column_map(residues[0][p], residues[1][p]))

    found = []
    for s in (0, 1):
        back = [{i: c for c, i in maps[p][s].items()} for p in (0, 1)]
        pairs = measure(sides[s][0], sides[s][1], thresholds, require_contact)
        found.append({(back[0][a], back[1][b]): kinds
                      for (a, b), kinds in pairs.items()})

    def label(s, partner, column):
        i = maps[partner][s].get(column)
        if i is None:
            return "-"
        number, resname = residues[s][partner][i - 1]
        return f"{resname} {number}"

    def types(kinds):
        return ", ".join(k for k in TYPES if k in kinds) or "none"

    rows = []
    for key in sorted(set(found[0]) | set(found[1])):
        names = [[label(s, p, key[p]) for p in (0, 1)] for s in (0, 1)]
        a, b = found[0].get(key, set()), found[1].get(key, set())
        substituted = any(
            names[0][p].split()[0] != names[1][p].split()[0] for p in (0, 1))
        if "-" in names[0] + names[1]:
            result = "not comparable"
        elif a == b:
            result = ("retained despite substitution" if substituted
                      else "conserved")
        elif not a:
            result = "gained"
        elif not b:
            result = "lost"
        elif a & b:
            result = "partly retained"
        else:
            result = "type changed"
        rows.append({
            "reference pair": f"{names[0][0]} – {names[0][1]}",
            "compared pair": f"{names[1][0]} – {names[1][1]}",
            "reference types": types(a),
            "compared types": types(b),
            "result": result,
        })
    return pd.DataFrame(rows, columns=[
        "reference pair", "compared pair", "reference types",
        "compared types", "result"])


def compare_step(files, file_infos, thresholds, require_contact=False):
    """Streamlit panel for mutation-aware interaction comparison."""
    st.subheader("Compare interactions between two structures")
    if not files or len(files) < 2:
        st.info("Upload at least two structures to compare interactions.")
        return

    picks = []
    for title, default, col in zip(
            ("Reference", "Compared"), (0, 1), st.columns(2)):
        with col:
            i = st.selectbox(
                f"{title} structure", range(len(files)), index=default,
                format_func=lambda n: files[n].name, key=f"cmp_file_{title}")
            f = files[i]
            chains = sorted(file_infos.get(f.name, {}))
            if len(chains) < 2:
                st.warning("This file needs at least two chains.")
                return
            first = st.selectbox(
                f"{title}: first chain", chains, index=0,
                key=f"cmp_a_{title}_{f.name}")
            second = st.selectbox(
                f"{title}: second chain", chains, index=1,
                key=f"cmp_b_{title}_{f.name}")
            if first == second:
                st.warning("Choose two different chains.")
                return
            picks.append((f, (first, second)))

    (ref, chains_ref), (other, chains_other) = picks
    settings = (ref.name, chains_ref, other.name, chains_other,
                ref.getvalue(), other.getvalue(),
                dict(thresholds), require_contact)

    if st.button("Compare interactions"):
        try:
            table = compare(ref.getvalue(), other.getvalue(), chains_ref,
                            chains_other, thresholds, require_contact)
            st.session_state["comparison"] = (settings, table)
        except Exception as error:
            st.error(f"Comparison failed: {error}")

    saved = st.session_state.get("comparison")
    if not saved or saved[0] != settings:
        return
    table = saved[1]
    if table.empty:
        st.info("No interactions were found between these chains.")
        return
    st.success(", ".join(
        f"{n} {r}" for r, n in table["result"].value_counts().items()))
    view = table
    if st.checkbox("Hide conserved pairs"):
        view = table[table["result"] != "conserved"]
    st.dataframe(view, hide_index=True)
    st.download_button(
        "Download comparison (CSV)", table.to_csv(index=False),
        "interaction_comparison.csv", "text/csv")

    # ---------- Ortholog / paralog summary ----------
    relation = st.selectbox(
        "How are these two proteins related?",
        ["Not specified", "Mutant or variant", "Orthologs", "Paralogs"],
        key="cmp_relation")

    for p, partner in enumerate(("First chain", "Second chain")):
        res_a = load_side(ref.getvalue(), chains_ref[p])[1]
        res_b = load_side(other.getvalue(), chains_other[p])[1]
        map_a, map_b = column_map(res_a, res_b)
        shared = set(map_a) & set(map_b)
        same = sum(res_a[map_a[c] - 1][1] == res_b[map_b[c] - 1][1]
                   for c in shared)
        if shared:
            st.write(f"{partner} identity: {100 * same / len(shared):.1f}% "
                     f"over {len(shared)} aligned residues")

    kept = ["conserved", "retained despite substitution"]
    differ = ["lost", "gained", "type changed", "partly retained"]
    if relation == "Orthologs":
        st.markdown("**Interactions kept across the two species**")
        st.dataframe(table[table["result"].isin(kept)], hide_index=True)
    elif relation in ("Paralogs", "Mutant or variant"):
        st.markdown("**Interactions that differ**")
        st.dataframe(table[table["result"].isin(differ)], hide_index=True)
