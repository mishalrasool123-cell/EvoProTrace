import streamlit as st
import tempfile
import subprocess
import json
import os
import zipfile
from io import BytesIO

import pandas as pd
import numpy as np
import py3Dmol
import streamlit.components.v1 as components
from scipy.spatial.distance import cdist
from scipy.spatial import cKDTree

from map_runner import (
    MODES, find_ligands, make_label_table, run_map, run_map_each
)

from msa_tools import (
    align_sequences,
    to_fasta,
    conservation_scores,
    residue_conservation,
    map_conservation_to_pdb,
    pairwise_align
)
from difflib import SequenceMatcher
from protein_prep import preparation_step
from residue_mapping import mapping_step
from interaction_compare import compare_step
from superpose import superpose_step

THREE_TO_ONE = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
    "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I",
    "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P",
    "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
    "MSE": "M"
}


def read_structure_info(pdb_bytes):
    """Return {chain: {"name": ..., "seq": ...}} for one PDB file."""
    text = pdb_bytes.decode("utf-8", errors="replace")
    names = {}
    current_name = ""
    chains = {}

    for line in text.splitlines():
        record = line[:6]

        if record == "COMPND":
            body = line[10:].strip()
            if body.startswith("MOLECULE:"):
                current_name = body.split(":", 1)[1].strip().rstrip(";")
            elif body.startswith("CHAIN:"):
                for c in body.split(":", 1)[1].replace(";", "").split(","):
                    names[c.strip()] = current_name

        elif record == "ATOM  ":
            if len(line) < 27 or line[16] not in (" ", "A"):
                continue
            chain = line[21].strip()
            if not chain:
                continue
            key = (line[22:27], line[17:20])
            info = chains.setdefault(chain, {"seq": [], "seen": set()})
            if key not in info["seen"]:
                info["seen"].add(key)
                info["seq"].append(
                    THREE_TO_ONE.get(line[17:20].strip(), "X")
                )

        elif record == "ENDMDL":
            break

    return {
        c: {"name": names.get(c, ""), "seq": "".join(v["seq"])}
        for c, v in chains.items()
    }


def similarity(a, b):
    if not a or not b:
        return 0.0
    return SequenceMatcher(None, a, b, autojunk=False).ratio()


def calculate_sequence_identity(seq1, seq2):
    """Calculate amino-acid identity from a global pairwise alignment."""
    if not seq1 or not seq2:
        return 0.0
    if seq1 == seq2:
        return 100.0

    aligned1, aligned2 = pairwise_align(seq1, seq2)

    comparable = 0
    identical = 0

    for aa1, aa2 in zip(aligned1, aligned2):

        if aa1 == "X" or aa2 == "X":
            continue

        comparable += 1

        if aa1 == aa2 and aa1 != "-":
            identical += 1

    if comparable == 0:
        return 0.0

    return 100.0 * identical / comparable


def build_protein_identity_report(file_infos):
    """Compare every detected chain across all uploaded PDB files."""

    proteins = []

    for filename, chains in file_infos.items():
        for chain_id, data in chains.items():
            sequence = data.get("seq", "")

            if sequence:
                proteins.append({
                    "file": filename,
                    "chain": chain_id,
                    "name": data.get("name") or "(not in file)",
                    "sequence": sequence
                })

    # Compare every chain with every other chain.
    parent = list(range(len(proteins)))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra = find(a)
        rb = find(b)

        if ra != rb:
            parent[rb] = ra

    identities = {}

    for i in range(len(proteins)):
        for j in range(i + 1, len(proteins)):
            identity = calculate_sequence_identity(
                proteins[i]["sequence"],
                proteins[j]["sequence"]
            )

            identities[(i, j)] = identity

            # Group only exact sequence matches.
            if (
                proteins[i]["sequence"] == proteins[j]["sequence"]
                and "X" not in proteins[i]["sequence"]
            ):
                union(i, j)

    # Assign stable group labels.
    roots = {}

    for i in range(len(proteins)):
        root = find(i)

        if root not in roots:
            roots[root] = f"P{len(roots) + 1}"

        proteins[i]["group"] = roots[root]

    rows = []

    for i, protein in enumerate(proteins):
        matches = []

        for j, other in enumerate(proteins):
            if i == j:
                continue

            key = (min(i, j), max(i, j))
            identity = identities[key]

            if identity >= 90.0:
                matches.append(
                    f"{other['file']} / Chain {other['chain']} "
                    f"({identity:.1f}%)"
                )

        rows.append({
            "File": protein["file"],
            "Chain": protein["chain"],
            "Detected name": protein["name"],
            "Residues": len(protein["sequence"]),
            "Protein group": protein["group"],
            "Best sequence identity (%)": (
                round(max(
                    value for key, value in identities.items()
                    if i in key
                ), 1)
                if any(i in key for key in identities)
                else "—"
            ),
            "Matched structures": "; ".join(matches) if matches else "No close match"
        })

    return rows


def group_files(file_infos, threshold=0.5):
    """Group files whose shared chains have similar sequences."""
    groups = []
    for fname, info in file_infos.items():
        placed = False
        for g in groups:
            ref = file_infos[g["files"][0]]
            shared = sorted(set(info) & set(ref))
            if not shared:
                continue
            a = "".join(info[c]["seq"] for c in shared)
            b = "".join(ref[c]["seq"] for c in shared)
            if similarity(a, b) >= threshold:
                g["files"].append(fname)
                g["chains"] = sorted(set(g["chains"]) & set(info))
                placed = True
                break
        if not placed:
            groups.append({"chains": sorted(info), "files": [fname]})
    return groups

    
def make_ss_label_table(pdb_bytes, chain):
    """Build a label table from HELIX/SHEET records. Returns CSV bytes or None."""
    text = pdb_bytes.decode("utf-8", errors="replace")
    elements = []
    seen_el = set()
    residues = []
    seen_res = set()

    for line in text.splitlines():
        record = line[:6]
        rng = None
        try:
            if record == "HELIX " and line[19] == chain:
                rng = (int(line[21:25]), int(line[33:37]), "H")
            elif record == "SHEET " and line[21] == chain:
                rng = (int(line[22:26]), int(line[33:37]), "S")
        except (ValueError, IndexError):
            rng = None
        if rng and rng not in seen_el:
            seen_el.add(rng)
            elements.append(rng)

        if (record == "ATOM  " and len(line) > 26
                and line[21] == chain and line[16] in (" ", "A")):
            try:
                num = int(line[22:26])
            except ValueError:
                continue
            if num not in seen_res:
                seen_res.add(num)
                residues.append((num, line[17:20].strip()))
        elif record == "ENDMDL":
            break

    if not elements or not residues:
        return None

    ss_of = {}
    for start, end, kind in sorted(elements):
        for n in range(start, end + 1):
            ss_of.setdefault(n, (kind, start))

    names = {"H": "Helix", "S": "Strand", "L": "Loop"}
    counters = {"H": 0, "S": 0, "L": 0}
    rows = []
    prev_key = None
    pos = 0

    for num, resname in residues:
        kind, start = ss_of.get(num, ("L", None))
        key = (kind, start)
        if key != prev_key:
            counters[kind] += 1
            pos = 0
            prev_key = key
        pos += 1
        rows.append({
            "residue_number": num,
            "residue_name": resname,
            "residue_label": f"{kind}{counters[kind]}.{pos}",
            "domain": names[kind]
        })

    return pd.DataFrame(rows).to_csv(index=False).encode("utf-8")


def show_centered(df, height=400):
    """Show a table with every header and value centered."""
    cell = "text-align:center;padding:4px 10px;border:1px solid #ddd;"
    head = "".join(
        f'<th style="{cell}background:#f3f3f3">{c}</th>'
        for c in df.columns
    )
    body = ""
    for row in df.itertuples(index=False):
        body += "<tr>" + "".join(
            f'<td style="{cell}">{v}</td>' for v in row
        ) + "</tr>"
    html = (
        f'<div style="max-height:{height}px;overflow:auto;'
        f'margin-bottom:1.2rem">'
        f'<table style="border-collapse:collapse;width:100%">'
        f"<thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>"
        f"</div>"
    )
    st.markdown(html, unsafe_allow_html=True)


EXAMPLE_DOMAINS = (
    "Sub_Domain,Domain,Start_Resid,End_Resid\n"
    "H1,N-terminal,1,25\n"
    "S1,N-terminal,26,40\n"
    "H2,Core,41,90\n"
    "S2,Core,91,110\n"
)

EXAMPLE_LABELS = (
    "residue_number,residue_name,residue_label,domain\n"
    "1,ALA,H1.1,N-terminal\n"
    "2,GLN,H1.2,N-terminal\n"
    "3,VAL,H1.3,N-terminal\n"
    "4,ILE,H1.4,N-terminal\n"
    "5,LYS,H1.5,N-terminal\n"
)


def make_fasta_zip(infos):
    """One FASTA file per PDB file, with all its chains. Returns ZIP bytes."""
    buf = BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for fname, info in infos.items():
            stem = fname.rsplit(".", 1)[0]
            text = ""
            for c, d in info.items():
                title = d["name"] or f"Chain {c}"
                text += f">{stem}_{c} | {title}\n{d['seq']}\n"
            z.writestr(stem + ".fasta", text)
    return buf.getvalue()

def domain_table_from_labels(label_csv_bytes):
    """Turn a label table into a domain table (one row per block)."""
    df = pd.read_csv(BytesIO(label_csv_bytes))
    df["sub"] = df["residue_label"].astype(str).str.split(".").str[0]
    run = (df["sub"] != df["sub"].shift()).cumsum()
    out = df.groupby(run, sort=False).agg(
        Sub_Domain=("sub", "first"),
        Domain=("domain", "first"),
        Start_Resid=("residue_number", "min"),
        End_Resid=("residue_number", "max")
    )
    return out.to_csv(index=False).encode("utf-8")


def chain_sequences(file_list, infos, chain):
    """{name: sequence} for one chain from every uploaded PDB file."""
    out = {}
    for f in file_list:
        seq = infos.get(f.name, {}).get(chain, {}).get("seq")
        if seq:
            out[f.name.rsplit(".", 1)[0] + "_" + chain] = seq
    return out
    
def chain_residues(pdb_text, chain):
    """[(residue number, residue name)] for one chain of a PDB text."""
    out, seen = [], set()
    for line in pdb_text.splitlines():
        if (line.startswith("ATOM  ") and line[21] == chain
                and line[16] in (" ", "A")):
            try:
                key = (int(line[22:26]), line[17:20].strip())
            except ValueError:
                continue
            if key not in seen:
                seen.add(key)
                out.append(key)
    return out
def column_interaction_counts(aligned, ref_name, residue_numbers, counts):
    """Interaction count for every alignment column, by position."""
    out, i = [], 0
    for ch in aligned[ref_name]:
        if ch == "-":
            out.append(0)
        else:
            n = residue_numbers[i] if i < len(residue_numbers) else None
            out.append(counts.get(n, 0))
            i += 1
    return out


def conservation_bar_chart(score_df, counts=None):
    """Grey = no interaction. Four colours = few to many interactions."""
    data = score_df["conservation"].reset_index(drop=True)
    x = score_df["column"].reset_index(drop=True).values
    if counts is None or max(counts) <= 0:
        st.bar_chart(
            pd.DataFrame({"Conservation": data.values}, index=x),
            color="#2E8B57"
        )
        return
    cnt = pd.Series(counts)
    levels = pd.cut(
        cnt, bins=np.linspace(0, cnt.max(), 5), labels=False
    )
    names = [
        "1 Interacting: fewest",
        "2 Interacting: few",
        "3 Interacting: many",
        "4 Interacting: most",
    ]
    chart = pd.DataFrame(index=x)
    chart["0 No interaction"] = data.where(levels.isna(), 0).values
    for k, name in enumerate(names):
        chart[name] = data.where(levels == k, 0).values
    st.bar_chart(
        chart,
        color=["#BFBFBF", "#648FFF", "#785EF0", "#DC267F", "#FFB000"]
    )


@st.cache_data(show_spinner="Comparing sequences...")
def cached_identity_report(infos):
    return build_protein_identity_report(infos)


def chain_coordinates(pdb_text):
    """{chain: [[x, y, z], ...]} heavy atoms from the ATOM records."""
    out = {}
    for line in pdb_text.splitlines():
        if line.startswith("ATOM  ") and line[16] in (" ", "A"):
            if line[76:78].strip().upper() in ("H", "D"):
                continue
            chain = line[21].strip()
            try:
                xyz = [float(line[30:38]), float(line[38:46]),
                       float(line[46:54])]
            except ValueError:
                continue
            out.setdefault(chain, []).append(xyz)
        elif line.startswith("ENDMDL"):
            break
    return out


@st.cache_data(show_spinner=False)
def suggest_pair(pdb_text, info, cutoff=4.0):
    """The two chains with the most atoms within cutoff, skipping pairs
    that have exactly the same sequence (copies of one protein)."""
    coords = chain_coordinates(pdb_text)
    chains = [c for c in sorted(info) if c in coords]
    trees = {c: cKDTree(np.array(coords[c])) for c in chains}
    best, best_n = None, 0
    for i, a in enumerate(chains):
        for b in chains[i + 1:]:
            if info[a]["seq"] == info[b]["seq"]:
                continue
            n = trees[a].count_neighbors(trees[b], cutoff)
            if n > best_n:
                best, best_n = (a, b), n
    return best


st.set_page_config(
    page_title="EvoProTrace",
    page_icon="🧬",
    layout="wide"
)


st.markdown("""
<style>
.block-container {
    padding-top: 2rem;
    max-width: 1200px;
}

/* Section headings: soft banner-style bar with a teal edge */
h3 {
    background: linear-gradient(135deg, #F3EEFA 0%, #E6F4F5 100%);
    color: #2D3748 !important;
    border-left: 6px solid #008C95;
    border-radius: 10px;
    padding: 10px 16px !important;
    margin-top: 1.6rem !important;
}

/* Big headings: same bar, purple edge */
h2 {
    background: linear-gradient(135deg, #E6F4F5 0%, #F3EEFA 100%);
    color: #2D3748 !important;
    border-left: 6px solid #5B3FA0;
    border-radius: 10px;
    padding: 12px 18px !important;
    margin-top: 2rem !important;
}

/* Main buttons: teal */
button[kind="primary"],
button[data-testid="stBaseButton-primary"] {
    background-color: #008C95 !important;
    border: none !important;
    border-radius: 10px !important;
    color: white !important;
}
button[kind="primary"]:hover,
button[data-testid="stBaseButton-primary"]:hover {
    background-color: #5B3FA0 !important;
}

/* Other buttons and download buttons: outlined */
button[kind="secondary"],
button[data-testid="stBaseButton-secondary"] {
    border: 1px solid #008C95 !important;
    border-radius: 10px !important;
    color: #008C95 !important;
}

/* Expanders */
[data-testid="stExpander"] {
    border: 1px solid #D9E2EC !important;
    border-radius: 12px !important;
}
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div style="background:linear-gradient(135deg,#F3EEFA 0%,#E6F4F5 100%);border:1px solid #D9E2EC;border-radius:16px;padding:22px 28px;display:flex;align-items:center;justify-content:center;gap:26px;flex-wrap:wrap;margin-bottom:8px;">
<svg width="110" height="96" viewBox="0 0 110 96" xmlns="http://www.w3.org/2000/svg">
<defs>
<linearGradient id="g1" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stop-color="#008C95"/><stop offset="1" stop-color="#5B8DEF"/></linearGradient>
<linearGradient id="g2" x1="0" y1="1" x2="1" y2="0"><stop offset="0" stop-color="#8E6BBF"/><stop offset="1" stop-color="#C9B6E8"/></linearGradient>
</defs>
<path d="M10 62 C 22 22, 36 88, 52 52 S 80 20, 100 40" fill="none" stroke="url(#g2)" stroke-width="11" stroke-linecap="round" opacity="0.55"/>
<path d="M10 54 C 22 14, 36 80, 52 44 S 80 12, 100 32" fill="none" stroke="url(#g1)" stroke-width="11" stroke-linecap="round"/>
<circle cx="24" cy="84" r="5" fill="#8E6BBF"/><circle cx="56" cy="74" r="5" fill="#008C95"/>
<circle cx="84" cy="70" r="5" fill="#5B8DEF"/><circle cx="100" cy="62" r="4" fill="#8E6BBF"/>
</svg>
<div style="text-align:left;">
<div style="font-size:64px;font-weight:800;line-height:1.05;letter-spacing:-1px;color:#008C95;">Evo<span style="color:#5B3FA0;">Pro</span>Trace</div>
<div style="font-size:19px;color:#4A5568;margin-top:6px;">Residue-level interaction maps, sequence conservation and 3D structure in one place</div>
<div style="margin-top:10px;">
<span style="background:#fff;border:1px solid #D9E2EC;border-radius:20px;padding:3px 12px;font-size:14px;color:#2D3748;margin-right:6px;">🧬 Interaction maps</span>
<span style="background:#fff;border:1px solid #D9E2EC;border-radius:20px;padding:3px 12px;font-size:14px;color:#2D3748;margin-right:6px;">🔬 Conservation</span>
<span style="background:#fff;border:1px solid #D9E2EC;border-radius:20px;padding:3px 12px;font-size:14px;color:#2D3748;">🧪 3D viewer</span>
</div>
</div>
</div>
""", unsafe_allow_html=True)


# --------------------------------------------------
# 1. UPLOAD PDB STRUCTURES
# --------------------------------------------------

st.subheader("Upload PDB structures")

files = st.file_uploader(
    "Upload one or more PDB files",
    type=["pdb"],
    accept_multiple_files=True
)
files = preparation_step(files)
protein_mode = st.radio(
    "Are the uploaded structures the same protein or different proteins?",
    ["Same protein in all files", "Different proteins in each file"],
    horizontal=True
)
same_protein = protein_mode.startswith("Same")

if not same_protein:
    st.info(
        "Residue numbers of different proteins can't be compared, so "
        "each file gets its own map. Choose the chains for each file "
        "under 'Chains for each file'. Alignment and conservation are "
        "switched off in this mode."
    )
n_files = len(files) if files else 0
file_infos = {}
group_chains = []
pick = 0

if n_files:
    st.caption(f"{n_files} structure(s) uploaded.")

    file_infos = {f.name: read_structure_info(f.getvalue()) for f in files}

    identity_rows = cached_identity_report(file_infos)

    if identity_rows:
        st.caption(
            "Protein groups are based on exact amino-acid sequence matches. "
            "Best identity is calculated using pairwise alignment. "
            "Matched structures lists chains with at least 90% identity."
        )

        identity_df = pd.DataFrame(identity_rows)

        show_centered(identity_df, height=400)

        st.markdown(
            "<div style='height:12px'></div>", unsafe_allow_html=True
        )

        st.download_button(
            "Download identity table (CSV)",
            data=identity_df.to_csv(index=False),
            file_name="protein_identity_table.csv",
            mime="text/csv",
            key="dl_identity_table"
        )
    else:
        st.warning("No protein sequences could be extracted from the uploaded files.")

    groups = group_files(file_infos)

    if same_protein and len(groups) > 1:
        st.warning(
            f"Your files form {len(groups)} different groups (different "
            "chains or unrelated sequences). The interaction map combines "
            "results across files, so only related structures should be "
            "analyzed together. Choose one group."
        )
        labels = [
            f"Group {i + 1}: chains {', '.join(g['chains'])} "
            f"({len(g['files'])} file(s))"
            for i, g in enumerate(groups)
        ]
        pick = st.selectbox(
            "Structures to analyze",
            range(len(groups)),
            format_func=lambda i: labels[i]
        )
        keep = set(groups[pick]["files"])
        files = [f for f in files if f.name in keep]
        n_files = len(files)
        st.caption("In this group: " + ", ".join(sorted(keep)))

    common = set(file_infos[files[0].name])
    for f in files[1:]:
        common &= set(file_infos[f.name])
    group_chains = sorted(common)


def chain_name(c):
    for f in files or []:
        n = file_infos.get(f.name, {}).get(c, {}).get("name")
        if n:
            return n
    return f"Chain {c}"


if files:
    st.download_button(
        "Download FASTA files made from these PDB files (ZIP)",
        data=make_fasta_zip({f.name: file_infos[f.name] for f in files}),
        file_name="fasta_from_pdb.zip",
        mime="application/zip",
        key="dl_fasta_zip"
    )

# --------------------------------------------------
# 2. CHOOSE THE ANALYSIS
# --------------------------------------------------

st.subheader("Choose the analysis")

mode_label = st.radio(
    "What do you want to map?",
    list(MODES.values()),
    horizontal=True
)

mode = [key for key, text in MODES.items() if text == mode_label][0]

chain2 = None
name2 = None
lig_resname = ""
lig_chain = ""
min_sep = 3

col1, col2 = st.columns(2)

with col1:
    if group_chains:
        chain1 = st.selectbox(
            "First chain" if mode == "pp" else "Protein chain",
            group_chains,
            format_func=lambda c: f"{c} – {chain_name(c)}",
            key=f"chain1_{pick}"
        )
        name1 = st.text_input(
            "First protein name" if mode == "pp" else "Protein name",
            chain_name(chain1),
            key=f"name1_{pick}_{chain1}"
        )
    else:
        chain1 = st.text_input(
            "First chain ID" if mode == "pp" else "Protein chain ID", "A"
        ).strip()
        name1 = st.text_input(
            "First protein name" if mode == "pp" else "Protein name",
            "Nanobody" if mode == "pp" else "Protein"
        )

with col2:
    if mode == "pp":
        others = [c for c in group_chains if c != chain1]
        if others:
            chain2 = st.selectbox(
                "Second chain",
                others,
                format_func=lambda c: f"{c} – {chain_name(c)}",
                key=f"chain2_{pick}_{chain1}"
            )
            name2 = st.text_input(
                "Second protein name",
                chain_name(chain2),
                key=f"name2_{pick}_{chain2}"
            )
        elif group_chains:
            st.warning(
                "These structures have only one chain. Protein vs protein "
                "needs two chains, so choose another analysis."
            )
        else:
            chain2 = st.text_input("Second chain ID", "B").strip()
            name2 = st.text_input("Second protein name", "Target")

    elif mode == "ligand":
        found = find_ligands(
            [(f.name, f.getvalue()) for f in files]
        ) if files else {}

        if found:
            options = [
                f"{code}  ({info['atoms']} atoms, in "
                f"{info['files']} of {n_files} files)"
                for code, info in found.items()
            ]
            choice = st.selectbox(
                "Ligand found in your files",
                options
            )
            lig_resname = choice.split()[0]
        else:
            st.caption("No small molecule (HETATM) was found in the files.")
            lig_resname = st.text_input(
                "Ligand name in the PDB file (for example FMN)",
                ""
            ).strip().upper()
        lig_chain = st.text_input(
            "Ligand chain ID (optional)",
            ""
        ).strip()
        name2 = lig_resname or "Ligand"

    else:
        min_sep = st.number_input(
            "Ignore pairs that are closer than this in the sequence",
            min_value=1,
            max_value=50,
            value=3,
            help="Residues next to each other in the chain always touch. "
                 "This hides those trivial pairs."
        )

if mode == "ligand":
    st.caption(
        "The ligand is read from HETATM lines. Columns of the map are "
        "ligand atoms, matched by atom name across structures."
    )

# --------------------------------------------------
# 3. INTERACTION SETTINGS
# --------------------------------------------------

st.subheader("Interaction settings")

col1, col2, col3 = st.columns(3)

with col1:
    hbond = st.number_input("Hydrogen bond (Å)", value=3.5)
    salt = st.number_input("Salt bridge (Å)", value=4.0)

with col2:
    picat = st.number_input("Pi-cation (Å)", value=6.0)
    hydro = st.number_input("Hydrophobic (Å)", value=4.0)

with col3:
    pistack = st.number_input("Pi-stacking (Å)", value=5.0)
    contact = st.number_input("Contact (Å)", value=4.0)

min_complexes = 1

require_contact = st.checkbox(
    "Show a pair only if the residues also touch (contact cutoff)",
    value=False
)

# --------------------------------------------------
# 4. RESIDUE LABELS AND DOMAINS (OPTIONAL)
# --------------------------------------------------

col1, col2 = st.columns(2)

with col1:
    pistack_angle = st.number_input(
        "Pi-stacking angle limit (degrees, 0 = off)",
        min_value=0.0,
        max_value=90.0,
        value=30.0,
        help="Rings count as stacked only if their flat faces are "
             "parallel (tilt up to this value) or, if the box on the "
             "right is ticked, T-shaped (tilt of 90 minus this value "
             "or more)."
    )

with col2:
    pistack_tshape = st.checkbox(
        "Also count T-shaped (perpendicular) rings",
        value=True
    )

st.subheader("Residue labels and domains (optional)")
ex1, ex2 = st.columns(2)
with ex1:
    st.download_button(
        "Download example domain table (CSV)",
        data=EXAMPLE_DOMAINS,
        file_name="example_domain_table.csv",
        mime="text/csv",
        key="ex_domains"
    )
with ex2:
    st.download_button(
        "Download example label table (CSV)",
        data=EXAMPLE_LABELS,
        file_name="example_label_table.csv",
        mime="text/csv",
        key="ex_labels"
    )
st.caption(
    "Residue numbers must match the numbering in your PDB file. "
    "Ranges in the domain table must not overlap."
)

label_files = {}
generated_downloads = []


def get_labels(key, title, chain):
    with st.expander(title):
        auto_ss = st.checkbox(
            "Make labels from helices and strands in the PDB file "
            "(no CSV needed)",
            key=key + "_auto"
        )
        label_up = st.file_uploader(
            "Label table (CSV with residue_number, residue_name, "
            "residue_label, domain)",
            type=["csv"],
            key=key + "_labels"
        )
        domain_up = st.file_uploader(
            "or a domain table (CSV with Sub_Domain, Domain, "
            "Start_Resid, End_Resid): labels are made for you",
            type=["csv"],
            key=key + "_domains"
        )
        auto_data = None
        if files and chain:
            auto_data = make_ss_label_table(files[0].getvalue(), chain)

        if auto_data is not None:
            d1, d2 = st.columns(2)
            with d1:
                st.download_button(
                    "Download label table made from the PDB (CSV)",
                    data=auto_data,
                    file_name=f"labels_{key}.csv",
                    mime="text/csv",
                    key=key + "_dl_auto_labels"
                )
            with d2:
                st.download_button(
                    "Download domain table made from the PDB (CSV)",
                    data=domain_table_from_labels(auto_data),
                    file_name=f"domain_table_{key}.csv",
                    mime="text/csv",
                    key=key + "_dl_auto_domains"
                )
        elif files and chain:
            st.caption(
                "This PDB has no HELIX/SHEET lines for this chain, so "
                "tables can't be made from it."
            )
        if label_up is not None:
            label_files[key] = (label_up.name, label_up.getvalue())

        elif domain_up is not None:
            pdb_bytes = files[0].getvalue() if files else None
            handle, path = tempfile.mkstemp(suffix=".csv")
            os.close(handle)
            ok, message = make_label_table(
                domain_up.getvalue(), pdb_bytes, chain, path
            )
            if ok:
                with open(path, "rb") as f:
                    data = f.read()
                label_files[key] = ("labels.csv", data)
                st.success(message)
                generated_downloads.append((key, data))
            else:
                st.error(message)
            os.remove(path)

        elif auto_ss:
            if auto_data is None:
                st.warning(
                    f"No HELIX/SHEET lines for chain {chain} in "
                    f"{files[0].name if files else 'the file'}. This is "
                    "common for AlphaFold or designed models. Use a "
                    "domain table instead."
                )
            else:
                label_files[key] = ("labels.csv", auto_data)
                n = auto_data.count(b"\n") - 1
                st.success(
                    f"Using helix/strand labels for {n} residues "
                    f"of chain {chain} on the map."
                )
                
get_labels("side1", f"Labels for {name1 or 'first protein'}", chain1)

if mode == "pp":
    get_labels("side2", f"Labels for {name2 or 'second protein'}", chain2)

use_labels_text = st.radio(
    "Text on the map axes",
    ["Domain labels (for example H1.3)", "Residue letter + number"],
    horizontal=True
)
use_labels = (
    "residue_label" if use_labels_text.startswith("Domain")
    else "residue_number"
)

for key, data in generated_downloads:
    st.download_button(
        f"Download the made labels ({key})",
        data=data,
        file_name=f"labels_{key}.csv",
        mime="text/csv",
        key="dl_" + key
    )
if not same_protein:
    st.subheader("Chains for each file")

    if mode != "pp":
        st.info(
            "Separate maps per file currently support protein vs protein "
            "only. Choose that analysis in section 2."
        )
    elif files:
        each_items = []
        use_ss_labels = st.checkbox(
            "Use helix/strand labels from each PDB file", value=True
        )
        for i, f in enumerate(files):
            info = file_infos.get(f.name, {})
            chains_f = sorted(info)
            st.markdown(f"**{f.name}**")
            if len(chains_f) < 2:
                st.warning("This file has fewer than two chains, so it is skipped.")
                continue

            def chain_label(c, info=info):
                return f"{c} – {info[c]['name'] or 'Chain ' + c}"

            sugg = suggest_pair(
                f.getvalue().decode("utf-8", errors="replace"), info
            )
            if sugg:
                st.caption(
                    f"Suggested pair: {sugg[0]} and {sugg[1]} (most "
                    "contacts between different proteins). You can "
                    "change it."
                )
            idx1 = chains_f.index(sugg[0]) if sugg else 0

            ca, cb = st.columns(2)
            with ca:
                f_ch1 = st.selectbox(
                    "First chain", chains_f,
                    index=idx1,
                    format_func=chain_label,
                    key=f"each1s_{i}_{f.name}"
                )
            with cb:
                others_f = [c for c in chains_f if c != f_ch1]
                idx2 = (
                    others_f.index(sugg[1])
                    if sugg and f_ch1 == sugg[0] and sugg[1] in others_f
                    else 0
                )
                f_ch2 = st.selectbox(
                    "Second chain", others_f,
                    index=idx2,
                    format_func=chain_label,
                    key=f"each2s_{i}_{f.name}_{f_ch1}"
                )
            lab1 = lab2 = None
            if use_ss_labels:
                lab1 = make_ss_label_table(f.getvalue(), f_ch1)
                lab2 = make_ss_label_table(f.getvalue(), f_ch2)
            label_files_f = {}
            if lab1:
                label_files_f["side1"] = ("labels.csv", lab1)
            if lab2:
                label_files_f["side2"] = ("labels.csv", lab2)

            each_items.append({
                "name": f.name,
                "data": f.getvalue(),
                "side1": {
                    "chain": f_ch1,
                    "name": info[f_ch1]["name"] or f"Chain {f_ch1}",
                    "use_labels": (
                        "residue_label" if lab1 else "residue_number"
                    )
                },
                "side2": {
                    "chain": f_ch2,
                    "name": info[f_ch2]["name"] or f"Chain {f_ch2}",
                    "use_labels": (
                        "residue_label" if lab2 else "residue_number"
                    )
                },
                "label_files": label_files_f or None
            })

        if each_items and st.button(
            "Generate a map for each file", type="primary"
        ):
            with st.spinner("Analyzing each file. Please wait..."):
                st.session_state["each_result"] = run_map_each(
                    each_items,
                    mode,
                    {
                        "contact": contact,
                        "hbond": hbond,
                        "salt_bridge": salt,
                        "pi_cation": picat,
                        "hydrophobic": hydro,
                        "pi_stacking": pistack,
                        "pi_stacking_angle": (
                            pistack_angle if pistack_angle > 0 else None
                        ),
                        "pi_stacking_t_shaped": pistack_tshape
                    },
                    min_sep=min_sep,
                    require_contact=require_contact
                )

        each = st.session_state.get("each_result")
        if each:
            for fname, res in each["results"]:
                st.subheader(fname)
                if not res["ok"]:
                    st.error("Analysis failed for this file.")
                    st.code(res["error"] or res.get("log", ""))
                    continue
                if res["png"]:
                    st.image(res["png"])
                if res["png_simple"]:
                    st.image(res["png_simple"])
            st.download_button(
                "Download all maps (ZIP, one folder per file)",
                data=each["zip"],
                file_name="maps_per_file.zip",
                mime="application/zip"
            )
# --------------------------------------------------
# 5. GENERATE INTERACTION MAP
# --------------------------------------------------

if same_protein and st.button("Generate interaction map", type="primary"):

    if not files:
        st.error("Please upload at least one PDB file.")

    elif not chain1:
        st.error("Please enter the chain ID.")

    elif mode == "pp" and (not chain2 or chain1 == chain2):
        st.error("Please enter two different chain IDs.")

    elif mode == "ligand" and not lig_resname:
        st.error("Please enter the ligand name (for example FMN).")

    else:
        side1 = {
            "chain": chain1,
            "name": name1,
            "use_labels": use_labels
        }

        if mode == "pp":
            side2 = {
                "chain": chain2,
                "name": name2,
                "use_labels": use_labels
            }
        elif mode == "ligand":
            side2 = {
                "resname": lig_resname,
                "chain": lig_chain,
                "name": name2
            }
        else:
            side2 = None

        with st.spinner("Analyzing structures. Please wait..."):
            st.session_state["map_result"] = run_map(
                [(f.name, f.getvalue()) for f in files],
                mode,
                side1,
                side2,
                {
                    "contact": contact,
                    "hbond": hbond,
                    "salt_bridge": salt,
                    "pi_cation": picat,
                    "hydrophobic": hydro,
                    "pi_stacking": pistack,
                    "pi_stacking_angle": (
                        pistack_angle if pistack_angle > 0 else None
                    ),
                    "pi_stacking_t_shaped": pistack_tshape
                },
                min_complexes,
                min_sep=min_sep,
                require_contact=require_contact,
                label_files=label_files
            )
        st.session_state["map_chains"] = (chain1, chain2)

result = st.session_state.get("map_result") if same_protein else None

if result is not None:
    if not result["ok"]:
        st.error("Analysis failed.")
        st.code(result["error"] or result.get("log", ""))

    else:
        st.success("Analysis completed.")

        if result.get("png"):
            st.subheader("Interaction map")
            st.image(result["png"])

            if result.get("png_simple"):
                st.subheader("Simplified interaction map")
                st.image(result["png_simple"])
            else:
                st.warning(
                    "The simplified interaction map was not generated."
                )
        else:
            st.warning(
                "No interaction map was generated. "
                "Check the chain IDs and interaction settings."
            )

        for filename in [
            "all_interaction_pairs.csv",
            "interaction_summary.csv"
        ]:
            if filename in result["tables"]:
                st.subheader(filename)
                show_centered(
                    pd.read_csv(BytesIO(result["tables"][filename]))
                )

        st.download_button(
            "Download all results (ZIP)",
            data=result["zip"],
            file_name="interaction_map_results.zip",
            mime="application/zip"
        )


mapping_step(files, file_infos)
compare_step(files, file_infos, {
    "contact": contact, "hbond": hbond, "salt_bridge": salt,
    "pi_cation": picat, "hydrophobic": hydro, "pi_stacking": pistack,
    "pi_stacking_angle": pistack_angle if pistack_angle > 0 else None,
    "pi_stacking_t_shaped": pistack_tshape
}, require_contact)
superpose_step(files, file_infos)
st.divider()
st.header("Automatic sequence alignment from the PDB files")

if not same_protein:
    st.info(
        "Alignment is switched off because the files contain "
        "different proteins."
    )
elif files and len(files) >= 2:
    jobs = [("First chain", chain1)]
    if mode == "pp" and chain2:
        jobs.append(("Second chain", chain2))

    if st.button("Align sequences from the PDB files"):
        for label, ch in jobs:
            seqs = chain_sequences(files, file_infos, ch)
            if len(seqs) < 2:
                st.warning(f"{label} (chain {ch}): fewer than 2 sequences found.")
                continue
            try:
                aligned_auto, method_auto = align_sequences(seqs)
                st.session_state["auto_msa_" + label] = (
                    aligned_auto, method_auto, ch
                )
            except Exception as error:
                st.error(f"{label}: alignment failed: {error}")
                
    for label, ch in jobs:
        item = st.session_state.get("auto_msa_" + label)
        if not item or item[2] != ch:
            continue
        aligned_auto, method_auto, _ = item
        ncols = len(next(iter(aligned_auto.values())))
        st.subheader(f"{label} (chain {ch})")
        st.success(
            f"Aligned {len(aligned_auto)} sequences, {ncols} columns "
            f"({method_auto})."
        )
        st.code(
            "\n".join(
                f"seq{i:<3} {s}"
                for i, s in enumerate(aligned_auto.values(), 1)
            ),
            language=None
        )
        for i, n in enumerate(aligned_auto, 1):
            st.caption(f"seq{i} = {n}")
        st.download_button(
            f"Download {label.lower()} alignment (FASTA)",
            data=to_fasta(aligned_auto),
            file_name=f"alignment_{label.lower().replace(' ', '_')}.fasta",
            mime="text/plain",
            key="dl_auto_" + label
        )
        score_auto = pd.DataFrame(conservation_scores(aligned_auto))
        st.markdown("**Conservation per alignment column**")

        counts_list = None
        res_map = st.session_state.get("map_result")
        mc = st.session_state.get("map_chains")
        side_idx = 0 if label == "First chain" else 1
        if (res_map and res_map["ok"] and mc and mc[side_idx] == ch
                and "interaction_summary.csv" in res_map["tables"]):
            summ = pd.read_csv(
                BytesIO(res_map["tables"]["interaction_summary.csv"])
            )
            col_name = "side1_number" if side_idx == 0 else "side2_number"
            counts = summ.groupby(col_name)["n_any"].sum().to_dict()
            ref_name = files[0].name.rsplit(".", 1)[0] + "_" + ch
            nums = [
                r for r, _ in chain_residues(
                    files[0].getvalue().decode("utf-8", errors="replace"),
                    ch
                )
            ]
            if (ref_name in aligned_auto
                    and len(nums) == len(aligned_auto[ref_name].replace("-", ""))):
                counts_list = column_interaction_counts(
                    aligned_auto, ref_name, nums, counts
                )

        if counts_list is None:
            st.caption(
                "Generate the interaction map first (same chains) to color "
                "the interacting columns."
            )
        conservation_bar_chart(score_auto, counts_list)
        show_centered(score_auto, height=400)
        st.download_button(
            f"Download {label.lower()} conservation scores (CSV)",
            data=score_auto.to_csv(index=False),
            file_name=f"conservation_{label.lower().replace(' ', '_')}.csv",
            mime="text/csv",
            key="dl_auto_scores_" + label
        )
elif files:
    st.info("Upload at least two related PDB files to align their sequences.")
# --------------------------------------------------
# 5. CONSERVATION ANALYSIS
# --------------------------------------------------

st.divider()
st.header("Conservation-Aware Protein Interaction Analysis")

conservation_fasta_files = st.file_uploader(
    "Upload multiple FASTA files containing related protein sequences",
    type=["fasta", "fa", "faa"],
    accept_multiple_files=True
)

sequences = {}

if conservation_fasta_files:

    for uploaded_file in conservation_fasta_files:

        fasta_text = uploaded_file.getvalue().decode("utf-8")
        current_name = None

        for line in fasta_text.splitlines():

            line = line.strip()

            if line.startswith(">"):
                current_name = f"{uploaded_file.name} | {line[1:]}"
                sequences[current_name] = ""

            elif current_name is not None:
                sequences[current_name] += line.upper()

    if len(sequences) < 2:
        st.warning("Please upload at least two protein sequences.")

    else:
        st.success(
            f"Successfully loaded {len(sequences)} protein sequences."
        )

        for name, sequence in sequences.items():
            st.write(f"**{name}:** {len(sequence)} amino acids")

        st.subheader("Select related protein sequences")

        selected_sequences = st.multiselect(
            "Choose sequences for conservation analysis",
            options=list(sequences.keys())
        )

        if len(selected_sequences) < 2:
            st.info("Select at least two related protein sequences.")

        else:

            if st.button("Align selected sequences"):

                try:
                    chosen = {
                        name: sequences[name]
                        for name in selected_sequences
                    }

                    aligned, method = align_sequences(chosen)

                    st.session_state["msa"] = aligned
                    st.session_state["msa_sequences"] = chosen
                    st.session_state["msa_method"] = method

                except Exception as error:
                    st.error(f"Alignment failed: {error}")


# --------------------------------------------------
# 6. DISPLAY ALIGNMENT AND CONSERVATION SCORES
# --------------------------------------------------

if "msa" in st.session_state:

    aligned = st.session_state["msa"]

    columns = len(next(iter(aligned.values())))

    st.success(
        f"Aligned {len(aligned)} sequences, "
        f"{columns} columns "
        f"({st.session_state['msa_method']})."
    )

    lines = []

    for i, (name, seq) in enumerate(aligned.items(), 1):
        lines.append(f"seq{i:<3} {seq}")

    st.code("\n".join(lines), language=None)

    for i, name in enumerate(aligned, 1):
        st.caption(f"seq{i} = {name}")

    st.download_button(
        "Download alignment (FASTA)",
        data=to_fasta(aligned),
        file_name="alignment.fasta",
        mime="text/plain"
    )

    scores = conservation_scores(aligned)
    score_table = pd.DataFrame(scores)

    st.subheader("Conservation per alignment column")

    conservation_bar_chart(score_table)

    show_centered(score_table, height=400)

    st.download_button(
        "Download conservation scores (CSV)",
        data=score_table.to_csv(index=False),
        file_name="conservation_scores.csv",
        mime="text/csv"
    )


# --------------------------------------------------
# 7. 3D STRUCTURE AND CONSERVATION VIEWER
# --------------------------------------------------

st.divider()
st.subheader("3D Structure and Conservation Viewer")

if files:

    selected_file = st.selectbox(
        "Select a PDB structure",
        files,
        format_func=lambda x: x.name
    )

    pdb_text = selected_file.getvalue().decode(
        "utf-8",
        errors="replace"
    )
    if not same_protein and mode == "pp":
        info_v = file_infos.get(selected_file.name, {})
        chains_v = sorted(info_v)
        if len(chains_v) >= 2:
            sugg_v = suggest_pair(pdb_text, info_v)
            v1, v2 = st.columns(2)
            with v1:
                chain1 = st.selectbox(
                    "Viewer: first chain", chains_v,
                    index=chains_v.index(sugg_v[0]) if sugg_v else 0,
                    key=f"view1_{selected_file.name}"
                )
            with v2:
                others_v = [c for c in chains_v if c != chain1]
                idx_v = (
                    others_v.index(sugg_v[1])
                    if sugg_v and chain1 == sugg_v[0]
                    and sugg_v[1] in others_v
                    else 0
                )
                chain2 = st.selectbox(
                    "Viewer: second chain", others_v,
                    index=idx_v,
                    key=f"view2_{selected_file.name}_{chain1}"
                )
        else:
            st.warning("This file has fewer than two chains.")

    pdb_conservation = {}
    sequence_scores = None
    conservation_sequence_name = None
    cons_aligned = None
    cons_seqs = None

    sources = {}
    auto_item = st.session_state.get("auto_msa_First chain")
    if same_protein and auto_item and auto_item[2] == chain1:
        sources["Automatic alignment from the PDB files"] = (
            auto_item[0], chain_sequences(files, file_infos, chain1)
        )
    if (
        same_protein
        and "msa" in st.session_state
        and "msa_sequences" in st.session_state
    ):
        sources["Uploaded FASTA alignment"] = (
            st.session_state["msa"], st.session_state["msa_sequences"]
        )

    if sources:
        source_name = st.selectbox(
            "Conservation source", list(sources.keys())
        )
        cons_aligned, cons_seqs = sources[source_name]

        if source_name.startswith("Automatic"):
            conservation_sequence_name = (
                selected_file.name.rsplit(".", 1)[0] + "_" + chain1
            )
            if conservation_sequence_name not in cons_aligned:
                st.warning(
                    "The selected PDB file is not in the automatic "
                    "alignment. Click the align button again."
                )
                conservation_sequence_name = None
        else:
            conservation_sequence_name = st.selectbox(
                "Select the FASTA sequence matching the first PDB chain",
                list(cons_aligned.keys())
            )

        if conservation_sequence_name:
            scores = conservation_scores(cons_aligned)
            sequence_scores = residue_conservation(
                cons_aligned,
                scores,
                conservation_sequence_name
            )

    cutoff = st.slider(
        "Interaction contact cutoff (Å)",
        2.0,
        8.0,
        4.0,
        0.1
    )

    atoms = {chain1: []}

    if mode == "pp":
        atoms[chain2] = []

    pdb_residues = []
    seen_residues = set()

    # ----------------------------------------------
    # Parse PDB ATOM records
    # ----------------------------------------------

    for line in pdb_text.splitlines():

        if not line.startswith("ATOM  "):
            continue

        if line[16] not in (" ", "A"):
            continue

        chain = line[21].strip()

        if chain not in atoms:
            continue

        atom_name = line[12:16].strip()
        element = line[76:78].strip().upper()

        if not element:
            element = "".join(
                c for c in atom_name if c.isalpha()
            )[:1].upper()

        if element in ("H", "D"):
            continue

        try:

            atom = {
                "xyz": [
                    float(line[30:38]),
                    float(line[38:46]),
                    float(line[46:54])
                ],
                "resi": int(line[22:26]),
                "resname": line[17:20].strip()
            }

            atoms[chain].append(atom)

            if chain == chain1:

                residue_key = (
                    atom["resi"],
                    atom["resname"]
                )

                if residue_key not in seen_residues:
                    pdb_residues.append(residue_key)
                    seen_residues.add(residue_key)

        except (ValueError, IndexError):
            continue

    # ----------------------------------------------
    # Map conservation scores to PDB residues
    # ----------------------------------------------

    if (
        sequence_scores is not None
        and pdb_residues
        and conservation_sequence_name is not None
    ):

        try:
            pdb_conservation = map_conservation_to_pdb(
                cons_seqs[conservation_sequence_name],
                sequence_scores,
                pdb_residues
            )

            st.success(
                f"Mapped conservation scores to "
                f"{len(pdb_conservation)} PDB residues."
            )

        except Exception as error:
            st.warning(f"Conservation mapping failed: {error}")

    color_choice = "First chain"
    pdb_conservation2 = {}

    if same_protein and mode == "pp" and chain2:
        color_choice = st.selectbox(
            "Show conservation colors on",
            ["First chain", "Second chain", "Both chains"]
        )
        if color_choice != "First chain":
            item2 = st.session_state.get("auto_msa_Second chain")
            seq_name2 = (
                selected_file.name.rsplit(".", 1)[0] + "_" + chain2
            )
            if item2 and item2[2] == chain2 and seq_name2 in item2[0]:
                try:
                    seqs2 = chain_sequences(files, file_infos, chain2)
                    sc2 = residue_conservation(
                        item2[0], conservation_scores(item2[0]), seq_name2
                    )
                    pdb_conservation2 = map_conservation_to_pdb(
                        seqs2[seq_name2], sc2,
                        chain_residues(pdb_text, chain2)
                    )
                except Exception as error:
                    st.warning(f"Second chain mapping failed: {error}")
            else:
                st.info(
                    "Click 'Align sequences from the PDB files' first "
                    "to color the second chain."
                )

    # ----------------------------------------------
    # Create 3D viewer
    # ----------------------------------------------

    viewer = py3Dmol.view(width=900, height=600)

    viewer.addModel(pdb_text, "pdb")

    show1 = color_choice in ("First chain", "Both chains")
    show2 = color_choice in ("Second chain", "Both chains")

    base1 = "blue"
    base2 = "orange"
    if pdb_conservation and not show2:
        base2 = "lightgrey"
    if pdb_conservation2 and not show1:
        base1 = "lightgrey"

    viewer.setStyle(
        {"chain": chain1},
        {"cartoon": {"color": base1}}
    )

    if mode == "pp":
        viewer.setStyle(
            {"chain": chain2},
            {"cartoon": {"color": base2}}
        )

    def conservation_color(score):
        if score >= 0.8:
            return "green"
        if score >= 0.5:
            return "yellow"
        return "red"

    if show1:
        for residue_number, score in pdb_conservation.items():
            viewer.addStyle(
                {"chain": chain1, "resi": residue_number},
                {"cartoon": {"color": conservation_color(score)}}
            )

    if show2:
        for residue_number, score in pdb_conservation2.items():
            viewer.addStyle(
                {"chain": chain2, "resi": residue_number},
                {"cartoon": {"color": conservation_color(score)}}
            )

    # ----------------------------------------------
    # Calculate protein-protein contacts
    # ----------------------------------------------

    if mode == "pp" and atoms[chain1] and atoms[chain2]:

        coords1 = np.array(
            [a["xyz"] for a in atoms[chain1]]
        )

        coords2 = np.array(
            [a["xyz"] for a in atoms[chain2]]
        )

        distances = cdist(coords1, coords2)
        indices = np.where(distances <= cutoff)

        residue_pairs = {}

        for i, j in zip(*indices):

            a = atoms[chain1][i]
            b = atoms[chain2][j]

            key = (a["resi"], b["resi"])
            distance = distances[i, j]

            if (
                key not in residue_pairs
                or distance < residue_pairs[key]["distance"]
            ):

                residue_pairs[key] = {
                    "distance": distance,
                    "a": a,
                    "b": b
                }

        # ------------------------------------------
        # Identify highly conserved interacting residues
        # ------------------------------------------

        conserved_interacting = []

        for (resi1, resi2), pair in residue_pairs.items():

            score = pdb_conservation.get(resi1)

            if score is not None and score >= 0.8:

                conserved_interacting.append({
                    "Residue": f"{pair['a']['resname']}{resi1}",
                    "Partner residue": f"{pair['b']['resname']}{resi2}",
                    "Conservation": round(score, 3)
                })

        # ------------------------------------------
        # Highlight interacting residues
        # ------------------------------------------

        show_labels = st.checkbox(
            "Show residue labels on the structure", value=True
        )
        show_hla_sticks = st.checkbox(
            "Show sticks for the first chain's contact residues", value=True
        )
        labelled_residues = set()

        for (resi1, resi2), pair in residue_pairs.items():

            if show_hla_sticks:
                viewer.addStyle(
                    {"chain": chain1, "resi": resi1},
                    {"stick": {"color": "yellow"}}
                )

            viewer.addStyle(
                {"chain": chain2, "resi": resi2},
                {"stick": {"color": "yellow"}}
            )

            if show_labels and (chain1, resi1) not in labelled_residues:

                viewer.addLabel(
                    f"{pair['a']['resname']}{resi1}",
                    {
                        "position": dict(zip(
                            ["x", "y", "z"],
                            pair["a"]["xyz"]
                        )),
                        "backgroundColor": "blue",
                        "fontColor": "white",
                        "fontSize": 11
                    }
                )

                labelled_residues.add((chain1, resi1))

            if show_labels and (chain2, resi2) not in labelled_residues:

                viewer.addLabel(
                    f"{pair['b']['resname']}{resi2}",
                    {
                        "position": dict(zip(
                            ["x", "y", "z"],
                            pair["b"]["xyz"]
                        )),
                        "backgroundColor": "orange",
                        "fontColor": "white",
                        "fontSize": 11
                    }
                )

                labelled_residues.add((chain2, resi2))

            viewer.addLine({
                "start": dict(zip(
                    ["x", "y", "z"],
                    pair["a"]["xyz"]
                )),
                "end": dict(zip(
                    ["x", "y", "z"],
                    pair["b"]["xyz"]
                )),
                "color": "yellow",
                "dashed": True,
                "linewidth": 2
            })

        st.success(
            f"Found {len(residue_pairs)} interacting residue pairs."
        )

        st.subheader("Highly conserved interacting residues")

        if conserved_interacting:

            show_centered(
                pd.DataFrame(conserved_interacting),
                height=300
            )

        else:
            st.info(
                "No highly conserved interacting residues were identified."
            )

    elif mode == "pp":
        st.warning(
            "Could not find atoms in both selected chains. "
            "Check the chain IDs."
        )

    else:
        st.info(
            "Contacts in the 3D viewer are shown for protein vs protein "
            "only. The structure is shown without contact lines."
        )

    # ----------------------------------------------
    # Display 3D structure
    # ----------------------------------------------

    viewer.zoomTo()

    components.html(
        viewer._make_html(),
        height=620,
        scrolling=False
    )

    st.caption(
        "Conservation colors: green = high, yellow = moderate, "
        "red = low. Yellow sticks and dashed lines indicate contacts."
    )

else:
    st.info("Upload a PDB file to view its 3D structure.")
