# EvoProTrace worked example: KRAS peptide bound to HLA-A*11:01

This example shows what EvoProTrace produces from four related crystal
structures: PDB 7OW3, 7OW4, 7OW5 and 7OW6 (Poole et al., Nat Commun
2022, doi:10.1038/s41467-022-32811-1).

## Dataset

| Entry | KRAS peptide | TCR | Copies of the complex |
|---|---|---|---|
| 7OW3 | wild type (VVVGAGGVGK) | no | 4 |
| 7OW4 | G12D (VVVGADGVGK) | no | 4 |
| 7OW5 | wild type (VVVGAGGVGK) | yes | 1 |
| 7OW6 | G12D (VVVGADGVGK) | yes | 1 |

## Settings used

- Same protein in all files
- Protein vs protein: first chain A (HLA), second chain C (KRAS peptide)
- Default distance limits: hydrogen bond 3.5 Å, salt bridge 4.0 Å,
  pi-cation 6.0 Å, hydrophobic 4.0 Å, pi-stacking 5.0 Å
- Only the first copy of the complex (chains A and C) is analysed in
  the four-copy files 7OW3 and 7OW4
- In 7OW4 the peptide residues Ala5 and Asp6 are missing from the
  model (REMARK 465), and chains G and J lack HLA residues 275 and 276

## Figure 1: Protein identity table

![Identity table](01_identity_table.png)

The app reads every chain in every file and compares their sequences.
Chains of the same protein, such as the HLA heavy chain, match each
other at 99 to 100% identity. The G12D peptide in 7OW6 matches the
wild-type peptides at 90%, which is the one changed residue out of
ten. Differences of a few tenths of a percent between HLA chains come
from residues that are not modelled in some structures. Full table:
`protein_identity_table.csv`.

## Figure 2: Detailed interaction map

![Detailed map](02_detailed_map.png)

Each residue pair is a block of four boxes: hydrogen bond (top left),
salt bridge (top right), pi-cation (bottom left), and hydrophobic with
pi-stacking (bottom right). The number in a box is how many of the
four structures show that interaction. Darker boxes mean more
structures. Grey means the interaction was not found.

## Figure 3: Simplified interaction map

![Simplified map](03_simplified_map.png)

One box per residue pair. The number is how many of the four
structures show any of the four interaction types for that pair.

## Figure 4: Summary table

![Summary table](04_summary_table.png)

The table behind the maps (`interaction_summary.csv`). For each residue
pair, `n_any` is the number of structures with any interaction, and
the other columns count each interaction type. The file
`all_interaction_pairs.csv` lists the same pairs for each structure
separately, so it shows which structure contributes each interaction.

## Figure 5: HLA conservation

![HLA conservation](05_hla_conservation.png)

Conservation of each HLA alignment position across the four
structures. Bar height is conservation. Bar colour shows how many
peptide contacts that position makes: green for none, then blue (few)
to red (many). Nearly all positions are fully conserved (1.0), because
the HLA is almost identical in all four files, so the coloured lines
mark where the peptide contacts are, not sequence variation. The first
position scores 0.5 because only two of the four structures include
that residue (gap fraction 0.5). Gaps lower the score as well as
differences between residues.

## Figure 6: Peptide conservation

![Peptide conservation](06_peptide_conservation.png)

Conservation of each peptide position. Colour shows how many HLA
contacts each position makes. Positions 1 and 10, the two ends of the
peptide, are identical in all structures and make the most contacts.
The lower bars in the middle of the peptide have two causes. Position 6
is glycine in 7OW3 and 7OW5 and aspartate in 7OW6 (the G12D change).
In 7OW4, residues Ala5 and Asp6 are not modelled, so the alignment has
gaps for them, and a gap in one of four structures lowers the score by
25%.

## Figure 7: 3D view

![3D view](07_3d_view.png)

Structure 7OW6 (G12D peptide with the TCR). The HLA is drawn in green
because it is almost identical across the four structures, so it scores
as highly conserved. The peptide lies in the HLA groove, and yellow
sticks mark residues within contact distance.

## Findings

1. **The two ends of the peptide make the same contacts in all four
   structures.** 16 residue pairs appear in all four structures. They
   involve peptide residues 1 to 3 and 8 to 10 and the same 13 HLA
   residues in every file: Tyr7, Tyr59, Glu63, Asp77, Tyr84, Tyr99,
   Asp116, Thr143, Lys146, Trp147, Tyr159, Trp167 and Tyr171.
2. **Asp6 of the G12D peptide makes extra contacts in 7OW6.** It forms
   hydrogen bonds with HLA Gln70 and Arg114 and a salt bridge with
   Arg114. These contacts are absent from the wild-type structures,
   where position 6 is a glycine. In 7OW4, which also carries the G12D
   peptide, residues Ala5 and Asp6 are not modelled, so no contacts can
   be reported for them there. The original paper also describes the
   HLA interaction network around D6 in 7OW6.

## Limits

- Contacts are based on distance only, without angles or energies, and
  a pair is listed only if it lies within the chosen limits.
- Alignment is by sequence position, not by structure.
- Four closely related structures show consistency, not importance.
- Differences between single structures may come from the crystal or
  the model and do not by themselves show a biological effect.
- In 7OW3 and 7OW4 only the first of four copies of the complex is
  analysed.

## Files in this folder

PDB files: `7OW3.pdb`, `7OW4.pdb`, `7OW5.pdb`, `7OW6.pdb`.
Tables: `protein_identity_table.csv`, `all_interaction_pairs.csv`,
`interaction_summary.csv`.
Figures: `01_identity_table.png` to `07_3d_view.png`.