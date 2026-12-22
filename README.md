# ATP-Binding Site Analysis of the Human Kinome

Protein language model embeddings and per-residue ATP-binding site prediction across
44 human protein kinases.

This project has two halves:

1. **Representation analysis** — embed each kinase with ESM-2 (650M), pool the
   per-residue representations into a single protein vector, and ask whether the
   resulting embedding space organises itself by kinase family.
2. **Binding site evaluation** — take per-residue ATP-binding probabilities produced
   from those same embeddings and benchmark them against curated UniProt binding site
   annotations, with a frequency analysis of which residues get predicted and a
   structural check on one kinase.

<p align="center">
  <img src="outputs/csk_binding_site_structure.png" width="520"
       alt="AlphaFold model of human CSK with predicted ATP-binding residues highlighted">
  <br>
  <em>Predicted ATP-binding residues (red) on the AlphaFold model of human CSK (P41240),
  clustered in the cleft between the N- and C-lobes of the kinase domain.</em>
</p>

---

## Dataset

| File | Contents |
| --- | --- |
| `kinase.fasta` | 44 human protein kinase sequences (UniProt) |
| `protein_family.csv` | Kinase family label per protein; a few kinases carry two labels |
| `binding_sites.csv` | 206 curated ATP-binding residues across 19 of the 44 kinases, with sequence lengths |
| `predict_results/*.tsv` | Per-residue ATP-binding probability for every kinase |
| `structures/` | AlphaFold model for CSK (P41240), used for the structural figure |

Families represented: tyrosine kinase, receptor tyrosine kinase, AGC, CMGC,
STE/Ser-Thr, and other.

---

## Pipeline

### 1. Embeddings and family structure — `esm_model.py`

```bash
python esm_model.py kinase.fasta outputs protein_family.csv
```

For each sequence the script

- parses the FASTA and extracts UniProt accessions,
- runs ESM-2 (`esm2_t33_650M_UR50D`) and takes layer-33 representations, dropping the
  BOS/EOS tokens so only real residues remain,
- pools the per-residue matrix into one 1280-dimensional vector per protein, under both
  **mean** and **max** pooling,
- projects both pooled spaces to 2D with t-SNE, plain and coloured by family,
- scores every family with a one-vs-rest silhouette score, so a family that occupies its
  own region of embedding space scores high and one that is scattered scores near zero
  or below.

Outputs: `embeddings.pkl`, `meanPooled_embeddings.pkl`, `maxPooled_embeddings.pkl`,
four t-SNE figures, and two silhouette tables.

### 2. Per-residue prediction

The pooled vectors answer a protein-level question, but binding sites are a
**residue-level** one, so the unpooled layer-33 representations are fed to the E2EATP
residual CNN head (see [Third-party component](#third-party-component)), which emits a
binding probability per residue. Results land in `predict_results/<accession>.tsv` with
columns `Index`, `AA`, `Prob`.

Running ESM-2 is by far the expensive step, so the predictor is driven from the
`embeddings.pkl` produced in step 1 rather than re-embedding every sequence.

### 3. Evaluation — `analyze.py`

```bash
python analyze.py
```

The script thresholds every residue in `predict_results/`, compares the predicted set
against `binding_sites.csv`, and reports accuracy, precision, TPR and FPR. Only the 19
kinases with curated annotations are scored; the remaining 25 would otherwise contribute
unlabelled residues that look like false positives. True negatives come from the
annotated sequence lengths, so every residue in an evaluated protein is accounted for.

Outputs: `outputs/histogram.png` and `outputs/ROC.png`.

---

## Results

### Embedding space is only weakly organised by family

| Family | Mean pooling | Max pooling |
| --- | --- | --- |
| other | 0.057 | 0.070 |
| CMGC | 0.063 | 0.055 |
| AGC | 0.061 | 0.039 |
| tyrosine kinase | 0.000 | 0.070 |
| receptor tyrosine kinase | −0.018 | 0.023 |
| STE / Ser-Thr | −0.036 | −0.055 |

Every silhouette score sits near zero, and two are negative. Pooled ESM-2 embeddings of
whole kinases do not separate cleanly by family — unsurprising, since these proteins
share a highly conserved catalytic fold and differ mostly in accessory domains and loop
regions, which averaging or maxing over the full sequence largely washes out. Max
pooling is slightly kinder to the tyrosine kinases, mean pooling to the receptor
tyrosine kinases, but neither produces well-separated clusters in the t-SNE projections.

<p align="center">
  <img src="outputs/meanPooled_viz_family.png" width="420"
       alt="t-SNE of mean-pooled embeddings coloured by family">
  <img src="outputs/maxPooled_viz_family.png" width="420"
       alt="t-SNE of max-pooled embeddings coloured by family">
</p>

### Residue-level prediction is conservative but far better than chance

| Cutoff | Accuracy | Precision | TPR | FPR |
| --- | --- | --- | --- | --- |
| 0.1 | 0.966 | 0.206 | 0.539 | 0.028 |
| 0.3 | 0.972 | 0.230 | 0.490 | 0.022 |
| 0.5 | 0.974 | 0.240 | 0.447 | 0.019 |
| 0.7 | 0.976 | 0.235 | 0.379 | 0.017 |
| 0.9 | 0.978 | 0.215 | 0.262 | 0.013 |

Across the 11 evaluated cutoffs the ROC curve hugs the left edge of the plot — the
false positive rate never exceeds ~3% — giving an area under the sampled curve of
roughly 0.76.

Accuracy above 0.97 is the least interesting number here: ATP-binding residues are about
1.3% of all residues, so predicting "not a binding site" everywhere already scores 0.987.
Precision and recall are the honest measures, and both say the same thing — the model
recovers a little under half of the curated sites at the default cutoff, and roughly one
predicted residue in four is a curated site. Raising the cutoff trades recall away
without buying much precision, so the probabilities are not well calibrated for
threshold tuning; 0.1–0.5 is the useful operating range.

The apparent false positives deserve a caveat. UniProt annotations are incomplete, and a
"false positive" adjacent to a curated site is often a genuine contact that was simply
never annotated. The structure figure above makes the point: the predicted residues for
CSK form one compact cluster in the ATP cleft rather than scattering over the surface,
which is what a genuinely wrong prediction would look like.

<p align="center">
  <img src="outputs/ROC.png" width="400" alt="ROC curve">
  <img src="outputs/histogram.png" width="440" alt="Predicted binding residues by amino acid">
</p>

### Predicted residues recover known kinase chemistry

868 residues are predicted at a 0.5 cutoff. Leucine leads on raw count simply because
leucine is common, so the histogram is more informative read as enrichment over the
background composition of these 44 sequences:

| Residue | Predicted | Enrichment |
| --- | --- | --- |
| Met | 31 | 1.69× |
| Asp | 66 | 1.65× |
| Asn | 51 | 1.58× |
| Gly | 94 | 1.55× |
| Lys | 64 | 1.40× |
| Pro | 7 | 0.13× |

That ranking is the canonical kinase ATP-binding apparatus: the glycine-rich P-loop
(GxGxxG) that caps the phosphates, the β3 lysine that coordinates the α- and
β-phosphates, the HRD aspartate and the DFG aspartate/asparagine that chelate magnesium,
and the gatekeeper-adjacent hinge methionines. Proline, which breaks the secondary
structure these motifs sit on, is depleted almost eightfold. All of it is recovered from
sequence alone, with no structural input.

---

## Setup

Requires Python 3.10+.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

The first ESM-2 run downloads ~2.5 GB of model weights. CPU is sufficient for 44
sequences; a GPU shortens step 1 considerably.

To reproduce the figures from the predictions already in this repository, only step 3
is needed:

```bash
python analyze.py
```

Steps 1 and 2 regenerate the embeddings and predictions from scratch and take
substantially longer.

---

## Third-party component

Per-residue probabilities come from **E2EATP** (Rao, Yu, Bai and Hu), a residual CNN
trained on ESM-2 embeddings for ATP-binding residue prediction. Its code and weights are
released for academic use only and are not redistributed here; the upstream repository is
[jun-csbio/e2eatp](https://github.com/jun-csbio/e2eatp).

To rerun step 2, clone E2EATP alongside this project and install it per its own
instructions. Its `predict.py` embeds each sequence itself; it takes a small edit to load
a precomputed embedding dictionary instead — an `-embeddings` argument pointing at
`outputs/embeddings.pkl`, with the per-sequence ESM-2 call replaced by a lookup on the
UniProt accession. The tensors `esm_model.py` saves already have the shape the CNN
expects.

Structure data from the [AlphaFold Protein Structure Database](https://alphafold.ebi.ac.uk/)
(CC BY 4.0). Sequences and binding site annotations from
[UniProt](https://www.uniprot.org/) (CC BY 4.0).

---

## Repository layout

```
esm_model.py              ESM-2 embedding, pooling, t-SNE, silhouette scoring
analyze.py                Prediction loading, metrics, ROC and residue histogram
kinase.fasta              44 human kinase sequences
protein_family.csv        Family labels
binding_sites.csv         Curated ATP-binding residues
predict_results/          Per-residue probabilities, one TSV per kinase
outputs/                  Generated figures and silhouette tables
structures/               AlphaFold model used for the structural figure
```

Pickled embeddings are not tracked — `embeddings.pkl` alone is ~180 MB. Step 1
regenerates them.

## License

Code in this repository is released under the MIT License (see `LICENSE`). The data and
third-party model described above carry their own licenses.
