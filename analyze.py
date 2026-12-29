"""Benchmark per-residue ATP-binding predictions against curated UniProt annotations.

Reads the per-residue probabilities in predict_results/, compares them with the curated
sites in binding_sites.csv, and writes a residue-frequency histogram and an ROC curve to
outputs/.

Usage:
    python analyze.py
"""

import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import sys
import os


class PredictionAnalyzer:

    def load_predictions(self, predictions_dir, cutoff):
        """Collect every residue whose predicted probability meets or exceeds cutoff.

        Returns a (protid, Index, AA, Prob) dataframe pooled across all the TSVs in the
        directory, with protid taken from each filename."""

        kept = []

        filenames = os.listdir(predictions_dir)

        for filename in filenames:
            if not filename.endswith(".tsv"):
                continue

            path = os.path.join(predictions_dir, filename)
            table = pd.read_csv(path, sep="\t")

            # Filenames are <accession>.tsv, so trimming the extension gives the protein id
            accession = filename[:len(filename) - 4]

            for _, row in table.iterrows():
                residue_index = row["Index"]
                residue = row["AA"]
                probability = row["Prob"]

                if probability >= cutoff:
                    kept.append((accession, residue_index, residue, probability))

        predictions = pd.DataFrame(kept, columns=["protid", "Index", "AA", "Prob"])

        return predictions

    def load_binding_sites(self, binding_sites_path):
        """Read the curated binding sites into a dataframe of (protid, binding_site,
        seq_length), one row per annotated residue."""

        return pd.read_csv(binding_sites_path)

    def calculate_metrics(self, predictions_dir, cutoff, binding_sites):
        """Score the predictions at one cutoff and return (accuracy, precision, tpr, fpr)."""

        # Only the 19 kinases with curated annotations are scored. The other 25 have no
        # labels, so every residue predicted in them would count as a false positive
        annotated_proteins = set(binding_sites["protid"])

        predictions = self.load_predictions(predictions_dir, cutoff)
        predictions = predictions[predictions["protid"].isin(annotated_proteins)]

        # Both files number residues in the same frame, so Index and binding_site are
        # directly comparable: reducing each side to a set of (protid, residue) pairs turns
        # the comparison into set arithmetic
        predicted_sites = set(zip(predictions["protid"], predictions["Index"]))
        curated_sites = set(zip(binding_sites["protid"],
                                binding_sites["binding_site"]))

        tp = len(predicted_sites & curated_sites)
        fp = len(predicted_sites - curated_sites)
        fn = len(curated_sites - predicted_sites)

        # seq_length is repeated on every row of a protein, so deduplicate before summing.
        # This accounts for every residue of an evaluated protein, which is what makes the
        # true negative count below well defined
        total_residues = binding_sites.drop_duplicates("protid")["seq_length"].sum()

        # Whatever is left over: neither predicted nor curated
        tn = total_residues - tp - fp - fn

        # Note that accuracy is dominated by tn here — curated sites are ~1.3% of all
        # residues, so predicting nothing at all already scores ~0.987
        accuracy = (tp + tn) / total_residues

        # The guards below cover empty prediction sets at the extreme cutoffs
        precision = 0.0

        if (tp + fp) > 0:
            precision = tp / (tp + fp)

        tpr = 0.0

        if (tp + fn) > 0:
            tpr = tp / (tp + fn)

        fpr = 0.0

        if (fp + tn) > 0:
            fpr = fp / (fp + tn)

        return accuracy, precision, tpr, fpr


def main():
    analyzer = PredictionAnalyzer()

    predictions = analyzer.load_predictions("predict_results", 0.5)

    # Tally the predicted residues by amino acid. Read this as enrichment over the
    # background composition of the 44 sequences rather than as raw counts — Leu leads
    # mostly because Leu is common
    residue_counts = {}

    for _, row in predictions.iterrows():
        if row["AA"] not in residue_counts:
            residue_counts[row["AA"]] = 1
        else:
            residue_counts[row["AA"]] += 1

    plt.figure(figsize=(8, 5))
    plt.bar(list(residue_counts.keys()), list(residue_counts.values()))
    plt.title("Predicted ATP-binding residues by amino acid (cutoff = 0.5)")
    plt.xlabel("Amino acid")
    plt.ylabel("Frequency")
    plt.savefig(os.path.join("outputs", "histogram.png"), dpi=150, bbox_inches="tight")
    plt.close()

    binding_sites = analyzer.load_binding_sites("binding_sites.csv")

    # Sweep 11 evenly spaced cutoffs: 0.0, 0.1, ..., 1.0
    cutoffs = np.linspace(0, 1, 11)

    tprs = []
    fprs = []

    for cutoff in cutoffs:
        accuracy, precision, tpr, fpr = analyzer.calculate_metrics(
            "predict_results", cutoff, binding_sites)
        tprs.append(tpr)
        fprs.append(fpr)

    plt.figure(figsize=(6, 6))
    plt.plot(fprs, tprs, marker="o", label="E2EATP")
    plt.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Random guessing")
    plt.title("ROC curve for E2EATP ATP-binding site predictions")
    plt.xlabel("False positive rate")
    plt.ylabel("True positive rate")
    plt.legend()
    plt.savefig(os.path.join("outputs", "ROC.png"), dpi=150, bbox_inches="tight")
    plt.close()


if __name__ == "__main__":
    main()
