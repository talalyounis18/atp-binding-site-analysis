"""Embed human kinase sequences with ESM-2, pool them into per-protein vectors, and ask
whether the resulting space organises itself by kinase family.

Writes to <output_dir>: the unpooled per-residue embeddings (embeddings.pkl, consumed by
the E2EATP predictor in step 2), the mean- and max-pooled vectors, four t-SNE figures and
a per-family silhouette table for each pooling regime.

Usage:
    python esm_model.py <fasta file> <output_dir> <protein family datafile>
"""

import torch
import numpy as np
import esm
from Bio import SeqIO
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
from sklearn.metrics import silhouette_score
import pandas as pd
import sys
import pickle
import os


class KinaseEmbedder:

    def __init__(self, fasta_path, output_dir, family_path):
        self.fasta_path = fasta_path
        self.output_dir = output_dir
        self.family_path = family_path

    def load_fasta(self, fasta_path):
        """Parse a FASTA file into a list of (uniprot_accession, sequence) tuples.

        UniProt headers look like sp|P41240|CSK_HUMAN, so the accession is the middle
        pipe-delimited field."""

        sequences = []

        with open(fasta_path) as handle:
            for record in SeqIO.parse(handle, "fasta"):
                accession = record.id.split('|')[1]
                sequence = record.seq
                entry = (accession, sequence)
                sequences.append(entry)

        return sequences

    def embed_sequences(self, sequences):
        """Embed each sequence with ESM-2 and return {accession: per-residue embedding}.

        Values are layer-33 tensors of shape (1, L, 1280) — one 1280-dimensional vector per
        residue, which is the shape the E2EATP CNN head expects."""

        embeddings = {}

        model, alphabet = esm.pretrained.esm2_t33_650M_UR50D()
        batch_converter = alphabet.get_batch_converter()
        model.eval()  # disables dropout, for deterministic results

        for entry in sequences:
            accession = entry[0]
            sequence = entry[1]

            _, _, tokens = batch_converter([entry])

            # Token count excluding padding: the sequence length plus the BOS and EOS tokens
            token_count = (tokens != alphabet.padding_idx).sum(1)

            with torch.no_grad():
                model_output = model(tokens, repr_layers=[33])
                token_embeddings = model_output["representations"][33]

                # Drop the leading BOS and trailing EOS tokens so that row i is residue i
                residue_embeddings = token_embeddings[:, 1:(token_count - 1)]

                embeddings[accession] = residue_embeddings

        return embeddings

    def pool_embeddings(self, embeddings, method):
        """Collapse each per-residue matrix into a single protein-level vector.

        Pass 'mean' for mean pooling; any other value gives max pooling, which keeps the
        strongest activation per feature instead of averaging across residues."""

        pooled = {}

        if method == 'mean':
            for accession in embeddings:
                residue_matrix = np.array(embeddings[accession])
                mean_vector = np.mean(residue_matrix, axis=1)
                pooled[accession] = mean_vector

            return pooled

        else:
            for accession in embeddings:
                residue_matrix = np.array(embeddings[accession])
                max_vector = np.max(residue_matrix, axis=1)
                pooled[accession] = max_vector

        return pooled

    def calculate_silhouette_scores(self, family_path, pooled_embeddings):
        """Score how well each family occupies its own region of the pooled embedding space.

        Each family is scored one-vs-rest: members get label 1 and every other kinase gets
        label 0, so a family clustered on its own scores high and one scattered among the
        others scores near zero or below. Returns a (family, silhouette_score) dataframe."""

        family_table = pd.read_csv(family_path)

        families_by_accession = {}
        all_families = set()
        scores = {}

        for _, row in family_table.iterrows():
            accession = row["protid"]
            family = row["family"]
            all_families.add(family)

            # A few kinases carry two family labels, so accumulate a list per protein
            if accession not in families_by_accession:
                families_by_accession[accession] = [family]
            else:
                families_by_accession[accession].append(family)

        # Row i of vectors is the pooled embedding for accessions[i]; the two stay parallel
        accessions = list(pooled_embeddings.keys())
        vectors = np.vstack([pooled_embeddings[a] for a in accessions])

        for family in all_families:
            is_member = []

            for accession in accessions:
                own_families = families_by_accession[accession]

                if family in own_families:
                    is_member.append(1)
                else:
                    is_member.append(0)

            labels = np.array(is_member)
            score = silhouette_score(vectors, labels)
            scores[family] = score

        scores_table = pd.DataFrame(list(scores.items()),
                                    columns=["family", "silhouette_score"])

        return scores_table


def main():
    if len(sys.argv) != 4:
        print("Usage: python esm_model.py <fasta file> <output_dir> <protein family datafile>")
        return

    fasta_path = sys.argv[1]
    output_dir = sys.argv[2]
    family_path = sys.argv[3]

    os.makedirs(output_dir, exist_ok=True)

    embedder = KinaseEmbedder(fasta_path, output_dir, family_path)
    sequences = embedder.load_fasta(fasta_path)

    # Running ESM-2 is by far the expensive step, so the unpooled embeddings are cached to
    # disk for the per-residue prediction stage to reuse
    residue_embeddings = embedder.embed_sequences(sequences)

    with open(os.path.join(output_dir, "embeddings.pkl"), "wb") as f:
        pickle.dump(residue_embeddings, f)

    mean_pooled = embedder.pool_embeddings(residue_embeddings, 'mean')

    with open(os.path.join(output_dir, "meanPooled_embeddings.pkl"), "wb") as f:
        pickle.dump(mean_pooled, f)

    max_pooled = embedder.pool_embeddings(residue_embeddings, 'max')

    with open(os.path.join(output_dir, "maxPooled_embeddings.pkl"), "wb") as f:
        pickle.dump(max_pooled, f)

    # t-SNE of the mean-pooled space. coords_mean follows the order of accessions_mean and
    # is reused below for the family-coloured version, so both figures share a projection
    accessions_mean = list(mean_pooled.keys())
    mean_vectors = np.vstack([mean_pooled[a] for a in accessions_mean])

    tsne_mean = TSNE(n_components=2, random_state=42)
    coords_mean = tsne_mean.fit_transform(mean_vectors)

    plt.figure(figsize=(7, 6))
    plt.scatter(coords_mean[:, 0], coords_mean[:, 1])
    plt.title("t-SNE of mean-pooled ESM2 embeddings")
    plt.xlabel("t-SNE 1")
    plt.ylabel("tSNE 2")
    plt.savefig(os.path.join(output_dir, "meanPooled_viz.png"), dpi=150, bbox_inches="tight")
    plt.close()

    # Same again for the max-pooled space
    accessions_max = max_pooled.keys()
    max_vectors = np.vstack([max_pooled[a] for a in accessions_max])

    tsne_max = TSNE(n_components=2, random_state=42)
    coords_max = tsne_max.fit_transform(max_vectors)

    plt.figure(figsize=(7, 6))
    plt.scatter(coords_max[:, 0], coords_max[:, 1])
    plt.title("t-SNE of max-pooled ESM2 embeddings")
    plt.xlabel("t-SNE 1")
    plt.ylabel("tSNE 2")
    plt.savefig(os.path.join(output_dir, "maxPooled_viz.png"), dpi=150, bbox_inches="tight")
    plt.close()

    mean_scores = embedder.calculate_silhouette_scores(family_path, mean_pooled)
    max_scores = embedder.calculate_silhouette_scores(family_path, max_pooled)

    mean_scores.to_csv(os.path.join(output_dir, "meanPooled_silhouette.csv"), index=False)
    max_scores.to_csv(os.path.join(output_dir, "maxPooled_silhouette.csv"), index=False)

    # Collapse the multi-label kinases into one combined label ("AGC + CMGC") so that every
    # protein contributes exactly one point to the legend
    family_table = pd.read_csv(family_path)
    family_of = family_table.groupby("protid")["family"].apply(
        lambda fams: " + ".join(sorted(fams))).to_dict()

    families_mean = [family_of[a] for a in accessions_mean]

    plt.figure(figsize=(8, 6))

    for family in sorted(set(families_mean)):
        points = [i for i, f in enumerate(families_mean) if f == family]
        plt.scatter(coords_mean[points, 0], coords_mean[points, 1], label=family)

    plt.title("t-SNE of mean-pooled ESM2 embeddings, colored by family")
    plt.xlabel("t-SNE 1")
    plt.ylabel("t-SNE 2")
    plt.legend(title=" Family ", bbox_to_anchor=(1.02, 1), loc="upper left")
    plt.savefig(os.path.join(output_dir, "meanPooled_viz_family.png"), dpi=150, bbox_inches="tight")
    plt.close()

    families_max = [family_of[a] for a in accessions_max]

    plt.figure(figsize=(8, 6))

    for family in sorted(set(families_max)):
        points = [i for i, f in enumerate(families_max) if f == family]
        plt.scatter(coords_max[points, 0], coords_max[points, 1], label=family)

    plt.title("t-SNE of max-pooled ESM2 embeddings, colored by family")
    plt.xlabel("t-SNE 1")
    plt.ylabel("t-SNE 2")
    plt.legend(title=" Family ", bbox_to_anchor=(1.02, 1), loc="upper left")
    plt.savefig(os.path.join(output_dir, "maxPooled_viz_family.png"), dpi=150, bbox_inches="tight")
    plt.close()


if __name__ == "__main__":
    main()
