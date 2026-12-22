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

class ESM_model(object):

    def __init__(self, fasta, output, meta):

        #Ini
        self.fasta_file = fasta

        self.output_dir = output

        self.meta_data = meta

    def load_fasta(self, fasta):

        """This function takes in a fasta file as input and extracts the UniProt protein
        ID and sequence from each entry in the file, and then returns as output a list of tuples
        where the first entry of each tuple is the protein ID and the second entry is the corresponding
        sequence"""

        #Initialize a list of tuples
        protein_list = []

        #Load in protein data and create a tuple (id, seq.) for each protein in FASTA

        with open(fasta) as handle:

            for prot in SeqIO.parse(handle, "fasta"):

                #Extract only the protein ID from the description

                protein_id = prot.id.split('|')[1]

                protein_seq = prot.seq

                protein = (protein_id, protein_seq)

                protein_list.append(protein)

        return protein_list

    def get_vectors(self, list_tuples_protId_seq):

        """This function takes in as input the list of tuples from load_fasta and returns
        a dictionary with the UniProt protein ids as the keys and their associated representation
        vectors from the ESM model as the values"""

        #Initialzie dictionary

        prot_embeddings = {}

        # Load ESM-2 model

        model, alphabet = esm.pretrained.esm2_t33_650M_UR50D()

        batch_converter = alphabet.get_batch_converter()

        #Disables dropout for deterministic results

        model.eval()  # disables dropout for deterministic results

        for prot in list_tuples_protId_seq:

            protID = prot[0]

            protSeq = prot[1]

            #Extract the name of the protein (id) via batch_label, the seq. as a string via batch_str, and
            #a tensor object of token numbers

            batch_label, batch_str, batch_tokens = batch_converter([prot])

            #Count tokens for the protein and get rid of any paddings (none in this case) to get protein length

            batch_len = (batch_tokens != alphabet.padding_idx).sum(1)

            #Extract per-residue representations (on CPU) for the protein

            with torch.no_grad():

                results = model(batch_tokens, repr_layers=[33])

                full_embedding = results["representations"][33]

                #Slice the embeddings vector to remove the start/stop embeddings to obtain the desired
                #protein per-residue representation

                processed_embedding = full_embedding[:, 1:(batch_len - 1)]

                #Add the processed embeddings vector to the embeddings dictionary for the current protein

                prot_embeddings[protID] = processed_embedding

        return prot_embeddings

    def pool_representations(self, dict_protId_embedding, mean_max_param):

        """This function takes in as input the dictionary of per token vectors
         and a string parameter denoting the pooling regime (‘mean’ or ‘max')
         and outputs a dictionary with the UniProt protein ids as keys and the
         pooled embedding vectors (as a numpy object) as the values"""

        #Initialize the pool_dict

        pool_dict = {}

        if mean_max_param == 'mean':

            for prot in dict_protId_embedding:

                #Convert the tensor object to a NumPy array

                embeddings_array = np.array(dict_protId_embedding[prot])

                #Calculate the mean vector across all the per-residue embeddings

                mean_embedding = np.mean(embeddings_array, axis = 1)

                #Add the mean vector to the embedding dict.

                pool_dict[prot] = mean_embedding

            return pool_dict

        else:

            for prot in dict_protId_embedding:

                #Convert the tensor object to a NumPy array

                embeddings_array = np.array(dict_protId_embedding[prot])

                #Calculate the max embedding vector by storing the max value for each feature across all residues

                max_embedding = np.max(embeddings_array, axis = 1)

                #Add the max_vector to the embedding dict.

                pool_dict[prot] = max_embedding

        return pool_dict

    def calculate_silhouette_score (self, family_data_file, pooled_vectors_dict):

        """This function takes in the protein family metadata file and a pooled vector dictionary,
        calculates the silhouette score for each family, and returns a dataframe with
         the family name and corresponding score per row. """

        #Load the family data file

        protein_data = pd.read_csv(family_data_file)

        #Create a protein -> family look-up dictionary and build up a set of all the families in the file

        family_lookup = {}

        families = set()

        #Intialize a scores dictionary

        scores = {}

        for _, row in protein_data.iterrows():

            prot_id = row["protid"]

            prot_family = row["family"]

            families.add(prot_family)

            #If this is the first time prot_id is seen, initialize the list

            if prot_id not in family_lookup:

                family_lookup[prot_id] = [prot_family]

            #Protein is part of multiple families, so add the additional family to the list for that protein

            else:

                family_lookup[prot_id].append(prot_family)

        #Create an array for all the protein ids and an array for all the corresponding representations (samples)

        prot_ids = list(pooled_vectors_dict.keys())

        samples = np.vstack([pooled_vectors_dict[p] for p in prot_ids])


        #Calcualte the silhouette score for each family by iterating over the family set
        #For each family, create a labels array where labels[i] = 1 if the protein for
        #samples[i] is in the current family

        for family in families:

            #Initialzie a labels vector

            labels = []

            #For each protein, extract the families it is a part of

            for prot in prot_ids:

                family_list = family_lookup[prot]

                #If the protein belongs to the current family, add a 1 as the corresponding label

                if family in family_list:

                    labels.append(1)

                else:

                    labels.append(0)

            labels_array = np.array(labels)

            score = silhouette_score(samples, labels_array)

            scores[family] = score

        #Create a DataFrame for the silhouette scores

        results = pd.DataFrame(list(scores.items()), columns=["family", "silhouette_score"])

        return results


def main():

    if len(sys.argv) != 4:

        print("Usage: python esm_model.py <fasta file> <output_dir> <protein family datafile>")

        return

    # Load fasta file

    fasta_file = sys.argv[1]

    #Load output directory

    output_dir = sys.argv[2]

    #Load protein family data file

    protein_family = sys.argv[3]

    #Make sure the output folder exists

    os.makedirs(output_dir, exist_ok=True)

    #Create an instance of the ESM_model class

    esm = ESM_model(fasta_file, output_dir, protein_family)

    #Load the fasta_file

    proteins = esm.load_fasta(fasta_file)

    #Run the proteins from load_fasta through get_vectors

    embedding_dict = esm.get_vectors(proteins)

    #Save the embeddings dictionary to <output_dir>/embeddings.pkl

    with open(os.path.join(output_dir, "embeddings.pkl"), "wb") as f:

        pickle.dump(embedding_dict, f)

    #Perform mean pooling

    mean_pooled = esm.pool_representations(embedding_dict, 'mean')

    #Save the mean pooling dict to <output_dir>/meanPooled_embeddings.pkl

    with open(os.path.join(output_dir, "meanPooled_embeddings.pkl"), "wb") as f:

        pickle.dump(mean_pooled, f)

    #Perform max pooling

    max_pooled = esm.pool_representations(embedding_dict, 'max')

    # Save the max pooling dict to <output_dir>/maxPooled_embeddings.pkl

    with open(os.path.join(output_dir, "maxPooled_embeddings.pkl"), "wb") as f:
        pickle.dump(max_pooled, f)

    #Prepare t-SNE inputs for mean pooling

    prot_ids_mean = list(mean_pooled.keys())

    #Stack mean pooling arrays into a 2D array

    mean_pools = np.vstack([mean_pooled[p] for p in prot_ids_mean])

    #Create a t-SNE object and run algorithm

    tsne_mean = TSNE(n_components = 2, random_state = 42)

    coords_mean = tsne_mean.fit_transform(mean_pools)

    #Plot the t-SNE for the mean pooling

    plt.figure(figsize=(7, 6))
    plt.scatter(coords_mean[:, 0], coords_mean[:, 1])
    plt.title("t-SNE of mean-pooled ESM2 embeddings")
    plt.xlabel("t-SNE 1")
    plt.ylabel("tSNE 2")
    plt.savefig(os.path.join(output_dir, "meanPooled_viz.png"), dpi=150, bbox_inches="tight")
    plt.close()

    #Prepare inputs for max pooling t-SNE

    prot_ids_max = max_pooled.keys()

    max_pools = np.vstack([max_pooled[p] for p in prot_ids_max])

    tsne_max = TSNE(n_components = 2, random_state = 42)

    coords_max = tsne_max.fit_transform(max_pools)

    plt.figure(figsize=(7, 6))
    plt.scatter(coords_max[:, 0], coords_max[:, 1])
    plt.title("t-SNE of max-pooled ESM2 embeddings")
    plt.xlabel("t-SNE 1")
    plt.ylabel("tSNE 2")
    plt.savefig(os.path.join(output_dir, "maxPooled_viz.png"), dpi=150, bbox_inches="tight")
    plt.close()

    #Calculate the silhouette scores for the mean pooled and max pooled dictionaries

    mean_scores = esm.calculate_silhouette_score(protein_family, mean_pooled)

    max_scores = esm.calculate_silhouette_score(protein_family, max_pooled)

    #Save each DataFrame as a CSV in the output folder

    mean_scores.to_csv(os.path.join(output_dir, "meanPooled_silhouette.csv"), index=False)

    max_scores.to_csv(os.path.join(output_dir, "maxPooled_silhouette.csv"), index=False)

    #Look up each protein's family (two proteins get a combined label)

    family_df = pd.read_csv(protein_family)
    family_of = family_df.groupby("protid")["family"].apply(lambda f: " + ".join(sorted(f))).to_dict()

    #Mean pooling: reuse coords_mean, whose rows follow prot_ids_mean
    fams_mean = [family_of[p] for p in prot_ids_mean]

    plt.figure(figsize=(8,6))

    for fam in sorted(set(fams_mean)):

        idx = [i for i, f in enumerate(fams_mean) if f == fam]
        plt.scatter(coords_mean[idx, 0], coords_mean[idx, 1], label=fam)

    plt.title("t-SNE of mean-pooled ESM2 embeddings, colored by family")
    plt.xlabel("t-SNE 1")
    plt.ylabel("t-SNE 2")
    plt.legend(title=" Family ", bbox_to_anchor=(1.02, 1), loc="upper left")
    plt.savefig(os.path.join(output_dir, "meanPooled_viz_family.png"), dpi=150, bbox_inches="tight")
    plt.close()

    # Max pooling: same steps with coords_max and prot_ids_max

    fams_max = [family_of[p] for p in prot_ids_max]

    plt.figure(figsize=(8,6))
    for fam in sorted(set(fams_max)):

        idx = [i for i, f in enumerate(fams_max) if f == fam]
        plt.scatter(coords_max[idx, 0], coords_max[idx, 1], label=fam)

    plt.title("t-SNE of max-pooled ESM2 embeddings, colored by family")
    plt.xlabel("t-SNE 1")
    plt.ylabel("t-SNE 2")
    plt.legend(title=" Family ", bbox_to_anchor=(1.02, 1), loc="upper left")
    plt.savefig(os.path.join(output_dir, "maxPooled_viz_family.png"), dpi=150, bbox_inches="tight")
    plt.close()


if __name__ == "__main__":

    main()
