import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import sys
import os

class AnalyzePredictions(object):

    def load_data(self, predicted_results_dir, cutoff):

        """This function takes in the directory with the predicted results and a cutoff value, and returns
        a dataframe where each row has a protid, Index, AA, Prob for all instances in the files where the predicted
        probability meets or exceeds the cutoff"""

        #Intialize a list where instances meeting criteria will be stored

        cutoff_exceed = []

        #List of all filenames in the predicted_results_dir folder

        files = os.listdir(predicted_results_dir)

        #Iterate through the files

        for filename in files:

            #Skip any files that are not .tsv files

            if not filename.endswith(".tsv"):

                continue

            #Get the path for the filename

            path = os.path.join(predicted_results_dir, filename)

            #Read each file, accounting for tab-separated file

            df = pd.read_csv(path, sep="\t")

            prot_id = filename[:len(filename) - 4]

            for _, row in df.iterrows():


                index = row["Index"]

                aa = row["AA"]

                prob = row["Prob"]

                if prob >= cutoff:

                    cutoff_exceed.append((prot_id, index, aa, prob))

        results = pd.DataFrame(cutoff_exceed, columns=["protid", "Index", "AA", "Prob"])

        return results

    def get_bindingSite_labels(self, protein_bindingSite_file):

        """This function reads the input file into a dataframe
         and returns this dataframe, such that each row has a protein id and one binding site."""

        return pd.read_csv(protein_bindingSite_file)

    def calculate_metrics(self, predicted_results_dir, cutoff, bindingSite_dataframe):

        """This function compares the predicted binding sites at a given cutoff against
        the known binding sites, and returns the accuracy, precision, true positive rate, and
        false positive rate (in that order). Only proteins in the known binding sites dataframe
        are included."""

        #Proteins that have known binding sites (only these are evaluated)

        known_proteins = set(bindingSite_dataframe["protid"])

        #Predicted positives: residues with Prob >= cutoff, restricted to proteins with known sites

        predictions = self.load_data(predicted_results_dir, cutoff)
        predictions = predictions[predictions["protid"].isin(known_proteins)]

        #Build set of (protid, site) pairs so predictions and known sites can be compared directly.
        #predict.py numbers residues from 0, while the binding site file numbers them from 1, so add 1 to each
        #predicted Index

        predicted_sites = set(zip(predictions["protid"], predictions["Index"]))
        known_sites = set(zip(bindingSite_dataframe["protid"], bindingSite_dataframe["binding_site"]))

        #Confusion matrix counts

        #Predicted and known

        tp = len(predicted_sites & known_sites)

        #Predicted but not known

        fp = len(predicted_sites - known_sites)

        #Known but not predicted

        fn = len(known_sites - predicted_sites)

        #Total residues across the evaluated proteins (one seq_length per protein)

        total_residues = bindingSite_dataframe.drop_duplicates("protid")["seq_length"].sum()

        #Everything else: neither predicted nor known

        tn = total_residues - tp - fp - fn

        #Metrics

        accuracy = (tp + tn) / total_residues

        # Precision

        precision = 0.0

        if (tp + fp) > 0:

            precision = tp / (tp + fp)

       # tpr

        tpr = 0.0

        if (tp + fn) > 0:

            tpr = tp / (tp + fn)

        #fpr

        fpr = 0.0

        if (fp + tn) > 0:

            fpr = fp / (fp + tn)

        return accuracy, precision, tpr, fpr


def main():

    analysis = AnalyzePredictions()

    cutoff_data = analysis.load_data("predict_results", 0.5)

    freq = {}

    for _, row in cutoff_data.iterrows():

        if row["AA"] not in freq:

            freq[row["AA"]] = 1

        else:

            freq[row["AA"]] += 1

    plt.figure(figsize=(8, 5))
    plt.bar(list(freq.keys()), list(freq.values()))
    plt.title("Predicted ATP-binding residues by amino acid (cutoff = 0.5)")
    plt.xlabel("Amino acid")
    plt.ylabel("Frequency")
    plt.savefig(os.path.join("outputs", "histogram.png"), dpi=150, bbox_inches="tight")
    plt.close()

    #Load known binding site

    bindingSite_df = analysis.get_bindingSite_labels("binding_sites.csv")

    #Evaluate the predictions at 11 evenly spaced cutoffs: 0.0, 0.1, ..., 1.0

    cutoffs = np.linspace(0, 1, 11)

    tprs = []
    fprs = []

    for cutoff in cutoffs:

        accuracy, precision, tpr, fpr = analysis.calculate_metrics("predict_results", cutoff, bindingSite_df)
        tprs.append(tpr)
        fprs.append(fpr)

    #Plot the ROC curve

    plt.figure(figsize=(6,6))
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
