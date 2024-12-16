import json
import os
from pathlib import Path

import pandas as pd
from IPython import display


class Paths:
    """Utility class for accessing paths"""

    def __init__(self, config_path: str):
        self.config_path = Path(config_path)
        with open(self.config_path) as f:
            self.paths = json.load(f)

    def __getitem__(self, key):
        """Allow dictionary-style access to paths"""
        return Path(self.paths[key])

    def __getattr__(self, name):
        """Allow attribute-style access to paths"""
        try:
            return Path(self.paths[name])
        except KeyError:
            raise AttributeError(f"No path found for '{name}'")


def combine_avg_std_tables_latex(avg_df, std_df, stack=False):
    print(f"Accuracy: {avg_df['accuracy'].iloc[0]} ± {std_df['accuracy'].iloc[0]}")
    new_df = dict()
    for k in avg_df:
        new_df[k] = avg_df[k].round(2).astype(str) + u" \u00B1 " + std_df[k].round(2).astype(str)
    new_df = pd.DataFrame(new_df).loc[["precision", "recall", "f1-score", "support"]]
    new_df = new_df[["0", "1", "macro avg"]].rename(columns={"0": "Low", "1": "High", "macro avg": "Avg."})
    if stack:
        return new_df.transpose().stack().to_frame().transpose()
    return new_df


def show_results(root, combine=True, stack=False):
    """
    Go over result tables in an experiments results root, and displays them in a jupyter notebook
    """
    results = pd.concat([
        pd.read_csv(os.path.join(root, f)).rename(columns={"Unnamed: 0": "metric"})
        for f in os.listdir(root) if f.endswith('.csv')
    ])
    # Average Results
    mean = results.groupby("metric").mean().loc[["precision", "recall", "f1-score", "support"], :]

    # Standard Deviation
    std = results.groupby("metric").std().loc[["precision", "recall", "f1-score", "support"], :]
    if combine:
        return combine_avg_std_tables_latex(mean, std, stack)
    print("Mean")
    display(mean)
    print("STD")
    display(std)
    return mean, std
