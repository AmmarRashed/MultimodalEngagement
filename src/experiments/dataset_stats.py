from pathlib import Path
from typing import Dict

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


class DatasetAnalyzer:
    def __init__(self, dataset_root: str, splits_root: str):
        """
        Initialize dataset analyzer.

        Args:
            dataset_root: Root directory containing the dataset
            splits_root: Directory containing split CSV files
        """
        self.dataset_root = Path(dataset_root)
        self.splits_root = Path(splits_root)
        self.data_df = self._load_dataset()
        self.splits = self._load_splits()

    def _load_dataset(self) -> pd.DataFrame:
        """Load the entire dataset into a DataFrame."""
        data = []
        for participant_dir in self.dataset_root.glob("*"):
            if not participant_dir.is_dir():
                continue

            participant_id = participant_dir.name

            for video_file in participant_dir.glob("*.npz"):
                filename_parts = video_file.stem.split('_')
                label = int(filename_parts[2])

                if label != 2:  # Ignore neutral class
                    binary_label = 1 if label > 2 else 0
                    data.append({
                        'ParticipantId': int(participant_id),
                        'VideoId': filename_parts[1],
                        'Label': binary_label,
                        'VideoPath': str(video_file)
                    })

        return pd.DataFrame(data)

    def _load_splits(self) -> Dict[int, pd.DataFrame]:
        """Load all split files into a dictionary."""
        splits = {}
        for split_file in self.splits_root.glob("*.csv"):
            fold = int(split_file.stem)
            splits[fold] = pd.read_csv(split_file)
        return splits

    def get_fold_stats(self, fold: int) -> pd.DataFrame:
        """
        Get detailed statistics for a specific fold.

        Returns DataFrame with columns:
        - Split (train/val/test)
        - NumParticipants
        - NumVideos
        - NumClass0
        - NumClass1
        - Class0Ratio
        - Class1Ratio
        """
        split_df = self.splits[fold]
        stats = []

        for split_type in split_df['Split'].unique():
            participants = split_df[split_df['Split'] == split_type]['ParticipantId']
            split_data = self.data_df[self.data_df['ParticipantId'].isin(participants)]

            class_counts = split_data['Label'].value_counts()
            total_videos = len(split_data)

            stats.append({
                'Fold': fold,
                'Split': split_type,
                'NumParticipants': len(participants),
                'NumVideos': total_videos,
                'NumClass0': class_counts.get(0, 0),
                'NumClass1': class_counts.get(1, 0),
                'Class0Ratio': class_counts.get(0, 0) / total_videos if total_videos > 0 else 0,
                'Class1Ratio': class_counts.get(1, 0) / total_videos if total_videos > 0 else 0
            })

        return pd.DataFrame(stats)

    def get_all_fold_stats(self) -> pd.DataFrame:
        """Get statistics for all folds combined."""
        all_stats = []
        for fold in self.splits.keys():
            fold_stats = self.get_fold_stats(fold)
            all_stats.append(fold_stats)

        return pd.concat(all_stats, ignore_index=True)

    def get_participant_class_distribution(self) -> pd.DataFrame:
        """
        Calculate class distribution statistics per participant.

        Returns DataFrame with columns:
        - ParticipantId
        - NumVideos
        - NumClass0
        - NumClass1
        - Class1Ratio
        """
        stats = []
        for participant_id, participant_data in self.data_df.groupby('ParticipantId'):
            class_counts = participant_data['Label'].value_counts()
            total_videos = len(participant_data)

            stats.append({
                'ParticipantId': participant_id,
                'NumVideos': total_videos,
                'NumClass0': class_counts.get(0, 0),
                'NumClass1': class_counts.get(1, 0),
                'Class1Ratio': class_counts.get(1, 0) / total_videos if total_videos > 0 else 0
            })

        return pd.DataFrame(stats)

    def get_class_distribution_summary(self) -> pd.DataFrame:
        """
        Get summary statistics of class distribution across participants.
        """
        participant_dist = self.get_participant_class_distribution()

        return pd.DataFrame({
            'Metric': ['Mean', 'Std', 'Min', 'Max', 'Median'],
            'NumVideos': [
                participant_dist['NumVideos'].mean(),
                participant_dist['NumVideos'].std(),
                participant_dist['NumVideos'].min(),
                participant_dist['NumVideos'].max(),
                participant_dist['NumVideos'].median()
            ],
            'Class1Ratio': [
                participant_dist['Class1Ratio'].mean(),
                participant_dist['Class1Ratio'].std(),
                participant_dist['Class1Ratio'].min(),
                participant_dist['Class1Ratio'].max(),
                participant_dist['Class1Ratio'].median()
            ]
        })

    def plot_fold_distributions(self) -> plt.Figure:
        """Plot class distributions across folds."""
        stats = self.get_all_fold_stats()

        fig, axes = plt.subplots(1, 2, figsize=(15, 5))

        # Plot number of videos
        sns.barplot(
            data=stats,
            x='Fold',
            y='NumVideos',
            hue='Split',
            ax=axes[0]
        )
        axes[0].set_title('Number of Videos per Split')
        axes[0].set_ylabel('Number of Videos')

        # Plot class ratios
        sns.barplot(
            data=stats,
            x='Fold',
            y='Class1Ratio',
            hue='Split',
            ax=axes[1]
        )
        axes[1].set_title('Positive Class Ratio per Split')
        axes[1].set_ylabel('Ratio of Positive Class')

        plt.tight_layout()
        return fig

    def plot_participant_distributions(self) -> plt.Figure:
        """Plot participant-wise distributions."""
        participant_dist = self.get_participant_class_distribution()

        fig, axes = plt.subplots(1, 2, figsize=(15, 5))

        # Plot distribution of number of videos
        sns.histplot(
            data=participant_dist,
            x='NumVideos',
            ax=axes[0]
        )
        axes[0].set_title('Distribution of Videos per Participant')

        # Plot distribution of positive class ratio
        sns.histplot(
            data=participant_dist,
            x='Class1Ratio',
            ax=axes[1]
        )
        axes[1].set_title('Distribution of Positive Class Ratio')

        plt.tight_layout()
        return fig
