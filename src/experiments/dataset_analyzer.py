from collections import defaultdict
from pathlib import Path
from typing import Dict

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


class DatasetAnalyzer:
    def __init__(self, dataset_root: str, splits_root: str):
        self.dataset_root = Path(dataset_root)
        self.splits_root = Path(splits_root)
        self.data_df = self._load_dataset()
        self.splits = self._load_splits()

    def _load_dataset(self) -> pd.DataFrame:
        """Load all dataset information into a DataFrame."""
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

    def overall_statistics(self) -> pd.DataFrame:
        """Calculate overall dataset statistics."""
        stats = {
            'Total Participants': len(self.data_df['ParticipantId'].unique()),
            'Total Videos': len(self.data_df),
            'Class 0 Videos': sum(self.data_df['Label'] == 0),
            'Class 1 Videos': sum(self.data_df['Label'] == 1),
            'Class Distribution (% Class 1)': (sum(self.data_df['Label'] == 1) / len(self.data_df)) * 100
        }
        return pd.DataFrame([stats])

    def participant_statistics(self) -> pd.DataFrame:
        """Calculate participant-level statistics."""
        participant_stats = []

        for participant_id in self.data_df['ParticipantId'].unique():
            participant_data = self.data_df[self.data_df['ParticipantId'] == participant_id]

            stats = {
                'ParticipantId': participant_id,
                'Total Videos': len(participant_data),
                'Class 0 Videos': sum(participant_data['Label'] == 0),
                'Class 1 Videos': sum(participant_data['Label'] == 1),
                'Class Distribution (% Class 1)': (sum(participant_data['Label'] == 1) / len(participant_data)) * 100
            }
            participant_stats.append(stats)

        return pd.DataFrame(participant_stats)

    def split_statistics(self) -> Dict[str, pd.DataFrame]:
        """Calculate statistics for each split type across all folds."""
        split_stats = defaultdict(list)

        for fold, split_df in self.splits.items():
            for split_type in ['train', 'validation', 'test', 'holdout']:
                if split_type not in split_df['Split'].unique():
                    continue

                participants = split_df[split_df['Split'] == split_type]['ParticipantId']
                split_data = self.data_df[self.data_df['ParticipantId'].isin(participants)]

                stats = {
                    'Fold': fold,
                    'Participants': len(participants),
                    'Total Videos': len(split_data),
                    'Class 0 Videos': sum(split_data['Label'] == 0),
                    'Class 1 Videos': sum(split_data['Label'] == 1),
                    'Class Distribution (% Class 1)': (sum(split_data['Label'] == 1) / len(split_data)) * 100
                }
                split_stats[split_type].append(stats)

        return {split_type: pd.DataFrame(stats_list)
                for split_type, stats_list in split_stats.items()}

    def visualize_overall_distribution(self) -> plt.Figure:
        """Create visualization of overall class distribution."""
        fig, ax = plt.subplots(figsize=(10, 6))

        class_counts = self.data_df['Label'].value_counts()
        sns.barplot(x=class_counts.index, y=class_counts.values, ax=ax)

        ax.set_title('Overall Class Distribution')
        ax.set_xlabel('Class')
        ax.set_ylabel('Number of Videos')

        return fig

    def visualize_participant_distributions(self) -> plt.Figure:
        """Create visualization of per-participant class distributions."""
        participant_stats = self.participant_statistics()

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))

        # Videos per participant
        sns.histplot(data=participant_stats, x='Total Videos', ax=ax1)
        ax1.set_title('Distribution of Videos per Participant')

        # Class distribution per participant
        sns.histplot(data=participant_stats, x='Class Distribution (% Class 1)', ax=ax2)
        ax2.set_title('Distribution of Class 1 Percentage per Participant')

        plt.tight_layout()
        return fig

    def visualize_split_distributions(self) -> plt.Figure:
        """Create visualization of class distributions across splits side by side."""
        split_stats = self.split_statistics()

        # Combine all split data into one DataFrame for easier plotting
        plot_data = []
        for split_type, stats in split_stats.items():
            if not stats.empty:
                stats['Split'] = split_type.capitalize()
                plot_data.append(stats)

        if not plot_data:
            raise ValueError("No split data available")

        combined_data = pd.concat(plot_data)

        # Create the plot
        fig, ax = plt.subplots(figsize=(12, 6))

        # Create boxplot
        sns.boxplot(data=combined_data, x='Split', y='Class Distribution (% Class 1)', ax=ax)

        # Add individual points for better distribution visualization
        sns.stripplot(data=combined_data, x='Split', y='Class Distribution (% Class 1)',
                      color='red', alpha=0.3, size=4, ax=ax)

        # Add mean and std annotations
        for i, split_type in enumerate(combined_data['Split'].unique()):
            split_data = combined_data[combined_data['Split'] == split_type]
            mean_val = split_data['Class Distribution (% Class 1)'].mean()
            std_val = split_data['Class Distribution (% Class 1)'].std()

            ax.text(i, ax.get_ylim()[1], f'μ={mean_val:.1f}%\nσ=±{std_val:.1f}%',
                    horizontalalignment='center', verticalalignment='bottom')

        ax.set_title('Class Distribution Across Splits', pad=30)
        ax.set_ylabel('Class 1 Percentage (%)')

        plt.tight_layout()
        return fig

    def analyze_fold_splits(self) -> Dict[str, pd.DataFrame]:
        """Analyze class distribution for each split in each fold."""
        fold_stats = defaultdict(list)

        for fold, split_df in self.splits.items():
            for split_type in split_df['Split'].unique():
                participants = split_df[split_df['Split'] == split_type]['ParticipantId']
                split_data = self.data_df[self.data_df['ParticipantId'].isin(participants)]

                stats = {
                    'Fold': fold,
                    'Split': split_type,
                    'Total': len(split_data),
                    'Class_0': sum(split_data['Label'] == 0),
                    'Class_1': sum(split_data['Label'] == 1),
                    'Class_0_Ratio': sum(split_data['Label'] == 0) / len(split_data),
                    'Class_1_Ratio': sum(split_data['Label'] == 1) / len(split_data)
                }
                fold_stats['detailed'].append(stats)

        detailed_df = pd.DataFrame(fold_stats['detailed'])

        # Calculate descriptive statistics for each metric grouped by split type
        metrics = ['Total', 'Class_0', 'Class_1', 'Class_0_Ratio', 'Class_1_Ratio']
        summary_stats = []

        for split_type in detailed_df['Split'].unique():
            split_data = detailed_df[detailed_df['Split'] == split_type]
            for metric in metrics:
                stats = split_data[metric].describe()
                summary_stats.append({
                    'Split': split_type,
                    'Metric': metric,
                    'Count': stats['count'],
                    'Mean': stats['mean'],
                    'Std': stats['std'],
                    'Min': stats['min'],
                    '25%': stats['25%'],
                    'Median': stats['50%'],
                    '75%': stats['75%'],
                    'Max': stats['max']
                })

        summary_df = pd.DataFrame(summary_stats)
        summary_df = summary_df.round(3)

        return {'detailed': detailed_df, 'summary': summary_df}

    def visualize_fold_splits(self) -> plt.Figure:
        """Create visualization of class distribution across folds and splits."""
        stats = self.analyze_fold_splits()['detailed']

        fig = plt.figure(figsize=(15, 10))
        gs = fig.add_gridspec(2, 2)

        # Sample counts boxplot
        ax1 = fig.add_subplot(gs[0, :])
        stats_melted = pd.melt(stats,
                               id_vars=['Fold', 'Split'],
                               value_vars=['Class_0', 'Class_1'],
                               var_name='Class', value_name='Count')
        sns.boxplot(data=stats_melted, x='Split', y='Count', hue='Class', ax=ax1)
        ax1.set_title('Sample Counts per Class Across Splits')

        # Class ratios boxplot
        ax2 = fig.add_subplot(gs[1, 0])
        sns.boxplot(data=stats, x='Split', y='Class_0_Ratio', ax=ax2)
        sns.stripplot(data=stats, x='Split', y='Class_0_Ratio',
                      color='red', alpha=0.3, size=4, ax=ax2)
        ax2.set_title('Class 0 Ratio Distribution')
        ax2.set_ylabel('Class 0 Ratio')

        ax3 = fig.add_subplot(gs[1, 1])
        sns.boxplot(data=stats, x='Split', y='Class_1_Ratio', ax=ax3)
        sns.stripplot(data=stats, x='Split', y='Class_1_Ratio',
                      color='red', alpha=0.3, size=4, ax=ax3)
        ax3.set_title('Class 1 Ratio Distribution')
        ax3.set_ylabel('Class 1 Ratio')

        plt.tight_layout()
        return fig

    def generate_summary_report(self) -> str:
        """Generate a text summary of key statistics."""
        overall_stats = self.overall_statistics().iloc[0]
        participant_stats = self.participant_statistics()
        split_stats = self.split_statistics()

        report = [
            "Dataset Summary Report",
            "===================\n",
            "Overall Statistics:",
            f"- Total Participants: {overall_stats['Total Participants']}",
            f"- Total Videos: {overall_stats['Total Videos']}",
            f"- Overall Class Distribution: {overall_stats['Class Distribution (% Class 1)']:.1f}% Class 1\n",

            "Participant Statistics:",
            f"- Videos per Participant: {participant_stats['Total Videos'].mean():.1f} ± {participant_stats['Total Videos'].std():.1f}",
            f"- Average Class 1 Percentage: {participant_stats['Class Distribution (% Class 1)'].mean():.1f}% ± {participant_stats['Class Distribution (% Class 1)'].std():.1f}%\n",

            "Split Statistics:"
        ]

        for split_type, stats in split_stats.items():
            if stats.empty:
                continue

            report.extend([
                f"\n{split_type.capitalize()} Split:",
                f"- Average Participants: {stats['Participants'].mean():.1f} ± {stats['Participants'].std():.1f}",
                f"- Average Videos: {stats['Total Videos'].mean():.1f} ± {stats['Total Videos'].std():.1f}",
                f"- Average Class 1 Percentage: {stats['Class Distribution (% Class 1)'].mean():.1f}% ± {stats['Class Distribution (% Class 1)'].std():.1f}%"
            ])

        return "\n".join(report)

def plot_with_error_bars(data: pd.DataFrame, x_col: str, y_col: str,
                         title: str) -> plt.Figure:
    """Helper function to create plots with error bars."""
    fig, ax = plt.subplots(figsize=(10, 6))

    means = data.groupby(x_col)[y_col].mean()
    sems = data.groupby(x_col)[y_col].sem()

    sns.barplot(x=means.index, y=means.values, ax=ax)
    ax.errorbar(x=range(len(means)), y=means.values,
                yerr=sems.values * 1.96, fmt='none', color='black',
                capsize=5)

    ax.set_title(title)
    ax.set_xlabel(x_col)
    ax.set_ylabel(y_col)

    return fig
