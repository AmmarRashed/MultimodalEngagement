import argparse
import os
from collections import defaultdict
from enum import Enum
from pathlib import Path
from typing import List, Optional, Dict, Set

import numpy as np
import pandas as pd


class SplitMode(Enum):
    ALL_DATA = "all_data"
    HOLDOUT = "holdout"


def get_participant_data(root_dir: str) -> pd.DataFrame:
    """
    Scan the root directory and create a DataFrame with participant information.
    """
    data = []
    root = Path(root_dir)

    for participant_dir in root.glob("*"):
        if not participant_dir.is_dir():
            continue

        participant_id = participant_dir.name

        for video_file in participant_dir.glob("*.npz"):
            filename_parts = video_file.stem.split('_')
            label = int(filename_parts[2])

            if label != 2:  # Ignore neutral class
                binary_label = 1 if label > 2 else 0
                data.append({
                    'ParticipantId': participant_id,
                    'Label': binary_label,
                    'VideoPath': str(video_file)
                })

    return pd.DataFrame(data)


def get_participant_class_counts(data: pd.DataFrame) -> Dict[str, Dict[int, int]]:
    """
    Get the number of videos per class for each participant.
    """
    counts = defaultdict(lambda: defaultdict(int))
    for _, row in data.iterrows():
        counts[row['ParticipantId']][row['Label']] += 1
    return counts


def has_minimum_class_coverage(
        participant_ids: List[str],
        class_counts: Dict[str, Dict[int, int]],
        min_videos_per_class: int = 3
) -> bool:
    """
    Check if a set of participants has minimum required videos for each class.
    """
    total_counts = defaultdict(int)
    for pid in participant_ids:
        for label, count in class_counts[pid].items():
            total_counts[label] += count

    return all(count >= min_videos_per_class for count in total_counts.values())


def find_valid_group_with_coverage(
        available_participants: List[str],
        size: int,
        class_counts: Dict[str, Dict[int, int]],
        min_videos_per_class: int,
        excluded_participants: Set[str] = set(),
        max_attempts: int = 1000,
        random_state: Optional[int] = None
) -> Optional[List[str]]:
    """
    Find a valid group of participants meeting class coverage requirements.
    If necessary, will include participants from excluded_participants to meet class requirements.
    """
    rng = np.random.RandomState(random_state)

    # First try without using excluded participants
    valid_participants = [p for p in available_participants if p not in excluded_participants]
    if len(valid_participants) >= size:
        for _ in range(max_attempts):
            selected = list(rng.choice(valid_participants, size=size, replace=False))
            if has_minimum_class_coverage(selected, class_counts, min_videos_per_class):
                return selected

    # If necessary, try including excluded participants
    all_participants = available_participants.copy()
    for _ in range(max_attempts):
        selected = list(rng.choice(all_participants, size=size, replace=False))
        if has_minimum_class_coverage(selected, class_counts, min_videos_per_class):
            return selected

    return None


def create_all_data_splits(
        data: pd.DataFrame,
        k: int,
        min_videos_per_class: int,
        random_state: Optional[int] = None
) -> List[Dict[str, List[str]]]:
    """
    Create splits using all data, ensuring each participant appears in validation and test sets.
    """
    class_counts = get_participant_class_counts(data)
    all_participants = list(data['ParticipantId'].unique())
    n_participants = len(all_participants)
    rng = np.random.RandomState(random_state)

    # Track participants that haven't been in validation/test sets
    not_in_validation = set(all_participants)
    not_in_test = set(all_participants)

    splits = []
    max_folds = (n_participants - 2 * k + 1)  # Ensure we have enough participants for train set

    for fold in range(max_folds):
        # Prioritize participants that haven't been in validation set
        val_participants = find_valid_group_with_coverage(
            all_participants, k, class_counts, min_videos_per_class,
            excluded_participants=set(all_participants) - not_in_validation,
            random_state=rng.randint(0, 1000000)
        )

        if val_participants is None:
            break

        # Update tracking sets
        not_in_validation.difference_update(val_participants)

        # For test set, prioritize participants that haven't been in test set
        remaining = [p for p in all_participants if p not in val_participants]
        test_participants = find_valid_group_with_coverage(
            remaining, k, class_counts, min_videos_per_class,
            excluded_participants=set(remaining) - not_in_test,
            random_state=rng.randint(0, 1000000)
        )

        if test_participants is None:
            break

        # Update tracking sets
        not_in_test.difference_update(test_participants)

        # Training set is all remaining participants
        train_participants = [p for p in all_participants
                              if p not in val_participants and p not in test_participants]

        splits.append({
            'train': train_participants,
            'validation': val_participants,
            'test': test_participants
        })

        # If all participants have been in both validation and test sets, we can stop
        if not not_in_validation and not not_in_test:
            break

    return splits


def create_holdout_splits(
        data: pd.DataFrame,
        holdout_participants: List[str],
        k: int,
        min_videos_per_class: int,
        random_state: Optional[int] = None
) -> List[Dict[str, List[str]]]:
    """
    Create splits with fixed holdout test set and rotating validation sets.
    """
    class_counts = get_participant_class_counts(data)

    # Verify holdout set has required class coverage
    if not has_minimum_class_coverage(holdout_participants, class_counts, min_videos_per_class):
        raise ValueError("Holdout set doesn't meet class coverage requirements")

    # Get remaining participants for train/validation
    all_participants = set(data['ParticipantId'].unique())
    remaining_participants = list(all_participants - set(holdout_participants))

    # Track participants that haven't been in validation set
    not_in_validation = set(remaining_participants)
    splits = []

    # Calculate maximum number of folds possible
    n_remaining = len(remaining_participants)
    max_folds = n_remaining // k

    for fold in range(max_folds):
        # Prioritize participants that haven't been in validation set
        val_participants = find_valid_group_with_coverage(
            remaining_participants, k, class_counts, min_videos_per_class,
            excluded_participants=set(remaining_participants) - not_in_validation,
            random_state=random_state + fold if random_state else None
        )

        if val_participants is None:
            break

        # Update tracking set
        not_in_validation.difference_update(val_participants)

        # Training set is all remaining participants not in validation
        train_participants = [p for p in remaining_participants if p not in val_participants]

        splits.append({
            'train': train_participants,
            'validation': val_participants,
            'test': holdout_participants
        })

        # If all participants have been in validation set, we can stop
        if not not_in_validation:
            break

    return splits


def save_splits(splits: List[Dict[str, List[str]]], output_dir: str) -> None:
    """
    Save splits to CSV files.
    """
    os.makedirs(output_dir, exist_ok=True)

    for fold_idx, split in enumerate(splits):
        split_data = []
        for split_type, participants in split.items():
            split_data.extend([
                {'ParticipantId': p, 'Split': split_type}
                for p in participants
            ])

        split_df = pd.DataFrame(split_data)
        split_df.to_csv(
            os.path.join(output_dir, f'{fold_idx}.csv'),
            index=False
        )


def main():
    parser = argparse.ArgumentParser(description='Generate dataset splits')
    parser.add_argument('--root_dir', required=True, help='Root directory of the dataset')
    parser.add_argument('--output_dir', required=True, help='Output directory for split files')
    parser.add_argument('--mode', type=SplitMode, choices=list(SplitMode),
                        required=True, help='Splitting mode')
    parser.add_argument('--k', type=int, required=True,
                        help='Number of participants in validation/test sets')
    parser.add_argument('--min_videos_per_class', type=int, default=3,
                        help='Minimum number of videos per class in validation/test sets')
    parser.add_argument('--holdout_participants', nargs='+',
                        help='Participants to hold out (required for holdout mode)')
    parser.add_argument('--random_state', type=int, help='Random seed for reproducibility')

    args = parser.parse_args()

    # Get participant data
    data = get_participant_data(args.root_dir)

    if args.mode == SplitMode.ALL_DATA:
        splits = create_all_data_splits(
            data,
            args.k,
            args.min_videos_per_class,
            args.random_state
        )
    else:  # HOLDOUT mode
        if not args.holdout_participants:
            raise ValueError("holdout_participants is required for holdout mode")

        splits = create_holdout_splits(
            data,
            args.holdout_participants,
            args.k,
            args.min_videos_per_class,
            args.random_state
        )

    if not splits:
        raise ValueError("Could not create any valid splits")

    save_splits(splits, args.output_dir)


if __name__ == '__main__':
    """
    Example Usage:

    # All-data mode
    python split_data.py \
        --root_dir /path/to/dataset \
        --output_dir /path/to/output \
        --mode all_data \
        --k 5 \
        --min_videos_per_class 3 \
        --random_state 42

    # Holdout mode
    python split_data.py \
        --root_dir /path/to/dataset \
        --output_dir /path/to/output \
        --mode holdout \
        --k 5 \
        --min_videos_per_class 3 \
        --holdout_participants P1 P2 P3 P4 P5 \
        --random_state 42
    """
    main()
