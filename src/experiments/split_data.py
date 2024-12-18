import argparse
import os
from collections import defaultdict
from enum import Enum
from pathlib import Path
from typing import List, Optional, Dict

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold


class SplitMode(Enum):
    NORMAL = "normal"
    HOLDOUT_SINGLE = "holdout_single"
    HOLDOUT_CV = "holdout_cv"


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

    Returns:
        Dict[str, Dict[int, int]]: Mapping of participant ID to their class distribution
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


def find_valid_participant_split(
        participants: List[str],
        size: int,
        class_counts: Dict[str, Dict[int, int]],
        min_videos_per_class: int = 3,
        max_attempts: int = 100,
        random_state: Optional[int] = None
) -> Optional[List[str]]:
    """
    Find a valid subset of participants that meets class coverage requirements.
    """
    rng = np.random.RandomState(random_state)

    for _ in range(max_attempts):
        selected = list(rng.choice(participants, size=size, replace=False))
        if has_minimum_class_coverage(selected, class_counts, min_videos_per_class):
            return selected

    return None


def create_split(
        data: pd.DataFrame,
        test_size: int,
        val_size: int,
        min_videos_per_class: int = 3,
        test_participants: Optional[List[str]] = None,
        random_state: Optional[int] = None
) -> Optional[Dict[str, List[str]]]:
    """
    Create a single train/val/test split ensuring class coverage.
    """
    class_counts = get_participant_class_counts(data)
    all_participants = list(data['ParticipantId'].unique())

    if test_participants is not None:
        if not has_minimum_class_coverage(test_participants, class_counts, min_videos_per_class):
            raise ValueError("Provided test participants don't meet class coverage requirements")
        remaining_participants = list(set(all_participants) - set(test_participants))
    else:
        test_participants = find_valid_participant_split(
            all_participants, test_size, class_counts,
            min_videos_per_class, random_state=random_state
        )
        if test_participants is None:
            return None
        remaining_participants = list(set(all_participants) - set(test_participants))

    # Find validation set
    val_participants = find_valid_participant_split(
        remaining_participants, val_size, class_counts,
        min_videos_per_class, random_state=random_state
    )
    if val_participants is None:
        return None

    train_participants = list(set(remaining_participants) - set(val_participants))

    return {
        'train': train_participants,
        'validation': val_participants,
        'test': test_participants
    }


def create_holdout_splits(
        data: pd.DataFrame,
        holdout_participants: List[str],
        val_size: int,
        min_videos_per_class: int = 3,
        is_cv: bool = False,
        random_state: Optional[int] = None
) -> List[Dict[str, List[str]]]:
    """
    Create splits after holding out specific participants.
    """
    class_counts = get_participant_class_counts(data)

    # Verify holdout set has required class coverage
    if not has_minimum_class_coverage(holdout_participants, class_counts, min_videos_per_class):
        raise ValueError("Holdout set doesn't meet class coverage requirements")

    # Get remaining participants
    all_participants = set(data['ParticipantId'].unique())
    remaining_participants = list(all_participants - set(holdout_participants))

    if not is_cv:
        # Single split
        val_participants = find_valid_participant_split(
            remaining_participants, val_size, class_counts,
            min_videos_per_class, random_state=random_state
        )
        if val_participants is None:
            raise ValueError("Couldn't find valid validation set")

        train_participants = list(set(remaining_participants) - set(val_participants))
        return [{
            'train': train_participants,
            'validation': val_participants,
            'test': holdout_participants
        }]
    else:
        # Calculate number of folds based on validation size
        n_folds = len(remaining_participants) // val_size
        splits = []

        # Use GroupKFold to get initial splits
        gkf = GroupKFold(n_splits=n_folds)
        temp_data = pd.DataFrame({'ParticipantId': remaining_participants})

        for train_idx, val_idx in gkf.split(temp_data, groups=temp_data['ParticipantId']):
            val_candidates = [remaining_participants[i] for i in val_idx]

            # Verify validation set meets requirements
            if has_minimum_class_coverage(val_candidates, class_counts, min_videos_per_class):
                train_participants = [remaining_participants[i] for i in train_idx]
                splits.append({
                    'train': train_participants,
                    'validation': val_candidates,
                    'holdout': holdout_participants
                })

        if not splits:
            raise ValueError("Couldn't create any valid CV splits")

        return splits


def main():
    parser = argparse.ArgumentParser(description='Generate dataset splits')
    parser.add_argument('--root_dir', required=True, help='Root directory of the dataset')
    parser.add_argument('--output_dir', required=True, help='Output directory for split files')
    parser.add_argument('--mode', type=SplitMode, choices=list(SplitMode),
                        default=SplitMode.NORMAL, help='Splitting mode')
    parser.add_argument('--test_size', type=int, help='Number of participants in test set')
    parser.add_argument('--val_size', type=int, required=True, help='Number of participants in validation set')
    parser.add_argument('--min_videos_per_class', type=int, default=3,
                        help='Minimum number of videos per class in validation/test sets')
    parser.add_argument('--test_participants', nargs='+', help='Specific participants for test set')
    parser.add_argument('--holdout_participants', nargs='+', help='Participants to hold out')
    parser.add_argument('--random_state', type=int, help='Random seed for reproducibility')

    args = parser.parse_args()

    # Get participant data
    data = get_participant_data(args.root_dir)

    if args.mode == SplitMode.NORMAL:
        if args.test_size is None:
            raise ValueError("test_size is required for normal mode")

        if args.test_participants:
            split = create_split(
                data,
                args.test_size,
                args.val_size,
                args.min_videos_per_class,
                test_participants=args.test_participants,
                random_state=args.random_state
            )
            if split is None:
                raise ValueError("Couldn't create valid split")
            save_splits([split], args.output_dir)
        else:
            # Try to create valid splits
            splits = []
            n_participants = len(data['ParticipantId'].unique())
            n_folds = n_participants // args.test_size

            for fold in range(n_folds):
                split = create_split(
                    data,
                    args.test_size,
                    args.val_size,
                    args.min_videos_per_class,
                    random_state=args.random_state + fold if args.random_state else None
                )
                if split:
                    splits.append(split)

            if not splits:
                raise ValueError("Couldn't create any valid splits")

            save_splits(splits, args.output_dir)

    elif args.mode in [SplitMode.HOLDOUT_SINGLE, SplitMode.HOLDOUT_CV]:
        if not args.holdout_participants:
            raise ValueError("holdout_participants is required for holdout modes")

        splits = create_holdout_splits(
            data,
            args.holdout_participants,
            args.val_size,
            args.min_videos_per_class,
            is_cv=(args.mode == SplitMode.HOLDOUT_CV),
            random_state=args.random_state
        )

        save_splits(splits, args.output_dir)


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


if __name__ == '__main__':
    """
    Example Usage:
    
    python split_data.py \
    --root_dir /path/to/dataset \
    --output_dir /path/to/output \
    --mode normal \
    --test_size 5 \
    --val_size 5 \
    --min_videos_per_class 3 \
    --random_state 42
    
    python split_data.py \
    --root_dir /path/to/dataset \
    --output_dir /path/to/output \
    --mode holdout_cv \
    --val_size 3 \
    --min_videos_per_class 3 \
    --holdout_participants P1 P2 P3 P4 P5 \
    --random_state 42
    """
    main()
