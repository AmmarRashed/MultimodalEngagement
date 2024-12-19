import argparse
import os
from collections import defaultdict
from enum import Enum
from pathlib import Path
from queue import Queue
from typing import List, Optional, Dict, Set, Tuple

import numpy as np
import pandas as pd


class SplitMode(Enum):
    ALL_DATA = "all_data"
    HOLDOUT = "holdout"


def get_participant_data(root_dir):
    # Load and preprocess data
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
    data = pd.DataFrame(data)
    return data


def get_participant_class_distribution(data: pd.DataFrame) -> Dict[str, Set[int]]:
    """Get the set of classes each participant has"""
    distribution = defaultdict(set)
    for _, row in data.iterrows():
        distribution[row['ParticipantId']].add(row['Label'])
    return distribution


def get_class_counts(participant_ids: List[str], data: pd.DataFrame) -> Dict[int, int]:
    """Count samples per class for given participants"""
    subset = data[data['ParticipantId'].isin(participant_ids)]
    return subset['Label'].value_counts().to_dict()


def categorize_participants(data: pd.DataFrame) -> Tuple[List[str], List[str]]:
    """Split participants into those with both labels and those with only positive"""
    distribution = get_participant_class_distribution(data)
    both_labels = []
    positive_only = []

    for pid, labels in distribution.items():
        if len(labels) == 2:
            both_labels.append(pid)
        elif 1 in labels:
            positive_only.append(pid)

    return both_labels, positive_only


def create_participant_queues(both_labels: List[str], positive_only: List[str],
                              excluded: Set[str] = set()) -> Tuple[Queue, Queue]:
    """Create queues for participants not in excluded set"""
    both_queue = Queue()
    pos_queue = Queue()

    for p in both_labels:
        if p not in excluded:
            both_queue.put(p)
    for p in positive_only:
        if p not in excluded:
            pos_queue.put(p)

    return both_queue, pos_queue


def build_balanced_set(size: int, both_queue: Queue, pos_queue: Queue,
                       min_per_class: int, data: pd.DataFrame) -> List[str]:
    """Build a participant set meeting size and class requirements"""
    selected = []
    class_counts = {0: 0, 1: 0}

    while len(selected) < size or class_counts[0] < min_per_class or class_counts[1] < min_per_class:
        if class_counts[0] < min_per_class and not both_queue.empty():
            selected.append(both_queue.get())
        elif len(selected) < size and not pos_queue.empty():
            selected.append(pos_queue.get())
        elif not both_queue.empty():
            selected.append(both_queue.get())
        else:
            break

        class_counts = get_class_counts(selected, data)

    return selected


def create_splits(data: pd.DataFrame, k: int, min_per_class: int,
                  mode: SplitMode, holdout_participants: Optional[List[str]] = None,
                  random_state: Optional[int] = None) -> List[Dict[str, List[str]]]:
    """Create splits using queue-based approach"""
    rng = np.random.RandomState(random_state)
    both_labels, positive_only = categorize_participants(data)

    # Shuffle participants
    rng.shuffle(both_labels)
    rng.shuffle(positive_only)

    splits = []
    if mode == SplitMode.HOLDOUT:
        remaining_both = [p for p in both_labels if p not in holdout_participants]
        remaining_pos = [p for p in positive_only if p not in holdout_participants]

        # Track validation coverage
        not_in_validation = set(remaining_both + remaining_pos)

        while not_in_validation:
            both_queue, pos_queue = create_participant_queues(
                remaining_both, remaining_pos,
                excluded=set(remaining_both + remaining_pos) - not_in_validation
            )

            val_participants = build_balanced_set(k, both_queue, pos_queue, min_per_class, data)
            if not val_participants:
                break

            not_in_validation.difference_update(val_participants)
            train_participants = [p for p in (remaining_both + remaining_pos)
                                  if p not in val_participants]

            splits.append({
                'train': train_participants,
                'validation': val_participants,
                'test': holdout_participants
            })
    else:  # ALL_DATA mode
        not_in_validation = set(both_labels + positive_only)
        not_in_test = set(both_labels + positive_only)

        while not_in_validation or not_in_test:
            # Handle validation set
            if not_in_validation:
                both_queue, pos_queue = create_participant_queues(
                    both_labels, positive_only,
                    excluded=set(both_labels + positive_only) - not_in_validation
                )
                val_participants = build_balanced_set(k, both_queue, pos_queue, min_per_class, data)
                if not val_participants:
                    break
                not_in_validation.difference_update(val_participants)
            else:
                val_participants = []

            # Handle test set
            if not_in_test:
                remaining = [p for p in (both_labels + positive_only) if p not in val_participants]
                both_queue, pos_queue = create_participant_queues(
                    [p for p in both_labels if p in remaining],
                    [p for p in positive_only if p in remaining],
                    excluded=set(remaining) - not_in_test
                )
                test_participants = build_balanced_set(k, both_queue, pos_queue, min_per_class, data)
                if not test_participants:
                    break
                not_in_test.difference_update(test_participants)
            else:
                test_participants = []

            if val_participants and test_participants:
                train_participants = [p for p in (both_labels + positive_only)
                                      if p not in val_participants and p not in test_participants]
                splits.append({
                    'train': train_participants,
                    'validation': val_participants,
                    'test': test_participants
                })

    return splits


def main():
    parser = argparse.ArgumentParser(description='Generate dataset splits')
    parser.add_argument('--root_dir', required=True, help='Root directory of the dataset')
    parser.add_argument('--output_dir', required=True, help='Output directory for split files')
    parser.add_argument('--mode', type=SplitMode, choices=list(SplitMode),
                        required=True, help='Splitting mode')
    parser.add_argument('--k', type=int, required=True,
                        help='Number of participants in validation/test sets')
    parser.add_argument('--min_per_class', type=int, default=3,
                        help='Minimum number of samples per class in validation/test sets')
    parser.add_argument('--holdout_participants', nargs='+',
                        help='Participants to hold out (required for holdout mode)')
    parser.add_argument('--random_state', type=int, help='Random seed for reproducibility')

    args = parser.parse_args()

    data = get_participant_data(args.root_dir)

    # Validate arguments
    if args.mode == SplitMode.HOLDOUT and not args.holdout_participants:
        raise ValueError("holdout_participants is required for holdout mode")

    # Create splits
    splits = create_splits(
        data=data,
        k=args.k,
        min_per_class=args.min_per_class,
        mode=args.mode,
        holdout_participants=args.holdout_participants,
        random_state=args.random_state
    )

    if not splits:
        raise ValueError("Could not create any valid splits")

    # Save splits
    os.makedirs(args.output_dir, exist_ok=True)
    for fold_idx, split in enumerate(splits):
        split_data = []
        for split_type, participants in split.items():
            split_data.extend([
                {'ParticipantId': p, 'Split': split_type}
                for p in participants
            ])
        split_df = pd.DataFrame(split_data)
        split_df.to_csv(os.path.join(args.output_dir, f'{fold_idx}.csv'), index=False)


if __name__ == '__main__':
    main()
