import argparse
import os
from collections import defaultdict
from pathlib import Path
from queue import Queue
from typing import List, Optional, Dict, Set, Tuple

import numpy as np
import pandas as pd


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
    return pd.DataFrame(data)


def get_participant_class_distribution(data: pd.DataFrame) -> Dict[str, Set[int]]:
    """Get the set of classes each participant has"""
    distribution = defaultdict(set)
    for _, row in data.iterrows():
        distribution[row['ParticipantId']].add(row['Label'])
    return distribution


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


def get_class_counts(participant_ids: List[str], data: pd.DataFrame) -> Dict[int, int]:
    """Count samples per class for given participants"""
    subset = data[data['ParticipantId'].isin(participant_ids)]
    return subset['Label'].value_counts().to_dict()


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


def create_outer_folds(data: pd.DataFrame, fold_size: int, min_per_class: int,
                       fixed_test_participants: Optional[List[str]] = None,
                       random_state: Optional[int] = None) -> List[List[str]]:
    """Create outer folds with balanced test sets"""
    rng = np.random.RandomState(random_state)
    both_labels, positive_only = categorize_participants(data)

    # Shuffle participants
    rng.shuffle(both_labels)
    rng.shuffle(positive_only)

    all_participants = set(both_labels + positive_only)
    test_fold_participants = []

    # Handle fixed test participants if provided
    if fixed_test_participants:
        if all(p in all_participants for p in fixed_test_participants):
            test_fold_participants.append(fixed_test_participants)
            all_participants.difference_update(fixed_test_participants)
        else:
            raise ValueError("Some fixed test participants not found in dataset")

    # Calculate number of full folds needed
    n_participants = len(all_participants)
    n_full_folds = n_participants // fold_size
    remainder = n_participants % fold_size

    # Create full-sized folds
    for _ in range(n_full_folds):
        both_queue, pos_queue = create_participant_queues(
            both_labels, positive_only,
            excluded=set(both_labels + positive_only) - all_participants
        )

        test_participants = build_balanced_set(fold_size, both_queue, pos_queue,
                                               min_per_class, data)
        if test_participants:
            test_fold_participants.append(test_participants)
            all_participants.difference_update(test_participants)

    # distribute the participants of the remainder fold onto other folds
    if remainder > 0 and all_participants:
        both_queue, pos_queue = create_participant_queues(
            both_labels, positive_only,
            excluded=set(both_labels + positive_only) - all_participants
        )

        remainder_participants = build_balanced_set(remainder, both_queue, pos_queue,
                                                    min_per_class, data)
        if remainder_participants:
            # Distribute remainder participants across existing non-fixed folds
            start_idx = 1 if fixed_test_participants else 0
            for i, participant in enumerate(remainder_participants):
                fold_idx = (i % (len(test_fold_participants) - start_idx)) + start_idx
                test_fold_participants[fold_idx].append(participant)

    return test_fold_participants


def create_inner_splits(data: pd.DataFrame, test_participants: List[str],
                        val_size: int, min_per_class: int,
                        random_state: Optional[int] = None) -> List[Dict[str, List[str]]]:
    """Create inner splits for a given outer fold"""
    from copy import deepcopy

    # Create splits using original function logic
    remaining_participants = [p for p in data['ParticipantId'].unique()
                              if p not in test_participants]

    both_labels, positive_only = categorize_participants(
        data[data['ParticipantId'].isin(remaining_participants)]
    )

    rng = np.random.RandomState(random_state)
    rng.shuffle(both_labels)
    rng.shuffle(positive_only)

    splits = []
    not_in_validation = set(both_labels + positive_only)

    # Calculate number of full folds needed
    n_participants = len(not_in_validation)
    n_full_folds = n_participants // val_size
    remainder = n_participants % val_size

    for _ in range(n_full_folds):
        both_queue, pos_queue = create_participant_queues(
            both_labels, positive_only,
            excluded=set(both_labels + positive_only) - not_in_validation
        )

        val_participants = build_balanced_set(val_size, both_queue, pos_queue,
                                              min_per_class, data)
        if val_participants:
            not_in_validation.difference_update(val_participants)
            train_participants = [p for p in (both_labels + positive_only)
                                  if p not in val_participants]

            splits.append({
                'train': train_participants,
                'validation': val_participants,
                'test': deepcopy(test_participants)  # Ensure independent copy
            })
    if remainder > 0 and not_in_validation:
        both_queue, pos_queue = create_participant_queues(
            both_labels, positive_only,
            excluded=set(both_labels + positive_only) - not_in_validation
        )

        remainder_participants = build_balanced_set(remainder, both_queue, pos_queue,
                                                    min_per_class, data)
        if remainder_participants:
            # Distribute remainder participants across existing validation folds
            for i, participant in enumerate(remainder_participants):
                fold_idx = i % len(splits)
                splits[fold_idx]['validation'].append(participant)
                # Update train set to exclude the new validation participant
                splits[fold_idx]['train'] = [p for p in splits[fold_idx]['train']
                                             if p != participant]

    return splits


def create_nested_cv_splits(data: pd.DataFrame, outer_fold_size: int,
                            inner_fold_size: int, min_per_class: int,
                            fixed_test_participants: Optional[List[str]] = None,
                            random_state: Optional[int] = None) -> Dict[int, List[Dict[str, List[str]]]]:
    """Create nested cross-validation splits"""
    # Create outer folds
    outer_test_sets = create_outer_folds(
        data=data,
        fold_size=outer_fold_size,
        min_per_class=min_per_class,
        fixed_test_participants=fixed_test_participants,
        random_state=random_state
    )

    if not outer_test_sets:
        raise ValueError("Could not create valid outer folds")

    # Create inner splits for each outer fold
    nested_splits = {}
    for fold_idx, test_participants in enumerate(outer_test_sets):
        inner_splits = create_inner_splits(
            data=data,
            test_participants=test_participants,
            val_size=inner_fold_size,
            min_per_class=min_per_class,
            random_state=random_state + fold_idx if random_state else None
        )

        if not inner_splits:
            raise ValueError(f"Could not create valid inner splits for outer fold {fold_idx}")

        nested_splits[fold_idx] = inner_splits

    return nested_splits


def save_nested_splits(splits: Dict[int, List[Dict[str, List[str]]]],
                       output_dir: str):
    """Save nested splits to CSV files"""
    for outer_fold_idx, inner_splits in splits.items():
        fold_dir = os.path.join(output_dir, f'fold_{outer_fold_idx}')
        os.makedirs(fold_dir, exist_ok=True)

        for inner_fold_idx, split in enumerate(inner_splits):
            split_data = []
            for split_type, participants in split.items():
                split_data.extend([
                    {'ParticipantId': p, 'Split': split_type}
                    for p in participants
                ])
            split_df = pd.DataFrame(split_data)
            split_df.to_csv(os.path.join(fold_dir, f'{inner_fold_idx}.csv'),
                            index=False)


def main():
    parser = argparse.ArgumentParser(description='Generate nested CV splits')
    parser.add_argument('--root_dir', required=True,
                        help='Root directory of the dataset')
    parser.add_argument('--output_dir', required=True,
                        help='Output directory for split files')
    parser.add_argument('--outer_fold_size', type=int, required=True,
                        help='Number of participants in outer test sets')
    parser.add_argument('--inner_fold_size', type=int, required=True,
                        help='Number of participants in validation sets')
    parser.add_argument('--min_per_class', type=int, default=3,
                        help='Minimum samples per class in validation/test sets')
    parser.add_argument('--fixed_test_participants', nargs='+',
                        help='Participants to use as test set in one outer fold')
    parser.add_argument('--random_state', type=int,
                        help='Random seed for reproducibility')

    args = parser.parse_args()

    # Load data
    data = get_participant_data(args.root_dir)

    # Create nested splits
    nested_splits = create_nested_cv_splits(
        data=data,
        outer_fold_size=args.outer_fold_size,
        inner_fold_size=args.inner_fold_size,
        min_per_class=args.min_per_class,
        fixed_test_participants=args.fixed_test_participants,
        random_state=args.random_state
    )

    # Save splits
    save_nested_splits(nested_splits, args.output_dir)


if __name__ == '__main__':
    """
    Example usage:
    
    python split_data.py \
      --root_dir /path/to/data \
      --output_dir /path/to/output \
      --outer_fold_size 5 \
      --inner_fold_size 5 \
      --min_per_class 5 \
      --fixed_test_participants P01 P02 P03 P04 P05 \
      --random_state 42
    """
    main()
