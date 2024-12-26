python split_data.py \
  --root_dir ../../data/Features/ \
  --output_dir ../../configs/splits/ \
  --outer_fold_size 5 \
  --inner_fold_size 5 \
  --min_per_class 10 \
  --fixed_test_participants 514 521 297 138 314 \
  --random_state 42
