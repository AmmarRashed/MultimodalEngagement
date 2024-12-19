python split_data.py     --root_dir ../../data/Features/     --output_dir ../../configs/splits/all_data/     --mode all_data     --k 5     --random_state 42 --min_per_class 5
python split_data.py     --root_dir ../../data/Features/     --output_dir ../../configs/splits/human_judges/     --mode holdout     --k 5     --random_state 42 --min_per_class 5 --holdout_participants 514 521 297 138 314
