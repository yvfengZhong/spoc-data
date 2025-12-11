export OBJAVERSE_HOUSES_DIR=~/zhongyufeng/code/spoc-robot-training/downloads/objaverse_houses/houses_2023_07_28
export OBJAVERSE_DATA_DIR=~/zhongyufeng/code/spoc-robot-training/downloads/objaverse_assets/2023_07_28

# python -m training.offline.online_eval --shuffle --eval_subset minival --output_basedir ~/zhongyufeng/code/spoc-robot-training/exps/test \
#  --test_augmentation --task_type ObjectNavType \
#  --input_sensors raw_navigation_camera raw_manipulation_camera last_actions an_object_is_in_hand \
#  --house_set objaverse --wandb_logging False --num_workers 1 \
#  --gpu_devices 0 --training_run_id SigLIP-ViTb-3-CHORES-S --local_checkpoint_dir ~/zhongyufeng/code/spoc-robot-training/downloads/checkpoints

# python -m training.offline.online_eval --shuffle --eval_subset minival --output_basedir ~/zhongyufeng/code/spoc-robot-training/exps/test \
#  --test_augmentation --task_type CHORES \
#  --input_sensors raw_navigation_camera raw_manipulation_camera last_actions an_object_is_in_hand \
#  --house_set objaverse --wandb_logging False --num_workers 2 \
#  --gpu_devices 0 --training_run_id SigLIP-ViTb-3-CHORES-S --local_checkpoint_dir ~/zhongyufeng/code/spoc-robot-training/downloads/checkpoints

# python -m training.offline.online_eval --shuffle --eval_subset minival --output_basedir ~/zhongyufeng/code/spoc-robot-training/exps/test_one_ddp_new \
#     --test_augmentation --task_type ONE_TASK_MIX --input_sensors raw_navigation_camera raw_manipulation_camera last_actions an_object_is_in_hand \
#     --house_set objaverse --wandb_logging False --num_workers 2 \
#     --gpu_devices 0 --training_run_id 1task_ddp --local_checkpoint_dir ~/zhongyufeng/code/spoc-robot-training/exps/test_one_ddp_new

python -m training.offline.online_eval --shuffle --eval_subset minival --output_basedir ~/zhongyufeng/code/spoc-robot-training/exps/test_objnavafford_SigLIP-ViTb-3-double-det-CHORES-S \
    --test_augmentation --task_type ObjectNavAffordance --input_sensors raw_navigation_camera raw_manipulation_camera last_actions an_object_is_in_hand \
    --house_set objaverse --wandb_logging False --num_workers 5 \
    --gpu_devices 0 --training_run_id SigLIP-ViTb-3-double-det-CHORES-S --local_checkpoint_dir ~/zhongyufeng/code/spoc-robot-training/downloads/checkpoints