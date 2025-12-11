export OBJAVERSE_DATA_BASE_DIR="downloads/objaverse_assets"
export OBJAVERSE_HOUSES_BASE_DIR="downloads/objaverse_houses"
export OBJAVERSE_DATA_DIR="downloads/objaverse_assets/2023_07_28"
export OBJAVERSE_HOUSES_DIR="downloads/objaverse_houses/houses_2023_07_28"
export CKPT_DIR="downloads/checkpoints"
export PYTHONPATH="~/zhongyufeng/code/spoc-robot-training"

# single-task

# full command
# python -m training.offline.train_pl --model EarlyFusionCnnTransformer --model_version siglip_base_3 \
#     --loss action --dataset_version ONE_TASK_MIX --data_dir "~/zhongyufeng/code/spoc-robot-training/downloads/training_data/fifteen" \
#     --output_dir "~/zhongyufeng/code/spoc-robot-training/exps/test_one" \
#     --max_samples 100000 --eval_max_samples 1600 --eval_every 500 --wandb_logging False --save_every 2000 \
#     --log_video_every 2000 --max_epochs 45 --per_gpu_batch 16 --num_nodes 1 --num_workers 10 --lr 0.0002 --sliding_window 100 \
#     --precision 16-mixed --input_sensors raw_navigation_camera raw_manipulation_camera last_actions an_object_is_in_hand \

# debug command
python -m training.offline.train_pl --model_version siglip_base_3 --dataset_version ONE_TASK_MIX \
    --data_dir "~/zhongyufeng/code/spoc-robot-training/downloads/training_data/fifteen" \
    --output_dir "~/zhongyufeng/code/spoc-robot-training/exps/test_one_ddp" \
    --wandb_logging False --max_epochs 45 --per_gpu_batch 32 --num_nodes 1 --num_workers 10 --lr 0.0002 --sliding_window 100 \
    --precision 16-mixed --input_sensors raw_navigation_camera raw_manipulation_camera last_actions an_object_is_in_hand \
    --eval_max_samples 10 --eval_every 10 --save_every 10 --log_video_every 10 --save_flag "workbench_1task_ddp_test" \
    --resume_local \

# simple command
# python -m training.offline.train_pl --model_version siglip_base_3 --dataset_version ONE_TASK_MIX \
#     --data_dir "~/zhongyufeng/code/spoc-robot-training/downloads/training_data/fifteen" \
#     --output_dir "~/zhongyufeng/code/spoc-robot-training/exps/test_one" \
#     --wandb_logging False --max_epochs 45 --per_gpu_batch 16 --num_nodes 1 --num_workers 10 --lr 0.0002 --sliding_window 100 \
#     --precision 16-mixed --input_sensors raw_navigation_camera raw_manipulation_camera last_actions an_object_is_in_hand \

# # multi-tasks
# python -m training.offline.train_pl --model EarlyFusionCnnTransformer --model_version siglip_base_3 /
#     --loss action --dataset_version CHORES --data_dir "~/zhongyufeng/code/spoc-robot-training/downloads/training_data/fifteen" /
#     --output_dir "~/zhongyufeng/code/spoc-robot-training/exps/test_chores" /
#     --max_samples 100000 --eval_max_samples 1600 --eval_every 500 --wandb_logging False --save_every 2000 /
#     --log_video_every 2000 --max_epochs 115 --per_gpu_batch 224 --num_nodes 1 --lr 0.0002 --sliding_window 100 /
#     --precision 16-mixed --input_sensors raw_navigation_camera raw_manipulation_camera last_actions an_object_is_in_hand /
#     nav_task_relevant_object_bbox manip_task_relevant_object_bbox nav_accurate_object_bbox manip_accurate_object_bbox/