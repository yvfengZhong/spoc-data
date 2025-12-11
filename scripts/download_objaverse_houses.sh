# [ ! -d "downloads/objaverse_houses" ] && mkdir -p downloads/objaverse_houses

# python -m scripts.download_objaverse_houses --save_dir ~/zhongyufeng/code/spoc-robot-training/downloads/objaverse_houses --subset val
python -m scripts.download_objaverse_houses --save_dir ~/zhongyufeng/code/spoc-robot-training/downloads/objaverse_houses --subset train