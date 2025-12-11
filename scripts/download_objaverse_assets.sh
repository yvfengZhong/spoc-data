[ ! -d "downloads/objaverse_assets" ] && mkdir -p downloads/objaverse_assets

python -m objathor.dataset.download_annotations --version 2023_07_28 --path ~/zhongyufeng/code/spoc-robot-training/downloads/objaverse_assets
# 这个很大，一定要等它下完！！！
python -m objathor.dataset.download_assets --version 2023_07_28 --path ~/zhongyufeng/code/spoc-robot-training/downloads/objaverse_assets