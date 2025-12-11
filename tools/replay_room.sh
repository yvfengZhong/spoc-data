source run.sh

# python test_multi.py --subset val
python test_multi_obj.py --task ${1} --num_worker ${2} --split ${3} --rgb_img ${4} --dep_img ${5}