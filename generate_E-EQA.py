import h5py
import os
from tqdm import tqdm
from collections import defaultdict
from concurrent import futures
import gzip
import json
import time

task="ObjectNavRoom"
img_root = f"~/zhongyufeng/spoc/fifteen/{task}/replay/train/"
# ok: 将x2,y2,z2直接写为pitch ,yaw,roll
question = (
    "Please describe the criteria distinguishing visible objects from invisible ones, "
    "and identify all visible and invisible objects in this room. "
    "List all detected objects using the format <object>[distance, alignment, pixel_mass, "
    "pixel_mass_threshold, proportion_visible], where 'object' is the name of the object. "
    "Based on the visible objects and the instruction, determine whether the next action is 'end' or should continue exploring."
)

def contains_alpha(s):
    for char in s:
        if char.isalpha():
            return True

    return False

def gpt_inference(episode_ids, info_dict, i_thread=0, vis_flag=False):
    infos = []
    # ok：测试000277/1轨迹
    episode_ids = ["000277"] if debug else episode_ids
    for episode_id in tqdm(episode_ids, total=len(episode_ids)) if i_thread == 0 else episode_ids:
        info = defaultdict(dict)
        info[episode_id] = defaultdict(dict)
        # episode_path = os.path.join(img_root, episode_id)
        file = os.path.join(img_root, episode_id, "hdf5_sensors.hdf5")
        if not os.path.exists(file): continue
        f = h5py.File(file, "r")
        for traj_id in f[episode_id].keys() if not debug else ["1"]:
            img_dir = os.path.join(img_root, episode_id, traj_id)
            img_names = os.listdir(img_dir)
            img_names = [img_name for img_name in img_names if '.jpg' in img_name and 'static' in img_name]
            img_names.sort(key=lambda x: int(x.split('.')[0].split('_')[-1]))

            room_and_obj = os.path.join(img_dir, "E-EQA.json.gz")
            with gzip.open(room_and_obj, 'rt', encoding='utf-8') as zipfile:
                room_and_objects = json.load(zipfile)
            instruction = room_and_objects["instruction"]
            ids = room_and_objects["ids"]
            visible_objects = room_and_objects["visible_objects"]
            un_visible_objects = room_and_objects["un_visible_objects"]

            for i, idx in enumerate(ids):
                objects = visible_objects[i]
                un_objects = un_visible_objects[i]
                # ok: 改为The objects in this room include
                answer = (
                    "For visible objects, they need to meet the criteria where the distance is less than 2 "
                    "and the alignment is less than 10. "
                    "Additionally, the pixel mass should be greater than the pixel mass threshold or the proportion "
                    "visible should be greater than 0.8. "
                    "If any of these criteria are not met, they are considered invisible objects. "
                    "The visible objects include: "
                )

                if len(objects) == 0:
                    answer += f"None. "
                else:
                    for obj in objects:
                        obj_list = []
                        for k in objects[obj].keys():
                            # obj_list.extend([k])
                            obj_list.extend([round(objects[obj][k], 2)])
                        answer += f"<{obj}>[{', '.join(map(str, obj_list))}], "

                    answer = answer[:-2] + ". "

                answer += f"The invisible objects include: "
                if len(un_objects) == 0:
                    answer += f"None."
                else:
                    for obj in un_objects:
                        obj_list = []
                        for k in un_objects[obj].keys():
                            # obj_list.extend([k])
                            obj_list.extend([round(un_objects[obj][k], 2)])
                        answer += f"<{obj}>[{', '.join(map(str, obj_list))}], "
                # ok：不用每个对话都有question，因为都是一样的，有一个就行
                    answer = answer[:-2] + ". "
                # info[episode_id][traj_id][img_idx] = dict(answer=answer)

                answer += f"For all visible objects, if they are the goal object indices in the instruction '{instruction}', then the next action is 'end'; otherwise, the agent needs to keep exploring."
                info[episode_id][traj_id][idx] = dict(answer=answer)
    
            if vis_flag:
                # print("#" * 30)
                # img_list = [os.path.join(img_dir, x) for x in img_names]
                # display_image(img_list)
                # print(info)
                pass

        infos.append(info)
        info_dict[i_thread].append(info)

    return infos

episode_ids = os.listdir(img_root)
episode_ids = [eid for eid in episode_ids if '.' not in eid]
print(f"Total number of episodes: {len(episode_ids)}")

debug = 0

info_dict = defaultdict(list)
num_thread = 1 # if debug else 8
if num_thread == 1:
    gpt_inference(episode_ids, info_dict, vis_flag=False)
else:
    count_data = (len(episode_ids) + num_thread - 1) // num_thread
    data_list = [episode_ids[i * count_data:(i + 1) * count_data] for i in range(num_thread)]

    info_list = []
    with futures.ThreadPoolExecutor(max_workers=num_thread) as executor:
        threads = [executor.submit(gpt_inference, data_thread, info_dict=info_dict, i_thread=i_thread) for i_thread, data_thread in enumerate(data_list)]
        for future in threads: # futures.as_completed(threads):
            info_list += future.result()

info_list_new = []
info_list_new.append({"question": question})
for i in range(num_thread):
    print(i, len(info_dict[i]))
    info_list_new += info_dict[i]

save_path = f"~/zhongyufeng/spoc/fifteen/{task}/replay/train_vqa_E-EQA.jsonl"
cur_save_path = save_path.replace('.jsonl', f'_{time.time()}.jsonl')

with open(cur_save_path, "w") as file:
    for item in info_list_new:
        file.write(json.dumps(item, ensure_ascii=False) + "\n")