import json
import gzip
import os

room_and_obj = "~/zhongyufeng/spoc/fifteen/ObjectNavRoom/replay/train/000164/0/E-EQA.json.gz"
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

print("end!!!")
print(answer)