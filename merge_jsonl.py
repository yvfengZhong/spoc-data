import json


task="ObjectNavType"
pre_episodes = []

for task_id in range(0, 6):
    per_file = f"~/zhongyufeng/spoc/fifteen/{task}/replay/train_vqa_{task_id}.jsonl"
    with open(per_file) as f:
        pre_infos = [json.loads(line) for line in f]
    print(f"episodes of task_id {task_id} already: {len(pre_infos)}")
    pre_episodes = pre_episodes + pre_infos

print(f"total episodes: {len(pre_episodes)}")

cur_save_path = f"~/zhongyufeng/spoc/fifteen/{task}/replay/train_vqa_all.jsonl"
with open(cur_save_path, "w") as file:
    for item in pre_episodes:
        file.write(json.dumps(item, ensure_ascii=False) + "\n")

with open(cur_save_path) as f:
    pre_infos = [json.loads(line) for line in f]
print(f"episodes of all already: {len(pre_infos)}")
