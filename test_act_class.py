import multiprocessing
import time
from tqdm import tqdm
import argparse

import json
import os

os.environ['OBJAVERSE_DATA_DIR']="~/zhongyufeng/code/spoc-robot-training/downloads/objaverse_assets/2023_07_28"
os.environ['OBJAVERSE_HOUSES_DIR']="~/zhongyufeng/code/spoc-robot-training/downloads/objaverse_houses/houses_2023_07_28"

import copy
import math
import platform
import random
import shutil
import sys
import traceback
import zipfile
from copy import deepcopy
from typing import List, Optional, Sequence

import ai2thor.platform
import cv2
import h5py
import numpy as np
import prior
from ai2thor.controller import Controller
from allenact_plugins.ithor_plugin.ithor_environment import IThorEnvironment
from moviepy.editor import ImageSequenceClip
from PIL import Image
from scipy.spatial.transform import Rotation as R
from torch.utils.data import Dataset
from torchvision.io import read_video
from tqdm import tqdm
from functools import partial
from collections import Counter, OrderedDict

from utils.constants.objaverse_data_dirs import OBJAVERSE_HOUSES_DIR
from utils.constants.stretch_initialization_utils import (
    ADDITIONAL_ARM_ARGS,
    ADDITIONAL_NAVIGATION_ARGS,
    AGENT_MOVEMENT_CONSTANT,
    AGENT_RADIUS_LIST,
    AGENT_ROTATION_DEG,
    ARM_MOVE_CONSTANT,
    HORIZON,
    INTEL_VERTICAL_FOV,
    STRETCH_COMMIT_ID,
    STRETCH_ENV_ARGS,
    STRETCH_WRIST_BOUND_1,
    STRETCH_WRIST_BOUND_2,
    WRIST_ROTATION,
)
from utils.distance_calculation_utils import position_dist, sum_dist_path
from utils.sensor_constant_utils import is_a_visual_sensor
from utils.string_utils import (
    convert_byte_to_string,
    json_templated_spec_to_dict,
    json_templated_to_NL_spec,
)
from utils.type_utils import THORActions
from utils.visualization_utils import add_bbox_sequence_to_frame_sequence


def calc_arm_movement(arm_1, arm_2):
    total_dist = 0
    for k in ["x", "y", "z"]:
        total_dist += (arm_1[k] - arm_2[k]) ** 2

    return total_dist**0.5

def get_current_agent_full_pose(controller):
    return {
        **controller.last_event.metadata["agent"],
        "arm": controller.last_event.metadata["arm"],
    }

def get_relative_stretch_current_arm_state(controller):
    arm = controller.last_event.metadata["arm"]["joints"]
    z = arm[-1]["rootRelativePosition"]["z"]
    x = arm[-1]["rootRelativePosition"]["x"]
    assert abs(x - 0) < 1e-3
    y = arm[0]["rootRelativePosition"]["y"] - 0.16297650337219238
    return dict(x=x, y=y, z=z)

def get_arm_wrist_rotation(controller):
    joint = controller.last_event.metadata["arm"]["joints"][-1]
    assert joint["name"] == "stretch_robot_wrist_2_jnt"
    return math.fmod(
        joint["rootRelativeRotation"]["w"] * joint["rootRelativeRotation"]["y"], 360
    )

def step(controller, **kwargs):
    kwargs["renderImageSynthesis"] = True

    return controller.step(**kwargs)

def agent_step(controller, action, base_pose):
    agents_full_pose_before_action = copy.deepcopy(
        dict(
            agent_pose=get_current_agent_full_pose(controller),
            arm_pose=get_relative_stretch_current_arm_state(controller),
            wrist=get_arm_wrist_rotation(controller),
        )
    )
    # move base
    if action in [
        THORActions.move_ahead,
        THORActions.move_back,
        THORActions.rotate_left,
        THORActions.rotate_right,
        THORActions.rotate_left_small,
        THORActions.rotate_right_small,
    ]: # 不是读取，是gt！！！        
        action_dict = dict(
            action="Teleport",
            position=dict(x=base_pose[0], y=base_pose[1], z=base_pose[2]),
            rotation=dict(x=base_pose[3], y=base_pose[4], z=base_pose[5]),
            horizon=0,
            standing=True,
        )
    # move arm
    elif action in [
        THORActions.move_arm_down,
        THORActions.move_arm_in,
        THORActions.move_arm_out,
        THORActions.move_arm_up,
        THORActions.move_arm_down_small,
        THORActions.move_arm_in_small,
        THORActions.move_arm_out_small,
        THORActions.move_arm_up_small,
    ]:
        base_position = get_relative_stretch_current_arm_state(controller)
        change_value = ARM_MOVE_CONSTANT
        small_change_value = ARM_MOVE_CONSTANT / 5
        if action == THORActions.move_arm_up:
            base_position["y"] += change_value
        elif action == THORActions.move_arm_down:
            base_position["y"] -= change_value
        elif action == THORActions.move_arm_out:
            base_position["z"] += change_value
        elif action == THORActions.move_arm_in:
            base_position["z"] -= change_value
        elif action == THORActions.move_arm_up_small:
            base_position["y"] += small_change_value
        elif action == THORActions.move_arm_down_small:
            base_position["y"] -= small_change_value
        elif action == THORActions.move_arm_out_small:
            base_position["z"] += small_change_value
        elif action == THORActions.move_arm_in_small:
            base_position["z"] -= small_change_value
        action_dict = dict(
            action="MoveArm",
            position=dict(x=base_position["x"], y=base_position["y"], z=base_position["z"]),
        )
    elif action in [
        THORActions.wrist_open,
        THORActions.wrist_close,
    ]:
        curr_wrist = get_arm_wrist_rotation(controller)
        if action == THORActions.wrist_open:
            rotation_value = -1 * min(
                WRIST_ROTATION, abs(curr_wrist - (STRETCH_WRIST_BOUND_2 + 360))
            )
        else:  # action == THORActions.wrist_close:
            rotation_value = min(WRIST_ROTATION, abs(STRETCH_WRIST_BOUND_1 - curr_wrist))

        action_dict = dict(action="RotateWristRelative", yaw=rotation_value)
    elif action == THORActions.pickup:
        action_dict = dict(action="PickupObject")
    elif action == THORActions.dropoff:
        action_dict = dict(action="ReleaseObject")
    elif action in [
        THORActions.done,
        THORActions.sub_done,
    ]:
        action_dict = dict(action="Done")
    else:
        print("Action not defined")
        raise NotImplementedError("Action not defined")

    if action_dict["action"] in ["RotateWristRelative", "MoveArm"]:
        action_dict = {**action_dict, **ADDITIONAL_ARM_ARGS}
    elif action_dict["action"] == "MoveAgent":
        action_dict = {**action_dict, **ADDITIONAL_NAVIGATION_ARGS}

    event = step(controller, **action_dict)

    if action == THORActions.dropoff:
        event = step(controller, action="AdvancePhysicsStep", simSeconds=2)

    agents_full_pose_after_action = copy.deepcopy(
        dict(
            agent_pose=get_current_agent_full_pose(controller),
            arm_pose=get_relative_stretch_current_arm_state(controller),
            wrist=get_arm_wrist_rotation(controller),
        )
    )

    # test for checking move arm is failing or not
    #  return false if arm move  is called but pose is not changed
    if action in THORActions.ARM_ACTIONS:
        event.metadata["lastActionSuccess"] = (
            calc_arm_movement(
                agents_full_pose_before_action["arm_pose"],
                agents_full_pose_after_action["arm_pose"],
            )
            > 1e-3
        )

    if action in [
        THORActions.wrist_open,
        THORActions.wrist_close,
    ]:
        event.metadata["lastActionSuccess"] = (
            abs(
                agents_full_pose_before_action["wrist"] - agents_full_pose_after_action["wrist"]
            )
            > 1e-3
        )

    # Only a failure moving if we don't move enough
    if action in THORActions.MOVE_ACTIONS:
        event.metadata["lastActionSuccess"] = (
            position_dist(
                agents_full_pose_before_action["agent_pose"]["position"],
                agents_full_pose_after_action["agent_pose"]["position"],
            )
            > 1e-2
        )

    # Only a failure rotating if we don't rotate enough
    if action in THORActions.ROTATE_ACTIONS:
        event.metadata["lastActionSuccess"] = (
            IThorEnvironment.rotation_dist(
                agents_full_pose_before_action["agent_pose"]["rotation"],
                agents_full_pose_after_action["agent_pose"]["rotation"],
            )
            > 2
        )
    return event

def calculate_intrinsic_matrix(fov_x_deg, width, height):
    fov_y_deg = fov_x_deg
    # 将角度转换为弧度
    fov_x = np.deg2rad(fov_x_deg)
    fov_y = np.deg2rad(fov_y_deg)

    # 计算焦距
    f_x = width / (2 * np.tan(fov_x / 2))
    f_y = height / (2 * np.tan(fov_y / 2))

    # 计算光心位置
    c_x = width / 2
    c_y = height / 2

    # 构建内参矩阵
    intrinsic_matrix = np.array([
        [f_x, 0, c_x],
        [0, f_y, c_y],
        [0, 0, 1]
    ])

    return intrinsic_matrix

def calculate_extrinsic_matrix(position, rotation):
    # 将欧拉角转换为旋转矩阵
    if len(rotation) == 3:
        # 假设输入的是欧拉角 (pitch, yaw, roll)的角度表示
        rotation_matrix = R.from_euler('xyz', rotation, True).as_matrix()
    elif len(rotation) == 4:
        # 假设输入的是四元数
        rotation_matrix = R.from_quat(rotation).as_matrix()
    else:
        raise ValueError("Rotation should be either 3 (Euler angles) or 4 (Quaternion) elements.")
    
    # 构建4x4外参矩阵
    extrinsic_matrix = np.eye(4)
    extrinsic_matrix[:3, :3] = rotation_matrix
    extrinsic_matrix[:3, 3] = position

    # # 如果是从相机坐标到世界坐标的变换，取逆
    # extrinsic_matrix = np.linalg.inv(extrinsic_matrix)
    
    return extrinsic_matrix

def recursively_create_groups(parent_group, traj, name):
    data = traj[name]
    if isinstance(data, dict):
        # 创建子组
        subgroup = parent_group.create_group(str(name))
        for key, value in data.items():
            # 递归处理子组内容
            recursively_create_groups(subgroup, data, key)
    elif isinstance(data, list):
        # 如果是数组，创建数据集
        parent_group.create_dataset(name=str(name), data=np.array(data), compression="gzip")
    elif isinstance(data, np.ndarray):
        # 如果是数组，创建数据集
        parent_group.create_dataset(name=str(name), data=data, compression="gzip")
    else:
        raise TypeError("Unsupported data type. Only dict and ndarray are allowed.")

def save_img(output_traj_dir, traj, name):
    # 将每个 RGB 图像保存为 JPEG 文件
    for idx, rgb_image in enumerate(traj[name]):
        # 创建图像对象
        image = Image.fromarray(rgb_image, mode='RGB')
        
        # 保存图像
        image_filename = os.path.join(output_traj_dir, f'{name}_{idx}.jpg')
        image.save(image_filename, format='JPEG')

def zip_folder_with_compression(folder_path, zip_path, compression_level=zipfile.ZIP_DEFLATED):
    # 创建 ZIP 文件
    with zipfile.ZipFile(zip_path, 'w', compression=compression_level) as zipf:
        # 遍历文件夹中的所有文件和子文件夹
        for root, dirs, files in os.walk(folder_path):
            for file in files:
                file_path = os.path.join(root, file)
                # 相对路径用于保留文件夹结构
                relative_path = os.path.relpath(file_path, folder_path)
                # 将文件添加到 ZIP 文件中，保留文件夹结构
                zipf.write(file_path, relative_path)

def count_zip_files(dir_path):
    # 获取目录下所有文件
    files = os.listdir(dir_path)
    
    # 筛选出所有以 '.zip' 结尾的文件
    zip_files = [f for f in files if f.endswith('.zip')]
    
    # 返回 zip 文件的数量
    return len(zip_files)

def count_folders_in_directory(directory_path):
    folder_count = len([f for f in os.listdir(directory_path) if os.path.isdir(os.path.join(directory_path, f))])
    return folder_count

def process_and_report_actions(args, data_dir, output_dir, house_ids, house_id_to_sub_house_id):
    total_action_count = Counter()
    
    with tqdm(total=len(house_ids)) as pbar:
        for house_id in house_ids:
            try:
                house_dir = os.path.join(data_dir, args.subset, house_id)
                
                for sub_house_id in house_id_to_sub_house_id[house_id]:
                    sensors_path = os.path.join(house_dir, "hdf5_sensors.hdf5")
                    with h5py.File(sensors_path, "r") as f:
                        grp = f[sub_house_id]
                        last_action_str = [convert_byte_to_string(row, None) for row in grp["last_action_str"]]
                        total_action_count.update(last_action_str)
                
                pbar.update(1)
            except Exception as e:
                print(f"处理房间 {house_id} 时出错: {str(e)}")
    
    priority_keys = ['m', 'b', 'l', 'r', 'ls', 'rs']
    sorted_action_count = OrderedDict()
    
    for key in priority_keys:
        sorted_action_count[key] = total_action_count.get(key, 0)
    
    for key, count in total_action_count.items():
        if key not in priority_keys:
            key = "start" if key == '' else key
            sorted_action_count[key] = count
    
    print(f"{args.task}所有房间和轨迹的动作统计:")
    for action, count in sorted_action_count.items():
        print(f"{action}: {count}")

def process_and_report_action_range(args, data_dir, output_dir, house_ids, house_id_to_sub_house_id):
    total_action_count = Counter()
    
    with tqdm(total=len(house_ids)) as pbar:
        for house_id in house_ids:
            try:
                house_dir = os.path.join(data_dir, args.subset, house_id)
                
                for sub_house_id in house_id_to_sub_house_id[house_id]:
                    sensors_path = os.path.join(house_dir, "hdf5_sensors.hdf5")
                    with h5py.File(sensors_path, "r") as f:
                        grp = f[sub_house_id]
                        last_agent_location = np.array(grp["last_agent_location"][:])

                        if len(last_agent_location) > 0:
                            # 计算每个维度的最小值
                            min_values = np.nanmin(last_agent_location, axis=0)

                            # 计算每个维度的最大值
                            max_values = np.nanmax(last_agent_location, axis=0)

                            # 定义维度名称
                            dim_names = ['pos_x', 'pos_y', 'pos_z', 'rot_x', 'rot_y', 'rot_z']

                            # 更新 total_action_count
                            for i, (min_val, max_val) in enumerate(zip(min_values, max_values)):
                                dim_name = dim_names[i]
                                if f"{dim_name}_min" not in total_action_count:
                                    total_action_count[f"{dim_name}_min"] = min_val
                                    total_action_count[f"{dim_name}_max"] = max_val
                                else:
                                    total_action_count[f"{dim_name}_min"] = min(total_action_count[f"{dim_name}_min"], min_val)
                                    total_action_count[f"{dim_name}_max"] = max(total_action_count[f"{dim_name}_max"], max_val)
                        else:
                            print(f"警告: {house_id}/{sub_house_id} 的 last_agent_location 为空")
                
                pbar.update(1)
            except Exception as e:
                print(f"处理房间 {house_id} 时出错: {str(e)}")
    
    print(f"{args.task}所有房间和轨迹的绝对动作范围统计:")
    for action, count in total_action_count.items():
        print(f"{action}: {count}")

def process_and_report_action_relative_range(args, data_dir, output_dir, house_ids, house_id_to_sub_house_id):
    total_action_count = Counter()
    
    with tqdm(total=len(house_ids)) as pbar:
        for house_id in house_ids:
            try:
                house_dir = os.path.join(data_dir, args.subset, house_id)
                
                for sub_house_id in house_id_to_sub_house_id[house_id]:
                    sensors_path = os.path.join(house_dir, "hdf5_sensors.hdf5")
                    with h5py.File(sensors_path, "r") as f:
                        grp = f[sub_house_id]
                        last_agent_location = np.array(grp["last_agent_location"][:])
                        last_agent_location = last_agent_location[1:] - last_agent_location[:-1]

                        if len(last_agent_location) > 0:
                            # 计算每个维度的最小值
                            min_values = np.nanmin(last_agent_location, axis=0)

                            # 计算每个维度的最大值
                            max_values = np.nanmax(last_agent_location, axis=0)

                            # 定义维度名称
                            dim_names = ['pos_x', 'pos_y', 'pos_z', 'rot_x', 'rot_y', 'rot_z']

                            # 更新 total_action_count
                            for i, (min_val, max_val) in enumerate(zip(min_values, max_values)):
                                dim_name = dim_names[i]
                                if f"{dim_name}_min" not in total_action_count:
                                    total_action_count[f"{dim_name}_min"] = min_val
                                    total_action_count[f"{dim_name}_max"] = max_val
                                else:
                                    total_action_count[f"{dim_name}_min"] = min(total_action_count[f"{dim_name}_min"], min_val)
                                    total_action_count[f"{dim_name}_max"] = max(total_action_count[f"{dim_name}_max"], max_val)
                        else:
                            print(f"警告: {house_id}/{sub_house_id} 的 last_agent_location 为空")
                
                pbar.update(1)
            except Exception as e:
                print(f"处理房间 {house_id} 时出错: {str(e)}")
    
    print(f"{args.task}所有房间和轨迹的相对动作范围统计:")
    for action, count in total_action_count.items():
        print(f"{action}: {count}")

def main(args, data_dir, output_dir, house_ids, house_id_to_sub_house_id, retry_count=0, max_retries=3):
    CHORESNAV = [
        "ObjectNavRoom",
        "ObjectNavRelAttribute",
        "ObjectNavAffordance",
        "ObjectNavLocalRef",
        "ObjectNavDescription",
        "RoomNav",
        "ObjectNavType",
    ]

    for task in CHORESNAV:
        args.task = task
        # process_and_report_actions(args, data_dir, output_dir, house_ids, house_id_to_sub_house_id)
        process_and_report_action_relative_range(args, data_dir, output_dir, house_ids, house_id_to_sub_house_id)

    return 0


def split_list(lst, k, i):
    # 计算每份的基本长度
    avg_len = len(lst) // k
    # 计算多出的元素数量（需要多分配一个元素的份数）
    extra = len(lst) % k
    
    # 计算当前分片的起始和结束索引
    start = i * avg_len + min(i, extra)
    end = start + avg_len + (1 if i < extra else 0)
    
    # 返回第i份
    return lst[start:end]

def find_duplicates(lst):
    # 用来保存已遇到的元素
    seen = set()
    # 用来保存重复的元素
    duplicates = set()
    
    for item in lst:
        if item in seen:
            duplicates.add(item)
        else:
            seen.add(item)
    
    return list(duplicates)

if __name__ == '__main__':
    # 创建解析器
    parser = argparse.ArgumentParser(description="示例: 处理命令行参数")

    # 添加参数
    parser.add_argument('--dataset', type=str, default="fifteen")
    parser.add_argument('--subset', type=str, default="train")
    parser.add_argument('--task', type=str, default="FetchType")
    parser.add_argument('--debug', type=bool, default=False)
    parser.add_argument('--num_worker', type=int, default=6)
    parser.add_argument('--mini_samples', type=int, default=200)
    parser.add_argument('--split', type=int, default=-1)

    parser.add_argument('--rgb_img', type=bool, default=False)
    parser.add_argument('--dep_img', type=bool, default=False)


    # 解析参数
    args = parser.parse_args()

    # dataset
    # 模型按照house_ids从datasets中读取house assets，因此datasets长度必须大于house_ids第一个房间的id，大概在100-200
    max_houses_per_split = {
        "train": int(1e9) if args.subset == "train" and args.debug == False else args.mini_samples, 
        "val": int(1e9) if args.subset == "val" and args.debug == False else args.mini_samples,
        }

    # gt
    data_dir = f"~/zhongyufeng/code/spoc-robot-training/downloads/training_data/{args.dataset}/{args.task}"

    house_id_to_sub_house_id_json = os.path.join(
                data_dir, f"house_id_to_sub_house_id_{args.subset}.json"
            )
    # select house files based on the process id
    with open(house_id_to_sub_house_id_json, "r") as f:
        house_id_to_sub_house_id = json.load(f)

    house_ids = sorted(list(house_id_to_sub_house_id.keys()))
    assert len(house_ids) > 0, f"{data_dir}/{args.subset} doesn't exist or has no houses"

    if args.debug:
        args.num_worker = 1
        house_ids = house_ids[:1] # 只测试第一个house id

    if args.subset == "train" and args.split != -1:
        assert args.split < 8, "split must < 8 !!!"
        house_ids = split_list(house_ids, 8, args.split)
    
    print("house_ids length:", len(house_ids))
    output_dir = f"~/zhongyufeng/spoc/{args.dataset}/{args.task}/replay"

    final_results = main(args, data_dir, output_dir, house_ids, house_id_to_sub_house_id)