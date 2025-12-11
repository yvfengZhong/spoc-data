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

# 定义工作函数
def worker(args, data_dir, output_dir, subset, house_id, datasets, house_id_to_sub_house_id):
    try:
        # 创建house_id输出文件夹
        output_house_dir = os.path.join(output_dir, subset, house_id)
        if not os.path.exists(output_house_dir):
            os.makedirs(output_house_dir)

        house_num = 0
        # 判断是否已经处理过
        if os.path.exists(os.path.join(output_dir, subset, house_id, "success.txt")):
            # traj_num = count_zip_files(output_house_dir)
            # traj_num = count_folders_in_directory(output_house_dir)
            house_num = 1 # 返回房间数量，而不是轨迹数量
            return house_num

        # 创建house_id输出hdf5
        file_name = "hdf5_sensors_test.hdf5" if args.debug else "hdf5_sensors.hdf5"
        output_hdf5 = os.path.join(output_house_dir, file_name)
        f_out = h5py.File(output_hdf5, "w")
        house_grp = f_out.create_group(str(house_id))

        # 读取house_id输入
        house_dir = os.path.join(data_dir, subset, house_id)
        scene = datasets[subset][int(house_id)] # 164

        # init controller
        controller_args={
            **STRETCH_ENV_ARGS,
            "platform": (
                ai2thor.platform.OSXIntel64
                if sys.platform.lower() == "darwin"
                else ai2thor.platform.CloudRendering
            ),
        }
        controller = Controller(**controller_args)
        
        # 所有轨迹
        for sub_house_id in house_id_to_sub_house_id[house_id]:
            if args.rgb_img and args.dep_img:
                # 创建traj_id输出文件夹
                output_traj_dir = os.path.join(output_house_dir, sub_house_id)
                if not os.path.exists(output_traj_dir):
                    os.makedirs(output_traj_dir)

            traj_grp = house_grp.create_group(str(sub_house_id))

            traj = dict(
                static_rgb=[], 
                gripper_rgb=[], 
                static_depth=[], 
                gripper_depth=[], 
                actions=[], 
                calib=dict(
                    rgb_static = dict(
                        extrinsic_matrix=[],
                        intrinsic_matrix=[],
                        position=[],
                        rotation=[],
                    ),
                    rgb_gripper = dict(
                        extrinsic_matrix=[],
                        intrinsic_matrix=[],
                        position=[],
                        rotation=[],
                    ),
                ), 
                cam_config=dict(
                    static_fov=[],
                    gripper_fov=[],
                ),
                base_position=[],
                base_rotation=[],
                base_matrix=[],
                wrist_position=[],
                wrist_rotation=[],
                is_hold=[],
                language=None,
                house_id=[int(house_id)],
            )
            # 最后返回的是一个房间有多少条轨迹！！！
            # bad_case_flag = False
            sample_id = f"house={house_id},sub_house_id={sub_house_id}"

            sensors_path = os.path.join(house_dir, "hdf5_sensors.hdf5")
            with h5py.File(sensors_path, "r") as f:
                grp = f[sub_house_id] # 轨迹id
                last_action_str = [convert_byte_to_string(row, None) for row in grp["last_action_str"]]
                last_action_success = grp["last_action_success"][:]
                last_agent_location = grp["last_agent_location"][:]
                traj["language"] = json_templated_to_NL_spec(convert_byte_to_string(grp["templated_task_spec"][0], None))
            
            # reset controller
            event = controller.reset(scene=scene)

            # reset base pose
            agent_starting_position = last_agent_location[0]
            event = controller.step(
                action="Teleport",
                position=dict(x=agent_starting_position[0], y=agent_starting_position[1], z=agent_starting_position[2]),
                rotation=dict(x=agent_starting_position[3], y=agent_starting_position[4], z=agent_starting_position[5]),
                horizon=0,
                standing=True,
                renderImageSynthesis=True,
            )

            # Do not display the unrealistic blue sphere on the agent's gripper
            event = controller.step("ToggleMagnetVisibility", visible=False, raise_for_failure=True, renderImageSynthesis=True)

            # reset gripper camera
            gripper_pos = controller.last_event.metadata["thirdPartyCameras"][0]["position"] 
            gripper_rot = controller.last_event.metadata["thirdPartyCameras"][0]["rotation"]
            gripper_fov = controller.last_event.metadata["thirdPartyCameras"][0]["fieldOfView"]
            event = controller.step(
                action="UpdateThirdPartyCamera",
                thirdPartyCameraId=0,
                position=gripper_pos,
                rotation=dict(x=gripper_rot["x"]-20, y=gripper_rot["y"], z=gripper_rot["z"]),
                fieldOfView=gripper_fov,
                renderImageSynthesis=True,
            )

            if house_num == 0: # 此处会让每条轨迹都保存一次rgb，最后保存的rgb是最后一条轨迹的rgb
                image = Image.fromarray(event.frame, mode='RGB')
                # 保存图像
                image_filename = os.path.join(output_house_dir, f'sample.jpg')
                image.save(image_filename, format='JPEG')

            for idx in range(len(last_action_str)):
                if last_action_str[idx] == "end": break

                # rgb img
                static_rgb = event.frame # 224 396 3
                gripper_rgb = event.third_party_camera_frames[0][:, :, :3] # 224 396 3
                traj["static_rgb"].append(static_rgb) 
                traj["gripper_rgb"].append(gripper_rgb) 

                # depth img 单位m
                static_depth = event.depth_frame # 224 396 
                gripper_depth = event.third_party_depth_frames[0] # 224 396 
                traj["static_depth"].append(static_depth) # 224 396 
                traj["gripper_depth"].append(gripper_depth) # 224 396 

                # cam_config
                static_fov = np.array(event.metadata["fov"]) # 58.70000076293945
                gripper_fov = np.array(event.metadata["thirdPartyCameras"][0]["fieldOfView"]) # 58.900001525878906
                traj["cam_config"]["static_fov"].append(static_fov)
                traj["cam_config"]["gripper_fov"].append(gripper_fov)

                # calib
                cameraHorizon = event.metadata["agent"]["cameraHorizon"] # 30.000059127807617
                base_rot = event.metadata["agent"]["rotation"] # {'x': -0.0, 'y': 0.0, 'z': 0.0}

                static_pos = np.array(list(event.metadata["cameraPosition"].values())) # array([2.46788025, 1.44569302, 1.19807959])
                # pose的y轴取负！！！
                static_pos_new = [static_pos[0], -static_pos[1], static_pos[2]]
                static_rot = np.array(list(dict(x=cameraHorizon, y=base_rot['y'], z=base_rot['z']).values())) # array([30.00005531, 90.        ,  0.        ])
                # rota的x轴取负！！！
                static_rot_new = [-static_rot[0], static_rot[1], static_rot[2]] # [-30.00005531311035, 90.0, 0.0]
                traj["calib"]["rgb_static"]['position'].append(static_pos_new)
                traj["calib"]["rgb_static"]['rotation'].append(static_rot_new)
                traj["calib"]["rgb_static"]['extrinsic_matrix'].append(calculate_extrinsic_matrix(static_pos_new, static_rot_new))
                traj["calib"]["rgb_static"]['intrinsic_matrix'].append(calculate_intrinsic_matrix(static_fov, static_rgb.shape[1], static_rgb.shape[0]))

                gripper_pos = np.array(list(event.metadata["thirdPartyCameras"][0]["position"].values())) # array([2.34115124, 1.42482579, 1.1460948 ])
                # pose的y轴取负！！！
                gripper_pos_new = [gripper_pos[0], -gripper_pos[1], gripper_pos[2]]
                gripper_rot = np.array(list(event.metadata["thirdPartyCameras"][0]["rotation"].values())) # array([ 2.99999905e+01,  1.80000000e+02, -7.47154218e-07])
                # rota的x轴取负！！！
                gripper_rot_new = [-gripper_rot[0], gripper_rot[1], gripper_rot[2]] # [-29.999990463256836, 180.0, -7.47154217606294e-07]
                traj["calib"]["rgb_gripper"]['position'].append(gripper_pos_new)
                traj["calib"]["rgb_gripper"]['rotation'].append(gripper_rot_new)
                traj["calib"]["rgb_gripper"]['extrinsic_matrix'].append(calculate_extrinsic_matrix(gripper_pos_new, gripper_rot_new))
                traj["calib"]["rgb_gripper"]['intrinsic_matrix'].append(calculate_intrinsic_matrix(gripper_fov, gripper_rgb.shape[1], gripper_rgb.shape[0]))
                
                # base pose
                base_pos = np.array(list(event.metadata["agent"]["position"].values())) # array([2.39999986, 0.90099216, 1.19999993])
                # pose的y轴取负！！！
                base_pos_new = [base_pos[0], -base_pos[1], base_pos[2]]
                base_rot = np.array(list(event.metadata["agent"]["rotation"].values())) # array([-0., 90.,  0.])
                # rota的x轴取负！！！agent的x和z轴rota应该为0！！！
                base_rot_new = [-base_rot[0], base_rot[1], base_rot[2]] # [0.0, 90.0, 0.0]
                base_pos_matrix = calculate_extrinsic_matrix(base_pos_new, base_rot_new)
                traj["base_position"].append(base_pos_new)
                traj["base_rotation"].append(base_rot_new)
                traj["base_matrix"].append(base_pos_matrix)

                wrist = event.metadata["arm"]["joints"][-1]
                wrist_pos = np.array(list(wrist["position"].values()))
                # pose的y轴取负！！！
                wrist_pos_new = [wrist_pos[0], -wrist_pos[1], wrist_pos[2]]
                wrist_rot = np.array(list(wrist["rotation"].values()))
                traj["wrist_position"].append(wrist_pos)
                traj["wrist_rotation"].append(wrist_rot)

                is_hold = 1 if len(event.metadata["arm"]["heldObjects"]) > 0 else 0 # 如果手上有东西，那么对应1；否则对应0
                traj["is_hold"].append(is_hold)

                # action
                traj["actions"].append(last_action_str[idx + 1])

                event = agent_step(controller, last_action_str[idx + 1], last_agent_location[idx + 1]) # 这里采用了方案3，执行每个动作的时候，只有 base_pose 使用 Teleport 直接到达
            # 不再检测是否所有动作执行结果都一致，最大程度replay轨迹
            #     # 检测是否所有动作执行结果都一致
            #     if event.metadata["lastActionSuccess"] != bool(last_action_success[idx + 1]):
            #         print(sample_id, "failed!", flush=True)
            #         # 记录到txt文件里
            #         bad_case_path = os.path.join(output_dir, subset, "bad_case.txt")
            #         with open(bad_case_path, 'a') as file:
            #             file.write(sample_id + '\n')

            #         if sub_house_id in house_grp:
            #             del house_grp[sub_house_id]

            #         if os.path.exists(output_traj_dir):
            #             shutil.rmtree(output_traj_dir)
                    
            #         bad_case_flag = True
            #         # 跳出当前轨迹
            #         break

            # # 对于bad case的轨迹，不保存结果
            # if bad_case_flag:
            #     continue

            recursively_create_groups(traj_grp, traj, "calib") # json.dumps(traj["calib"], indent=4)
            recursively_create_groups(traj_grp, traj, "cam_config") # json.dumps(traj["cam_config"], indent=4)
            recursively_create_groups(traj_grp, traj, "base_position")
            recursively_create_groups(traj_grp, traj, "base_rotation")
            recursively_create_groups(traj_grp, traj, "base_matrix")
            recursively_create_groups(traj_grp, traj, "wrist_position")
            recursively_create_groups(traj_grp, traj, "wrist_rotation")
            recursively_create_groups(traj_grp, traj, "is_hold")
            recursively_create_groups(traj_grp, traj, "house_id")

            dtype = h5py.string_dtype(encoding='utf-8')
            traj_grp.create_dataset("actions", data=traj["actions"], dtype=dtype)
            traj_grp.create_dataset("language", data=traj["language"], dtype=dtype)

            if args.dep_img:
                eval_log_dir = os.path.join(output_traj_dir, f"static_depth.npz")
                static_depth_arr = np.array(traj["static_depth"]).astype(np.float16)
                np.savez_compressed(eval_log_dir, static_depth_arr)

                eval_log_dir = os.path.join(output_traj_dir, f"gripper_depth.npz")
                gripper_depth_arr = np.array(traj["gripper_depth"]).astype(np.float16)
                np.savez_compressed(eval_log_dir, gripper_depth_arr)

            if args.rgb_img:
                save_img(output_traj_dir, traj, "static_rgb")
                save_img(output_traj_dir, traj, "gripper_rgb")

            # if args.rgb_img and args.dep_img:
            #     # 压缩文件夹，设置压缩程度为 9（最大压缩）
            #     zip_folder_with_compression(output_traj_dir, f"{output_traj_dir}.zip", compression_level=zipfile.ZIP_DEFLATED)
            #     if not args.debug:
            #         # 删除原始文件夹
            #         shutil.rmtree(output_traj_dir)

            # 记录成功的轨迹
            # traj_num += 1

            # 如果debug，只记录一个轨迹就结束房间
            if args.debug:
                break
        # 每个房间保存一个hdf5文件，方便读取每个轨迹的长度    
        f_out.close()
        controller.stop()
        success_txt = os.path.join(output_house_dir, "success.txt")
        with open(success_txt, 'a') as file:
            file.write(" ")
        house_num = 1 # 整个房间成功了，才返回1

        return house_num

    except Exception as e:
        print(e, flush=True)
        return e

def main(args, data_dir, output_dir, house_ids, datasets, house_id_to_sub_house_id, retry_count=0, max_retries=3):
    def handle_result(idx, failed_house_ids, pbar, result):
        if isinstance(result, Exception):
            print(f"Error replay house {idx}: {result}", flush=True)
            failed_house_ids.append(idx)
            output_house_dir = os.path.join(output_dir, args.subset, idx) # 只有replay能删除房间dir！！！
            if os.path.exists(output_house_dir):
                shutil.rmtree(output_house_dir)
        else:
            results.append(result)
        pbar.update() # fix2:不管是不是Exception，都要更新pbar

    failed_house_ids = []
    results = []  # 确保每次调用 main 都初始化 results
    # 创建进程池
    with multiprocessing.Pool(processes=args.num_worker) as pool:
        # 创建 tqdm 进度条
        with tqdm(total=len(house_ids), desc=f"Retry count: {retry_count}") as pbar:
            # 使用 apply_async 提交任务，每次任务完成后更新进度条
            # 初始化标志变量
            flag = 0
            for idx in house_ids:
                if os.path.exists(os.path.join(output_dir, args.subset, idx, "success.txt")):
                    results.append(1)  # fix1:假设已完成的任务结果为1
                    pbar.update()
                    continue
                else:
                    # 仅在第一次判定为 false 且 flag 为 0 时输出 idx
                    if flag == 0:
                        print(f"start house: {idx}", flush=True)
                        flag = 1
                # 使用 partial 预先绑定 idx
                callback_with_idx = partial(handle_result, idx, failed_house_ids, pbar)
                error_callback_with_idx = partial(handle_result, idx, failed_house_ids, pbar)
                # 使用 apply_async 提交任务
                pool.apply_async(worker, args=(args, data_dir, output_dir, args.subset, idx, datasets, house_id_to_sub_house_id),
                                callback=callback_with_idx,
                                error_callback=error_callback_with_idx)

            pool.close()
            pool.join()

        final_results = [r for r in results if not isinstance(r, Exception)]
        print(f'Current result: {sum(final_results)}', flush=True)

    if len(failed_house_ids) > 0: # fix3:对于失败的house，不要直接放入原来的house_ids，要用新的循环来解决
        print(f'Number of failed house_ids: {len(failed_house_ids)}', flush=True)
        if retry_count < max_retries:
            print(f"Retrying for the {retry_count + 1} time...", flush=True)
            retry_results = main(args, data_dir, output_dir, failed_house_ids, datasets, house_id_to_sub_house_id, retry_count + 1, max_retries)
            final_results.extend(retry_results)
        else:
            print(f"Reached the maximum retry count {max_retries}, still have {len(failed_house_ids)} house_ids failed", flush=True)

    return final_results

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

def str2bool(v):
    if isinstance(v, bool):
        return v
    if v.lower() in ('yes', 'true', 't', 'y', '1'):
        return True
    elif v.lower() in ('no', 'false', 'f', 'n', '0'):
        return False
    else:
        raise argparse.ArgumentTypeError('Boolean value expected.')

if __name__ == '__main__':
    # 创建解析器
    parser = argparse.ArgumentParser(description="示例: 处理命令行参数")

    # 添加参数
    parser.add_argument('--dataset', type=str, default="fifteen")
    parser.add_argument('--subset', type=str, default="train")
    parser.add_argument('--task', type=str, default="FetchType")
    parser.add_argument('--debug', type=str2bool, default=False)
    parser.add_argument('--num_worker', type=int, default=6)
    parser.add_argument('--mini_samples', type=int, default=200)
    parser.add_argument('--split', type=int, default=-1)

    parser.add_argument('--rgb_img', type=str2bool, default=False)
    parser.add_argument('--dep_img', type=str2bool, default=False)


    # 解析参数
    args = parser.parse_args()

    # dataset
    # 模型按照house_ids从datasets中读取house assets，因此datasets长度必须大于house_ids第一个房间的id，大概在100-200
    max_houses_per_split = {
        "train": int(1e9) if args.subset == "train" and args.debug == False else args.mini_samples, 
        "val": int(1e9) if args.subset == "val" and args.debug == False else args.mini_samples,
        }
    for _ in range(3):
        try:
            datasets = prior.load_dataset(
                dataset="spoc-data",
                entity="spoc-robot",
                revision="local-objaverse-procthor-houses",
                path_to_splits=None,
                split_to_path={
                    k: os.path.join(OBJAVERSE_HOUSES_DIR, f"{k}.jsonl.gz")
                    for k in max_houses_per_split.keys()
                },
                max_houses_per_split=max_houses_per_split,
            )
            break
        except Exception as e:
            print(f"Error loading assets: {e}")
            continue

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

    final_results = main(args, data_dir, output_dir, house_ids, datasets, house_id_to_sub_house_id)
    print(f'Final result: {sum(final_results)}')