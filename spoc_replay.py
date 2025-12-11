import json
import os

os.environ['OBJAVERSE_DATA_DIR']="~/zhongyufeng/code/spoc-robot-training/downloads/objaverse_assets/2023_07_28"
os.environ['OBJAVERSE_HOUSES_DIR']="~/zhongyufeng/code/spoc-robot-training/downloads/objaverse_houses/houses_2023_07_28"
# from utils.constants.stretch_initialization_utils import ALL_STRETCH_ACTIONS
# from dataclasses import dataclass, field


# action2idx = {action: i for i, action in enumerate(ALL_STRETCH_ACTIONS)}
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
from robouniview.data.data_utils  import deproject, cam
import open3d as o3d


data_dir = "~/zhongyufeng/code/spoc-robot-training/downloads/training_data/fifteen/FetchType"
subset = "train"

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

def quaternion_to_euler(x, y, z, w):
    """
    将四元数转换为欧拉角
    :param q: 四元数，格式为 [w, x, y, z]
    :return: 欧拉角，格式为 [roll, pitch, yaw]
    """
    # 计算roll（X轴旋转）
    sinr_cosp = 2 * (w * x + y * z)
    cosr_cosp = 1 - 2 * (x * x + y * y)
    roll = math.atan2(sinr_cosp, cosr_cosp)

    # 计算pitch（Y轴旋转）
    sinp = 2 * (w * y - z * x)
    if abs(sinp) >= 1:
        pitch = math.copysign(math.pi / 2, sinp)  # 使用90度
    else:
        pitch = math.asin(sinp)

    # 计算yaw（Z轴旋转）
    siny_cosp = 2 * (w * z + x * y)
    cosy_cosp = 1 - 2 * (y * y + z * z)
    yaw = math.atan2(siny_cosp, cosy_cosp)

    return np.degrees([roll, pitch, yaw])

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
    """
    计算相机的外参矩阵。
    
    参数:
    position -- 相机在世界坐标系中的位置，形如[x, y, z]的numpy数组。
    rotation -- 相机的旋转，使用欧拉角（yaw, pitch, roll）或四元数表示的旋转矩阵，形如[yaw, pitch, roll]或四元数。
    
    返回:
    extrinsic_matrix -- 4x4的外参矩阵。
    """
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
    """
    递归遍历字典，创建 HDF5 组或数据集。
    
    :param parent_group: 当前的 HDF5 组
    :param data: 当前的数据，可以是字典或 numpy 数组
    """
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

# # calib
# idx = 1
# traj = dict(
#     calib={}
#     )
# traj["calib"][idx] = {}
# cameraHorizon = 30.000059127807617
# base_rot = np.array(list({'x': -0.0, 'y': 0.0, 'z': 0.0}.values()))

# static_fov = 60
# static_pos = np.array([2.25192022, 1.44569302, 7.31788063])
# static_rot = np.array([30.00005913,  0.        ,  0.        ])
# traj["calib"][idx]["rgb_static"] = {} 
# traj["calib"][idx]["rgb_static"]['extrinsic_matrix'] = calculate_extrinsic_matrix(static_pos, static_rot)
# traj["calib"][idx]["rgb_static"]['intrinsic_matrix'] = calculate_intrinsic_matrix(static_fov, 396, 224)

# output_path = os.path.join(data_dir, "replay", f"{subset}.hdf5")
# f_out = h5py.File(output_path, "w")
# traj_grp = f_out.create_group(str(0))
# recursively_create_groups(traj_grp, traj, "calib")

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

def get_pointcloud(traj, idx, house_id):
    # 从相机坐标到世界坐标的变换，取逆
    static_extrinsic_matrix = np.linalg.inv(traj["calib"]["rgb_static"]['extrinsic_matrix'][idx])
    gripper_extrinsic_matrix = np.linalg.inv(traj["calib"]["rgb_gripper"]['extrinsic_matrix'][idx])
    one_extrinsic_matrix = np.linalg.inv(traj["calib"]["rgb_one"]['extrinsic_matrix'][idx])
    # 由于不同任务世界坐标系不同，这里使用本体坐标统一世界坐标系到本体上。
    static_extrinsic_matrix = np.dot(static_extrinsic_matrix, traj["base_pose"][0])
    gripper_extrinsic_matrix = np.dot(gripper_extrinsic_matrix, traj["base_pose"][0])
    # # 平移矩阵 T_translate
    # T_translate = np.array([
    #     [1, 0, 0, -0.174],    # 
    #     [0, 1, 0, 0.0],     # 
    #     [0, 0, 1, 0],    # 
    #     [0, 0, 0, 1] 
    # ])
    # gripper_extrinsic_matrix = np.dot(gripper_extrinsic_matrix, T_translate)
    # 这里*-1是为了deproject
    static_extrinsic_matrix = static_extrinsic_matrix * np.array([[1,1,1,1],[-1,-1,-1,-1],[-1,-1,-1,-1],[1,1,1,1]])
    gripper_extrinsic_matrix = gripper_extrinsic_matrix * np.array([[1,1,1,1],[-1,-1,-1,-1],[-1,-1,-1,-1],[1,1,1,1]])
    one_extrinsic_matrix = one_extrinsic_matrix * np.array([[1,1,1,1],[-1,-1,-1,-1],[-1,-1,-1,-1],[1,1,1,1]])

    # 将处理后的cam外参+内参用于反投影深度图到3D坐标（即点云）
    static_cam = cam(static_extrinsic_matrix, traj["static_rgb"][idx].shape[0], traj["static_rgb"][idx].shape[1], traj["cam_config"]["static_fov"][idx])
    gripper_cam = cam(gripper_extrinsic_matrix, traj["gripper_rgb"][idx].shape[0], traj["gripper_rgb"][idx].shape[1], traj["cam_config"]["gripper_fov"][idx])
    one_cam = cam(one_extrinsic_matrix, traj["one_rgb"][idx].shape[0], traj["one_rgb"][idx].shape[1], traj["cam_config"]["one_fov"][idx])

    static_pcd = deproject(
        static_cam, traj["static_depth"][idx],  #注意这里没有翻转
        homogeneous=False, sanity_check=False
    ).transpose(1, 0)

    gripper_pcd = deproject(
        gripper_cam, traj["gripper_depth"][idx], #注意这里没有翻转
        homogeneous=False, sanity_check=False
    ).transpose(1, 0)

    one_pcd = deproject(
        one_cam, traj["one_depth"][idx], #注意这里没有翻转
        homogeneous=False, sanity_check=False
    ).transpose(1, 0)

    rgb = {}
    rgb['rgb_static'] = traj["static_rgb"][idx]
    rgb['rgb_gripper'] = traj["gripper_rgb"][idx]
    rgb['rgb_one'] = traj["one_rgb"][idx]

    # rgb拉直
    static_rgb = np.reshape(
        rgb['rgb_static'], (rgb['rgb_static'].shape[0] * rgb['rgb_static'].shape[1], 3)
    )
    gripper_rgb = np.reshape(
        rgb['rgb_gripper'], (rgb['rgb_gripper'].shape[0] * rgb['rgb_gripper'].shape[1], 3)
    )
    one_rgb = np.reshape(
        rgb['rgb_one'], (rgb['rgb_one'].shape[0] * rgb['rgb_one'].shape[1], 3)
    )
    # 点云的rgb
    pcd_rgb = np.concatenate([static_rgb, gripper_rgb], axis=0)
    pcd_rgb = pcd_rgb / 255

    tmp_path = "~/zhongyufeng/code/spoc-robot-training/exps/chores"
    if 1:
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(static_pcd[:, :3])
        pcd.colors = o3d.utility.Vector3dVector(static_rgb / 255)
        o3d.io.write_point_cloud(os.path.join(tmp_path, f"{house_id}_static_base_{idx}.pcd"), pcd)
        pcd.points = o3d.utility.Vector3dVector(gripper_pcd[:, :3])
        pcd.colors = o3d.utility.Vector3dVector(gripper_rgb / 255)
        o3d.io.write_point_cloud(os.path.join(tmp_path, f"{house_id}_gripper_base_{idx}.pcd"), pcd)
        # pcd.points = o3d.utility.Vector3dVector(one_pcd[:, :3])
        # pcd.colors = o3d.utility.Vector3dVector(one_rgb / 255)
        # o3d.io.write_point_cloud(os.path.join(tmp_path, f"{house_id}_one_{idx}.pcd"), pcd)

        cv2.imwrite(os.path.join(tmp_path, f"{house_id}_rgb_static_base_{idx}.jpg"), traj["static_rgb"][idx][:, :, ::-1])
        cv2.imwrite(os.path.join(tmp_path, f"{house_id}_rgb_gripper_base_{idx}.jpg"), traj["gripper_rgb"][idx][:, :, ::-1])
        # cv2.imwrite(os.path.join(tmp_path, f"{house_id}_rgb_one_{idx}.jpg"), traj["one_rgb"][idx][:, :, ::-1])

# dataset
max_houses_per_split = {
    "train": int(10) if subset == "train" else 0, 
    "val": int(10) if subset == "val" else 0
    }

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

# gt
house_id_to_sub_house_id_json = os.path.join(
            data_dir, f"house_id_to_sub_house_id_{subset}.json"
        )
# select house files based on the process id
with open(house_id_to_sub_house_id_json, "r") as f:
    house_id_to_sub_house_id = json.load(f)

house_ids = sorted(list(house_id_to_sub_house_id.keys()))
assert len(house_ids) > 0, f"{data_dir}/{subset} doesn't exist or has no houses"

debug = True

if debug:
    house_ids = house_ids[:1]

output_dir = "~/zhongyufeng/spoc/fifteen/FetchType/replay"

# 所有房子
for house_id in tqdm(house_ids):
    house_dir = os.path.join(data_dir, subset, house_id)

    # 创建house_id输出文件夹
    output_house_dir = os.path.join(output_dir, subset, house_id)
    if not os.path.exists(output_house_dir):
        os.makedirs(output_house_dir)

    # 创建traj_id输出hdf5
    output_hdf5 = os.path.join(output_house_dir, "hdf5_sensors_test.hdf5")
    f_out = h5py.File(output_hdf5, "w")
    house_grp = f_out.create_group(str(house_id))

    # reset controller
    scene = datasets[subset][int(house_id)]
    # 所有轨迹
    for sub_house_id in house_id_to_sub_house_id[house_id]:
        # 创建traj_id输出文件夹
        output_traj_dir = os.path.join(output_dir, subset, house_id, sub_house_id)
        if not os.path.exists(output_traj_dir):
            os.makedirs(output_traj_dir)

        traj_grp = house_grp.create_group(str(sub_house_id))

        traj = dict(
            static_rgb=[], 
            gripper_rgb=[], 
            one_rgb=[], 
            static_depth=[], 
            gripper_depth=[], 
            one_depth=[], 
            actions=[], 
            calib=dict(
                rgb_static = dict(
                    extrinsic_matrix=[],
                    intrinsic_matrix=[],
                ),
                rgb_gripper = dict(
                    extrinsic_matrix=[],
                    intrinsic_matrix=[],
                ),
                rgb_one = dict(
                    extrinsic_matrix=[],
                    intrinsic_matrix=[],
                ),
            ), 
            cam_config=dict(
                static_fov=[],
                gripper_fov=[],
                one_fov=[],
            ),
            base_pose=[],
            language=None,
        )

        bad_case = False
        sample_id = f"house={house_id},sub_house_id={sub_house_id}"
        # print("processing:", sample_id)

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
            renderImageSynthesis=True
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
            renderImageSynthesis=True
        )

        event = controller.step(
            action="AddThirdPartyCamera",
            position=dict(x=1, y=1, z=1),
            rotation=dict(x=0, y=0, z=0),
            fieldOfView=90,
            renderImageSynthesis=True
        )

        img_queue = []
        img_queue_gr = []
        for idx in range(len(last_action_str)):
            if last_action_str[idx] == "end": break

            # rgb img
            static_rgb = event.frame # 224 396 3
            gripper_rgb = event.third_party_camera_frames[0][:, :, :3] # 224 396 3
            one_rgb = event.third_party_camera_frames[1][:, :, :3] # 224 396 3
            traj["static_rgb"].append(static_rgb) 
            traj["gripper_rgb"].append(gripper_rgb) 
            traj["one_rgb"].append(one_rgb) 

            # depth img 单位m
            static_depth = event.depth_frame # 224 396 
            gripper_depth = event.third_party_depth_frames[0] # 224 396 
            one_depth = event.third_party_depth_frames[1] # 224 396 
            traj["static_depth"].append(static_depth) # 224 396 
            traj["gripper_depth"].append(gripper_depth) # 224 396 
            traj["one_depth"].append(one_depth) # 224 396 

            # cam_config
            static_fov = np.array(event.metadata["fov"]) # 58.70000076293945
            gripper_fov = np.array(event.metadata["thirdPartyCameras"][0]["fieldOfView"]) # 58.900001525878906
            one_fov = np.array(event.metadata["thirdPartyCameras"][1]["fieldOfView"]) # 58.900001525878906
            traj["cam_config"]["static_fov"].append(static_fov)
            traj["cam_config"]["gripper_fov"].append(gripper_fov)
            traj["cam_config"]["one_fov"].append(one_fov)

            # base pose
            base_pos = np.array(list(event.metadata["agent"]["position"].values())) # array([2.25      , 0.90099216, 7.25      ])
            base_pos_new = [base_pos[0], -base_pos[1], base_pos[2]]
            base_rot = np.array(list(event.metadata["agent"]["rotation"].values())) # array([-0.,  0.,  0.])
            base_pos_matrix = calculate_extrinsic_matrix(base_pos_new, base_rot)
            traj["base_pose"].append(base_pos_matrix)

            # calib
            cameraHorizon = event.metadata["agent"]["cameraHorizon"] # 30.000059127807617
            base_rot = event.metadata["agent"]["rotation"] # {'x': -0.0, 'y': 90.0, 'z': 0.0}

            static_pos = np.array(list(event.metadata["cameraPosition"].values())) # array([2.46788025, 1.44569302, 1.19807959])
            static_rot = np.array(list(dict(x=cameraHorizon, y=base_rot['y'], z=base_rot['z']).values())) # array([30.00005531, 90.        ,  0.        ])
            static_pos = [static_pos[0], -static_pos[1], static_pos[2]]
            static_rot_new = [-static_rot[0], static_rot[1], static_rot[2]]
            traj["calib"]["rgb_static"]['extrinsic_matrix'].append(calculate_extrinsic_matrix(static_pos, static_rot_new))
            traj["calib"]["rgb_static"]['intrinsic_matrix'].append(calculate_intrinsic_matrix(static_fov, static_rgb.shape[1], static_rgb.shape[0]))

            gripper_pos = np.array(list(event.metadata["thirdPartyCameras"][0]["position"].values())) # array([2.34115124, 1.42482579, 1.1460948 ])
            gripper_rot = np.array(list(event.metadata["thirdPartyCameras"][0]["rotation"].values())) # array([ 2.99999905e+01,  1.80000000e+02, -7.47154218e-07])
            gripper_pos = [gripper_pos[0], -gripper_pos[1], gripper_pos[2]]
            gripper_rot_new = [-gripper_rot[0], gripper_rot[1], gripper_rot[2]]
            traj["calib"]["rgb_gripper"]['extrinsic_matrix'].append(calculate_extrinsic_matrix(gripper_pos, gripper_rot_new))
            traj["calib"]["rgb_gripper"]['intrinsic_matrix'].append(calculate_intrinsic_matrix(gripper_fov, gripper_rgb.shape[1], gripper_rgb.shape[0]))

            one_pos = np.array(list(event.metadata["thirdPartyCameras"][1]["position"].values())) # array([2.34115124, 1.42482579, 1.1460948 ])
            one_rot = np.array(list(event.metadata["thirdPartyCameras"][1]["rotation"].values())) # array([ 2.99999905e+01,  1.80000000e+02, -7.47154218e-07])
            traj["calib"]["rgb_one"]['extrinsic_matrix'].append(calculate_extrinsic_matrix(one_pos, one_rot))
            traj["calib"]["rgb_one"]['intrinsic_matrix'].append(calculate_intrinsic_matrix(one_fov, one_rgb.shape[1], one_rgb.shape[0]))

            # action
            traj["actions"].append(last_action_str[idx + 1])

            event = agent_step(controller, last_action_str[idx + 1], last_agent_location[idx + 1])
            # 检测是否所有动作执行结果都一致
            if event.metadata["lastActionSuccess"] != bool(last_action_success[idx + 1]):
                print(sample_id, "failed!")
                # 记录到txt文件里
                bad_case = os.path.join("~/zhongyufeng/spoc/fifteen/FetchType/replay", subset, "bad_case.txt")
                with open(bad_case, 'a') as file:
                    file.write(sample_id + '\n')
                
                bad_case = True
                break

        # traj_grp.create_dataset("static_rgb", data=np.array(traj["static_rgb"]), compression="gzip")
        # traj_grp.create_dataset("gripper_rgb", data=np.array(traj["gripper_rgb"]), compression="gzip")
        # traj_grp.create_dataset("static_depth", data=np.array(traj["static_depth"], dtype=np.float16), compression="gzip", compression_opts=9)
        # traj_grp.create_dataset("gripper_depth", data=np.array(traj["gripper_depth"], dtype=np.float16), compression="gzip", compression_opts=9)

        # for axe in [0, 1, 2]:
        #     for deg in [-30, 0, 30]:
        #         static_rgb = event.frame # 224 396 3
        #         static_depth = event.depth_frame # 224 396 
        #         static_fov = np.array(event.metadata["fov"]) # 58.70000076293945
        #         static_pos = np.array([0, 0, 0])

        #         static_rot = [0, 0, 0]
        #         static_rot[axe] = deg
        #         static_extrinsic_matrix = calculate_extrinsic_matrix(static_pos, static_rot)
        #         static_extrinsic_matrix = np.linalg.inv(static_extrinsic_matrix)
        #         static_extrinsic_matrix = static_extrinsic_matrix * np.array([[1,1,1,1],[-1,-1,-1,-1],[-1,-1,-1,-1],[1,1,1,1]])

        #         # 将处理后的cam外参+内参用于反投影深度图到3D坐标（即点云）
        #         static_cam = cam(static_extrinsic_matrix, static_rgb.shape[0], static_rgb.shape[1], static_fov)

        #         static_pcd = deproject(
        #             static_cam, static_depth,  #注意这里没有翻转
        #             homogeneous=False, sanity_check=False
        #         ).transpose(1, 0)

        #         rgb = {}
        #         rgb['rgb_static'] = static_rgb
        #         # rgb拉直
        #         static_rgb = np.reshape(
        #             rgb['rgb_static'], (rgb['rgb_static'].shape[0] * rgb['rgb_static'].shape[1], 3)
        #         )
        #         # 点云的rgb
        #         pcd_rgb = static_rgb
        #         pcd_rgb = pcd_rgb / 255

        #         tmp_path = "~/zhongyufeng/code/spoc-robot-training/exps/chores"
        #         pcd = o3d.geometry.PointCloud()
        #         pcd.points = o3d.utility.Vector3dVector(static_pcd[:, :3])
        #         pcd.colors = o3d.utility.Vector3dVector(static_rgb / 255)
        #         o3d.io.write_point_cloud(os.path.join(tmp_path, f"static_{axe}_{deg}.pcd"), pcd)
        #         # pcd.points = o3d.utility.Vector3dVector(gripper_pcd[:, :3])
        #         # pcd.colors = o3d.utility.Vector3dVector(gripper_rgb / 255)
        #         # o3d.io.write_point_cloud(os.path.join(tmp_path, "gripper_new.pcd"), pcd)

        #         # cv2.imwrite(os.path.join(tmp_path, "rgb_static.jpg"), traj["static_rgb"][0][:, :, ::-1])
        #         # cv2.imwrite(os.path.join(tmp_path, "rgb_gripper.jpg"), traj["gripper_rgb"][0][:, :, ::-1])                

        if bad_case:
            continue

        # recursively_create_groups(traj_grp, traj, "calib") # json.dumps(traj["calib"], indent=4)
        # recursively_create_groups(traj_grp, traj, "cam_config") # json.dumps(traj["cam_config"], indent=4)
        # traj_grp.create_dataset("base_pose", data=np.array(traj["base_pose"]))

        # dtype = h5py.string_dtype(encoding='utf-8')
        # traj_grp.create_dataset("actions", data=traj["actions"], dtype=dtype)
        # traj_grp.create_dataset("language", data=traj["language"], dtype=dtype)

        # eval_log_dir = os.path.join(output_traj_dir, f"static_depth.npz")
        # np.savez_compressed(eval_log_dir, np.array(traj["static_depth"], dtype=np.float16))

        # eval_log_dir = os.path.join(output_traj_dir, f"gripper_depth.npz")
        # np.savez_compressed(eval_log_dir, np.array(traj["gripper_depth"], dtype=np.float16))

        # eval_log_dir = os.path.join(output_house_dir, f"static_rgb_{sub_house_id}.mp4")
        # img_clip = ImageSequenceClip(traj["static_rgb"], fps=10)
        # img_clip.write_videofile(eval_log_dir, fps=10)

        # eval_log_dir = os.path.join(output_house_dir, f"gripper_rgb_{sub_house_id}.mp4")
        # img_clip = ImageSequenceClip(traj["gripper_rgb"], fps=10)
        # img_clip.write_videofile(eval_log_dir, fps=10)

        # eval_log_dir = os.path.join(output_house_dir, f"static_depth_{sub_house_id}.mp4")
        # img_clip = ImageSequenceClip(traj["static_depth"], fps=10)
        # img_clip.write_videofile(eval_log_dir, fps=10)

        # eval_log_dir = os.path.join(output_house_dir, f"gripper_depth_{sub_house_id}.mp4")
        # img_clip = ImageSequenceClip(traj["gripper_depth"], fps=10)
        # img_clip.write_videofile(eval_log_dir, fps=10)

        # save_img(output_traj_dir, traj, "static_rgb")
        # save_img(output_traj_dir, traj, "gripper_rgb")

        # # 压缩文件夹，设置压缩程度为 9（最大压缩）
        # zip_folder_with_compression(output_traj_dir, f"{output_traj_dir}.zip", compression_level=zipfile.ZIP_DEFLATED)

        # # 压缩文件夹为 ZIP 文件
        # shutil.make_archive(base_name=output_traj_dir, format='zip', root_dir=output_traj_dir)
        # # 删除原始文件夹
        # shutil.rmtree(output_traj_dir)

        get_pointcloud(traj, 0, house_id)
        # get_pointcloud(traj, len(traj["actions"]) // 2, house_id)

        if debug:
            break

    f_out.close()



print("done!")