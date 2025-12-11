import multiprocessing
import time
from tqdm import tqdm
import argparse

import json
import gzip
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
from itertools import chain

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
from utils.data_generation_utils.navigation_utils import (
    get_rooms_polymap_and_type,
    get_room_id_from_location,
    rotation_from,
)
from utils.bbox_utils import get_basis_for_3d_box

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

ALIGNMENT_THRESHOLD = 180
from contextlib import contextmanager
from environment.spoc_objects import SPOCObject

@contextmanager
def include_object_metadata_context(controller):
    needs_reset = len(controller.last_event.metadata["objects"]) == 0
    try:
        if needs_reset:
            controller.step("ResetObjectFilter")
            assert controller.last_event.metadata["lastActionSuccess"]
        yield None
    finally:
        if needs_reset:
            obj_meta = controller.last_event.metadata["objects"]
            controller.step("SetObjectFilter", objectIds=[])
            controller.last_event.metadata["objects"] = obj_meta
            assert controller.last_event.metadata["lastActionSuccess"]

def get_object(controller, object_id: str, include_receptacle_info: bool = False):
    """
    NOTE: It may be much less efficient to `include_receptacle_info` than to not.

    :param object_id:
    :param include_receptacle_info:
    :return:
    """
    if include_receptacle_info or any(
        object_id == o["objectId"] for o in controller.last_event.metadata["objects"]
    ):
        with include_object_metadata_context(controller):
            return SPOCObject(controller.last_event.get_object(object_id))

    meta = controller.step(
        action="GetObjectMetadata", objectIds=[object_id], raise_for_failure=True
    ).metadata["actionReturn"][0]

    del meta[
        "parentReceptacles"
    ]  # This will always be None when using GetObjectMetadata so remove it so there is no ambiguity
    return SPOCObject(meta)

def get_object_position(controller, object_id):
    try:
        return get_object(controller, object_id)["position"]
    except KeyError:
        event = get_object(controller, object_id)
        print(event)
        print(object_id)

def get_agent_alignment_to_object(controller, object_id: str, use_arm_orientation: bool = False):
    current_agent_pose = get_current_agent_full_pose(controller) # 本体位置和朝向
    if use_arm_orientation: # 如果是夹爪相机看到的，那么绕y轴旋转90度到夹爪相机朝向
        current_agent_pose = copy.deepcopy(current_agent_pose)
        current_agent_pose["rotation"]["y"] += 90
    object_location = get_object_position(controller, object_id) # 获取物体的位置
    vector = rotation_from(current_agent_pose, object_location) # 表示物体相对于机器人的旋转角。如果是-10度，那么说明机器人要顺时针方向旋转10度才和物体同向
    return vector

def manipulation_camera_segmentation(
    controller,
):
    if controller.last_event.instance_segmentation_frame is None:
        controller.step("Pass", renderImageSynthesis=True)
        assert controller.last_event.instance_segmentation_frame is not None, (
            "Must pass `renderInstanceSegmentation=True` on initialization"
            " to obtain a manipulation_camera_segmentation"
        )

    return controller.last_event.third_party_instance_masks[0]

def navigation_camera_segmentation(
    controller,
):
    if controller.last_event.instance_segmentation_frame is None:
        controller.step("Pass", renderImageSynthesis=True)
        assert controller.last_event.instance_segmentation_frame is not None, (
            "Must pass `renderInstanceSegmentation=True` on initialization"
            " to obtain a navigation_camera_segmentation"
        )

    return controller.last_event.instance_masks

def is_any_object_sufficiently_visible_and_in_center_frame(
    controller: "StretchController",
    object_ids: List[str],
    scale: float = 1.5e4,
    manipulation_camera=False,
    absolute_min_pixels: int = 5, # 表示物体可见的最小像素数量（默认为 5 个像素）
):
    # Note: this code assumes INTEL_VERTICAL_FOV = 59 is used
    # Note: small object of e.g. 0.15 * 0.15 -> 0.0225 m2 (scale ~10,000 for 200 pixels) 如果物体的表面积为0.0225 m2，那么经过scale（10,000）放大为200个像素，相当于认为1cm2等于1像素
    # Also, constraining the maximum threshold to be 1000 (the old one for non-SMALL_TYPES), 表示物体可见的最大像素数量（默认为 1000 个像素）
    # and the minimum to be 200 (the old one for SMALL_TYPES). 表示物体可见的最小像素数量（默认为 200 个像素）
    # Note: Using default scale=15,000 instead of 10,000 as `ProportionOfObjectVisible` resolves it. 经过scale（15,000）放大为200个像素，相当于认为1cm2等于1.5像素
    # Note: default image height = 224 -> 224 ^ 2 = 50176 pixels is the area for a 1:1 image shape ratio. 将图像尺寸调整为224*224的正方形，即视野中央位置
    # 计算每个物体的像素上限值
    # scale_to_apply = scale * (224 ** 2) / 50176 # 物体表面积与像素个数的比例scale为15,000
    # pixel_mass_thresholds = {} # 存放物体的像素上限值
    # for oid in object_ids:
    #     if manipulation_camera: # 如果是夹爪相机，直接认为物体的像素上限值为200
    #         pixel_mass_thresholds[oid] = absolute_min_pixels
    #     else: # 如果是本体相机，需要通过物体表面积来计算像素上限值
    #         # # d1, d2, d3 are the dimensions of the bbox, in meters
    #         try:
    #             _, mags = get_basis_for_3d_box(controller.get_object(oid)) # 获取物体的 3D 包围盒尺寸（d1, d2, d3），单位为m
    #         except (KeyboardInterrupt, SystemExit):
    #             raise
    #         except:
    #             # This is a hack to deal with the fact that the basis `get_basis_for_3d_box` may
    #             # fail for some objects. In that case, we just use the default value of 200.
    #             pixel_mass_thresholds[oid] = absolute_min_pixels # 对于无法获取 3D 包围盒的物体，直接认为物体的像素上限值为200
    #             continue
    #         d1, d2, d3 = tuple(mags)
    #         largest_bbox_face_area = max(d1 * d2, d2 * d3, d3 * d1) # 根据物体的 3D 包围盒尺寸（d1, d2, d3），以物体6个面的最大面积作为物体的像素上限值
    #         pixel_mass_thresholds[oid] = max(
    #             min(scale_to_apply * largest_bbox_face_area, 1000), absolute_min_pixels # 物体的像素上限值被限制在 200 到 1000 之间
    #         )
    # 计算每个物体的对齐度和像素占比
    oid_to_seg = None
    target_visibility_quant = {} # 存放物体的像素个数对齐度和像素占比
    for oid in object_ids:
        alignment = abs(
            get_agent_alignment_to_object(controller, oid, use_arm_orientation=manipulation_camera) # 表示物体相对于机器人的旋转角。如果是-10度，那么说明机器人要顺时针方向旋转10度才和物体同向
        )
        # if alignment <= ALIGNMENT_THRESHOLD: # 只有物体相对于机器人的旋转角小于+-30度，物体才被认为在中央视野内
        if oid_to_seg is None: # 获取instance_masks
            # Have to do this here to avoid loading the segmentation masks
            # when we don't need to
            oid_to_seg = (
                manipulation_camera_segmentation(controller)
                if manipulation_camera
                else navigation_camera_segmentation(controller)
            )
        try:
            pixel_mass = oid_to_seg[oid].sum() # 获取物体在图像中的像素数量
            # empty_top = (
            #     None  # MANIP CAMERA ONLY: Make sure there are at least 10% empty pixels on top of the image
            #     if not manipulation_camera
            #     else (
            #         oid_to_seg[oid][: int(0.1 * 224)] == 0 # 检查图像顶部 10% 的区域是否为空，确保物体没有占据图像顶部
            #     ).all()
            # )
        except KeyError:
            pixel_mass = 0
            # empty_top = False

        target_visibility_quant[oid] = {
            "alignment": alignment, # 对齐度
            "pixel_mass": pixel_mass, # 像素占比
            # "empty_top": empty_top, # 顶部是否为空
        }

    sufficient_visibility = []
    for obj_id, obj_data in target_visibility_quant.items():
        # if obj_data["alignment"] >= ALIGNMENT_THRESHOLD: # 对齐度需要在+-30度以内，否则pass
        #     continue

        if obj_data["pixel_mass"] < absolute_min_pixels: # 像素占比需要超过200个像素，否则pass
            continue

        # if obj_data["pixel_mass"] <= pixel_mass_thresholds[obj_id]: # 检查物体的像素质量是否大于像素上限值，也就是自己的最大的一个面
        #     # The pixel mass threshold can be overly strict so we include here an approximate check 这样的检查过于严格，所以考虑可见比例
        #     # to see if the object is > prop_visible_threshold visible and, if it is, we say its ok.
        #     prop_visible = controller.step(
        #         action="ProportionOfObjectVisible",
        #         objectId=list(target_visibility_quant.keys())[0],
        #     ).metadata["actionReturn"]
        #     if prop_visible < PROP_VISIBLE_THRESHOLD: # 物体的可见比例需要超过0.8，否则pass
        #         continue

        # if obj_data["empty_top"] is not None and (not obj_data["empty_top"]):
        #     continue

        sufficient_visibility.append(obj_id)

    return sufficient_visibility

def world_to_local_position(point_world, extrinsic_matrix):
    """
    将点从世界坐标系转换到局部坐标系。

    :param point_world: 点在世界坐标系中的位置 (numpy 数组)
    :param extrinsic_matrix: 外参矩阵 (4x4 numpy 数组)
    :return: 点在局部坐标系中的位置 (numpy 数组)
    """
    # 将点转换为齐次坐标
    point_world_homogeneous = np.append(point_world, 1.0)
    
    # 计算局部坐标
    point_local_homogeneous = np.dot(np.linalg.inv(extrinsic_matrix), point_world_homogeneous)
    
    # 返回非齐次坐标
    return point_local_homogeneous[:3]

def world_to_local_rotation(euler_a_world, euler_b_world):
    # 只考虑 y 轴旋转
    y_a = euler_a_world[1]
    y_b = euler_b_world[1]

    # 计算局部 y 轴旋转
    y_local = y_a - y_b

    # 返回旋转后的欧拉角，保持 x 和 z 为 0
    return np.array([0.0, y_local, 0.0])

def calculate_relative_distance(controller, object_id):
    current_agent_pose = get_current_agent_full_pose(controller) # 本体位置和朝向
    object_location = get_object_position(controller, object_id) # 获取物体的位置

    # 获取agent的坐标
    agent_x = current_agent_pose["position"]["x"]
    # agent_y = current_agent_pose["position"]["y"]
    agent_z = current_agent_pose["position"]["z"]

    # 获取object的坐标
    object_x = object_location["x"]
    # object_y = object_location["y"]
    object_z = object_location["z"]

    # 计算欧几里得距离
    distance = math.sqrt((agent_x - object_x)**2 +
                        #  (agent_y - object_y)**2 +
                         (agent_z - object_z)**2)

    return distance

def get_visible_object_with_parameters(controller, object_ids, absolute_min_pixels=200):
    scale_to_apply = 15000 # 物体表面积与像素个数的比例scale为15,000
    # 计算每个物体的像素上限值
    pixel_mass_thresholds = {} # 存放物体的像素上限值
    for oid in object_ids:
        # 如果是本体相机，需要通过物体表面积来计算像素上限值
        # # d1, d2, d3 are the dimensions of the bbox, in meters
        try:
            _, mags = get_basis_for_3d_box(get_object(controller, oid)) # 获取物体的 3D 包围盒尺寸（d1, d2, d3），单位为m
        except (KeyboardInterrupt, SystemExit):
            raise
        except:
            # This is a hack to deal with the fact that the basis `get_basis_for_3d_box` may
            # fail for some objects. In that case, we just use the default value of 200.
            pixel_mass_thresholds[oid] = 200 # 对于无法获取 3D 包围盒的物体，直接认为物体的像素上限值为200
            continue
        d1, d2, d3 = tuple(mags)
        largest_bbox_face_area = max(d1 * d2, d2 * d3, d3 * d1) # 根据物体的 3D 包围盒尺寸（d1, d2, d3），以物体6个面的最大面积作为物体的像素上限值
        pixel_mass_thresholds[oid] = max(
            min(scale_to_apply * largest_bbox_face_area, 1000), absolute_min_pixels # 物体的像素上限值被限制在 200 到 1000 之间
        )
    # 计算每个物体的夹角和像素占比
    oid_to_seg = None
    target_visibility_quant = {} # 存放物体的像素个数对齐度和像素占比
    for oid in object_ids:
        # 计算距离
        distance = calculate_relative_distance(controller, oid)
        # 计算夹角
        alignment = abs(
            get_agent_alignment_to_object(controller, oid, use_arm_orientation=False) # 表示物体相对于机器人的旋转角。如果是-10度，那么说明机器人要顺时针方向旋转10度才和物体同向
        )
        # 计算实际像素
        if oid_to_seg is None: # 获取instance_masks
            # Have to do this here to avoid loading the segmentation masks
            # when we don't need to
            oid_to_seg = (navigation_camera_segmentation(controller))
        try:
            pixel_mass = oid_to_seg[oid].sum() # 获取物体在图像中的像素数量
        except KeyError:
            pixel_mass = 0
            empty_top = False

        # 计算像素占比
        prop_visible = controller.step(
            action="ProportionOfObjectVisible",
            objectId=oid, # list(target_visibility_quant.keys())[0],
        ).metadata["actionReturn"]

        target_visibility_quant[oid] = {
            "distance": distance, # 距离
            "alignment": alignment, # 对齐度
            "pixel_mass": pixel_mass, # 像素占比
            "pixel_mass_threshold": pixel_mass_thresholds[oid], # 最大像素
            "proportion_visible": prop_visible,
        }

    sufficient_visibility = {}
    un_sufficient_visibility = {}
    for obj_id, obj_data in target_visibility_quant.items():
        if obj_data["distance"] > 2: # 距离需要在2m以内，否则pass
            un_sufficient_visibility[obj_id] = target_visibility_quant[obj_id]
            continue

        if obj_data["alignment"] >= 10: # 对齐度需要在+-10度以内，否则pass
            un_sufficient_visibility[obj_id] = target_visibility_quant[obj_id]
            continue

        if obj_data["pixel_mass"] < absolute_min_pixels: # 像素占比需要超过200个像素，否则pass
            un_sufficient_visibility[obj_id] = target_visibility_quant[obj_id]
            continue

        if obj_data["pixel_mass"] <= pixel_mass_thresholds[obj_id]: # 检查物体的像素质量是否大于像素上限值，也就是自己的最大的一个面
            # The pixel mass threshold can be overly strict so we include here an approximate check 这样的检查过于严格，所以考虑可见比例
            # to see if the object is > prop_visible_threshold visible and, if it is, we say its ok.
            if obj_data["proportion_visible"] < 0.8: # 如果像素质量没有超过自己最大的一个面，那么物体的可见比例需要超过0.8，否则pass
                un_sufficient_visibility[obj_id] = target_visibility_quant[obj_id]
                continue
        
        sufficient_visibility[obj_id] = target_visibility_quant[obj_id]

    return sufficient_visibility, un_sufficient_visibility

def convert_to_serializable(obj):
    if isinstance(obj, np.int64):
        return int(obj)
    raise TypeError(f"Object of type {type(obj)} is not JSON serializable")

# 定义工作函数
def worker(args, data_dir, output_dir, subset, house_id, datasets, house_id_to_sub_house_id):
    try:
        # 创建house_id输出文件夹
        output_house_dir = os.path.join(output_dir, subset, house_id)
        if not os.path.exists(output_house_dir): # 如果不存在房间dir，说明之前跳过了这个房间，不要生成E-EQA.txt文件
            house_num = 1 # 返回房间数量，而不是轨迹数量
            return house_num

        house_num = 0
        # 判断是否已经处理过
        if os.path.exists(os.path.join(output_dir, subset, house_id, "E-EQA.txt")):
            # traj_num = count_zip_files(output_house_dir)
            # traj_num = count_folders_in_directory(output_house_dir)
            house_num = 1 # 返回房间数量，而不是轨迹数量
            return house_num

        # # 创建house_id输出hdf5
        # file_name = "hdf5_sensors_test.hdf5" if args.debug else "hdf5_sensors.hdf5"
        # output_hdf5 = os.path.join(output_house_dir, file_name)
        # f_out = h5py.File(output_hdf5, "w")
        # house_grp = f_out.create_group(str(house_id))

        # 读取house_id输入
        house_dir = os.path.join(data_dir, subset, house_id)
        scene = datasets[subset][int(house_id)] # 277
        room_poly_map, room_type_dict = get_rooms_polymap_and_type(scene)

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
            # 创建traj_id输出文件夹
            output_traj_dir = os.path.join(output_house_dir, sub_house_id)
            if not os.path.exists(output_traj_dir): # 如果不存在轨迹dir，说明之前跳过了这个轨迹，同样也不生成json文件
                continue

            # traj_grp = house_grp.create_group(str(sub_house_id))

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

            traj_new = dict(
                room_names=[],
                visible_objects=[],
            )

            traj_end = dict(
                instruction=None,
                ids=[],
                visible_objects=[],
                un_visible_objects=[],
            )

            # 最后返回的是一个房间有多少条轨迹！！！
            bad_case_flag = False
            sample_id = f"house={house_id},sub_house_id={sub_house_id}"

            sensors_path = os.path.join(house_dir, "hdf5_sensors.hdf5")
            with h5py.File(sensors_path, "r") as f:
                grp = f[sub_house_id] # 轨迹id
                last_action_str = [convert_byte_to_string(row, None) for row in grp["last_action_str"]]
                last_action_success = grp["last_action_success"][:]
                last_agent_location = grp["last_agent_location"][:]
                traj["language"] = json_templated_to_NL_spec(convert_byte_to_string(grp["templated_task_spec"][0], None))
                traj_end["instruction"] = traj["language"]
            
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
            # 不需要保存rgb了
            # if house_num == 0: # 此处会让每条轨迹都保存一次rgb，最后保存的rgb是最后一条轨迹的rgb
            #     image = Image.fromarray(event.frame, mode='RGB')
            #     # 保存图像
            #     image_filename = os.path.join(output_house_dir, f'sample.jpg')
            #     image.save(image_filename, format='JPEG')


            # traj_end["goal_category"] = scene["metadata"]["roomSpecId"].split('-')[-1]
            # room_goal = scene["metadata"]["roomSpecId"].split('-')[1] # 需要和room_name进行比较以确认

            # target_ids = []
            # goal_num = int(scene["metadata"]["roomSpecId"].split('-')[-2])
            # goal_idx = -1
            all_objects = event.metadata["objects"] # 在step之前，获取scene中所有objects
            # for idx, obj in enumerate(all_objects):
            #     if traj_end["goal_category"].lower() == obj['name'].split('|')[0].lower():
            #         goal_idx = idx
            #         break

            # while goal_num > 0:
            #     target_ids.append(all_objects[goal_idx]['name'])
            #     print(all_objects[goal_idx]['position'])
            #     goal_num -= 1
            #     goal_idx += 1

            # waypoints = {}
            # if len(target_ids) > 0:
            #     for target in target_ids:
            #         target_position = get_object_position(controller, target)  # 这是绝对位置，y表示向上
            #         waypoints[target] = {}
            #         waypoints[target]["position"] = target_position

            # 确定开始遍历的下标
            start_index = max(len(last_action_str) - 3, 0)

            for idx in range(start_index, len(last_action_str)):
                if last_action_str[idx] == "end": break

                traj_end["ids"].append(idx)

                # rgb img
                static_rgb = event.frame # 224 396 3
                gripper_rgb = event.third_party_camera_frames[0][:, :, :3] # 224 396 3
                # traj["static_rgb"].append(static_rgb) 
                # traj["gripper_rgb"].append(gripper_rgb) 

                # depth img 单位m
                static_depth = event.depth_frame # 224 396 
                gripper_depth = event.third_party_depth_frames[0] # 224 396 
                # traj["static_depth"].append(static_depth) # 224 396 
                # traj["gripper_depth"].append(gripper_depth) # 224 396 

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

                # room_id = get_room_id_from_location(room_poly_map, base_pos)
                # room_name = room_type_dict[room_id]
                # traj_new["room_names"].append(room_name)

                # ne = controller.step("GetVisibleObjects", maxDistance=2)
                # candi = ne.metadata["actionReturn"]
                # sufficient_visibility = is_any_object_sufficiently_visible_and_in_center_frame(controller, object_ids=candi, absolute_min_pixels=100)
                # obs_dict = {}
                # obs = ne.metadata["objects"]
                # for o in obs:
                #     obs_dict[o['name']] = {'position': o['position'], 'rotation': o['rotation']}

                # vis_obj = []
                # for c in sufficient_visibility:
                #     obj_dict = {}
                #     if c in obs_dict:
                #         obj_dict['name'] = c
                #         extrinsic_matrix = calculate_extrinsic_matrix(static_pos, static_rot)
                #         position = world_to_local_position(np.array(list(obs_dict[c]['position'].values())), extrinsic_matrix)
                #         rotation = world_to_local_rotation(np.array(list(obs_dict[c]['rotation'].values())), static_rot)
                #         obj_dict['position'] = {'x': position[0], 'y': position[1], 'z': position[2]}
                #         obj_dict['rotation'] =  {'x': rotation[0], 'y': rotation[1], 'z': rotation[2]}
                #         vis_obj.append(obj_dict)

                # traj_new["visible_objects"].append(vis_obj)

                candi = controller.step("GetVisibleObjects", maxDistance=2).metadata["actionReturn"] # 获得当前帧所有可视物体
                vis_obj, un_vis_obj = get_visible_object_with_parameters(controller, object_ids=candi) # 计算每个可视物体的距离、夹角、可视面积、最大面积、可视比例

                traj_end["visible_objects"].append(vis_obj)

                traj_end["un_visible_objects"].append(un_vis_obj)

                event = agent_step(controller, last_action_str[idx + 1], last_agent_location[idx + 1])
                # # 检测是否所有动作执行结果都一致
                # if event.metadata["lastActionSuccess"] != bool(last_action_success[idx + 1]):
                #     print(sample_id, "failed!", flush=True)
                #     # 记录到txt文件里
                #     bad_case_path = os.path.join(output_dir, subset, "bad_case.txt")
                #     with open(bad_case_path, 'a') as file:
                #         file.write(sample_id + '\n')

                #     if sub_house_id in house_grp:
                #         del house_grp[sub_house_id]

                #     if os.path.exists(output_traj_dir):
                #         shutil.rmtree(output_traj_dir)
                    
                #     bad_case_flag = True
                #     # 跳出当前轨迹
                #     break

            # 保存traj_end
            file_path = os.path.join(output_traj_dir, "E-EQA.json.gz")

            # 将字典保存为压缩的 JSON 文件
            with gzip.open(file_path, 'wt', encoding='utf-8') as zipfile:
                json.dump(traj_end, zipfile, default=convert_to_serializable)

            # # 保存traj_new
            # file_path = os.path.join(output_traj_dir, "room_and_objects.json.gz")

            # # 将字典保存为 JSON 文件
            # with open(file_path, 'w') as json_file:
            #     json.dump(traj_new, json_file)

            # # 将字典保存为压缩的 JSON 文件
            # with gzip.open(file_path, 'wt', encoding='utf-8') as zipfile:
            #     json.dump(traj_new, zipfile)

            # 对于bad case的轨迹，不保存结果
            # if bad_case_flag:
            #     continue

            # recursively_create_groups(traj_grp, traj, "calib") # json.dumps(traj["calib"], indent=4)
            # recursively_create_groups(traj_grp, traj, "cam_config") # json.dumps(traj["cam_config"], indent=4)
            # recursively_create_groups(traj_grp, traj, "base_position")
            # recursively_create_groups(traj_grp, traj, "base_rotation")
            # recursively_create_groups(traj_grp, traj, "base_matrix")
            # recursively_create_groups(traj_grp, traj, "wrist_position")
            # recursively_create_groups(traj_grp, traj, "wrist_rotation")
            # recursively_create_groups(traj_grp, traj, "is_hold")
            # recursively_create_groups(traj_grp, traj, "house_id")

            # dtype = h5py.string_dtype(encoding='utf-8')
            # traj_grp.create_dataset("actions", data=traj["actions"], dtype=dtype)
            # traj_grp.create_dataset("language", data=traj["language"], dtype=dtype)

            # if args.dep_img:
            #     eval_log_dir = os.path.join(output_traj_dir, f"static_depth.npz")
            #     static_depth_arr = np.array(traj["static_depth"]).astype(np.float16)
            #     np.savez_compressed(eval_log_dir, static_depth_arr)

            #     eval_log_dir = os.path.join(output_traj_dir, f"gripper_depth.npz")
            #     gripper_depth_arr = np.array(traj["gripper_depth"]).astype(np.float16)
            #     np.savez_compressed(eval_log_dir, gripper_depth_arr)

            # if args.rgb_img:
            #     save_img(output_traj_dir, traj, "static_rgb")
            #     save_img(output_traj_dir, traj, "gripper_rgb")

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
        # f_out.close()
        controller.stop()
        success_txt = os.path.join(output_house_dir, "E-EQA.txt")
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
            # output_house_dir = os.path.join(output_dir, args.subset, idx) # 不能参考replay那样删除房间dir！！！
            # if os.path.exists(output_house_dir):
            #     shutil.rmtree(output_house_dir)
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
                if os.path.exists(os.path.join(output_dir, args.subset, idx, "E-EQA.txt")):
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
        house_ids = house_ids[:5] # 只测试第一个house id

    if args.subset == "train" and args.split != -1:
        assert args.split < 8, "split must < 8 !!!"
        house_ids = split_list(house_ids, 8, args.split)
    
    print("house_ids length:", len(house_ids))
    output_dir = f"~/zhongyufeng/spoc/{args.dataset}/{args.task}/replay"

    final_results = main(args, data_dir, output_dir, house_ids, datasets, house_id_to_sub_house_id)
    print(f'Final result: {sum(final_results)}')