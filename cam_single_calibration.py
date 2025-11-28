import numpy as np
import glob, os
from data_preprocessing import (
    filter_files,
    extract_number,
    read_data_Transformation_comma,
)
from calibrate_util import (
    calibrate_instrincs,
    calibrate_eye_to_hand,
    calibrate_eye_in_hand
)

# import cv2
# import matplotlib.pyplot as plt

"""_summary_
    This script calibrates the intrinsic and extrinsic parameters of one eye of a camera setup.
    It processes images from left and right cameras, filters out bad images,
    calibrates the intrinsic parameters, and then calibrates the extrinsic parameters
    using the transformation data provided in a text file, 12x1.
    The script also visualizes the calibration results.
    The calibration results are printed and can be used for further processing.
    The script assumes that the images are stored in a specific folder structure.
    Notes for users:
    1. change the image_folder and file_type to your own folder
    2. change the datatxt_path to your own path
    3. change the exclude_list to your own list
    4. change the pattern_size and square_size to your own values, especially the square_size unit, here is m; the data_preprocessing.py default read mm unit.
    5. change the ShowProjectError and ShowCorners to Ture or False to show the corners and projection error.
    6. image names are in the format of "00.jpg", "11.jpg" etc; transformation data provided in a text file, 12x1, translation part in mm.
"""

## ====  Step 1. save stereo images in order and exclude bad images ====
data_folder = "./data_0904/"
cam_name = "left"
datatxt_path = data_folder + "datasets_" + cam_name + ".txt"
image_folder = data_folder + cam_name
file_type = "png"
Calibrate_Eye_to_Hand = "eye_to_hand"  # eye_to_hand or eye_in_hand
Calibrate_Eye_in_Hand = "eye_in_hand"
calibrate_type = Calibrate_Eye_to_Hand  # choose one type

image_files = glob.glob(os.path.join(image_folder + "/", "*." + file_type))
data_len = len(image_files)


image_files_sorted = sorted(image_files, key=lambda x: extract_number(x, file_type))
print(f"Found {len(image_files_sorted)} images in {image_folder}")
# print(image_files_sorted)


exclude_list = [8]
image_files_filtered, exclude_data_ids, exclude_image_names = filter_files(
    image_files_sorted, exclude_list, file_type
)
print(f"Filtered left:{len(image_files_filtered)} images after excluding bad images")
print(
    f"Excluded data ids: {exclude_data_ids}; ",
    f"Excluded image names: {exclude_image_names}",
)


## ====  Step 2. calibrate camera instrinsic  ====
print("\n<<<<<<<  begin instrinsic params calibration  >>>>>>>")
pattern_size = (11, 8)  # 内部角点数（非方格数）
square_size = 10.0 / 1000  # 方格实际尺寸（m）

ShowProjectError = True
ShowCorners = False

# print([(id, f) for id, f in enumerate(image_files_filtered)])
reprojection_fig_name = cam_name
RTarget2Cam, TTarget2Cam, intrinsic_matrix, dist = calibrate_instrincs(
    image_files_filtered,
    pattern_size,
    square_size,
    ShowProjectError,
    ShowCorners,
    reprojection_fig_name,
    data_len
)
print("*" * 12)
np.set_printoptions(precision=4, suppress=True)
print(reprojection_fig_name, " intrinsic_matrix: \n", repr(intrinsic_matrix))
print("distortion: \n", repr(dist))

print("<<<<<<<  end instrinsic params calibration  >>>>>>>\n")

## ====  Step 2. calibrate camera extrinsic  ====
print("<<<<<<<  begin extrinsic params calibration  >>>>>>>")


def calibrate_extrincs(
    exclude_data_ids, image_files_filtered, RTarget2Cam, TTarget2Cam, datatxt_path
):
    # ======= step 2:  get camera extrincs
    T_list = read_data_Transformation_comma(datatxt_path)
    filtered_T_list = [
        item for i, item in enumerate(T_list) if i not in exclude_data_ids
    ]
    # print(f"Filtered left T_list: {len(filtered_T_list)} data in " + datatxt_path)
    # print(f"filtered_T_list: {filtered_T_list}")
    # print(list(enumerate(image_files_filtered)))
    REnd2Base = []
    pEnd2Base = []

    for i in range(len(filtered_T_list)):
        REnd2Base.append(filtered_T_list[i][:3, :3])
        pEnd2Base.append(filtered_T_list[i][:3, 3])

    # REnd2Base = np.array(REnd2Base)
    # TEnd2Base = np.array(pEnd2Base)
    print(f"REnd2Base num: {len(REnd2Base)}, pEnd2Base num: {len(pEnd2Base)}")
    print(f"pEnd2Base: {list(enumerate(pEnd2Base))}")

    print("*" * 12)
    print(reprojection_fig_name, " extrinsic_matrix:")
    if calibrate_type == Calibrate_Eye_to_Hand:
        R, t = calibrate_eye_to_hand(REnd2Base, pEnd2Base, RTarget2Cam, TTarget2Cam)
    elif calibrate_type == Calibrate_Eye_in_Hand:
        R, t = calibrate_eye_in_hand(REnd2Base, pEnd2Base, RTarget2Cam, TTarget2Cam)


calibrate_extrincs(
    exclude_data_ids, image_files_filtered, RTarget2Cam, TTarget2Cam, datatxt_path
)

print("<<<<<<<  end extrinsic params calibration  >>>>>>>")
