from scipy.spatial.transform import Rotation as RotTrans
import numpy as np
import sys
import re


def euler_to_matrix(position, euler_angles):
    """
    将位置和欧拉角转换为 4x4 齐次变换矩阵
    Args:
        position: [x, y, z] 位置
        euler_angles: [roll, pitch, yaw] 欧拉角 (ZYX顺序)
    Returns:
        4x4 变换矩阵
    """
    rotation = RotTrans.from_euler("zyx", euler_angles, degrees=False).as_matrix()
    transform = np.eye(4)
    transform[:3, :3] = rotation
    transform[:3, 3] = position
    return transform


def read_data(file_path):
    """
    从 data.txt 读取数据并处理
    Args:
        file_path: 数据文件路径
    Returns:
        joint_positions_list: 所有关节角度的列表（每行7个值）
        transform_matrices_list: 所有末端位姿的变换矩阵列表（4x4）
    """
    joint_positions_list = []
    transform_matrices_list = []

    with open(file_path, "r") as file:
        for line in file:
            data = list(map(float, line.strip().split()))

            # 前7个是关节角度 (rad)
            joint_positions = data[:7]
            joint_positions_list.append(joint_positions)

            # 后6个是末端位姿 (position + euler angles)
            position = [t / 1000.0 for t in data[7:10]]  # x, y, z
            euler_angles = data[10:13]  # roll, pitch, yaw (假设是ZYX顺序)

            # 转换为变换矩阵
            transform_matrix = euler_to_matrix(position, euler_angles)
            transform_matrices_list.append(transform_matrix)

    return joint_positions_list, transform_matrices_list


def read_data_Transformation_with_joints(file_path):
    joint_positions_list = []
    transform_matrices_list = []

    # 打开文件并逐行读取
    with open(file_path, "r") as file:
        for line in file:
            # 去掉行首行尾的空白字符，并按空格分割数据
            data = line.strip().split()
            # 将数据转换为浮点数
            data = [float(x) for x in data]

            # 提取7个关节的位置（前7个值）
            joint_positions = []  # data[:7]

            # 提取变换矩阵（后12个值，reshape为3x4矩阵）
            transformation_matrix = np.array(data[7:]).reshape(3, 4)
            # transformation_matrix = np.array(data).reshape(3, 4)
            # 将变换矩阵的最后一列从毫米转换为米
            # transformation_matrix[:, 3] /= 1000.0

            # 将3x4矩阵扩展为4x4矩阵，并在最后一行添加 [0, 0, 0, 1]
            extended_transformation_matrix = np.vstack(
                (transformation_matrix, [0, 0, 0, 1])
            )

            # print(f"extended_transformation_matrix: {extended_transformation_matrix}")
            # sys.exit(0)
            # 将结果添加到列表中
            joint_positions_list.append(joint_positions)
            transform_matrices_list.append(extended_transformation_matrix)
    return joint_positions_list, transform_matrices_list


def read_data_Transformation(file_path):
    # joint_positions_list = []
    transform_matrices_list = []

    # 打开文件并逐行读取
    with open(file_path, "r") as file:
        for line in file:
            # print("line: ", line)
            # 去掉行首行尾的空白字符，并按空格分割数据
            data = line.strip().split()
            # 将数据转换为浮点数
            data = [float(x) for x in data]
            if len(data) < 12:
                continue
            else:
                # 提取变换矩阵（后12个值，reshape为3x4矩阵）
                transformation_matrix = np.array(data).reshape(3, 4)
                # 将变换矩阵的最后一列从毫米转换为米
                # transformation_matrix[:, 3] /= 1000.0

                # 将3x4矩阵扩展为4x4矩阵，并在最后一行添加 [0, 0, 0, 1]
                extended_transformation_matrix = np.vstack(
                    (transformation_matrix, [0, 0, 0, 1])
                )

                # print(f"extended_transformation_matrix: {extended_transformation_matrix}")
                # sys.exit(0)
                # 将结果添加到列表中
                # joint_positions_list.append(joint_positions)
                transform_matrices_list.append(extended_transformation_matrix)
    return transform_matrices_list

def read_data_Transformation_comma(file_path):
    # joint_positions_list = []
    transform_matrices_list = []

    # 打开文件并逐行读取
    with open(file_path, "r") as file:
        for line in file:
            # print("line: ", line)
            # 去掉行首行尾的空白字符，并按空格分割数据
            parts = re.split(r'[,\s]+', line.strip())
            data = list(map(float, filter(None, parts)))   # filter 去掉空字符串
            # 将数据转换为浮点数
            data = [float(x) for x in data]
            if len(data) < 12:
                continue
            else:
                # 提取变换矩阵（后12个值，reshape为3x4矩阵）
                transformation_matrix = np.array(data).reshape(3, 4)
                # 将变换矩阵的最后一列从毫米转换为米
                transformation_matrix[:, 3] /= 1000.0

                # 将3x4矩阵扩展为4x4矩阵，并在最后一行添加 [0, 0, 0, 1]
                extended_transformation_matrix = np.vstack(
                    (transformation_matrix, [0, 0, 0, 1])
                )

                # print(f"extended_transformation_matrix: {extended_transformation_matrix}")
                # sys.exit(0)
                # 将结果添加到列表中
                # joint_positions_list.append(joint_positions)
                transform_matrices_list.append(extended_transformation_matrix)
    return transform_matrices_list

#####   ========  files preprocessing  ==========
def extract_number(filename, filetype="png"):
    # 提取文件名中的数字并排序（例如 "0.png" -> 0, "13.png" -> 13）
    pattern = rf"(\d+)\.{re.escape(filetype)}"
    match = re.search(pattern, filename)
    return int(match.group(1)) if match else -1


def filter_files(file_list, exclude_list, filetype="png"):
    # 排除特定数字对,应的文件,,
    filtered_files = []
    exclude_data_ids = []
    exclude_image_names = []
    # i = 0
    for id, filename in enumerate(file_list):
        number = extract_number(filename, filetype)
        if number not in exclude_list:
            filtered_files.append(filename)
        else:
            exclude_data_ids.append(id)
            exclude_image_names.append(str(number) + "." + filetype)
        # i += 1
    return filtered_files, exclude_data_ids, exclude_image_names


def extract_files(file_list, extract_list, filetype="png"):
    # 排除特定数字对,应的文件,,
    filtered_files = []
    exclude_data_ids = []
    exclude_image_names = []
    include_image_names = []
    # i = 0
    for id, filename in enumerate(file_list):
        number = extract_number(filename, filetype)
        if number in extract_list:
            filtered_files.append(filename)
            include_image_names.append(str(number) + "." + filetype)
        else:
            exclude_data_ids.append(id)
            exclude_image_names.append(str(number) + "." + filetype)
        # i += 1
    # print(exclude_data_ids, filtered_files)
    return filtered_files, exclude_data_ids, exclude_image_names, include_image_names
