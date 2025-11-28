import cv2
import numpy as np
import re

# from scipy.spatial.transform import Rotation as R
import matplotlib.pyplot as plt


def check_chessboard_corners_consistency(
    img, board_size, square_size, max_repr_err=0.2, max_angle_dev=5.0, max_aspect=0.2
):
    nx, ny = board_size
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img

    ret, corners = cv2.findChessboardCorners(
        gray,
        (nx, ny),
        cv2.CALIB_CB_ADAPTIVE_THRESH
        + cv2.CALIB_CB_FAST_CHECK
        + cv2.CALIB_CB_NORMALIZE_IMAGE,
    )
    if not ret:
        return None, None, "棋盘格未检测到"

    cv2.cornerSubPix(
        gray,
        corners,
        (11, 11),
        (-1, -1),
        (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001),
    )

    # 3D-2D 一致性
    objp = np.zeros((nx * ny, 3), np.float32)
    objp[:, :2] = np.mgrid[0:nx, 0:ny].T.reshape(-1, 2) * square_size
    _, rvec, tvec = cv2.solvePnP(objp, corners, np.eye(3), None)
    imgpts, _ = cv2.projectPoints(objp, rvec, tvec, np.eye(3), None)
    repr_err = cv2.norm(corners, imgpts.reshape(-1, 1, 2), cv2.NORM_L2) / len(corners)
    if repr_err > max_repr_err:
        return ret, None, f"重投影误差 {repr_err:.2f} > {max_repr_err}"

    # 内部几何一致性
    a = corners[1:] - corners[:-1]
    dx = np.linalg.norm(a[:-ny], axis=2).mean()
    dy = np.linalg.norm(a[ny - 1 :: ny], axis=2).mean()
    cosang = np.dot(a[0, 0, 0], a[ny, 0, 0]) / (
        np.linalg.norm(a[0, 0]) * np.linalg.norm(a[ny, 0])
    )
    ang = np.arccos(np.clip(cosang, -1, 1)) * 180 / np.pi
    if abs(ang - 90) > max_angle_dev or abs(dx - dy) / dx > max_aspect:
        return ret, None, "内部几何异常"

    return ret, corners, "OK"


def check_chessboard_corners(img, pattern_size, ShowCorners=False):
    img_raw = img.copy()
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    ret, corners = cv2.findChessboardCorners(gray, pattern_size)
    if ret:

        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
        corners = cv2.cornerSubPix(gray, corners, (10, 10), (-1, -1), criteria)
        cv2.drawChessboardCorners(img, pattern_size, corners, ret)
        if ShowCorners:
            # plot image using maplotlib. The title should "Detected corner in image: " + i
            # plot image using maplotlib. The title should "Detected corner in image: " + i
            plt.imshow(img)
            plt.title("Detected corner in image: " + str(i))
            plt.show()
        cv2.putText(
            img,
            text="good img",
            org=(10, 30),  # 文字左下角坐标
            fontFace=cv2.FONT_HERSHEY_SIMPLEX,
            fontScale=1.0,
            color=(0, 0, 255),  # BGR 顺序：红
            thickness=2,
            lineType=cv2.LINE_AA,
        )
        return img, corners, img_raw
    else:
        cv2.putText(
            img,
            text="bad image",
            org=(10, 30),  # 文字左下角坐标
            fontFace=cv2.FONT_HERSHEY_SIMPLEX,
            fontScale=1.0,
            color=(0, 0, 255),  # BGR 顺序：红
            thickness=2,
            lineType=cv2.LINE_AA,
        )
        print("No chessboard found in image! Please change to other place.")
        return img, None, img_raw


def find_chessboard_corners(images, image_num_list, pattern_size, ShowCorners=False):
    """Finds the chessboard patterns and, if ShowImage is True, shows the images with the corners"""
    chessboard_corners = []
    IndexWithImg = []
    i = 0
    print("Finding corners...")
    for image in images:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        ret, corners = cv2.findChessboardCorners(gray, pattern_size)
        if ret:

            criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
            corners = cv2.cornerSubPix(gray, corners, (10, 10), (-1, -1), criteria)

            chessboard_corners.append(corners)

            cv2.drawChessboardCorners(image, pattern_size, corners, ret)
            if ShowCorners:
                # plot image using maplotlib. The title should "Detected corner in image: " + i
                plt.imshow(image)
                plt.title("Detected corner in image: " + str(image_num_list[i]))
                plt.show()
            # Save the image in a folder Named "DetectedCorners"
            # make folder
            # if not os.path.exists("DetectedCorners"):
            #     os.makedirs("DetectedCorners")

            # cv2.imwrite("DetectedCorners/DetectedCorners" + str(i) + ".png", image)

            IndexWithImg.append(i)
            i = i + 1
        else:
            print("No chessboard found in image: ", i)
            i = i + 1
    return chessboard_corners, IndexWithImg


def calculate_intrinsics(
    chessboard_corners, IndexWithImg, pattern_size, square_size, ImgSize
):
    """Calculates the intrinc camera parameters fx, fy, cx, cy from the images"""
    # Find the corners of the chessboard in the image
    imgpoints = chessboard_corners
    # Find the corners of the chessboard in the real world
    objpoints = []
    for i in range(len(IndexWithImg)):
        objp = np.zeros((pattern_size[0] * pattern_size[1], 3), np.float32)
        objp[:, :2] = (
            np.mgrid[0 : pattern_size[0], 0 : pattern_size[1]].T.reshape(-1, 2)
            * square_size
        )
        objpoints.append(objp)
    # Find the intrinsic matrix
    ret, mtx, dist, rvecs, tvecs = cv2.calibrateCamera(
        objpoints, imgpoints, ImgSize, None, None
    )

    reprojection_mean_error, reprojection_errors = calculate_reprojection_error(
        objpoints,
        imgpoints,
        rvecs,
        tvecs,
        mtx,
        dist,
    )

    return mtx, dist, reprojection_mean_error, reprojection_errors


def calculate_reprojection_error(objpoints, imgpoints, rvecs, tvecs, mtx, dist):
    """Calculates the reprojection error of the camera for each image. The output is the mean reprojection error
    If ShowPlot is True, it will show the reprojection error for each image in a bar graph
    """

    total_error = 0
    num_points = 0
    errors = []

    for i in range(len(objpoints)):
        imgpoints_projected, _ = cv2.projectPoints(
            objpoints[i], rvecs[i], tvecs[i], mtx, dist
        )
        imgpoints_projected = imgpoints_projected.reshape(-1, 1, 2)
        error = cv2.norm(imgpoints[i], imgpoints_projected, cv2.NORM_L2) / len(
            imgpoints_projected
        )
        errors.append(error)
        total_error += error
        num_points += 1

    mean_error = total_error / num_points

    return mean_error, errors


def compute_camera_poses(
    chessboard_corners, pattern_size, square_size, intrinsic_matrix, dist, Testing=False
):
    """Takes the chessboard corners and computes the camera poses"""
    # Create the object points.Object points are points in the real world that we want to find the pose of.
    object_points = np.zeros((pattern_size[0] * pattern_size[1], 3), dtype=np.float32)
    object_points[:, :2] = (
        np.mgrid[0 : pattern_size[0], 0 : pattern_size[1]].T.reshape(-1, 2)
        * square_size
    )

    # Estimate the pose of the chessboard corners
    RTarget2Cam = []
    TTarget2Cam = []
    i = 1
    for corners in chessboard_corners:
        _, rvec, tvec = cv2.solvePnP(object_points, corners, intrinsic_matrix, dist)
        # rvec is the rotation vector, tvec is the translation vector
        if Testing == True:
            print(
                "Current iteration: ",
                i,
                " out of ",
                len(chessboard_corners[0]),
                " iterations.",
            )

            # Convert the rotation vector to a rotation matrix
            print("rvec: ", rvec)
            print("rvec[0]: ", rvec[0])
            print("rvec[1]: ", rvec[1])
            print("rvec[2]: ", rvec[2])
            print("--------------------")
        i = 1 + i
        R, _ = cv2.Rodrigues(
            rvec
        )  # R is the rotation matrix from the target frame to the camera frame
        RTarget2Cam.append(R)
        TTarget2Cam.append(tvec)

    return RTarget2Cam, TTarget2Cam


from itertools import count


def calibrate_instrincs(
    image_files_list,
    pattern_size=(11, 8),
    square_size=10.0 / 1000,
    ShowProjectError=True,
    ShowCorners=True,
    reprojecttion_fig_name="",
    data_len=21
):
    # read images in image_folder, at least 20 images, and calibrate the instric
    # return: RTarget2Cam, TTarget2Cam, intrinsic_matrix, dist
    # pattern_size = (11, 8) #(12, 9)
    # square_size = 10.0 / 1000
    # pattern_size = (11, 8)  # (12, 9)
    # square_size = 10.0 / 1000
    # ShowProjectError = True
    # ShowCorners = False
    images = []
    # for group in group_lists:
    # image_files = sorted(glob.glob(f'{image_folder}/*.png'))

    images_group = [cv2.imread(f) for f in image_files_list]
    images.extend(images_group)
    image_num_list = [int(re.split(r"[\./]+", i)[-2]) for i in image_files_list]

    chessboard_corners, IndexWithImg = find_chessboard_corners(
        images, image_num_list, pattern_size, ShowCorners=ShowCorners
    )
    intrinsic_matrix, dist, reprojection_mean_error, reprojection_errors = (
        calculate_intrinsics(
            chessboard_corners,
            IndexWithImg,
            pattern_size,
            square_size,
            images[0].shape[:2][::-1],
        )
    )

    print("The projection error from the calibration is: ", reprojection_mean_error)

    # print(image_num_list)
    data_len = 21
    if ShowProjectError:
        # Plotting the bar graph
        take = count()
        fig, ax = plt.subplots()
        img_indices = range(0, data_len)
        errors = [
            reprojection_errors[next(take)] if n in image_num_list else 0
            for n in img_indices
        ]

        ax.set_xlim(-1, data_len)
        ax.set_xticks(range(0, data_len))  # [0,1,2,...,20]
        ax.set_xticklabels(range(0, data_len))
        ax.bar(img_indices, errors)
        ax.set_xlabel("Image Index")
        ax.set_ylabel("Reprojection Error")
        ax.set_title(reprojecttion_fig_name + " Cam Reprojection Error for Each Image")
        plt.show()
        # print(reprojection_errors)

        # Save the bar plot as a .png
        fig.savefig(reprojecttion_fig_name + "_ReprojectionError.png")
        print(
            "save reprojection error figure as: ",
            reprojecttion_fig_name + "_ReprojectionError.png",
        )

    # Calculate camera extrinsics
    RTarget2Cam, TTarget2Cam = compute_camera_poses(
        chessboard_corners, pattern_size, square_size, intrinsic_matrix, dist
    )

    return RTarget2Cam, TTarget2Cam, intrinsic_matrix, dist


def calibrate_eye_in_hand(R_gripper2base, t_gripper2base, R_target2cam, t_target2cam):
    # 转换为 numpy 数组
    R_gripper2base = np.array(R_gripper2base)
    t_gripper2base = np.array(t_gripper2base)
    R_target2cam = np.array(R_target2cam)
    t_target2cam = np.array(t_target2cam)
    # calibrate
    R, t = cv2.calibrateHandEye(
        R_gripper2base=R_gripper2base,
        t_gripper2base=t_gripper2base,
        R_target2cam=R_target2cam,
        t_target2cam=t_target2cam,
        method=4,
    )

    return R, t


import sys


def calibrate_eye_to_hand(R_gripper2base, t_gripper2base, R_target2cam, t_target2cam):
    # change coordinates from gripper2base to base2gripper
    R_base2gripper, t_base2gripper = [], []
    for R, t in zip(R_gripper2base, t_gripper2base):
        R_b2g = R.T
        t_b2g = -R_b2g @ t
        R_base2gripper.append(R_b2g)
        t_base2gripper.append(t_b2g)
        # print(f"R_base2gripper: {R}, t_base2gripper: {t}")
        # print(f"R_base2gripper: {R_b2g}, t_base2gripper: {t_b2g}")
        # sys.exit(0)

    # 将列表转换为 NumPy 数组
    R_b2g = np.array(R_base2gripper)  # Shape (N, 3, 3)
    t_b2g = np.array(t_base2gripper)  # Shape (N, 3)

    # 确保 R_target2cam 和 t_target2cam 的格式正确
    R_t2c = np.array(R_target2cam)  # Shape (N, 3, 3)
    t_t2c = np.array(t_target2cam)  # Shape (N, 3)

    # print(
    #     f"R_base2gripper shape: {R_b2g.shape}, t_base2gripper shape: {t_b2g.shape}"
    # )  # sys.exit(0)
    # print(f"R_base2gripper shape: {R_b2g.shape}, t_base2gripper shape: {t_b2g.shape}")
    # print(f"R_target2cam shape: {R_t2c.shape}, t_target2cam shape: {t_t2c.shape}")
    for i in range(5):
        print(f"------ Method: {i}  --------")
        try:
            # R, t = cv2.calibrateHandEye(
            #     R_gripper2base = R_gripper2base, #R_b2g,#R_b2g[:8, :, :], #
            #     t_gripper2base = t_gripper2base, # t_b2g,# t_b2g[:8, :], #
            #     R_target2cam = R_t2c,#[:8, :, :], #R_gripper2b,
            #     t_target2cam = t_t2c,#[:8, :], #t_gripper2b,
            #     method=i # cv2.CALIB_HAND_EYE_TSAI
            # )
            R, t = cv2.calibrateHandEye(
                R_gripper2base=R_b2g,  # R_b2g[:8, :, :], #
                t_gripper2base=t_b2g,  # t_b2g[:8, :], #
                R_target2cam=R_t2c,  # [:8, :, :], #R_gripper2b,
                t_target2cam=t_t2c,  # [:8, :], #t_gripper2b,
                method=i,  # cv2.CALIB_HAND_EYE_TSAI
            )
            # print(f"R: {R}, t: {t}")
            T = np.eye(4)
            T[:3, :3] = R  # 填入旋转矩阵
            T[:3, 3] = t.reshape(-1)  # 填入平移向量
            np.set_printoptions(precision=4, suppress=True)
            print(f"T: \n{repr(T)}")
        except Exception as e:
            print(f"err msg: {e}")
    print(f"------ end  --------")
    return R, t
