# camera_calibration_cv
`python cam_single_calibration.py` for calibration

- main: cam_single_calibratio.py  # main calibration file
- calibrate_util.py  # opencv calibration algorithm part
- data_preprocessing.py  # used for the data.txt (pose data file) preprocessing, since the data may contain joint_angle, or just TCP pose data in different formats.

### Pre-setting following item in main file
data_folder = "./data/"  # your cam and pose txt data folder
cam_name = "left"   # camera name, used for dual cam, if single just use ""
datatxt_path = data_folder + "datasets_" + cam_name + ".txt"
image_folder = data_folder + cam_name
file_type = "png"   # type of your cam capture picture
Calibrate_Eye_to_Hand = "eye_to_hand"  # eye_to_hand or eye_in_hand
Calibrate_Eye_in_Hand = "eye_in_hand"
calibrate_type = Calibrate_Eye_to_Hand  # choose one type 

exclude_list = [8]  # try to set exclude list of the pic, any image with too large reprojection error should be added through its image list number, start from 1.

pattern_size = (11, 8)  # 内部角点数（非方格数）
square_size = 10.0 / 1000  # 方格实际尺寸（m）

ShowProjectError = True  # first time calibration, sugggest set True to check the bad images
ShowCorners = False  # set false since we have added corner checker in the image capture step.


