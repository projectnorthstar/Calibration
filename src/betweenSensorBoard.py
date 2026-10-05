from utils.cameras import T265Camera, XvisioCamera, LeapCamera, Cv2Camera
from utils.trackers import Alt
from utils.transformHelpers import rotToEuler, rotToQuat

import time
import cv2
import json
import sys
import numpy as np
import argparse


# ============================================================
# Transform helpers
# ============================================================


def make_transform(rotation, translation):
    """
    Create a 4x4 homogeneous transform.

    Transforms points:

        source -> destination
    """

    T = np.eye(4, dtype=np.float64)

    T[:3, :3] = rotation
    T[:3, 3] = translation

    return T


def invert_transform(T):
    """
    Invert a rigid 4x4 transform.
    """

    R = T[:3, :3]
    t = T[:3, 3]

    T_inv = np.eye(4, dtype=np.float64)

    T_inv[:3, :3] = R.T
    T_inv[:3, 3] = -R.T @ t

    return T_inv


def rvec_tvec_to_transform(rvec, tvec):
    """
    Convert OpenCV rvec/tvec into:

        T_camera_board

    i.e.

        Board -> Camera
    """

    R, _ = cv2.Rodrigues(np.asarray(rvec).reshape(3, 1))

    t = np.asarray(tvec).reshape(3)

    return make_transform(R, t)


def rotation_angle_degrees(R):
    """
    Return the angular magnitude of a rotation matrix in degrees.
    """

    trace = np.trace(R)

    cos_angle = (trace - 1.0) / 2.0

    cos_angle = np.clip(cos_angle, -1.0, 1.0)

    return np.degrees(np.arccos(cos_angle))


def rotation_difference_degrees(R1, R2):
    """
    Angular difference between two rotations.
    """

    R_delta = R2 @ R1.T

    return rotation_angle_degrees(R_delta)


def rotation_average(rotations):
    """
    Average rotation matrices using SVD.
    """

    if len(rotations) == 0:
        raise ValueError("Cannot average zero rotations")

    M = np.zeros((3, 3), dtype=np.float64)

    for R in rotations:
        M += R

    U, _, Vt = np.linalg.svd(M)

    R_avg = U @ Vt

    if np.linalg.det(R_avg) < 0:

        U[:, -1] *= -1

        R_avg = U @ Vt

    return R_avg


def average_transforms(transforms):
    """
    Average rigid transforms.

    Translation:
        arithmetic mean

    Rotation:
        SVD rotation average
    """

    if len(transforms) == 0:
        raise ValueError("Cannot average zero transforms")

    translations = np.array([T[:3, 3] for T in transforms], dtype=np.float64)

    rotations = [T[:3, :3] for T in transforms]

    translation = np.mean(translations, axis=0)

    rotation = rotation_average(rotations)

    return make_transform(rotation, translation)


def transform_to_json(T):
    """
    Convert transform to:

        [translation, quaternion]
    """

    R = T[:3, :3]
    t = T[:3, 3]

    q = rotToQuat(R)

    return [t.tolist(), q.tolist()]


def quatToRot(q):
    """
    Convert quaternion [x, y, z, w] to a 3x3
    rotation matrix.
    """

    x, y, z, w = q

    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def quat_mul(q1, q2):
    """
    Quaternion multiplication.

    Format:

        [x, y, z, w]

    Result represents:

        q1 * q2
    """

    x1, y1, z1, w1 = q1
    x2, y2, z2, w2 = q2

    return np.array(
        [
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        ],
        dtype=np.float64,
    )


def stereo_baseline_meters(sensor_name):
    """
    Return the left/right optical-center separation.

    All stereo sensors use 64 mm except XVisio,
    which uses 50 mm.
    """

    if sensor_name == "XvisioCamera":
        return 0.050

    return 0.064


def optical_to_stereo_center_transform(T_optical_board, camera_index, baseline_meters):
    """
    Convert:

        Board -> Optical Camera

    into:

        Board -> Stereo Centre

    The stereo coordinate origin is halfway between
    the left and right optical centres.

    Assumptions:

        +X = right
        +Y = down
        +Z = forward

    For the left camera:

        stereo centre = +baseline/2 along camera X

    For the right camera:

        stereo centre = -baseline/2 along camera X

    Therefore:

        p_center = p_camera - R * center_offset

    where center_offset is the position of the stereo
    centre expressed in the optical camera coordinate system.
    """

    R = T_optical_board[:3, :3]
    t = T_optical_board[:3, 3]

    half_baseline = baseline_meters / 2.0

    if camera_index == 0:
        # Stereo centre is to the right of the left camera.
        center_offset = np.array([half_baseline, 0.0, 0.0], dtype=np.float64)

    else:
        # Stereo centre is to the left of the right camera.
        center_offset = np.array([-half_baseline, 0.0, 0.0], dtype=np.float64)

    # Convert the stereo-centre offset from the optical
    # camera coordinate system into the board-to-camera
    # translation frame.
    t_center = t - R @ center_offset

    return make_transform(R, t_center)


def opencv_to_unity(T):
    """
    Convert an OpenCV rigid transform to Unity coordinates.

    The supplied T is:

        Other Sensor -> Eye

    OpenCV:

        +X = right
        +Y = down
        +Z = forward

    Unity:

        +X = right
        +Y = up
        +Z = forward
    """

    ti = invert_transform(T)

    C = np.diag([1.0, -1.0, 1.0])

    R_cv = ti[:3, :3]
    t_cv = ti[:3, 3]

    R_unity = C @ R_cv @ C

    t_unity = C @ t_cv

    q_unity = rotToQuat(R_unity)

    return [t_unity.tolist(), q_unity.tolist()]


# ============================================================
# ArUco board helpers
# ============================================================


def collect_board_points(corners, ids, board):
    """
    Convert detected ArUco markers into corresponding:

        object_points
        image_points

    using every visible board marker corner.
    """

    board_ids = set(int(x) for x in board.getIds().flatten())

    board_object_lookup = {}

    board_ids_array = board.getIds().flatten()

    board_obj = board.getObjPoints()

    for i, marker_id in enumerate(board_ids_array):

        board_object_lookup[int(marker_id)] = np.asarray(board_obj[i], dtype=np.float64)

    object_points = []
    image_points = []

    used_ids = []

    for marker_corners, marker_id in zip(corners, ids.flatten()):

        marker_id = int(marker_id)

        if marker_id not in board_ids:
            continue

        if marker_id not in board_object_lookup:
            continue

        image_marker = np.asarray(marker_corners, dtype=np.float64).reshape(4, 2)

        object_marker = np.asarray(
            board_object_lookup[marker_id], dtype=np.float64
        ).reshape(4, 3)

        object_points.extend(object_marker)

        image_points.extend(image_marker)

        used_ids.append(marker_id)

    if len(object_points) == 0:
        return (None, None, [])

    return (
        np.asarray(object_points, dtype=np.float64),
        np.asarray(image_points, dtype=np.float64),
        used_ids,
    )


def calculate_reprojection_error(
    object_points, image_points, rvec, tvec, camera_matrix, dist_coeffs
):
    """
    Calculate per-corner reprojection error.
    """

    projected, _ = cv2.projectPoints(
        object_points, rvec, tvec, camera_matrix, dist_coeffs
    )

    projected = projected.reshape(-1, 2)

    image_points = image_points.reshape(-1, 2)

    errors = np.linalg.norm(projected - image_points, axis=1)

    return errors


def refine_board_pose(
    object_points,
    image_points,
    camera_matrix,
    dist_coeffs,
    initial_rvec=None,
    initial_tvec=None,
):
    """
    Estimate and refine a board pose.

    Pipeline:

        solvePnP
            ↓
        solvePnPRefineLM
            ↓
        reprojection error
            ↓
        remove bad corners
            ↓
        solvePnPRefineLM again

    Returns:

        rvec
        tvec
        reprojection_error
        per_corner_errors
    """

    if len(object_points) < 4:
        return None

    # --------------------------------------------------------
    # Initial pose
    # --------------------------------------------------------

    if initial_rvec is None or initial_tvec is None:

        success, rvec, tvec = cv2.solvePnP(
            object_points,
            image_points,
            camera_matrix,
            dist_coeffs,
            flags=cv2.SOLVEPNP_ITERATIVE,
        )

        if not success:
            return None

    else:

        rvec = np.asarray(initial_rvec, dtype=np.float64).reshape(3, 1)

        tvec = np.asarray(initial_tvec, dtype=np.float64).reshape(3, 1)

    # --------------------------------------------------------
    # Nonlinear refinement
    # --------------------------------------------------------

    rvec, tvec = cv2.solvePnPRefineLM(
        object_points,
        image_points,
        camera_matrix,
        dist_coeffs,
        rvec,
        tvec,
        criteria=(cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_COUNT, 100, 1e-10),
    )

    # --------------------------------------------------------
    # First reprojection error
    # --------------------------------------------------------

    errors = calculate_reprojection_error(
        object_points, image_points, rvec, tvec, camera_matrix, dist_coeffs
    )

    # --------------------------------------------------------
    # Robust corner rejection
    # --------------------------------------------------------

    median_error = np.median(errors)

    mad = np.median(np.abs(errors - median_error))

    robust_sigma = 1.4826 * mad

    threshold = max(1.0, median_error + 3.0 * robust_sigma)

    threshold = max(threshold, 2.0)

    good = errors <= threshold

    # --------------------------------------------------------
    # Second refinement using good corners
    # --------------------------------------------------------

    if np.count_nonzero(good) >= 8:

        object_points_refined = object_points[good]

        image_points_refined = image_points[good]

        rvec, tvec = cv2.solvePnPRefineLM(
            object_points_refined,
            image_points_refined,
            camera_matrix,
            dist_coeffs,
            rvec,
            tvec,
            criteria=(cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_COUNT, 100, 1e-10),
        )

        errors = calculate_reprojection_error(
            object_points, image_points, rvec, tvec, camera_matrix, dist_coeffs
        )

    reprojection_error = float(np.sqrt(np.mean(errors**2)))

    return {
        "rvec": rvec,
        "tvec": tvec,
        "reprojection_error": reprojection_error,
        "corner_errors": errors,
        "good_corners": int(np.count_nonzero(good)),
        "total_corners": int(len(errors)),
    }


def detect_board_pose(
    frame,
    camera,
    camera_index,
    aruco_dict,
    aruco_params,
    board,
    marker_length,
    should_undistort,
    max_reprojection_error=2.0,
):
    """
    Detect the ArUco board and calculate:

        T_camera_board

    using all visible board corners.

    Returns:

        transform
        display_corners
        filtered_ids
        diagnostics
    """

    # --------------------------------------------------------
    # Detect markers
    # --------------------------------------------------------

    corners, ids, rejected = cv2.aruco.detectMarkers(
        frame, aruco_dict, parameters=aruco_params
    )

    if ids is None or len(ids) == 0:

        return (None, [], None, None)

    board_ids = set(int(x) for x in board.getIds().flatten())

    filtered_corners = []
    filtered_ids = []

    for corner, marker_id in zip(corners, ids.flatten()):

        if int(marker_id) in board_ids:

            filtered_corners.append(corner.copy())

            filtered_ids.append([int(marker_id)])

    if len(filtered_corners) == 0:

        return (None, [], None, None)

    filtered_ids = np.asarray(filtered_ids, dtype=np.int32)

    display_corners = [corner.copy() for corner in filtered_corners]

    # --------------------------------------------------------
    # Collect board geometry
    # --------------------------------------------------------

    object_points, image_points, used_ids = collect_board_points(
        filtered_corners, filtered_ids, board
    )

    if object_points is None:

        return (None, display_corners, filtered_ids, None)

    # --------------------------------------------------------
    # Convert corners into rectilinear coordinates if needed.
    #
    # Display coordinates remain untouched.
    # --------------------------------------------------------

    pose_points = image_points.copy()

    if should_undistort:

        func = (
            camera.leftPixelToRectilinear
            if camera_index == 0
            else camera.rightPixelToRectilinear
        )

        pose_points = np.asarray(
            [func(point) for point in pose_points], dtype=np.float64
        )

    # --------------------------------------------------------
    # Camera intrinsics
    # --------------------------------------------------------

    camera_matrix = np.asarray(camera.getCameraMatrix(camera_index), dtype=np.float64)

    # Points are in rectilinear coordinates, so use zero
    # distortion.
    dist_coeffs = np.zeros(5, dtype=np.float64)

    # --------------------------------------------------------
    # PnP + LM refinement
    # --------------------------------------------------------

    result = refine_board_pose(object_points, pose_points, camera_matrix, dist_coeffs)

    if result is None:

        return (None, display_corners, filtered_ids, None)

    # --------------------------------------------------------
    # Reject poor observations.
    # --------------------------------------------------------

    if result["reprojection_error"] > max_reprojection_error:

        return (None, display_corners, filtered_ids, result)

    transform = rvec_tvec_to_transform(result["rvec"], result["tvec"])

    return (transform, display_corners, filtered_ids, result)


# ============================================================
# Main
# ============================================================


if __name__ == "__main__":

    # --------------------------------------------------------
    # Configuration
    # --------------------------------------------------------

    arucoMarkerLength = 0.031

    boardCols = 5
    boardRows = 7

    boardMarkerSeparation = 0.006

    samplesRequired = 400

    maxReprojectionError = 2.0

    maxRotationDeviation = 5.0

    supportedCameras = {
        "T26x": {"cls": T265Camera, "kwargs": {"undistort": True, "exposure": 25000}},
        "Xvisio": {
            "cls": XvisioCamera,
            "kwargs": {"undistort": True, "exposure": 15000},
        },
        "Leap": {
            "cls": LeapCamera,
            "kwargs": {"undistort": False},
            "undistortCorners": True,
        },
        "Cv2Camera": {
            "cls": Cv2Camera,
            "kwargs": {"index": 0, "exposure": 0},
            "exposure": {"minimum": -8, "maximum": 0, "singleStep": 1, "value": 0},
        },
    }

    supportedTrackers = {
        "Alt": {
            "cls": Alt,
            "kwargs": {
                "environmentData": "AntilatencyAltEnvironmentHorizontalGrid~"
                "AgAFBAAAAD-amZk-AAAAAM3MjD4AAAAAAAAAAADNzAw_"
                "AAIBAQEDAQE",
                "placementData": "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA",
            },
        }
    }

    # --------------------------------------------------------
    # Arguments
    # --------------------------------------------------------

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "-r", "--record", help="Record detected positions to CSV", action="store_true"
    )

    parser.add_argument(
        "-s",
        "--sensors",
        help=(
            "List of sensors "
            f"({'|'.join(list(supportedCameras.keys()) + list(supportedTrackers.keys()))})"
        ),
        nargs="+",
        required=True,
    )

    parser.add_argument(
        "-sr",
        "--save-reference",
        help=("Stage 1: save the Board -> Eye reference " "to this JSON file"),
        default=None,
    )

    parser.add_argument(
        "-rs",
        "--reference-json",
        help=("Stage 2: load the Board -> Eye reference " "from this JSON file"),
        default=None,
    )

    parser.add_argument(
        "-l",
        "--length",
        help="ArUco marker length in metres",
        type=float,
        default=arucoMarkerLength,
    )

    parser.add_argument(
        "--samples",
        help="Number of valid board observations to collect",
        type=int,
        default=samplesRequired,
    )

    parser.add_argument(
        "--max-error",
        help="Maximum RMS ArUco reprojection error in pixels",
        type=float,
        default=maxReprojectionError,
    )

    args = parser.parse_args()

    # --------------------------------------------------------
    # Validate operation
    # --------------------------------------------------------

    stage1 = args.save_reference is not None

    stage2 = args.reference_json is not None

    if stage1 and stage2:

        raise RuntimeError(
            "Use either --save-reference " "or --reference-json, not both."
        )

    if not stage1 and not stage2:

        raise RuntimeError(
            "You must specify either:\n"
            "  --save-reference eye_board.json\n"
            "or:\n"
            "  --reference-json eye_board.json"
        )

    if stage1:

        if len(args.sensors) != 1:

            raise RuntimeError("Stage 1 requires exactly one eye sensor.")

        if args.sensors[0] not in supportedCameras:

            raise RuntimeError("Stage 1 requires a camera as the eye sensor.")

    # --------------------------------------------------------
    # ArUco dictionary / board
    # --------------------------------------------------------

    arucoDict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_1000)

    arucoParams = cv2.aruco.DetectorParameters()

    arucoParams.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX

    arucoParams.cornerRefinementWinSize = 7

    arucoParams.cornerRefinementMaxIterations = 100

    arucoParams.cornerRefinementMinAccuracy = 0.01

    # --------------------------------------------------------
    # Board
    # --------------------------------------------------------

    board = cv2.aruco.GridBoard(
        (boardCols, boardRows), args.length, boardMarkerSeparation, arucoDict
    )

    # --------------------------------------------------------
    # Create sensors
    # --------------------------------------------------------

    trackersId = []
    camerasId = []
    sensors = []
    undistortCorners = []

    for i, key in enumerate(args.sensors):

        sensor = None

        if key in supportedCameras:

            sc = supportedCameras[key]

            sensor = sc["cls"](**sc["kwargs"])

            camerasId.append(i)

            undistortCorners.append(sc.get("undistortCorners", False) is True)

        elif key in supportedTrackers:

            sc = supportedTrackers[key]

            sensor = sc["cls"](**sc["kwargs"])

            trackersId.append(i)

        else:

            raise RuntimeError(f"Sensor {key} not supported")

        sensors.append(sensor)

    camerasId = tuple(camerasId)

    trackersId = tuple(trackersId)

    sensors = tuple(sensors)

    # --------------------------------------------------------
    # Stage 1 validation
    # --------------------------------------------------------

    if stage1:

        if len(camerasId) != 1:

            raise RuntimeError("Stage 1 requires exactly one camera.")

        if len(trackersId) != 0:

            raise RuntimeError("Trackers are not used during Stage 1.")

        eyeCameraId = camerasId[0]

        eyeSensor = sensors[eyeCameraId]

        eyeSensorName = type(eyeSensor).__name__

        eyeBaseline = stereo_baseline_meters(eyeSensorName)

        print()
        print("==============================================")
        print(" ARUCO EYE / BOARD CALIBRATION - STAGE 1")
        print("==============================================")
        print()

        print("The camera is the Eye reference.")

        print()

        print("Measuring:")

        print()

        print("    Board -> Eye")

        print()

        print("Using BOTH stereo views.")

        print("Pose origin: stereo camera centre.")

        print()

        print(f"Stereo baseline: " f"{eyeBaseline * 1000.0:.1f} mm")

        print()

        print("Saving reference to:")

        print(f"    {args.save_reference}")

        print()

        print("Keep the board rigidly attached " "to the eye camera.")

        print()

    # --------------------------------------------------------
    # Stage 2 validation
    # --------------------------------------------------------

    if stage2:

        if len(camerasId) == 0:

            raise RuntimeError("Stage 2 requires at least one camera.")

        print()
        print("==============================================")
        print(" ARUCO SENSOR / EYE CALIBRATION - STAGE 2")
        print("==============================================")
        print()

        print("Reference:")

        print("    Board -> Eye")

        print()

        print("For every other camera:")

        print("    Board -> Other Sensor")

        print()

        print("Calculated:")

        print("    Other Sensor -> Eye")

        print()

        print("Using BOTH stereo views.")

        print("Each pose origin is the centre " "between the stereo cameras.")

        print()

        print("Stereo baselines:")

        for cid in camerasId:

            sensor_name = type(sensors[cid]).__name__

            baseline = stereo_baseline_meters(sensor_name)

            print(f"    {sensor_name}: " f"{baseline * 1000.0:.1f} mm")

        print()

        print("The board may move during this stage.")

        print()

        # ----------------------------------------------------
        # Load Stage 1 reference
        # ----------------------------------------------------

        with open(args.reference_json, "r") as f:

            reference = json.load(f)

        if reference.get("format") != "aruco_eye_board_reference":

            raise RuntimeError("Invalid reference JSON format.")

        reference_transform = reference.get("transform")

        if reference_transform is None:

            raise RuntimeError("Reference JSON does not contain a transform.")

        translation = np.asarray(reference_transform["translation"], dtype=np.float64)

        q = np.asarray(reference_transform["rotation"], dtype=np.float64)

        # ----------------------------------------------------
        # Quaternion -> rotation matrix
        # ----------------------------------------------------

        qnorm = np.linalg.norm(q)

        if qnorm == 0:

            raise RuntimeError("Invalid zero-length quaternion.")

        q = q / qnorm

        R_eye_board = quatToRot(q)

        T_eye_board = make_transform(R_eye_board, translation)

        print("Loaded Board -> Eye reference:")

        print(np.array2string(T_eye_board, precision=6, suppress_small=True))

        print()

    # --------------------------------------------------------
    # Wait for cameras
    # --------------------------------------------------------

    while not all(sensors[camId].ready for camId in camerasId):

        time.sleep(1)

    # --------------------------------------------------------
    # Sample storage
    #
    # IMPORTANT:
    #
    # Every valid left/right observation is stored after
    # conversion to the stereo-centre coordinate system.
    # --------------------------------------------------------

    eyeBoardTransforms = []

    otherSensorTransforms = {sensor_id: [] for sensor_id in camerasId}

    rawBoardPoses = {sensor_id: [] for sensor_id in camerasId}

    reprojectionErrors = {sensor_id: [] for sensor_id in camerasId}

    # --------------------------------------------------------
    # Main acquisition loop
    # --------------------------------------------------------

    while True:

        waitedKey = cv2.waitKey(10)

        frames = []

        for camId in camerasId:

            result = sensors[camId].read(peek=True)

            if result is None:

                frames.append(None)

            else:

                frames.append(result[1])

        # ----------------------------------------------------
        # Process cameras
        # ----------------------------------------------------

        for frame_index, cid in enumerate(camerasId):

            cam = sensors[cid]

            frame = frames[frame_index]

            if frame is None:
                continue

            sensor_name = type(cam).__name__

            baseline = stereo_baseline_meters(sensor_name)

            # ------------------------------------------------
            # Stereo cameras provide two images side-by-side.
            # ------------------------------------------------

            camera_frames = np.hsplit(frame, 2)

            # ------------------------------------------------
            # BOTH stereo views participate in calibration.
            #
            # PnP initially produces:
            #
            #     Board -> Left Optical Camera
            #
            # or:
            #
            #     Board -> Right Optical Camera
            #
            # These are then shifted to:
            #
            #     Board -> Stereo Centre
            #
            # so both observations have the same origin.
            # ------------------------------------------------

            for j, camera_frame in enumerate(camera_frames):

                color = cv2.cvtColor(camera_frame, cv2.COLOR_GRAY2BGR)

                (T_camera_board, detected_corners, detected_ids, diagnostics) = (
                    detect_board_pose(
                        camera_frame,
                        cam,
                        j,
                        arucoDict,
                        arucoParams,
                        board,
                        args.length,
                        undistortCorners[frame_index],
                        args.max_error,
                    )
                )

                # ------------------------------------------------
                # Draw detected markers.
                # ------------------------------------------------

                if detected_ids is not None:

                    color = cv2.aruco.drawDetectedMarkers(
                        color, detected_corners, detected_ids, borderColor=(0, 0, 255)
                    )

                # ------------------------------------------------
                # Display diagnostics.
                # ------------------------------------------------

                if diagnostics is not None:

                    text = f"RMS: " f"{diagnostics['reprojection_error']:.2f}px"

                    cv2.putText(
                        color,
                        text,
                        (10, 25),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.65,
                        (0, 255, 0),
                        2,
                        cv2.LINE_AA,
                    )

                    text = (
                        f"Corners: "
                        f"{diagnostics['good_corners']}/"
                        f"{diagnostics['total_corners']}"
                    )

                    cv2.putText(
                        color,
                        text,
                        (10, 50),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.65,
                        (0, 255, 0),
                        2,
                        cv2.LINE_AA,
                    )

                # ------------------------------------------------
                # Calibration
                # ------------------------------------------------

                if T_camera_board is not None:

                    # --------------------------------------------
                    # Draw the axes using the ORIGINAL optical
                    # camera pose.
                    #
                    # This is necessary because the image belongs
                    # to the optical camera, not the stereo centre.
                    # --------------------------------------------

                    rvec, _ = cv2.Rodrigues(T_camera_board[:3, :3])

                    tvec = T_camera_board[:3, 3]

                    camera_matrix = np.asarray(cam.getCameraMatrix(j), dtype=np.float64)

                    dist_coeffs = np.zeros(5, dtype=np.float64)

                    cv2.drawFrameAxes(
                        color, camera_matrix, dist_coeffs, rvec, tvec, 0.05
                    )

                    # --------------------------------------------
                    # Convert:
                    #
                    #     Board -> Optical Camera
                    #
                    # into:
                    #
                    #     Board -> Stereo Centre
                    # --------------------------------------------

                    T_stereo_board = optical_to_stereo_center_transform(
                        T_camera_board, j, baseline
                    )

                    # --------------------------------------------
                    # Stage 1
                    # --------------------------------------------

                    if stage1:

                        #
                        # Eye camera origin is the centre
                        # between the two optical cameras.
                        #
                        # Therefore this is:
                        #
                        #     Board -> Eye
                        #

                        eyeBoardTransforms.append(T_stereo_board)

                        rawBoardPoses[cid].append(T_stereo_board[:3, 3])

                        if diagnostics is not None:

                            reprojectionErrors[cid].append(
                                diagnostics["reprojection_error"]
                            )

                        print(
                            f"\rEye board samples: "
                            f"{len(eyeBoardTransforms)}/"
                            f"{args.samples}",
                            end="",
                        )

                    # --------------------------------------------
                    # Stage 2
                    # --------------------------------------------

                    elif stage2:

                        #
                        # Board -> Other Sensor
                        #
                        # where the Other Sensor origin is the
                        # centre between its stereo cameras.
                        #

                        T_sensor_board = T_stereo_board

                        #
                        # Board -> Eye:
                        #
                        #     T_eye_board
                        #
                        # Other Sensor -> Board:
                        #
                        #     inverse(T_sensor_board)
                        #
                        # Therefore:
                        #
                        # Other Sensor -> Eye:
                        #
                        #     T_eye_board
                        #     @
                        #     inverse(T_sensor_board)
                        #

                        T_other_to_eye = T_eye_board @ invert_transform(T_sensor_board)

                        otherSensorTransforms[cid].append(T_other_to_eye)

                        rawBoardPoses[cid].append(T_sensor_board[:3, 3])

                        if diagnostics is not None:

                            reprojectionErrors[cid].append(
                                diagnostics["reprojection_error"]
                            )

                        print(
                            f"\r"
                            f"{sensor_name}"
                            f" -> Eye: "
                            f"{len(otherSensorTransforms[cid])}/"
                            f"{args.samples}",
                            end="",
                        )

                # ------------------------------------------------
                # Indicate that BOTH sides are being used.
                # ------------------------------------------------

                cv2.putText(
                    color,
                    "CALIBRATION",
                    (10, color.shape[0] - 15),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 255, 255),
                    2,
                    cv2.LINE_AA,
                )

                cv2.putText(
                    color,
                    f"STEREO {'LEFT' if j == 0 else 'RIGHT'}",
                    (10, color.shape[0] - 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (0, 255, 255),
                    2,
                    cv2.LINE_AA,
                )

                cv2.imshow(
                    f"{sensor_name}_{j}", cv2.resize(color, (0, 0), fx=0.5, fy=0.5)
                )

        # ----------------------------------------------------
        # Finish
        # ----------------------------------------------------

        if stage1:

            if len(eyeBoardTransforms) >= args.samples:

                break

        else:

            if all(
                len(otherSensorTransforms[cid]) >= args.samples for cid in camerasId
            ):

                break

        # ----------------------------------------------------
        # Manual exit
        # ----------------------------------------------------

        if waitedKey == ord("q"):

            break

    print()

    # --------------------------------------------------------
    # Release sensors
    # --------------------------------------------------------

    for sensor in sensors:

        sensor.release()

    cv2.destroyAllWindows()

    # ========================================================
    # STAGE 1
    # ========================================================

    if stage1:

        if len(eyeBoardTransforms) == 0:

            raise RuntimeError("No valid ArUco board observations " "were recorded.")

        print(
            f"{len(eyeBoardTransforms)} " f"valid stereo-centre board samples recorded."
        )

        # ----------------------------------------------------
        # First estimate
        # ----------------------------------------------------

        initial = average_transforms(eyeBoardTransforms)

        # ----------------------------------------------------
        # Reject rotational outliers.
        #
        # Since the board is rigidly attached to the eye,
        # Board -> Eye rotation should be constant.
        # ----------------------------------------------------

        filteredTransforms = []

        for T in eyeBoardTransforms:

            error = rotation_difference_degrees(initial[:3, :3], T[:3, :3])

            if error <= maxRotationDeviation:

                filteredTransforms.append(T)

        print("Stage 1 rotation filtering:")

        print(f"    Input:    " f"{len(eyeBoardTransforms)}")

        print(f"    Accepted: " f"{len(filteredTransforms)}")

        print(f"    Rejected: " f"{len(eyeBoardTransforms) - len(filteredTransforms)}")

        if len(filteredTransforms) == 0:

            raise RuntimeError(
                "All Stage 1 observations were " "rejected by rotation filtering."
            )

        # ----------------------------------------------------
        # Final average
        # ----------------------------------------------------

        T_eye_board = average_transforms(filteredTransforms)

        print()

        print("==============================================")

        print(" Board -> Eye")

        print("==============================================")

        print()

        print(np.array2string(T_eye_board, precision=6, suppress_small=True))

        # ----------------------------------------------------
        # Rotation statistics
        # ----------------------------------------------------

        rotation_errors = []

        for T in filteredTransforms:

            rotation_errors.append(
                rotation_difference_degrees(T_eye_board[:3, :3], T[:3, :3])
            )

        print()

        print("Rotation stability:")

        print(f"    Mean:   " f"{np.mean(rotation_errors):.5f} deg")

        print(f"    Median: " f"{np.median(rotation_errors):.5f} deg")

        print(f"    Max:    " f"{np.max(rotation_errors):.5f} deg")

        # ----------------------------------------------------
        # Translation stability
        # ----------------------------------------------------

        translation_errors = []

        for T in filteredTransforms:

            translation_errors.append(
                np.linalg.norm(T[:3, 3] - T_eye_board[:3, 3]) * 1000.0
            )

        print()

        print("Translation stability:")

        print(f"    Mean:   " f"{np.mean(translation_errors):.3f} mm")

        print(f"    Median: " f"{np.median(translation_errors):.3f} mm")

        print(f"    Max:    " f"{np.max(translation_errors):.3f} mm")

        # ----------------------------------------------------
        # Quaternion
        # ----------------------------------------------------

        q = rotToQuat(T_eye_board[:3, :3])

        reference_json = {
            "format": "aruco_eye_board_reference",
            "version": 3,
            "transform": {
                "translation": T_eye_board[:3, 3].tolist(),
                "rotation": q.tolist(),
            },
        }

        with open(args.save_reference, "w") as f:

            json.dump(reference_json, f, indent=4)

        print()

        print("Saved Board -> Eye reference to:")

        print(f"    {args.save_reference}")

        print()

        print("Reference origin:")

        print("    Centre between stereo cameras")

        print()

        print("Stage 2 can now be performed using:")

        print()

        print(
            f"    python betweenSensorBoard.py "
            f"-s <OtherSensorA OtherSensorB> "
            f"--reference-json "
            f"{args.save_reference}"
        )

        print()

    # ========================================================
    # STAGE 2
    # ========================================================

    if stage2:

        calibration = {
            "eye_offset": None,
            "input_offset": None,
            "ipd": 64.0,
            "sensor_offsets": {},
        }

        print("==============================================")

        print(" Other Sensor -> Eye calibration")

        print("==============================================")

        print()

        for cid in camerasId:

            sensor = sensors[cid]

            sensor_name = type(sensor).__name__

            transforms = otherSensorTransforms[cid]

            if len(transforms) == 0:

                print(f"{sensor_name}: " f"No valid board observations.")

                continue

            # ------------------------------------------------
            # First average
            # ------------------------------------------------

            initial = average_transforms(transforms)

            # ------------------------------------------------
            # Reject rotational outliers.
            #
            # Board can move, so translation cannot be used
            # as a consistency check.
            # ------------------------------------------------

            rotation_filtered = []

            rotation_errors = []

            for T in transforms:

                error = rotation_difference_degrees(initial[:3, :3], T[:3, :3])

                rotation_errors.append(error)

                if error <= maxRotationDeviation:

                    rotation_filtered.append(T)

            print(f"{sensor_name}:")

            print(f"    Input observations: " f"{len(transforms)}")

            print(f"    Rotation accepted:   " f"{len(rotation_filtered)}")

            print(
                f"    Rotation rejected:   "
                f"{len(transforms) - len(rotation_filtered)}"
            )

            if len(rotation_filtered) == 0:

                print("    WARNING: all observations " "rejected.")

                continue

            # ------------------------------------------------
            # Final transform
            # ------------------------------------------------

            T_other_to_eye = average_transforms(rotation_filtered)

            print()

            print(f"From: {sensor_name}")

            print("To:   Eye")

            print()

            print("OpenCV")

            print("T_other_to_eye =")

            print(np.array2string(T_other_to_eye, precision=6, suppress_small=True))

            # ------------------------------------------------
            # Rotation statistics
            # ------------------------------------------------

            final_rotation_errors = []

            for T in rotation_filtered:

                final_rotation_errors.append(
                    rotation_difference_degrees(T_other_to_eye[:3, :3], T[:3, :3])
                )

            print()

            print("Rotation stability:")

            print(f"    Mean:   " f"{np.mean(final_rotation_errors):.5f} deg")

            print(f"    Median: " f"{np.median(final_rotation_errors):.5f} deg")

            print(f"    Max:    " f"{np.max(final_rotation_errors):.5f} deg")

            # ------------------------------------------------
            # Unity conversion
            # ------------------------------------------------

            unity_transform = opencv_to_unity(T_other_to_eye)

            # ------------------------------------------------
            # XVisio correction
            #
            # Apply a 180 degree rotation around GLOBAL
            # Unity Z.
            #
            # Quaternion:
            #
            #     [0, 0, 1, 0]
            #
            # and:
            #
            #     q_final = q_z180 * q
            #
            # This is equivalent to the previous:
            #
            #     R_z180 @ R
            # ------------------------------------------------

            #            if sensor_name == "XvisioCamera":

            # 180 degrees around Unity Z.
            #
            # Quaternion format:
            #     [x, y, z, w]
            #
            # sin(180/2) = 1
            # cos(180/2) = 0
            #
            #                q_z180 = np.array(
            #                    [
            #                        0.0,
            #                        0.0,
            #                        1.0,
            #                        0.0
            #                    ],
            #                    dtype=np.float64
            #                )

            #                q_original = np.asarray(
            #                    unity_transform[1],
            #                    dtype=np.float64
            #                )

            # Apply the Z rotation to the existing Unity rotation.
            #                q_corrected = quat_mul(
            #                    q_z180,
            #                    q_original
            #                )

            #                q_corrected /= np.linalg.norm(
            #                    q_corrected
            #                )
            #                print("Original Unity quaternion:")
            #                print(unity_transform[1])#
            #
            #               print("Z180 quaternion:")
            #               print(q_z180.tolist())

            #                print("Corrected Unity quaternion:")
            #                print(q_corrected.tolist())
            #                unity_transform = [
            #                    unity_transform[0],
            #                    q_corrected.tolist()
            #                ]

            #                print()
            #                print(
            #                    "XVisio: applied 180° rotation around Unity Z"
            #                )

            print()

            print("Unity")

            print()

            print("translation:")

            print("Vector3(" + ",".join(str(x) for x in unity_transform[0]) + ")")

            print()

            print("rotation:")

            print("Quaternion(" + ",".join(str(x) for x in unity_transform[1]) + ")")

            print()

            # ------------------------------------------------
            # Generic sensor offset
            # ------------------------------------------------

            calibration["sensor_offsets"][sensor_name] = unity_transform

            # ------------------------------------------------
            # Preserve original fields
            # ------------------------------------------------

            if sensor_name == "LeapCamera":

                calibration["input_offset"] = unity_transform

            elif sensor_name in ("T265Camera", "XvisioCamera"):

                calibration["eye_offset"] = unity_transform

            # ------------------------------------------------
            # Optional CSV
            # ------------------------------------------------

            if args.record:

                filename = f"points_{sensor_name}.csv"

                np.savetxt(filename, rawBoardPoses[cid], delimiter=",")

                print(f"Saved raw board positions to: " f"{filename}")

        # ----------------------------------------------------
        # Final JSON
        # ----------------------------------------------------

        print()

        print("==============================================")

        print(" Final calibration")

        print("==============================================")

        print()

        print(json.dumps(calibration, indent=4))

        with open("calibration.json", "w") as f:

            json.dump(calibration, f, indent=4)

        print()

        print("Calibration saved to " "calibration.json! OwO 🐾🐾")
