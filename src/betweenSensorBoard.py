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

    The returned matrix transforms points from the source
    coordinate system into the destination coordinate system.

    Example:
        T_eye_board

    transforms:
        board coordinates -> eye coordinates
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
    Convert OpenCV rvec/tvec into a 4x4 transform.

    OpenCV ArUco pose convention:

        X_camera = R * X_board + t

    Therefore this is:

        T_camera_board

    i.e. Board -> Camera.
    """
    R, _ = cv2.Rodrigues(np.asarray(rvec).reshape(3, 1))
    t = np.asarray(tvec).reshape(3)

    return make_transform(R, t)


def rotation_average(rotations):
    """
    Average a collection of rotation matrices using SVD.
    """
    if len(rotations) == 0:
        raise ValueError("Cannot average zero rotations")

    M = np.zeros((3, 3), dtype=np.float64)

    for R in rotations:
        M += R

    U, _, Vt = np.linalg.svd(M)

    R_avg = U @ Vt

    # Ensure a proper rotation matrix.
    if np.linalg.det(R_avg) < 0:
        U[:, -1] *= -1
        R_avg = U @ Vt

    return R_avg


def average_transforms(transforms):
    """
    Average rigid transforms.

    Translation is averaged component-wise.
    Rotation is averaged using SVD.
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
    Convert a transform into the format used by the calibration JSON.

    Translation:
        [x, y, z]

    Rotation:
        quaternion [x, y, z, w]
    """
    R = T[:3, :3]
    t = T[:3, 3]

    q = rotToQuat(R)

    return [t.tolist(), q.tolist()]


def quat_mul(q1, q2):
    """
    Quaternion multiplication.

    Quaternion format:
        [x, y, z, w]
    """
    x1, y1, z1, w1 = q1
    x2, y2, z2, w2 = q2

    return np.array(
        [
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        ]
    )


def transform_to_unity(T, sensor_name):
    """
    Convert an OpenCV transform into the Unity convention used
    by the original calibration script.

    IMPORTANT:

    T is already:

        Other Sensor -> Eye

    We do NOT invert it here.

    The coordinate-system conversion is applied only after
    calculating the correct Other Sensor -> Eye transform.
    """
    R = T[:3, :3]
    t = T[:3, 3]

    ru = rotToEuler(R) * (-1, 1, -1)
    rqu = rotToQuat(R) * (-1, 1, -1, 1)
    tu = t * (1, -1, 1)

    if sensor_name == "XvisioCamera":
        rqu = quat_mul(rqu, np.array([0.0, 0.0, 1.0, 0.0]))

    return [tu.tolist(), rqu.tolist()]


# ============================================================
# ArUco board helpers
# ============================================================


def detect_board_pose(
    frame,
    camera,
    camera_index,
    aruco_dict,
    aruco_params,
    board,
    marker_length,
    should_undistort,
):
    """
    Detect the ArUco board and return:

        T_camera_board

    which means:

        Board -> Camera

    Returns:
        transform, detected_corners, detected_ids
    """

    corners, ids, rejected = cv2.aruco.detectMarkers(
        frame, aruco_dict, parameters=aruco_params
    )

    if ids is None or len(ids) == 0:
        return None, corners, ids

    # Flatten IDs to make filtering easier.
    ids_flat = ids.flatten()

    # Keep only markers that belong to the supplied board.
    board_ids = set(int(x) for x in board.getIds().flatten())

    filtered_corners = []
    filtered_ids = []

    for corner, marker_id in zip(corners, ids_flat):
        if int(marker_id) in board_ids:
            filtered_corners.append(corner)
            filtered_ids.append([int(marker_id)])

    if len(filtered_corners) == 0:
        return None, corners, ids

    filtered_ids = np.asarray(filtered_ids, dtype=np.int32)

    # Leap's camera images are distorted but its pixel-to-
    # rectilinear functions can be used to transform the corners.
    if should_undistort:
        func = (
            camera.leftPixelToRectilinear
            if camera_index == 0
            else camera.rightPixelToRectilinear
        )

        filtered_corners = [
            np.apply_along_axis(func, -1, corner) for corner in filtered_corners
        ]

    camera_matrix = camera.getCameraMatrix(camera_index)

    # The supplied corners are already rectified where necessary,
    # therefore use zero distortion here.
    dist_coeffs = np.zeros(5)

    rvec = np.zeros((3, 1), dtype=np.float64)
    tvec = np.zeros((3, 1), dtype=np.float64)

    valid, rvec, tvec = cv2.aruco.estimatePoseBoard(
        filtered_corners, filtered_ids, board, camera_matrix, dist_coeffs, rvec, tvec
    )

    if not valid:
        return None, filtered_corners, filtered_ids

    transform = rvec_tvec_to_transform(rvec, tvec)

    return transform, filtered_corners, filtered_ids


# ============================================================
# Main
# ============================================================

if __name__ == "__main__":

    # --------------------------------------------------------
    # Configuration
    # --------------------------------------------------------

    arucoMarkerLength = 0.025

    # The generated board is:
    #
    #   5 columns
    #   7 rows
    #   25 mm marker
    #   5 mm separation
    #
    boardCols = 5
    boardRows = 7
    boardMarkerSeparation = 0.005

    # Number of frames to collect before calculating a result.
    # Press Q to stop early.
    samplesRequired = 100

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
            "kwargs": {"index": 2, "exposure": 0},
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
        "-h", "--help", help="Show help message and exit", action="help"
    )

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
        "--save-reference",
        help=("Stage 1: save the Board -> Eye reference " "to this JSON file"),
        default=None,
    )

    parser.add_argument(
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

    args = parser.parse_args()

    # --------------------------------------------------------
    # Validate operation
    # --------------------------------------------------------

    stage1 = args.save_reference is not None
    stage2 = args.reference_json is not None

    if stage1 and stage2:
        raise RuntimeError(
            "Use either --save-reference or --reference-json, " "not both."
        )

    if not stage1 and not stage2:
        raise RuntimeError(
            "You must specify either:\n"
            "  --save-reference eye_board.json\n"
            "or:\n"
            "  --reference-json eye_board.json"
        )

    # Stage 1 should have exactly one camera.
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

    # GridBoard marker IDs start at 0 and increment across
    # the board. This matches the generator script.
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

            undistortCorners.append(sc.get("undistortCorners") is True)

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
        print(f"Saving reference to:")
        print(f"    {args.save_reference}")
        print()
        print("Keep the board rigidly attached to the eye camera.")
        print()

    # --------------------------------------------------------
    # Stage 2 validation
    # --------------------------------------------------------

    if stage2:

        if len(camerasId) == 0:
            raise RuntimeError(
                "Stage 2 requires at least one camera that " "can see the ArUco board."
            )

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

        T_eye_board = make_transform(
            np.eye(3), np.asarray(reference_transform["translation"], dtype=np.float64)
        )

        q = np.asarray(reference_transform["rotation"], dtype=np.float64)

        # Convert quaternion [x,y,z,w] to rotation matrix.
        # Do this manually so we don't depend on another helper.
        x, y, z, w = q

        qnorm = np.linalg.norm(q)

        if qnorm == 0:
            raise RuntimeError("Invalid zero-length quaternion in reference.")

        x /= qnorm
        y /= qnorm
        z /= qnorm
        w /= qnorm

        R_eye_board = np.array(
            [
                [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
            ]
        )

        T_eye_board = make_transform(R_eye_board, reference_transform["translation"])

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
    # --------------------------------------------------------

    #
    # Stage 1:
    #
    #     eyeBoardTransforms
    #
    # contains:
    #
    #     Board -> Eye
    #
    eyeBoardTransforms = []

    #
    # Stage 2:
    #
    #     otherSensorTransforms[sensor_id]
    #
    # contains:
    #
    #     Other Sensor -> Eye
    #
    otherSensorTransforms = {sensor_id: [] for sensor_id in camerasId}

    # Raw board poses for optional CSV recording.
    rawBoardPoses = {sensor_id: [] for sensor_id in camerasId}

    # --------------------------------------------------------
    # Main acquisition loop
    # --------------------------------------------------------

    while True:

        waitedKey = cv2.waitKey(10)

        # ----------------------------------------------------
        # Read camera frames
        # ----------------------------------------------------

        frames = []

        for camId in camerasId:

            frame_data = sensors[camId].read(peek=True)[1]

            frames.append(frame_data)

        # ----------------------------------------------------
        # Process cameras
        # ----------------------------------------------------

        for frame_index, cid in enumerate(camerasId):

            cam = sensors[cid]
            frame = frames[frame_index]

            # Stereo cameras provide two images side-by-side.
            camera_frames = np.hsplit(frame, 2)

            for j, camera_frame in enumerate(camera_frames):

                color = cv2.cvtColor(camera_frame, cv2.COLOR_GRAY2BGR)

                T_camera_board, detected_corners, detected_ids = detect_board_pose(
                    camera_frame,
                    cam,
                    j,
                    arucoDict,
                    arucoParams,
                    board,
                    args.length,
                    undistortCorners[frame_index],
                )

                if detected_ids is not None:

                    color = cv2.aruco.drawDetectedMarkers(
                        color, detected_corners, detected_ids, borderColor=(0, 0, 255)
                    )

                if T_camera_board is not None:

                    rvec, _ = cv2.Rodrigues(T_camera_board[:3, :3])

                    tvec = T_camera_board[:3, 3]

                    camera_matrix = cam.getCameraMatrix(j)
                    dist_coeffs = np.zeros(5)

                    cv2.drawFrameAxes(
                        color, camera_matrix, dist_coeffs, rvec, tvec, 0.05
                    )

                    # ----------------------------------------
                    # Stage 1
                    # ----------------------------------------

                    if stage1:

                        #
                        # Stage 1 camera IS the Eye.
                        #
                        # Therefore:
                        #
                        #     T_camera_board
                        #
                        # is:
                        #
                        #     T_eye_board
                        #
                        eyeBoardTransforms.append(T_camera_board)

                        rawBoardPoses[cid].append(T_camera_board[:3, 3])

                        print(
                            f"\rEye board samples: "
                            f"{len(eyeBoardTransforms)}/"
                            f"{args.samples}",
                            end="",
                        )

                    # ----------------------------------------
                    # Stage 2
                    # ----------------------------------------

                    elif stage2:

                        #
                        # Current camera observes:
                        #
                        #     Board -> Other Sensor
                        #
                        T_sensor_board = T_camera_board

                        #
                        # We want:
                        #
                        #     Other Sensor -> Eye
                        #
                        #
                        # T_eye_board:
                        #
                        #     Board -> Eye
                        #
                        #
                        # inverse(T_sensor_board):
                        #
                        #     Other Sensor -> Board
                        #
                        #
                        # Therefore:
                        #
                        #     T_eye_sensor =
                        #         T_eye_board
                        #         @
                        #         inverse(T_sensor_board)
                        #
                        T_other_to_eye = T_eye_board @ invert_transform(T_sensor_board)

                        otherSensorTransforms[cid].append(T_other_to_eye)

                        rawBoardPoses[cid].append(T_sensor_board[:3, 3])

                        print(
                            f"\r"
                            f"{type(cam).__name__} -> Eye: "
                            f"{len(otherSensorTransforms[cid])}/"
                            f"{args.samples}",
                            end="",
                        )

                cv2.imshow(
                    f"{type(cam).__name__}_{j}",
                    cv2.resize(color, (0, 0), fx=0.5, fy=0.5),
                )

        # ----------------------------------------------------
        # Finish automatically once enough samples are ready
        # ----------------------------------------------------

        if stage1:

            if len(eyeBoardTransforms) >= args.samples:
                break

        else:

            # Finish once every camera has enough samples.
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
            raise RuntimeError("No valid ArUco board observations were recorded.")

        print(f"{len(eyeBoardTransforms)} " f"valid board samples recorded.")

        #
        # Average the fixed Board -> Eye transform.
        #
        T_eye_board = average_transforms(eyeBoardTransforms)

        print()
        print("==============================================")
        print(" Board -> Eye")
        print("==============================================")
        print()

        print(np.array2string(T_eye_board, precision=6, suppress_small=True))

        print()

        # ----------------------------------------------------
        # Convert rotation to quaternion
        # ----------------------------------------------------

        q = rotToQuat(T_eye_board[:3, :3])

        reference_json = {
            "format": "aruco_eye_board_reference",
            "version": 1,
            #
            # VERY IMPORTANT:
            #
            # This is:
            #
            #     Board -> Eye
            #
            # NOT:
            #
            #     Eye -> Board
            #
            "transform": {
                "translation": T_eye_board[:3, 3].tolist(),
                "rotation": q.tolist(),
            },
        }

        with open(args.save_reference, "w") as f:
            json.dump(reference_json, f, indent=4)

        print(f"Saved Board -> Eye reference to:")
        print(f"    {args.save_reference}")

        print()
        print("Stage 2 can now be performed using:")
        print()
        print(
            f"    python calibration.py "
            f"-s <OtherSensor> "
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
            #
            # Generic transforms for any sensor.
            #
            # Each transform is:
            #
            #     Other Sensor -> Eye
            #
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
                print(f"{sensor_name}: " "No valid board observations.")
                continue

            #
            # Average all of the Other Sensor -> Eye
            # transforms.
            #
            T_other_to_eye = average_transforms(transforms)

            print(f"From: {sensor_name}")
            print(f"To:   Eye")
            print()

            print("OpenCV")

            print("T_other_to_eye =")

            print(np.array2string(T_other_to_eye, precision=6, suppress_small=True))

            print()

            # ------------------------------------------------
            # Unity conversion
            # ------------------------------------------------

            unity_transform = transform_to_unity(T_other_to_eye, sensor_name)

            print("Unity")

            print("translation:")

            print(f"Vector3(" f"{','.join(str(x) for x in unity_transform[0])}" f")")

            print("rotation:")

            print(f"Quaternion(" f"{','.join(str(x) for x in unity_transform[1])}" f")")

            print()

            # ------------------------------------------------
            # Generic sensor offset
            # ------------------------------------------------

            calibration["sensor_offsets"][sensor_name] = unity_transform

            # ------------------------------------------------
            # Preserve original calibration fields
            # ------------------------------------------------

            #
            # Leap:
            #
            # The original calibration script used
            # input_offset for Leap.
            #
            if sensor_name == "LeapCamera":
                calibration["input_offset"] = unity_transform

            #
            # T265 / Xvisio:
            #
            # The original script used eye_offset for
            # these camera types.
            #
            elif sensor_name in ("T265Camera", "XvisioCamera"):
                calibration["eye_offset"] = unity_transform

            # ------------------------------------------------
            # Optional CSV recording
            # ------------------------------------------------

            if args.record:

                filename = f"points_{sensor_name}.csv"

                np.savetxt(filename, rawBoardPoses[cid], delimiter=",")

                print(f"Saved raw board positions to:" f" {filename}")

        # ----------------------------------------------------
        # Print final JSON
        # ----------------------------------------------------
        print(json.dumps(calibration, indent=4))
        # Save calibration to JSON file
        with open("calibration.json", "w") as f:
            json.dump(calibration, f, indent=4)
        print(f"calibration saved to calibration.json! OwO 🐾🐾")
