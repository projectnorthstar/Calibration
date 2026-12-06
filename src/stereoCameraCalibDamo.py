import argparse
import time
import json

import numpy as np
import cv2

# ============================================================
# CONFIGURATION
# ============================================================

NUM_IMAGES_REQUIRED = 20        # target shown in the UI
MIN_IMAGES_REQUIRED = 12        # minimum before calibration is allowed

CHECKERBOARD_DIMENSION = 0.027  # metres (square size) - set to YOUR board
CHECKERBOARD_WIDTH = 9          # inner corners
CHECKERBOARD_HEIGHT = 6         # inner corners

# Capture mode. Must give 1280x800 per eye (2560x800 side-by-side).
#    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
#    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 400)
CAPTURE_WIDTH = 1280
CAPTURE_HEIGHT = 400
CAPTURE_FPS = 60

# None = leave the camera's exposure alone (the old script never touched it).
EXPOSURE = None

# Physical camera mounting orientation - if you have issues plug in the
# upper one first, then the second one.
#
# Per-camera flags (index = camera index). Both are independent:
#   UPSIDE_DOWN[i] - rotate each eye image 180 degrees in place.
#   SWAP_EYES[i]   - swap which half of the side-by-side frame is left/right.
# A camera physically mounted upside down usually needs BOTH, since turning
# the device over also swaps which imager is on the left.
# Missing entries default to False. Can be overridden on the command line.
#
# Camera 0 = upper camera, mounted upside down.
# Camera 1 = lower camera, mounted normally.
UPSIDE_DOWN = [True, False]
SWAP_EYES = [False, True]

CAPTURE_COOLDOWN = 0.75         # seconds between snapshots per camera
MIN_POSE_CHANGE_PX = 15.0       # a new snapshot must differ from earlier ones
                                # (set to 0 to disable)

UI_SCALE = 0.5                  # UI is half size
WINDOW_NAME = "Stereo Calibration"

CALIBRATION_FILE = "dualCameraCalibration.npz"
# One JSON file per stereo device: cameraCalibration_0.json, cameraCalibration_1.json
JSON_FILE_TEMPLATE = "cameraCalibration_{}.json"

# ============================================================
# CHECKERBOARD DETECTION SETTINGS (same as the old working script)
# ============================================================

PATTERN_SIZE = (CHECKERBOARD_WIDTH, CHECKERBOARD_HEIGHT)
criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 50, 1e-3)
subpix_window = (11, 11)
subpix_zero_zone = (-1, -1)


def make_object_points():
    pattern_points = np.zeros((int(np.prod(PATTERN_SIZE)), 3), np.float32)
    pattern_points[:, :2] = np.indices(PATTERN_SIZE).T.reshape(-1, 2)
    return pattern_points * CHECKERBOARD_DIMENSION


OBJ_POINTS = make_object_points()


# ============================================================
# HELPERS
# ============================================================


def camera_flag(flags, camera_index):
    return bool(flags[camera_index]) if camera_index < len(flags) else False


def orientation_label(camera_index):
    flags = []
    if camera_flag(UPSIDE_DOWN, camera_index):
        flags.append("UPSIDE-DOWN")
    if camera_flag(SWAP_EYES, camera_index):
        flags.append("SWAPPED")
    return " ".join(flags) if flags else "NORMAL"


def orient_camera_frame(frame, camera_index):
    """Apply the upside-down / swapped-eye flags to a side-by-side frame."""
    half = frame.shape[1] // 2
    left_eye = frame[:, :half]
    right_eye = frame[:, half:half * 2]

    if camera_flag(UPSIDE_DOWN, camera_index):
        left_eye = cv2.rotate(left_eye, cv2.ROTATE_180)
        right_eye = cv2.rotate(right_eye, cv2.ROTATE_180)

    if camera_flag(SWAP_EYES, camera_index):
        left_eye, right_eye = right_eye, left_eye

    return np.hstack((left_eye, right_eye))


def to_gray(img):
    if img.ndim == 2:
        return img
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


def to_bgr(img):
    if img.ndim == 2:
        return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    return img


def detect_pair(left_gray, right_gray):
    """
    Same logic as the old script: look for the board in the left view first,
    only look in the right view if the left one succeeded, and only refine
    corners (cornerSubPix) when BOTH views found the board.
    """
    result = {
        "left_found": False,
        "right_found": False,
        "left_corners": None,
        "right_corners": None,
    }

    found_l, corners_l = cv2.findChessboardCorners(left_gray, PATTERN_SIZE)
    if not found_l:
        return result

    result["left_found"] = True
    result["left_corners"] = corners_l

    found_r, corners_r = cv2.findChessboardCorners(right_gray, PATTERN_SIZE)
    if not found_r:
        return result

    result["right_found"] = True
    result["left_corners"] = cv2.cornerSubPix(
        left_gray, corners_l, subpix_window, subpix_zero_zone, criteria
    )
    result["right_corners"] = cv2.cornerSubPix(
        right_gray, corners_r, subpix_window, subpix_zero_zone, criteria
    )
    return result


def is_new_pose(corners, existing):
    """Reject snapshots that are nearly identical to one already taken."""
    if MIN_POSE_CHANGE_PX <= 0:
        return True
    pts = corners.reshape(-1, 2)
    for other in existing:
        d = np.mean(np.linalg.norm(pts - other.reshape(-1, 2), axis=1))
        if d < MIN_POSE_CHANGE_PX:
            return False
    return True


# ============================================================
# CALIBRATION (same method as the old working script)
# ============================================================


def create_calibration(left_points, right_points, image_size):
    """
    Joint stereo calibration: intrinsics, distortion (tangential fixed to 0)
    and the left->right extrinsics are all estimated together by
    cv2.stereoCalibrate, then the pair is rectified.
    """
    if len(left_points) < MIN_IMAGES_REQUIRED:
        raise RuntimeError(
            f"Need at least {MIN_IMAGES_REQUIRED} snapshots; "
            f"only {len(left_points)} available."
        )

    object_points = [OBJ_POINTS] * len(left_points)

    rms, lcm, ldc, rcm, rdc, R, T, E, F = cv2.stereoCalibrate(
        object_points,
        left_points,
        right_points,
        None,
        None,
        None,
        None,
        image_size,
        flags=cv2.CALIB_FIX_TANGENT_DIST,
    )

    R1, R2, P1, P2, Q, roi1, roi2 = cv2.stereoRectify(
        lcm, ldc, rcm, rdc, image_size, R, T
    )

    return {
        "rms": float(rms),
        "leftCameraMatrix": lcm,
        "leftDistCoeffs": ldc,
        "rightCameraMatrix": rcm,
        "rightDistCoeffs": rdc,
        "leftToRightRot": R,
        "leftToRightTrans": T,
        "essentialMat": E,
        "fundamentalMat": F,
        "R1": R1,
        "R2": R2,
        "P1": P1,
        "P2": P2,
        "Q": Q,
        "roi1": roi1,
        "roi2": roi2,
        "imageSize": (int(image_size[0]), int(image_size[1])),
        "numViews": len(left_points),
    }


def calibration_to_json_dict(cal):
    """Build the JSON structure for a single stereo device."""
    width, height = cal["imageSize"]
    T = np.asarray(cal["leftToRightTrans"], dtype=np.float64).flatten()

    return {
        "leftCameraMatrix": np.asarray(cal["leftCameraMatrix"]).tolist(),
        "rightCameraMatrix": np.asarray(cal["rightCameraMatrix"]).tolist(),
        "leftDistCoeffs": np.asarray(cal["leftDistCoeffs"]).reshape(1, -1).tolist(),
        "rightDistCoeffs": np.asarray(cal["rightDistCoeffs"]).reshape(1, -1).tolist(),
        "R": np.asarray(cal["leftToRightRot"]).tolist(),
        "T": T.tolist(),
        "R1": np.asarray(cal["R1"]).tolist(),
        "R2": np.asarray(cal["R2"]).tolist(),
        "P1": np.asarray(cal["P1"]).tolist(),
        "P2": np.asarray(cal["P2"]).tolist(),
        "imageWidth": int(width),
        "imageHeight": int(height),
        "baseline": float(np.linalg.norm(T)),
    }


def write_calibration_json(calibrations):
    for i, cal in enumerate(calibrations):
        if cal is None:
            continue

        if "imageSize" not in cal:
            print(
                f"Camera {i}: saved calibration has no image size, "
                "skipping JSON export (recalibrate to export it)."
            )
            continue

        filename = JSON_FILE_TEMPLATE.format(i)
        with open(filename, "w") as f:
            json.dump(calibration_to_json_dict(cal), f, indent=4)
        print(f"Wrote {filename}")


def make_maps(cal, image_size):
    left_map = cv2.initUndistortRectifyMap(
        cal["leftCameraMatrix"],
        cal["leftDistCoeffs"],
        cal["R1"],
        cal["P1"],
        image_size,
        cv2.CV_32FC1,
    )

    right_map = cv2.initUndistortRectifyMap(
        cal["rightCameraMatrix"],
        cal["rightDistCoeffs"],
        cal["R2"],
        cal["P2"],
        image_size,
        cv2.CV_32FC1,
    )

    return left_map, right_map


def save_calibrations(calibrations):
    data = np.empty(len(calibrations), dtype=object)
    for i, cal in enumerate(calibrations):
        data[i] = cal
    np.savez(CALIBRATION_FILE, calibrations=data)
    write_calibration_json(calibrations)
    print(f"Saved {CALIBRATION_FILE}")


# ============================================================
# DRAWING
# ============================================================


def draw_text(img, text, xy, scale=1.0, thickness=1):
    cv2.putText(
        img,
        text,
        xy,
        cv2.FONT_HERSHEY_SIMPLEX,
        scale * UI_SCALE,
        (255, 255, 255),
        thickness,
        cv2.LINE_AA,
    )


def draw_panel(img, lines, width=440):
    line_h = 22
    height = min(img.shape[0], 14 + len(lines) * line_h)
    roi = img[:height, :width]
    dark = np.full_like(roi, (20, 20, 20))
    cv2.addWeighted(dark, 0.78, roi, 0.22, 0, roi)

    y = 25
    for line in lines:
        draw_text(img, line, (12, y), 1.0, 1)
        y += line_h


def draw_board(frame, corners, colour=(0, 255, 0)):
    if corners is None:
        return

    cv2.drawChessboardCorners(frame, PATTERN_SIZE, corners, True)

    pts = corners.reshape(-1, 2).astype(int)
    cv2.polylines(
        frame,
        [np.array([pts[0], pts[CHECKERBOARD_WIDTH - 1],
                   pts[-1], pts[-CHECKERBOARD_WIDTH]], dtype=np.int32)],
        True,
        colour,
        2,
    )


# ============================================================
# MAIN
# ============================================================


def main(camera_count=1):
    if camera_count < 1:
        raise ValueError("camera_count must be at least 1")
    calibrations = [None] * camera_count
    undistort_maps = [None] * camera_count

    # --------------------------------------------------------
    # Load existing calibration
    # --------------------------------------------------------

    try:
        loaded = np.load(CALIBRATION_FILE, allow_pickle=True)
        calibrations = (list(loaded["calibrations"]) + [None] * camera_count)[:camera_count]
        if any(c is not None for c in calibrations):
            write_calibration_json(calibrations)
            print("Loaded existing calibration.")
    except Exception as e:
        print(f"No usable calibration file found: {e}")

    # --------------------------------------------------------
    # Open cameras
    # --------------------------------------------------------

    caps = []

    for camera_index in range(camera_count):
        cap = cv2.VideoCapture(camera_index)
        if not cap.isOpened():
            for c in caps:
                c.release()
            raise RuntimeError(f"Could not open camera {camera_index}")

        cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAPTURE_WIDTH)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAPTURE_HEIGHT)
        cap.set(cv2.CAP_PROP_FPS, CAPTURE_FPS)

        if EXPOSURE is not None:
            cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 1)
            cap.set(cv2.CAP_PROP_EXPOSURE, EXPOSURE)

        caps.append(cap)

    # Actual per-eye frame size, taken from the frames OpenCV returns.
    image_sizes = [None] * camera_count
    current_detections = [None] * camera_count

    # --------------------------------------------------------
    # State
    # --------------------------------------------------------

    all_left = [[] for _ in range(camera_count)]
    all_right = [[] for _ in range(camera_count)]
    last_capture = [0.0] * camera_count
    message = ["Ready - press SPACE"] * camera_count

    # --------------------------------------------------------
    # Main loop
    # --------------------------------------------------------

    try:
        while True:
            displays = []

            for i in range(camera_count):
                ret, frame = caps[i].read()

                if not ret or frame is None:
                    current_detections[i] = None
                    continue

                frame = orient_camera_frame(frame, i)

                half = frame.shape[1] // 2

                left_frame = frame[:, :half].copy()
                right_frame = frame[:, half:half * 2].copy()

                new_size = (left_frame.shape[1], left_frame.shape[0])
                if image_sizes[i] != new_size:
                    image_sizes[i] = new_size
                    undistort_maps[i] = None  # rebuild maps for new size

                if calibrations[i] is not None:
                    # Calibrated: show the rectified preview, no detection.
                    current_detections[i] = None

                    if undistort_maps[i] is None:
                        undistort_maps[i] = make_maps(
                            calibrations[i],
                            image_sizes[i],
                        )

                    left_rect = cv2.remap(
                        left_frame,
                        undistort_maps[i][0][0],
                        undistort_maps[i][0][1],
                        cv2.INTER_LINEAR,
                    )
                    right_rect = cv2.remap(
                        right_frame,
                        undistort_maps[i][1][0],
                        undistort_maps[i][1][1],
                        cv2.INTER_LINEAR,
                    )

                    combined = np.hstack((to_bgr(left_rect), to_bgr(right_rect)))

                    # Horizontal epipolar guides.
                    for y in range(0, combined.shape[0], 40):
                        cv2.line(
                            combined,
                            (0, y),
                            (combined.shape[1], y),
                            (80, 80, 80),
                            1,
                        )

                    baseline_mm = float(
                        np.linalg.norm(calibrations[i]["leftToRightTrans"]) * 1000.0
                    )

                    lines = [
                        f"W: {frame.shape[1]}, H: {frame.shape[0]}",
                        f"CAMERA {i}  {orientation_label(i)}",
                        "CALIBRATED",
                        f"Stereo RMS: {calibrations[i]['rms']:.3f}px",
                        f"Baseline: {baseline_mm:.1f} mm",
                        "R = reset and recapture",
                        "ESC = quit",
                    ]

                else:
                    detection = detect_pair(
                        to_gray(left_frame),
                        to_gray(right_frame),
                    )
                    current_detections[i] = detection

                    left_vis = to_bgr(left_frame).copy()
                    right_vis = to_bgr(right_frame).copy()

                    if detection["left_found"]:
                        draw_board(left_vis, detection["left_corners"])
                    if detection["right_found"]:
                        draw_board(right_vis, detection["right_corners"])

                    combined = np.hstack((left_vis, right_vis))

                    if detection["left_found"]:
                        right_status = "OK" if detection["right_found"] else "NO BOARD"
                    else:
                        right_status = "-"

                    lines = [
                        f"W: {frame.shape[1]}, H: {frame.shape[0]}",
                        f"CAMERA {i}  {orientation_label(i)}",
                        f"Snapshots: {len(all_left[i])}/{NUM_IMAGES_REQUIRED}",
                        f"Left: {'OK' if detection['left_found'] else 'NO BOARD'}",
                        f"Right: {right_status}",
                        message[i],
                        "SPACE = capture   R = reset",
                        "C = calibrate   ESC = quit",
                    ]

                draw_panel(combined, lines)
                displays.append(combined)

            if displays:
                # Two stereo devices displayed vertically. Widths can differ
                # between devices, so pad rather than letting vstack fail.
                width = max(d.shape[1] for d in displays)
                padded = []
                for d in displays:
                    if d.shape[1] < width:
                        pad = np.zeros(
                            (d.shape[0], width - d.shape[1], 3), d.dtype
                        )
                        d = np.hstack((d, pad))
                    padded.append(d)
                cv2.imshow(WINDOW_NAME, np.vstack(padded))

            key = cv2.waitKey(1) & 0xFF

            if key == 27:  # ESC
                break

            if key == ord("r"):
                all_left = [[] for _ in range(camera_count)]
                all_right = [[] for _ in range(camera_count)]
                calibrations = [None] * camera_count
                undistort_maps = [None] * camera_count
                message = ["Reset"] * camera_count
                print("All snapshots and calibrations reset.")

            elif key == ord(" "):
                now = time.time()

                for i in range(camera_count):
                    if calibrations[i] is not None:
                        continue

                    detection = current_detections[i]

                    if detection is None:
                        message[i] = "No frame"
                        continue

                    if now - last_capture[i] < CAPTURE_COOLDOWN:
                        message[i] = "Wait..."
                        continue

                    if not (detection["left_found"] and detection["right_found"]):
                        message[i] = "Board must be seen by both eyes"
                        print(f"Camera {i}: snapshot rejected - board not in both views")
                        continue

                    if not is_new_pose(detection["left_corners"], all_left[i]):
                        message[i] = "Rejected: move the board more"
                        print(f"Camera {i}: snapshot rejected - too similar")
                        continue

                    all_left[i].append(detection["left_corners"].copy())
                    all_right[i].append(detection["right_corners"].copy())
                    last_capture[i] = now
                    message[i] = f"Captured ({len(all_left[i])})"
                    print(f"Camera {i}: {len(all_left[i])} samples recorded")

            elif key == ord("c"):
                for i in range(camera_count):
                    if calibrations[i] is not None:
                        continue

                    if len(all_left[i]) < MIN_IMAGES_REQUIRED:
                        message[i] = (
                            f"Need {MIN_IMAGES_REQUIRED} snapshots "
                            f"(have {len(all_left[i])})"
                        )
                        continue

                    try:
                        image_size = image_sizes[i]
                        if image_size is None:
                            raise RuntimeError("No frame size available yet")

                        print(f"\nCalibrating stereo camera {i}...")
                        cal = create_calibration(
                            all_left[i],
                            all_right[i],
                            image_size,
                        )

                        calibrations[i] = cal
                        undistort_maps[i] = make_maps(cal, image_size)

                        baseline_mm = float(
                            np.linalg.norm(cal["leftToRightTrans"]) * 1000.0
                        )

                        message[i] = (
                            f"CALIBRATED RMS={cal['rms']:.3f}px "
                            f"views={cal['numViews']}"
                        )

                        print(
                            f"Camera {i} calibrated: "
                            f"stereo RMS={cal['rms']:.4f}px, "
                            f"views={cal['numViews']}, "
                            f"baseline={baseline_mm:.1f} mm"
                        )

                        save_calibrations(calibrations)

                    except Exception as e:
                        message[i] = f"CALIBRATION FAILED: {str(e)[:55]}"
                        print(f"Camera {i} calibration failed: {e}")

    finally:
        for cap in caps:
            cap.release()

        cv2.destroyAllWindows()


def positive_float(value):
    f = float(value)
    if f <= 0:
        raise argparse.ArgumentTypeError(f"must be > 0, got {value}")
    return f


def flagged_indices(flags):
    return " ".join(str(i) for i, v in enumerate(flags) if v) or "none"


def parse_args():
    epilog = (
        "configured values:\n"
        f"  checkerboard        {CHECKERBOARD_WIDTH}x{CHECKERBOARD_HEIGHT} inner corners, "
        f"{CHECKERBOARD_DIMENSION} m squares\n"
        f"  capture             {CAPTURE_WIDTH}x{CAPTURE_HEIGHT} @ {CAPTURE_FPS} fps\n"
        f"  snapshots           target {NUM_IMAGES_REQUIRED}, minimum {MIN_IMAGES_REQUIRED}\n"
        f"  capture cooldown    {CAPTURE_COOLDOWN} s\n"
        f"  min pose change     {MIN_POSE_CHANGE_PX} px\n"
        f"  upside-down cams    {flagged_indices(UPSIDE_DOWN)}\n"
        f"  swapped-eye cams    {flagged_indices(SWAP_EYES)}\n"
        f"  output files        {CALIBRATION_FILE}, "
        f"{JSON_FILE_TEMPLATE.format('<N>')}\n"
        "\n"
        "keys (in the preview window):\n"
        "  SPACE   capture a snapshot (board must be seen by both eyes)\n"
        "  C       calibrate (needs at least "
        f"{MIN_IMAGES_REQUIRED} snapshots)\n"
        "  R       reset all snapshots and calibrations\n"
        "  ESC     quit\n"
        "\n"
        "example:\n"
        "  python stereoCameraCalibDamo.py --cameras 2 --square_size 0.025"
    )

    parser = argparse.ArgumentParser(
        description="Stereo camera calibration",
        epilog=epilog,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--cameras", type=int, default=1,
        help="number of stereo devices to open (default: 1)",
    )
    parser.add_argument(
        "--square_size", "--square-size", dest="square_size",
        type=positive_float, default=CHECKERBOARD_DIMENSION, metavar="METRES",
        help="checkerboard square size in metres "
             f"(default: {CHECKERBOARD_DIMENSION})",
    )
    parser.add_argument(
        "--upside-down", type=int, nargs="*", metavar="INDEX", default=None,
        help="camera indices mounted upside down (overrides UPSIDE_DOWN, "
             f"currently: {flagged_indices(UPSIDE_DOWN)}; "
             "pass with no indices to clear)",
    )
    parser.add_argument(
        "--swap-eyes", type=int, nargs="*", metavar="INDEX", default=None,
        help="camera indices whose left/right eyes are swapped (overrides "
             f"SWAP_EYES, currently: {flagged_indices(SWAP_EYES)}; "
             "pass with no indices to clear)",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    CHECKERBOARD_DIMENSION = args.square_size
    OBJ_POINTS = make_object_points()
    print(f"Checkerboard square size: {CHECKERBOARD_DIMENSION} m")
    if args.upside_down is not None:
        UPSIDE_DOWN = [i in args.upside_down for i in range(args.cameras)]
    if args.swap_eyes is not None:
        SWAP_EYES = [i in args.swap_eyes for i in range(args.cameras)]
    main(args.cameras)