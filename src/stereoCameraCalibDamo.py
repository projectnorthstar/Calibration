import numpy as np
import cv2
import time
import datetime
import json
from pathlib import Path

# ============================================================
# CONFIGURATION
# ============================================================

NUM_IMAGES_REQUIRED = 20
MIN_IMAGES_REQUIRED = 12
CHECKERBOARD_DIMENSION = 0.029  # metres (square size)
CHECKERBOARD_WIDTH = 9          # inner corners
CHECKERBOARD_HEIGHT = 6         # inner corners

EXPOSURE = 0

# Physical camera mounting orientation.
# Camera 0 = upper camera, mounted upside down.
# Camera 1 = lower camera, mounted normally.
# NOTE: the rotation is applied to the WHOLE side-by-side frame before it is
# split. For a 180 degree mounting this is correct: it both rotates each
# image and swaps which half is the physical left/right imager.
CAMERA_ROTATIONS = [180, 0]

CAPTURE_COOLDOWN = 0.75         # seconds between snapshots per camera
MIN_BOARD_AREA_RATIO = 0.025
MIN_BOARD_COVERAGE = 0.10
MIN_POSE_CHANGE_PX = 15.0       # a new snapshot must differ from all earlier ones
MAX_VIEW_RMS = 2.0              # pixels - per-view rejection ceiling
MAX_STEREO_RMS = 2.0            # pixels - reject bad stereo calibrations
MAX_OUTLIER_ITERATIONS = 3

# "standard" = k1,k2 only (stable, recommended unless the lens is very wide)
# "rational" = 8 coefficients (can wildly overfit with few views -> stretching)
DISTORTION_MODEL = "standard"

RECTIFY_ALPHA = 0.0

UI_SCALE = 0.5              # UI is half size
WINDOW_NAME = "Stereo Calibration"

CALIBRATION_FILE = "dualCameraCalibration.npz"
JSON_FILE = "cameraCalibration.json"
SNAPSHOT_DIR = Path("calibration_snapshots")

# ============================================================
# HELPERS
# ============================================================

criteria = (
    cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER,
    40,
    0.001,
)

subpix_window = (11, 11)
subpix_zero_zone = (-1, -1)
current_frames = [None, None]
current_detections = [None, None]


def make_object_points():
    obj = np.zeros(
        (CHECKERBOARD_WIDTH * CHECKERBOARD_HEIGHT, 3),
        np.float32,
    )
    obj[:, :2] = np.mgrid[
        0:CHECKERBOARD_WIDTH,
        0:CHECKERBOARD_HEIGHT
    ].T.reshape(-1, 2)
    obj *= CHECKERBOARD_DIMENSION
    return obj


OBJ_POINTS = make_object_points()


def write_calibration_json(calibrations):
    device_calibrations = {
        "deviceCalibrations": []
    }

    for i, cal in enumerate(calibrations):
        device_calibrations["deviceCalibrations"].append({
            "source": i,
            "date": datetime.datetime.now().strftime("%I:%M%p on %B %d, %Y"),
            "baseline": float(cal["leftToRightTrans"][0]) * -1.0,
            "cameras": [
                {
                    "distCoeffs": cal["leftDistCoeffs"].flatten().tolist(),
                    "cameraMatrix": cal["leftCameraMatrix"].flatten().tolist(),
                    "rectificationMatrix": cal["R1"].flatten().tolist(),
                    "newCameraMatrix": cal["P1"].flatten().tolist(),
                },
                {
                    "distCoeffs": cal["rightDistCoeffs"].flatten().tolist(),
                    "cameraMatrix": cal["rightCameraMatrix"].flatten().tolist(),
                    "rectificationMatrix": cal["R2"].flatten().tolist(),
                    "newCameraMatrix": cal["P2"].flatten().tolist(),
                },
            ],
        })

    with open(JSON_FILE, "w") as f:
        json.dump(device_calibrations, f, indent=4)


def orient_camera_frame(frame, camera_index):
    """Rotate a complete camera frame according to its physical mounting."""
    rotation = CAMERA_ROTATIONS[camera_index] % 360
    if rotation == 180:
        half = frame.shape[1] // 2
        left_eye = cv2.rotate(frame[:, half:half * 2], cv2.ROTATE_180)
        right_eye = cv2.rotate(frame[:, :half], cv2.ROTATE_180)
        return np.hstack((right_eye, left_eye))
    if rotation == 0:
        half = frame.shape[1] // 2
        left_eye = frame[:, :half]
        right_eye = frame[:, half:half * 2]
        return np.hstack((right_eye, left_eye))
    raise ValueError("Camera rotation must be 0 or 180")


def detect_board(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    flags = (
        cv2.CALIB_CB_ADAPTIVE_THRESH
        | cv2.CALIB_CB_NORMALIZE_IMAGE
        | cv2.CALIB_CB_FAST_CHECK
    )

    found, corners = cv2.findChessboardCorners(
        gray,
        (CHECKERBOARD_WIDTH, CHECKERBOARD_HEIGHT),
        flags,
    )

    if found:
        corners = cv2.cornerSubPix(
            gray,
            corners,
            subpix_window,
            subpix_zero_zone,
            criteria,
        )
    else:
        # More expensive fallback for difficult images. The SB detector is
        # already sub-pixel accurate, so no cornerSubPix here.
        found, corners = cv2.findChessboardCornersSB(
            gray,
            (CHECKERBOARD_WIDTH, CHECKERBOARD_HEIGHT),
            flags=cv2.CALIB_CB_NORMALIZE_IMAGE,
        )

    if not found or corners is None:
        return False, None, 0.0, 0.0

    corners = np.ascontiguousarray(corners, dtype=np.float32)

    x, y, w, h = cv2.boundingRect(corners)
    area_ratio = (w * h) / float(image.shape[0] * image.shape[1])

    # How much of the image width/height the board occupies.
    coverage = max(
        w / image.shape[1],
        h / image.shape[0],
    )

    return True, corners, area_ratio, coverage


def align_pair(left_corners, right_corners):
    """
    The board's corner ordering can flip by 180 degrees between the left and
    right views. If it does, left/right correspondences are wrong and stereo
    calibration produces garbage (extremely stretched rectification).
    Both views see the board from nearly the same direction, so the vector
    from first to last corner must point the same way in both.
    """
    vl = left_corners[-1, 0] - left_corners[0, 0]
    vr = right_corners[-1, 0] - right_corners[0, 0]

    if float(np.dot(vl, vr)) < 0.0:
        right_corners = np.ascontiguousarray(right_corners[::-1])

    return left_corners, right_corners


def board_quality(left, right):
    """Return (ok, score, reason) for a stereo board pair."""
    for name, data in (("left", left), ("right", right)):
        found, corners, area, coverage = data
        if not found:
            return False, 0.0, f"{name}: board not found"

        if area < MIN_BOARD_AREA_RATIO:
            return False, 0.0, f"{name}: board too small"

        if coverage < MIN_BOARD_COVERAGE:
            return False, 0.0, f"{name}: board coverage too small"

        pts = corners.reshape(-1, 2)
        if not np.all(np.isfinite(pts)):
            return False, 0.0, f"{name}: invalid corner coordinates"

    score = min(left[2], right[2]) * 100.0
    return True, score, "OK"


def is_new_pose(corners, existing):
    """Reject snapshots that are nearly identical to one already taken."""
    pts = corners.reshape(-1, 2)
    for other in existing:
        d = np.mean(np.linalg.norm(pts - other.reshape(-1, 2), axis=1))
        if d < MIN_POSE_CHANGE_PX:
            return False
    return True


def reprojection_errors(objpoints, imgpoints, camera_matrix, dist, rvecs, tvecs):
    errors = []

    for obj, img, rvec, tvec in zip(
        objpoints, imgpoints, rvecs, tvecs
    ):
        projected, _ = cv2.projectPoints(
            obj,
            rvec,
            tvec,
            camera_matrix,
            dist,
        )
        projected = projected.reshape(-1, 2)
        actual = img.reshape(-1, 2)

        errors.append(
            float(np.sqrt(np.mean(np.sum((projected - actual) ** 2, axis=1))))
        )

    return np.asarray(errors)


def mono_flags():
    # Square pixels: keep fx/fy locked to the initial guess ratio (1.0).
    # Free fx/fy is the most common cause of a "stretched" result.
    flags = (
        cv2.CALIB_USE_INTRINSIC_GUESS
        | cv2.CALIB_FIX_ASPECT_RATIO
        | cv2.CALIB_ZERO_TANGENT_DIST
    )
    if DISTORTION_MODEL == "rational":
        flags |= cv2.CALIB_RATIONAL_MODEL
    else:
        flags |= cv2.CALIB_FIX_K3
    return flags


def calibrate_mono(objpoints, imgpoints, image_size):
    if len(objpoints) < MIN_IMAGES_REQUIRED:
        raise RuntimeError(
            f"Need at least {MIN_IMAGES_REQUIRED} valid snapshots; "
            f"only {len(objpoints)} available."
        )

    w, h = image_size
    initial_matrix = np.array(
        [[w, 0, w / 2.0],
         [0, w, h / 2.0],
         [0, 0, 1.0]],
        dtype=np.float64,
    )

    rms, camera_matrix, dist, rvecs, tvecs = cv2.calibrateCamera(
        objpoints,
        imgpoints,
        image_size,
        initial_matrix,
        None,
        flags=mono_flags(),
    )

    errors = reprojection_errors(
        objpoints,
        imgpoints,
        camera_matrix,
        dist,
        rvecs,
        tvecs,
    )

    return {
        "rms": float(rms),
        "cameraMatrix": camera_matrix,
        "distCoeffs": dist,
        "rvecs": rvecs,
        "tvecs": tvecs,
        "errors": errors,
    }


def robust_mono_calibration(objpoints, imgpoints, image_size):
    """
    Iteratively calibrate and discard views with unusually high
    reprojection error. This protects the calibration from a bad snapshot.
    """
    indices = list(range(len(objpoints)))

    for _ in range(MAX_OUTLIER_ITERATIONS + len(objpoints)):
        current_obj = [objpoints[i] for i in indices]
        current_img = [imgpoints[i] for i in indices]

        result = calibrate_mono(current_obj, current_img, image_size)
        errors = result["errors"]

        if len(errors) <= MIN_IMAGES_REQUIRED:
            break

        median = float(np.median(errors))
        mad = float(np.median(np.abs(errors - median)))

        threshold = min(
            MAX_VIEW_RMS,
            max(0.35, median + 3.0 * max(mad, 0.05)),
        )

        bad_local = np.where(errors > threshold)[0]

        if len(bad_local) == 0:
            break

        # Remove only the worst view each iteration.
        worst_local = int(bad_local[np.argmax(errors[bad_local])])

        if len(indices) - 1 < MIN_IMAGES_REQUIRED:
            break

        print(
            f"Rejecting mono view {indices[worst_local]}: "
            f"{errors[worst_local]:.3f}px RMS"
        )
        indices.pop(worst_local)

    result = calibrate_mono(
        [objpoints[i] for i in indices],
        [imgpoints[i] for i in indices],
        image_size,
    )

    result["indices"] = indices
    return result


def calibrate_stereo(left_points, right_points, image_size,
                     left_result, right_result):
    flags = cv2.CALIB_FIX_INTRINSIC

    rms, lk, ld, rk, rd, R, T, E, F = cv2.stereoCalibrate(
        [OBJ_POINTS.copy() for _ in left_points],
        left_points,
        right_points,
        left_result["cameraMatrix"],
        left_result["distCoeffs"],
        right_result["cameraMatrix"],
        right_result["distCoeffs"],
        image_size,
        criteria=(
            cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER,
            100,
            1e-6,
        ),
        flags=flags,
    )

    return {
        "rms": float(rms),
        "leftCameraMatrix": lk,
        "leftDistCoeffs": ld,
        "rightCameraMatrix": rk,
        "rightDistCoeffs": rd,
        "leftToRightRot": R,
        "leftToRightTrans": T,
        "essentialMat": E,
        "fundamentalMat": F,
    }


def create_calibration(left_points, right_points, image_size):
    """
    Calibrate each camera robustly, then retain only views accepted by
    BOTH mono calibrations before stereo calibration.
    """
    objpoints = [OBJ_POINTS.copy() for _ in left_points]

    left = robust_mono_calibration(objpoints, left_points, image_size)
    right = robust_mono_calibration(objpoints, right_points, image_size)

    common = sorted(
        set(left["indices"]).intersection(right["indices"])
    )

    if len(common) < MIN_IMAGES_REQUIRED:
        raise RuntimeError(
            f"Only {len(common)} common good views remain; "
            f"need at least {MIN_IMAGES_REQUIRED}."
        )

    left_points_final = [left_points[i] for i in common]
    right_points_final = [right_points[i] for i in common]

    # Recalculate intrinsics from exactly the common set.
    left = calibrate_mono(
        [OBJ_POINTS.copy() for _ in common],
        left_points_final,
        image_size,
    )
    right = calibrate_mono(
        [OBJ_POINTS.copy() for _ in common],
        right_points_final,
        image_size,
    )

    stereo = calibrate_stereo(
        left_points_final,
        right_points_final,
        image_size,
        left,
        right,
    )

    if not np.isfinite(stereo["rms"]) or stereo["rms"] > MAX_STEREO_RMS:
        raise RuntimeError(
            f"Stereo RMS is {stereo['rms']:.3f}px, above "
            f"the configured limit of {MAX_STEREO_RMS:.3f}px."
        )

    R1, R2, P1, P2, Q, roi1, roi2 = cv2.stereoRectify(
        stereo["leftCameraMatrix"],
        stereo["leftDistCoeffs"],
        stereo["rightCameraMatrix"],
        stereo["rightDistCoeffs"],
        image_size,
        stereo["leftToRightRot"],
        stereo["leftToRightTrans"],
        flags=cv2.CALIB_ZERO_DISPARITY,
        alpha=RECTIFY_ALPHA,
    )

    # Sanity check: a degenerate calibration shows up as a wildly different
    # focal length after rectification.
    fx_ratio = float(P1[0, 0] / stereo["leftCameraMatrix"][0, 0])
    if not np.isfinite(fx_ratio) or not (0.3 < fx_ratio < 3.0):
        raise RuntimeError(
            f"Degenerate rectification (focal ratio {fx_ratio:.2f}); "
            "recapture with more varied board poses."
        )

    if float(stereo["leftToRightTrans"][0]) == 0.0:
        raise RuntimeError("Zero baseline - left/right likely wrong.")

    stereo.update({
        "R1": R1,
        "R2": R2,
        "P1": P1,
        "P2": P2,
        "Q": Q,
        "roi1": roi1,
        "roi2": roi2,
        "usedViews": common,
        "leftRMS": left["rms"],
        "rightRMS": right["rms"],
    })

    return stereo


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
    np.savez(
        CALIBRATION_FILE,
        calibrations=np.asarray(calibrations, dtype=object),
    )
    write_calibration_json(calibrations)
    print(f"Saved {CALIBRATION_FILE} and {JSON_FILE}")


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
    if corners is not None:
        cv2.drawChessboardCorners(
            frame,
            (CHECKERBOARD_WIDTH, CHECKERBOARD_HEIGHT),
            corners,
            True,
        )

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
# LOAD EXISTING CALIBRATION
# ============================================================

calibrations = [None, None]
undistort_maps = [None, None]

try:
    loaded = np.load(CALIBRATION_FILE, allow_pickle=True)
    calibrations = list(loaded["calibrations"])

    if all(c is not None for c in calibrations):
        write_calibration_json(calibrations)
        print("Loaded existing calibration.")
except Exception as e:
    print(f"No usable calibration file found: {e}")

# ============================================================
# OPEN CAMERAS
# ============================================================

caps = []

for camera_index in range(2):
    cap = cv2.VideoCapture(camera_index)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 400)
    cap.set(cv2.CAP_PROP_FPS, 60)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open camera {camera_index}")

    cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0)
    cap.set(cv2.CAP_PROP_EXPOSURE, EXPOSURE)

    caps.append(cap)

# Actual per-eye frame size, taken from the frames OpenCV returns.
image_sizes = [None, None]

# ============================================================
# STATE
# ============================================================

all_left = [[], []]
all_right = [[], []]
last_capture = [0.0, 0.0]
message = ["Ready - press SPACE", "Ready - press SPACE"]

# ============================================================
# MAIN LOOP
# ============================================================

try:
    while True:
        displays = []

        for i in range(2):
            ret, frame = caps[i].read()

            if not ret or frame is None:
                current_detections[i] = None
                continue

            frame = orient_camera_frame(frame, i)

            half = frame.shape[1] // 2

            leftFrame = frame[:, :half].copy()
            rightFrame = frame[:, half:half * 2].copy()

            left = leftFrame.copy()
            right = rightFrame.copy()

            l = detect_board(leftFrame)
            r = detect_board(rightFrame)

            current_frames[i] = (leftFrame, rightFrame)
            current_detections[i] = {"left": l, "right": r}

            new_size = (leftFrame.shape[1], leftFrame.shape[0])
            if image_sizes[i] != new_size:
                image_sizes[i] = new_size
                undistort_maps[i] = None  # rebuild maps for new size

            if l[0]:
                draw_board(left, l[1])
            if r[0]:
                draw_board(right, r[1])

            combined = np.hstack((left, right))

            if calibrations[i] is not None:
                if undistort_maps[i] is None:
                    undistort_maps[i] = make_maps(
                        calibrations[i],
                        image_sizes[i],
                    )

                # Remap the clean frames (no overlay drawn on them).
                left_rect = cv2.remap(
                    leftFrame,
                    undistort_maps[i][0][0],
                    undistort_maps[i][0][1],
                    cv2.INTER_LINEAR,
                )
                right_rect = cv2.remap(
                    rightFrame,
                    undistort_maps[i][1][0],
                    undistort_maps[i][1][1],
                    cv2.INTER_LINEAR,
                )

                combined = np.hstack((left_rect, right_rect))

                # Horizontal epipolar guides.
                for y in range(0, combined.shape[0], 40):
                    cv2.line(
                        combined,
                        (0, y),
                        (combined.shape[1], y),
                        (80, 80, 80),
                        1,
                    )

                lines = [
                    f"W: {frame.shape[1]}, H: {frame.shape[0]}",
                    f"CAMERA {i}  ROT={CAMERA_ROTATIONS[i]}deg",
                    "CALIBRATED",
                    f"Stereo RMS: {calibrations[i]['rms']:.3f}px",
                    f"Baseline: {abs(float(calibrations[i]['leftToRightTrans'][0])) * 1000:.1f} mm",
                    "R = reset and recapture",
                    "ESC = quit",
                ]
            else:
                lines = [
                    f"W: {frame.shape[1]}, H: {frame.shape[0]}",
                    f"CAMERA {i}  ROT={CAMERA_ROTATIONS[i]}deg",
                    f"Snapshots: {len(all_left[i])}/{NUM_IMAGES_REQUIRED}",
                    f"Left: {'OK' if l[0] else 'NO BOARD'}",
                    f"Right: {'OK' if r[0] else 'NO BOARD'}",
                    message[i],
                    "SPACE = capture   R = reset",
                    "C = calibrate   ESC = quit",
                ]

            draw_panel(combined, lines)
            displays.append(combined)

        if len(displays) == 2:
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
            all_left = [[], []]
            all_right = [[], []]
            calibrations = [None, None]
            undistort_maps = [None, None]
            message = ["Reset", "Reset"]
            print("All snapshots and calibrations reset.")

        elif key == ord(" "):
            now = time.time()

            for i in range(2):
                detection = current_detections[i]

                if calibrations[i] is not None:
                    continue

                if detection is None:
                    message[i] = "No frame"
                    continue

                if now - last_capture[i] < CAPTURE_COOLDOWN:
                    message[i] = "Wait..."
                    continue

                ok, score, reason = board_quality(
                    detection["left"], detection["right"]
                )

                if not ok:
                    message[i] = f"Rejected: {reason}"
                    print(f"Camera {i}: snapshot rejected - {reason}")
                    continue

                left_corners, right_corners = align_pair(
                    detection["left"][1], detection["right"][1]
                )

                if not is_new_pose(left_corners, all_left[i]):
                    message[i] = "Rejected: move the board more"
                    print(f"Camera {i}: snapshot rejected - too similar")
                    continue

                all_left[i].append(left_corners.copy())
                all_right[i].append(right_corners.copy())
                last_capture[i] = now
                message[i] = f"Captured ({len(all_left[i])})"
                print(f"Camera {i}: snapshot accepted")

        elif key == ord("c"):
            for i in range(2):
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

                    message[i] = (
                        f"CALIBRATED RMS={cal['rms']:.3f}px "
                        f"views={len(cal['usedViews'])}"
                    )

                    print(
                        f"Camera {i} calibrated: "
                        f"stereo RMS={cal['rms']:.4f}px, "
                        f"left={cal['leftRMS']:.3f}px, "
                        f"right={cal['rightRMS']:.3f}px, "
                        f"views={len(cal['usedViews'])}"
                    )

                    # Save only when both stereo devices are calibrated.
                    if all(c is not None for c in calibrations):
                        save_calibrations(calibrations)
                        print("Both stereo devices calibrated and saved.")

                except Exception as e:
                    message[i] = f"CALIBRATION FAILED: {str(e)[:55]}"
                    print(f"Camera {i} calibration failed: {e}")

finally:
    for cap in caps:
        cap.release()

    cv2.destroyAllWindows()