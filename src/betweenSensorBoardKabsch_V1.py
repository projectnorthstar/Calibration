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
# Constants
# ============================================================

EPSILON = 1e-9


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

    translations = np.array(
        [T[:3, 3] for T in transforms],
        dtype=np.float64,
    )

    rotations = [T[:3, :3] for T in transforms]

    translation = np.mean(
        translations,
        axis=0,
    )

    rotation = rotation_average(rotations)

    return make_transform(
        rotation,
        translation,
    )


def transform_to_json(T):
    """
    Convert transform to:

        [translation, quaternion]
    """

    R = T[:3, :3]
    t = T[:3, 3]

    q = rotToQuat(R)

    return [
        t.tolist(),
        q.tolist(),
    ]


def quatToRot(q):
    """
    Convert quaternion [x, y, z, w] to
    a 3x3 rotation matrix.
    """

    x, y, z, w = q

    return np.array(
        [
            [
                1 - 2 * (y * y + z * z),
                2 * (x * y - z * w),
                2 * (x * z + y * w),
            ],
            [
                2 * (x * y + z * w),
                1 - 2 * (x * x + z * z),
                2 * (y * z - x * w),
            ],
            [
                2 * (x * z - y * w),
                2 * (y * z + x * w),
                1 - 2 * (x * x + y * y),
            ],
        ],
        dtype=np.float64,
    )


def quat_mul(q1, q2):
    """
    Quaternion multiplication.

    Format:

        [x, y, z, w]

    Result:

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


# ============================================================
# Unity-compatible Kabsch solver
# ============================================================


def quaternion_multiply(q1, q2):
    """
    Quaternion multiplication.

    Format:

        [x, y, z, w]
    """

    return quat_mul(q1, q2)


def quaternion_normalize(q):
    norm = np.linalg.norm(q)

    if norm < EPSILON:

        return np.array(
            [0.0, 0.0, 0.0, 1.0],
            dtype=np.float64,
        )

    return q / norm


def quaternion_rotate_vector(q, v):
    """
    Rotate vector v by quaternion q.

    q = [x, y, z, w]
    """

    q_xyz = q[:3]

    w = q[3]

    t = 2.0 * np.cross(
        q_xyz,
        v,
    )

    return (
        v
        + w * t
        + np.cross(
            q_xyz,
            t,
        )
    )


def quaternion_angle_axis(angle, axis):
    """
    Create quaternion from angle-axis.

    angle is in radians.
    """

    axis_norm = np.linalg.norm(axis)

    if axis_norm < EPSILON:

        return np.array(
            [0.0, 0.0, 0.0, 1.0],
            dtype=np.float64,
        )

    axis = axis / axis_norm

    half_angle = angle * 0.5

    s = np.sin(half_angle)
    c = np.cos(half_angle)

    return np.array(
        [
            axis[0] * s,
            axis[1] * s,
            axis[2] * s,
            c,
        ],
        dtype=np.float64,
    )


def matrix_from_quaternion(q):
    """
    Equivalent to Unity:

        q * Vector3.right
        q * Vector3.up
        q * Vector3.forward

    Returns the three rotated basis vectors.
    """

    return np.array(
        [
            quaternion_rotate_vector(
                q,
                np.array([1.0, 0.0, 0.0]),
            ),
            quaternion_rotate_vector(
                q,
                np.array([0.0, 1.0, 0.0]),
            ),
            quaternion_rotate_vector(
                q,
                np.array([0.0, 0.0, 1.0]),
            ),
        ],
        dtype=np.float64,
    )


def extract_rotation(
    A,
    q=None,
    iterations=9,
):
    """
    Port of:

        KabschSolver.extractRotation()

    from Unity.

    A:
        3x3 covariance matrix.
    """

    if q is None:

        q = np.array(
            [0.0, 0.0, 0.0, 1.0],
            dtype=np.float64,
        )

    else:

        q = np.asarray(
            q,
            dtype=np.float64,
        )

    for _ in range(iterations):

        quat_basis = matrix_from_quaternion(q)

        omega = (
            np.cross(
                quat_basis[0],
                A[0],
            )
            + np.cross(
                quat_basis[1],
                A[1],
            )
            + np.cross(
                quat_basis[2],
                A[2],
            )
        )

        denominator = abs(
            np.dot(
                quat_basis[0],
                A[0],
            )
            + np.dot(
                quat_basis[1],
                A[1],
            )
            + np.dot(
                quat_basis[2],
                A[2],
            )
            + EPSILON
        )

        omega *= 1.0 / denominator

        w = np.linalg.norm(omega)

        if w < EPSILON:
            break

        delta_q = quaternion_angle_axis(
            w,
            omega / w,
        )

        q = quaternion_multiply(
            delta_q,
            q,
        )

        # Unity:
        #
        # q = Quaternion.Lerp(q, q, 0f)
        #
        # Normalises the quaternion.

        q = quaternion_normalize(q)

    return q


def transpose_mult(
    vec1,
    vec2,
):
    """
    Equivalent to Unity:

        TransposeMult(vec1, vec2)

    i.e.

        vec1^T * vec2
    """

    vec1 = np.asarray(
        vec1,
        dtype=np.float64,
    )

    vec2 = np.asarray(
        vec2,
        dtype=np.float64,
    )

    return vec1.T @ vec2


def kabsch_solver(
    in_points,
    ref_points,
    optimal_rotation_iterations=200,
    solve_scale=False,
):
    """
    Unity-compatible Kabsch solver.

    Computes:

        in_points -> ref_points

    Therefore:

        p_ref = R * p_in + t

    Returns a dictionary containing the solution.
    """

    in_points = np.asarray(
        in_points,
        dtype=np.float64,
    )

    ref_points = np.asarray(
        ref_points,
        dtype=np.float64,
    )

    if in_points.shape != ref_points.shape:

        raise ValueError("in_points and ref_points must have identical shapes")

    if in_points.ndim != 2 or in_points.shape[1] != 3:

        raise ValueError("Points must have shape Nx3")

    count = len(in_points)

    if count == 0:

        raise ValueError("Cannot solve Kabsch with zero points")

    # --------------------------------------------------------
    # Centroids
    # --------------------------------------------------------

    in_centroid = np.mean(
        in_points,
        axis=0,
    )

    ref_centroid = np.mean(
        ref_points,
        axis=0,
    )

    # --------------------------------------------------------
    # Center points
    # --------------------------------------------------------

    in_pts = in_points - in_centroid

    ref_pts = ref_points - ref_centroid

    # --------------------------------------------------------
    # Scale
    # --------------------------------------------------------

    if solve_scale and count > 1:

        in_scale = np.sum(
            np.linalg.norm(
                in_points - in_centroid,
                axis=1,
            )
        )

        ref_scale = np.sum(
            np.linalg.norm(
                ref_points - ref_centroid,
                axis=1,
            )
        )

        if abs(in_scale) > EPSILON:

            scale_ratio = ref_scale / in_scale

        else:

            scale_ratio = 1.0

    else:

        scale_ratio = 1.0

    # --------------------------------------------------------
    # Rotation
    # --------------------------------------------------------

    if count != 1:

        covariance = transpose_mult(
            in_pts,
            ref_pts,
        )

        quaternion = extract_rotation(
            covariance,
            iterations=optimal_rotation_iterations,
        )

    else:

        quaternion = np.array(
            [0.0, 0.0, 0.0, 1.0],
            dtype=np.float64,
        )

    quaternion = quaternion_normalize(quaternion)

    # --------------------------------------------------------
    # Quaternion -> rotation matrix
    # --------------------------------------------------------

    x, y, z, w = quaternion

    rotation = np.array(
        [
            [
                1 - 2 * (y * y + z * z),
                2 * (x * y - z * w),
                2 * (x * z + y * w),
            ],
            [
                2 * (x * y + z * w),
                1 - 2 * (x * x + z * z),
                2 * (y * z - x * w),
            ],
            [
                2 * (x * z - y * w),
                2 * (y * z + x * w),
                1 - 2 * (x * x + y * y),
            ],
        ],
        dtype=np.float64,
    )

    # --------------------------------------------------------
    # Homogeneous transform
    # --------------------------------------------------------

    transform = np.eye(
        4,
        dtype=np.float64,
    )

    transform[:3, :3] = rotation * scale_ratio

    transform[:3, 3] = ref_centroid - scale_ratio * rotation @ in_centroid

    # --------------------------------------------------------
    # Residuals
    # --------------------------------------------------------

    transformed = (rotation @ in_points.T).T * scale_ratio + transform[:3, 3]

    residuals = np.linalg.norm(
        transformed - ref_points,
        axis=1,
    )

    rms = float(np.sqrt(np.mean(residuals**2)))

    return {
        "transform": transform,
        "rotation": rotation,
        "quaternion": quaternion,
        "translation": transform[:3, 3],
        "scale_ratio": scale_ratio,
        "in_centroid": in_centroid,
        "ref_centroid": ref_centroid,
        "covariance": (
            transpose_mult(
                in_pts,
                ref_pts,
            )
            if count != 1
            else None
        ),
        "residuals": residuals,
        "rms": rms,
    }


def pixel_to_camera_ray(
    pixel,
    camera_matrix,
):
    """
    Convert rectilinear pixel coordinates into
    a normalised camera-space ray.

    Coordinate system:

        +X = right
        +Y = down
        +Z = forward
    """

    u, v = pixel

    fx = camera_matrix[0, 0]
    fy = camera_matrix[1, 1]

    cx = camera_matrix[0, 2]
    cy = camera_matrix[1, 2]

    ray = np.array(
        [
            (u - cx) / fx,
            (v - cy) / fy,
            1.0,
        ],
        dtype=np.float64,
    )

    ray /= np.linalg.norm(ray)

    return ray


def triangulate_stereo_point(
    left_pixel,
    right_pixel,
    left_camera_matrix,
    right_camera_matrix,
    baseline_meters,
):
    """
    Triangulate a point from the left/right cameras.

    Returned point is in the stereo-centre coordinate
    system.

    Coordinate system:

        +X = right
        +Y = down
        +Z = forward
    """

    ray_left = pixel_to_camera_ray(
        left_pixel,
        left_camera_matrix,
    )

    ray_right = pixel_to_camera_ray(
        right_pixel,
        right_camera_matrix,
    )

    half_baseline = baseline_meters / 2.0

    # --------------------------------------------------------
    # Stereo centre is the origin.
    #
    # Left camera is negative X.
    # Right camera is positive X.
    # --------------------------------------------------------

    origin_left = np.array(
        [
            -half_baseline,
            0.0,
            0.0,
        ],
        dtype=np.float64,
    )

    origin_right = np.array(
        [
            half_baseline,
            0.0,
            0.0,
        ],
        dtype=np.float64,
    )

    # --------------------------------------------------------
    # Closest points between the two rays.
    # --------------------------------------------------------

    d1 = ray_left
    d2 = ray_right

    r = origin_left - origin_right

    a = np.dot(
        d1,
        d1,
    )

    b = np.dot(
        d1,
        d2,
    )

    c = np.dot(
        d2,
        d2,
    )

    d = np.dot(
        d1,
        r,
    )

    e = np.dot(
        d2,
        r,
    )

    denominator = a * c - b * b

    if abs(denominator) < EPSILON:

        return (
            None,
            np.inf,
        )

    s = (b * e - c * d) / denominator

    t = (a * e - b * d) / denominator

    point_left = origin_left + d1 * s

    point_right = origin_right + d2 * t

    point = (point_left + point_right) * 0.5

    triangulation_error = np.linalg.norm(point_left - point_right)

    return (
        point,
        triangulation_error,
    )


# ============================================================
# ArUco board helpers
# ============================================================


def collect_board_points(
    corners,
    ids,
    board,
):
    """
    Convert detected ArUco markers into corresponding:

        object_points
        image_points

    using every visible board marker corner.
    """

    board_ids_array = board.getIds().flatten()

    board_obj = board.getObjPoints()

    board_object_lookup = {}

    for i, marker_id in enumerate(board_ids_array):

        board_object_lookup[int(marker_id)] = np.asarray(
            board_obj[i],
            dtype=np.float64,
        )

    object_points = []
    image_points = []

    used_ids = []

    for marker_corners, marker_id in zip(
        corners,
        ids.flatten(),
    ):

        marker_id = int(marker_id)

        if marker_id not in board_object_lookup:
            continue

        image_marker = np.asarray(
            marker_corners,
            dtype=np.float64,
        ).reshape(4, 2)

        object_marker = np.asarray(
            board_object_lookup[marker_id],
            dtype=np.float64,
        ).reshape(4, 3)

        object_points.extend(object_marker)

        image_points.extend(image_marker)

        used_ids.append(marker_id)

    if len(object_points) == 0:

        return (
            None,
            None,
            [],
        )

    return (
        np.asarray(
            object_points,
            dtype=np.float64,
        ),
        np.asarray(
            image_points,
            dtype=np.float64,
        ),
        used_ids,
    )


def detect_board_corners(
    frame,
    aruco_dict,
    aruco_params,
    board,
):
    """
    Detect all board markers.

    Returns:

        detected_corners
        detected_ids
        object_points
        image_points
    """

    corners, ids, rejected = cv2.aruco.detectMarkers(
        frame,
        aruco_dict,
        parameters=aruco_params,
    )

    if ids is None or len(ids) == 0:

        return (
            [],
            None,
            None,
            None,
        )

    board_ids = set(int(x) for x in board.getIds().flatten())

    filtered_corners = []
    filtered_ids = []

    for corner, marker_id in zip(
        corners,
        ids.flatten(),
    ):

        marker_id = int(marker_id)

        if marker_id in board_ids:

            filtered_corners.append(corner.copy())

            filtered_ids.append([marker_id])

    if len(filtered_corners) == 0:

        return (
            [],
            None,
            None,
            None,
        )

    filtered_ids = np.asarray(
        filtered_ids,
        dtype=np.int32,
    )

    object_points, image_points, _ = collect_board_points(
        filtered_corners,
        filtered_ids,
        board,
    )

    return (
        filtered_corners,
        filtered_ids,
        object_points,
        image_points,
    )


def build_corner_correspondences(
    left_corners,
    left_ids,
    left_object_points,
    left_image_points,
    right_corners,
    right_ids,
    right_object_points,
    right_image_points,
):
    """
    Match the same physical ArUco corners between
    left and right cameras.

    Matching is based on:

        marker ID
        corner index

    Returns:

        object_points
        left_image_points
        right_image_points
    """

    if left_ids is None or right_ids is None:

        return (
            None,
            None,
            None,
        )

    left_lookup = {}
    right_lookup = {}

    left_ids_flat = left_ids.flatten()

    right_ids_flat = right_ids.flatten()

    # --------------------------------------------------------
    # Left lookup
    # --------------------------------------------------------

    for marker_index, marker_id in enumerate(left_ids_flat):

        marker_corners = np.asarray(
            left_corners[marker_index],
            dtype=np.float64,
        ).reshape(4, 2)

        for corner_index in range(4):

            left_lookup[
                (
                    int(marker_id),
                    corner_index,
                )
            ] = marker_corners[corner_index]

    # --------------------------------------------------------
    # Right lookup
    # --------------------------------------------------------

    for marker_index, marker_id in enumerate(right_ids_flat):

        marker_corners = np.asarray(
            right_corners[marker_index],
            dtype=np.float64,
        ).reshape(4, 2)

        for corner_index in range(4):

            right_lookup[
                (
                    int(marker_id),
                    corner_index,
                )
            ] = marker_corners[corner_index]

    # --------------------------------------------------------
    # Board geometry.
    #
    # collect_board_points() preserves the marker/corner
    # ordering, so reconstruct the lookup here.
    # --------------------------------------------------------

    board_object_lookup = {}

    point_index = 0

    for marker_id in left_ids_flat:

        marker_id = int(marker_id)

        for corner_index in range(4):

            board_object_lookup[
                (
                    marker_id,
                    corner_index,
                )
            ] = left_object_points[point_index]

            point_index += 1

    # --------------------------------------------------------
    # Build correspondences.
    # --------------------------------------------------------

    object_points = []
    left_points = []
    right_points = []

    for key in left_lookup:

        if key not in right_lookup:
            continue

        if key not in board_object_lookup:
            continue

        object_points.append(board_object_lookup[key])

        left_points.append(left_lookup[key])

        right_points.append(right_lookup[key])

    if len(object_points) == 0:

        return (
            None,
            None,
            None,
        )

    return (
        np.asarray(
            object_points,
            dtype=np.float64,
        ),
        np.asarray(
            left_points,
            dtype=np.float64,
        ),
        np.asarray(
            right_points,
            dtype=np.float64,
        ),
    )


# Drop-in debug replacement for calculate_stereo_board_pose().
# Paste over the original (keeps the same signature and return value).
# Needs: numpy as np, collections.Counter, plus your existing
# triangulate_stereo_point() and kabsch_solver().

from collections import Counter

DEBUG_STATS = Counter()
DEBUG_EVERY = 30  # print each rejection reason once every N occurrences


def _dbg(reason, message):
    """Count a rejection reason and print it every DEBUG_EVERY hits."""
    DEBUG_STATS[reason] += 1
    n = DEBUG_STATS[reason]
    if n == 1 or n % DEBUG_EVERY == 0:
        print(f"\n[pose-debug] ({n}x) {reason}: {message}")


def _pairwise_scale_estimate(object_points, stereo_points):
    """
    Rotation-invariant scale check: compare distances between corner
    pairs in board space vs triangulated space. Returns the median
    ratio (triangulated / board). ~1.0 means scale is fine.
    """
    n = len(object_points)
    if n < 2:
        return None
    ratios = []
    for i in range(n):
        for j in range(i + 1, n):
            d_board = np.linalg.norm(object_points[i] - object_points[j])
            d_stereo = np.linalg.norm(stereo_points[i] - stereo_points[j])
            if d_board > 1e-6:
                ratios.append(d_stereo / d_board)
    return float(np.median(ratios)) if ratios else None


def calculate_stereo_board_pose(
    object_points,
    left_image_points,
    right_image_points,
    left_camera_matrix,
    right_camera_matrix,
    baseline_meters,
    camera,
    should_undistort,
    max_triangulation_error=0.005,
    max_kabsch_error=0.005,
):
    if object_points is None:
        _dbg("no_object_points", "object_points is None")
        return None

    if len(object_points) < 4:
        _dbg(
            "too_few_matched_corners",
            f"only {len(object_points)} matched corners (need >= 4)",
        )
        return None

    left_points = left_image_points.copy()
    right_points = right_image_points.copy()

    if should_undistort:
        left_points = np.asarray(
            [camera.leftPixelToRectilinear(p) for p in left_points],
            dtype=np.float64,
        )
        right_points = np.asarray(
            [camera.rightPixelToRectilinear(p) for p in right_points],
            dtype=np.float64,
        )

    left_camera_matrix = np.asarray(left_camera_matrix, dtype=np.float64)
    right_camera_matrix = np.asarray(right_camera_matrix, dtype=np.float64)

    stereo_points = []
    triangulation_errors = []
    valid_object_points = []

    # Per-corner rejection counters for this call.
    n_parallel = 0
    n_tri_err = 0
    n_behind = 0
    all_tri_errs = []
    all_z = []
    all_disp = []  # left_u - right_u (should be > 0 for a correct pair)

    for object_point, left_pixel, right_pixel in zip(
        object_points, left_points, right_points
    ):
        all_disp.append(float(left_pixel[0] - right_pixel[0]))

        point, tri_err = triangulate_stereo_point(
            left_pixel,
            right_pixel,
            left_camera_matrix,
            right_camera_matrix,
            baseline_meters,
        )

        if point is None:
            n_parallel += 1
            continue

        all_tri_errs.append(float(tri_err))
        all_z.append(float(point[2]))

        if tri_err > max_triangulation_error:
            n_tri_err += 1
            continue

        if point[2] <= 0:
            n_behind += 1
            continue

        stereo_points.append(point)
        triangulation_errors.append(tri_err)
        valid_object_points.append(object_point)

    total = len(object_points)
    med_disp = float(np.median(all_disp)) if all_disp else float("nan")

    if len(stereo_points) < 4:
        msg = (
            f"kept {len(stereo_points)}/{total} corners | "
            f"parallel/degenerate={n_parallel}, "
            f"tri_err>{max_triangulation_error*1000:.1f}mm={n_tri_err}, "
            f"behind_camera={n_behind} | "
            f"baseline={baseline_meters!r} | "
            f"median disparity(px)={med_disp:.2f} "
            f"(should be POSITIVE; negative => left/right swapped) | "
        )
        if all_tri_errs:
            msg += (
                f"tri_err mm: median={np.median(all_tri_errs)*1000:.2f} "
                f"max={np.max(all_tri_errs)*1000:.2f} | "
                f"z m: median={np.median(all_z):.3f} "
                f"min={np.min(all_z):.3f} max={np.max(all_z):.3f}"
            )
        _dbg("triangulation_rejected_too_many", msg)
        return None

    valid_object_points = np.asarray(valid_object_points, dtype=np.float64)
    stereo_points = np.asarray(stereo_points, dtype=np.float64)

    # Scale sanity check (independent of rotation/translation).
    scale_est = _pairwise_scale_estimate(valid_object_points, stereo_points)

    result = kabsch_solver(
        valid_object_points,
        stereo_points,
        optimal_rotation_iterations=200,
        solve_scale=False,
    )

    first_rms = result["rms"]

    residuals = result["residuals"]
    median_error = np.median(residuals)
    mad = np.median(np.abs(residuals - median_error))
    robust_sigma = 1.4826 * mad

    threshold = max(0.001, median_error + 3.0 * robust_sigma)
    threshold = min(threshold, max_kabsch_error)

    good = residuals <= threshold
    n_good = int(np.count_nonzero(good))

    second_solved = False
    if n_good >= 4:
        result = kabsch_solver(
            valid_object_points[good],
            stereo_points[good],
            optimal_rotation_iterations=200,
            solve_scale=False,
        )
        second_solved = True

    if result["rms"] > max_kabsch_error:
        # Diagnostic only: what would a scaled solve give?
        diag = kabsch_solver(
            valid_object_points,
            stereo_points,
            optimal_rotation_iterations=200,
            solve_scale=True,
        )
        _dbg(
            "kabsch_rms_too_high",
            f"final rms={result['rms']*1000:.2f} mm "
            f"(limit {max_kabsch_error*1000:.2f}) | "
            f"first-pass rms={first_rms*1000:.2f} mm | "
            f"outlier threshold={threshold*1000:.2f} mm, "
            f"good={n_good}/{len(residuals)}, "
            f"second solve={'yes' if second_solved else 'no'} | "
            f"pairwise scale (tri/board)={scale_est:.4f} | "
            f"solve_scale ratio={diag['scale_ratio']:.4f}, "
            f"scaled rms={diag['rms']*1000:.2f} mm | "
            f"baseline={baseline_meters!r}, "
            f"median z={np.median(stereo_points[:, 2]):.3f} m, "
            f"mean tri_err={np.mean(triangulation_errors)*1000:.2f} mm",
        )
        return None

    DEBUG_STATS["accepted"] += 1
    if DEBUG_STATS["accepted"] == 1 or DEBUG_STATS["accepted"] % DEBUG_EVERY == 0:
        print(
            f"\n[pose-debug] ACCEPTED ({DEBUG_STATS['accepted']}x): "
            f"rms={result['rms']*1000:.2f} mm, "
            f"good={n_good}/{len(residuals)}, "
            f"pairwise scale={scale_est:.4f}, "
            f"median z={np.median(stereo_points[:, 2]):.3f} m"
        )

    return {
        "transform": result["transform"],
        "rms": result["rms"],
        "residuals": result["residuals"],
        "good_corners": n_good,
        "total_corners": int(len(valid_object_points)),
        "triangulation_error": (
            float(np.mean(triangulation_errors)) if triangulation_errors else 0.0
        ),
        "object_points": valid_object_points,
        "stereo_points": stereo_points,
    }


# ============================================================
# OpenCV -> Unity
# ============================================================


def opencv_to_unity(T):
    """
    Convert an OpenCV rigid transform to Unity coordinates.

    Supplied T is:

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

    C = np.diag(
        [
            1.0,
            -1.0,
            1.0,
        ]
    )

    R_cv = ti[:3, :3]

    t_cv = ti[:3, 3]

    R_unity = C @ R_cv @ C

    t_unity = C @ t_cv

    q_unity = rotToQuat(R_unity)

    return [
        t_unity.tolist(),
        q_unity.tolist(),
    ]
# ============================================================
# OpenCV -> OpenXR
# ============================================================

def opencv_to_openxr(T):
    """
    Convert an OpenCV rigid transform to OpenXR coordinates.

    Supplied T is:

        Other Sensor -> Eye

    OpenCV:

        +X = right
        +Y = down
        +Z = forward

    OpenXR:

        +X = right
        +Y = up
        -Z = forward
    """

    ti = invert_transform(T)

    C = np.diag(
        [
            1.0,
            -1.0,
            -1.0,
        ]
    )

    R_cv = ti[:3, :3]
    t_cv = ti[:3, 3]

    R_openxr = C @ R_cv @ C

    t_openxr = C @ t_cv

    q_openxr = rotToQuat(R_openxr)

    return [
        t_openxr.tolist(),
        q_openxr.tolist(),
    ]
# ============================================================
# Main
# ============================================================


if __name__ == "__main__":

    # --------------------------------------------------------
    # Configuration
    # --------------------------------------------------------

    arucoMarkerLength = 0.0295

    boardCols = 5
    boardRows = 7

    boardMarkerSeparation = 0.005

    samplesRequired = 200

    # Maximum RMS Kabsch error.
    #
    # 0.005 m = 5 mm.

    maxKabschError = 0.005

    # Maximum distance between the two stereo rays.

    maxTriangulationError = 0.005

    maxRotationDeviation = 15.0

    supportedCameras = {
        "T26x": {
            "cls": T265Camera,
            "kwargs": {
                "undistort": True,
                "exposure": 25000,
            },
        },
        "Xvisio": {
            "cls": XvisioCamera,
            "kwargs": {
                "undistort": True,
                "exposure": 15000,
            },
        },
        "Leap": {
            "cls": LeapCamera,
            "kwargs": {
                "undistort": False,
            },
            "undistortCorners": True,
        },
        "Cv2Camera": {
            "cls": Cv2Camera,
            "kwargs": {
                "index": 0,
                "exposure": 0,
            },
            "exposure": {
                "minimum": -8,
                "maximum": 0,
                "singleStep": 1,
                "value": 0,
            },
        },
        "Cv2CameraTop": {
            "cls": Cv2Camera,
            "kwargs": {
                "index": 0,
                "exposure": 0,
                "undistort": True,
                "upsideDown": True
            },
            "exposure": {
                "minimum": -8,
                "maximum": 0,
                "singleStep": 1,
                "value": 0,
            },
        },
        "Cv2CameraBot": {
            "cls": Cv2Camera,
            "kwargs": {
                "index": 1,
                "exposure": 0,
                "undistort": True,
                "upsideDown": False,
            },
            "exposure": {
                "minimum": -8,
                "maximum": 0,
                "singleStep": 1,
                "value": 0,
            },
        },
        "Cv2CameraBottom": {
            "cls": Cv2Camera,
            "kwargs": {
                "index": 1,
                "exposure": 0,
                "undistort": True,
                "upsideDown": False
            },
            "exposure": {
                "minimum": -8,
                "maximum": 0,
                "singleStep": 1,
                "value": 0,
            },
        },
    }

    supportedTrackers = {
        "Alt": {
            "cls": Alt,
            "kwargs": {
                "environmentData": (
                    "AntilatencyAltEnvironmentHorizontalGrid~"
                    "AgAFBAAAAD-amZk-AAAAAM3MjD4AAAAAAAAAAADNzAw_"
                    "AAIBAQEDAQE"
                ),
                "placementData": ("AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"),
            },
        }
    }

    # --------------------------------------------------------
    # Arguments
    # --------------------------------------------------------

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "-r",
        "--record",
        help="Record detected positions to CSV",
        action="store_true",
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
        "--save_reference",
        help=("Stage 1: save the top/bottom sensor and midpoint reference " "to this JSON file"),
        default=None,
    )

    parser.add_argument(
        "-rs",
        "--reference_json",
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
        help="Maximum RMS Kabsch 3D error in metres",
        type=float,
        default=maxKabschError,
    )

    parser.add_argument(
        "--max-triangulation-error",
        help="Maximum stereo ray intersection error in metres",
        type=float,
        default=maxTriangulationError,
    )

    args = parser.parse_args()

    # --------------------------------------------------------
    # Validate operation
    # --------------------------------------------------------

    stage1 = args.save_reference is not None

    stage2 = args.reference_json is not None

    if stage1 and stage2:

        raise RuntimeError(
            "Use either -sr " "or --rs, not both."
        )

    if not stage1 and not stage2:

        raise RuntimeError(
            "You must specify either:\n"
            "  -sr\n"
            "or:\n"
            "  -rs"
        )

    if stage1:

        required_stage1_sensors = ["Cv2CameraTop", "Cv2CameraBot"]
        if args.sensors != required_stage1_sensors:
            raise RuntimeError(
                "Stage 1 requires sensors in this order: "
                "-s Cv2CameraTop Cv2CameraBot"
            )

    # --------------------------------------------------------
    # ArUco dictionary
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
        (
            boardCols,
            boardRows,
        ),
        args.length,
        boardMarkerSeparation,
        arucoDict,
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

            undistortCorners.append(
                sc.get(
                    "undistortCorners",
                    False,
                )
                is True
            )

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
    # Wait for every requested camera, reporting readiness individually.
    # This also makes it clear which device failed instead of appearing to
    # hang while only one camera window is visible.
    camera_ready_since = time.time()
    last_ready_report = 0.0
    camera_ready_timeout = 30.0

    for cid in camerasId:
        print(f"Opening {args.sensors[cid]} (sensor slot {cid})...", flush=True)

    while not all(sensors[camId].ready for camId in camerasId):
        now = time.time()

        if now - last_ready_report >= 1.0:
            states = ", ".join(
                f"{args.sensors[cid]}={'READY' if sensors[cid].ready else 'WAITING'}"
                for cid in camerasId
            )
            print(f"Camera startup: {states}", flush=True)
            last_ready_report = now

        if now - camera_ready_since > camera_ready_timeout:
            failed = [
                f"{args.sensors[cid]} (slot {cid})"
                for cid in camerasId
                if not sensors[cid].ready
            ]
            for sensor in sensors:
                try:
                    sensor.release()
                except Exception:
                    pass
            raise RuntimeError(
                "Timed out waiting for camera(s) to become ready: "
                + ", ".join(failed)
                + ". Check that both devices are connected and that their OpenCV "
                  "camera indices are correct."
            )

        time.sleep(0.1)

    print(
        "Camera startup complete: "
        + ", ".join(f"{args.sensors[cid]}=READY" for cid in camerasId),
        flush=True,
    )
    # --------------------------------------------------------
    # Stage 1 validation
    # --------------------------------------------------------

    if stage1:

        if len(camerasId) != 2 or len(trackersId) != 0:
            raise RuntimeError("Stage 1 requires exactly the top and bottom cameras, and no trackers.")

        print()
        print("==============================================")
        print(" ARUCO TOP / BOTTOM SENSOR CALIBRATION - STAGE 1")
        print("==============================================")
        print()
        print("Measuring each sensor pose relative to the ArUco board.")
        print("The reference transform uses the origin midway between the top and bottom sensor origins.")
        print("Each camera uses both stereo views; ArUco corners are triangulated and aligned using Kabsch.")
        print()
        print(f"Top baseline:    {sensors[camerasId[0]].baseline * 1000.0:.1f} mm")
        print(f"Bottom baseline: {sensors[camerasId[1]].baseline * 1000.0:.1f} mm")
        print(f"Maximum Kabsch RMS: {args.max_error * 1000.0:.2f} mm")
        print(f"Maximum triangulation error: {args.max_triangulation_error * 1000.0:.2f} mm")
        print(f"Saving reference to: {args.save_reference}")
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

        print("ArUco corners are triangulated and " "aligned using Kabsch.")

        print()

        print("Each pose origin is the centre " "between the stereo cameras.")

        print()

        print("Stereo baselines:")

        for cid in camerasId:

            sensor_name = args.sensors[cid]

            baseline = sensors[cid].baseline

            print(f"    {sensor_name}: " f"{baseline * 1000.0:.1f} mm")
        # ----------------------------------------------------
        # Load Stage 1 reference
        # ----------------------------------------------------

        with open(
            "./out/reference.json",
            "r",
        ) as f:

            reference = json.load(f)

        if reference.get("format") != "aruco_eye_board_reference":

            raise RuntimeError("Invalid reference JSON format.")

        reference_transform = reference.get("transform")

        if reference_transform is None:

            raise RuntimeError("Reference JSON does not contain a transform.")

        translation = np.asarray(
            reference_transform["translation"],
            dtype=np.float64,
        )

        q = np.asarray(
            reference_transform["rotation"],
            dtype=np.float64,
        )

        # ----------------------------------------------------
        # Quaternion -> rotation
        # ----------------------------------------------------

        qnorm = np.linalg.norm(q)

        if qnorm == 0:

            raise RuntimeError("Invalid zero-length quaternion.")

        q = q / qnorm

        R_eye_board = quatToRot(q)

        # Stage 1 stores the physical midpoint sensor pose relative to
        # the marker (MidpointSensor -> Marker). Stage 2 calculations use
        # the inverse convention (Marker/Board -> Eye), so invert here.
        T_midpoint_to_board = make_transform(
            R_eye_board,
            translation,
        )
        T_eye_board = invert_transform(T_midpoint_to_board)

        print("Loaded Board -> Eye reference (inverse of stored midpoint pose):")

        print(
            np.array2string(
                T_midpoint_to_board,
                precision=6,
                suppress_small=True,
            )
        )

        print()

    # --------------------------------------------------------
    # Wait for cameras
    # --------------------------------------------------------

    # --------------------------------------------------------
    # Sample storage
    # --------------------------------------------------------

    # Stage 1 stores Board -> Sensor transforms for each camera, plus
    # paired Board -> midpoint-origin transforms for the reference JSON.
    eyeBoardTransforms = []
    stage1SensorTransforms = {
        "Cv2CameraTop": [],
        "Cv2CameraBot": [],
    }

    otherSensorTransforms = {sensor_id: [] for sensor_id in camerasId}

    rawBoardPoses = {sensor_id: [] for sensor_id in camerasId}

    kabschErrors = {sensor_id: [] for sensor_id in camerasId}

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

        stage1FrameTransforms = {}

        for frame_index, cid in enumerate(camerasId):

            cam = sensors[cid]

            frame = frames[frame_index]

            if frame is None:
                continue

            sensor_name = args.sensors[cid]

            baseline = cam.baseline

            # ------------------------------------------------
            # Split stereo frame.
            # ------------------------------------------------

            camera_frames = np.hsplit(
                frame,
                2,
            )

            left_frame = camera_frames[0]

            right_frame = camera_frames[1]

            # ------------------------------------------------
            # Detect left board.
            # ------------------------------------------------

            (
                left_corners,
                left_ids,
                left_object_points,
                left_image_points,
            ) = detect_board_corners(
                left_frame,
                arucoDict,
                arucoParams,
                board,
            )

            # ------------------------------------------------
            # Detect right board.
            # ------------------------------------------------

            (
                right_corners,
                right_ids,
                right_object_points,
                right_image_points,
            ) = detect_board_corners(
                right_frame,
                arucoDict,
                arucoParams,
                board,
            )

            # ------------------------------------------------
            # Camera matrices.
            # ------------------------------------------------

            left_camera_matrix = np.asarray(
                cam.getCameraMatrix(0),
                dtype=np.float64,
            )

            right_camera_matrix = np.asarray(
                cam.getCameraMatrix(1),
                dtype=np.float64,
            )

            # ------------------------------------------------
            # Visualisation.
            # ------------------------------------------------

            left_color = cv2.cvtColor(
                left_frame,
                cv2.COLOR_GRAY2BGR,
            )

            right_color = cv2.cvtColor(
                right_frame,
                cv2.COLOR_GRAY2BGR,
            )

            if left_ids is not None:

                left_color = cv2.aruco.drawDetectedMarkers(
                    left_color,
                    left_corners,
                    left_ids,
                    borderColor=(
                        0,
                        0,
                        255,
                    ),
                )

            if right_ids is not None:

                right_color = cv2.aruco.drawDetectedMarkers(
                    right_color,
                    right_corners,
                    right_ids,
                    borderColor=(
                        0,
                        0,
                        255,
                    ),
                )

            diagnostics = None

            T_stereo_board = None

            # ------------------------------------------------
            # Require both stereo views.
            # ------------------------------------------------

            if (
                left_ids is not None
                and right_ids is not None
                and left_object_points is not None
                and right_object_points is not None
            ):

                (
                    object_points,
                    stereo_left_points,
                    stereo_right_points,
                ) = build_corner_correspondences(
                    left_corners,
                    left_ids,
                    left_object_points,
                    left_image_points,
                    right_corners,
                    right_ids,
                    right_object_points,
                    right_image_points,
                )
                print(
                    f"\rL ids={None if left_ids is None else len(left_ids)} "
                    f"R ids={None if right_ids is None else len(right_ids)} "
                    f"matched corners={0 if object_points is None else len(object_points)}",
                    end="",
                )
                if object_points is not None:

                    result = calculate_stereo_board_pose(
                        object_points,
                        stereo_left_points,
                        stereo_right_points,
                        left_camera_matrix,
                        right_camera_matrix,
                        baseline,
                        cam,
                        undistortCorners[frame_index],
                        args.max_triangulation_error,
                        args.max_error,
                    )

                    if result is not None:

                        T_stereo_board = result["transform"]

                        diagnostics = result

            # ------------------------------------------------
            # Draw diagnostics.
            # ------------------------------------------------

            if diagnostics is not None:

                text = f"Kabsch RMS: " f"{diagnostics['rms'] * 1000.0:.2f} mm"

                cv2.putText(
                    left_color,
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
                    left_color,
                    text,
                    (10, 50),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.65,
                    (0, 255, 0),
                    2,
                    cv2.LINE_AA,
                )

                text = (
                    f"Triangulation: "
                    f"{diagnostics['triangulation_error'] * 1000.0:.2f} mm"
                )

                cv2.putText(
                    left_color,
                    text,
                    (10, 75),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.65,
                    (0, 255, 0),
                    2,
                    cv2.LINE_AA,
                )

            # ------------------------------------------------
            # Calibration result.
            # ------------------------------------------------

            if T_stereo_board is not None:

                # --------------------------------------------
                # Stage 1
                # --------------------------------------------

                if stage1:

                    sensor_key = args.sensors[cid]
                    stage1FrameTransforms[sensor_key] = T_stereo_board
                    stage1SensorTransforms[sensor_key].append(T_stereo_board)
                    rawBoardPoses[cid].append(T_stereo_board[:3, 3].copy())

                    if diagnostics is not None:
                        kabschErrors[cid].append(diagnostics["rms"])

                # --------------------------------------------
                # Stage 2
                # --------------------------------------------

                elif stage2:

                    T_sensor_board = T_stereo_board

                    # Board -> Eye
                    #
                    # Other Sensor -> Board
                    #
                    # Other Sensor -> Eye

                    T_other_to_eye = T_eye_board @ invert_transform(T_sensor_board)

                    otherSensorTransforms[cid].append(T_other_to_eye)

                    rawBoardPoses[cid].append(
                        T_sensor_board[
                            :3,
                            3,
                        ]
                    )

                    if diagnostics is not None:

                        kabschErrors[cid].append(diagnostics["rms"])

                    print(
                        f"\r"
                        f"{sensor_name}"
                        f" -> Eye: "
                        f"{len(otherSensorTransforms[cid])}/"
                        f"{args.samples}",
                        end="",
                    )

            # ------------------------------------------------
            # Display status.
            # ------------------------------------------------

            cv2.putText(
                left_color,
                "KABSCH CALIBRATION",
                (
                    10,
                    left_color.shape[0] - 15,
                ),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 255),
                2,
                cv2.LINE_AA,
            )

            cv2.putText(
                left_color,
                "STEREO LEFT",
                (
                    10,
                    left_color.shape[0] - 40,
                ),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (0, 255, 255),
                2,
                cv2.LINE_AA,
            )

            cv2.putText(
                right_color,
                "KABSCH CALIBRATION",
                (
                    10,
                    right_color.shape[0] - 15,
                ),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 255),
                2,
                cv2.LINE_AA,
            )

            cv2.putText(
                right_color,
                "STEREO RIGHT",
                (
                    10,
                    right_color.shape[0] - 40,
                ),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (0, 255, 255),
                2,
                cv2.LINE_AA,
            )

            cv2.imshow(
                f"{sensor_name}_0",
                cv2.resize(
                    left_color,
                    (0, 0),
                    fx=0.5,
                    fy=0.5,
                ),
            )

            cv2.imshow(
                f"{sensor_name}_1",
                cv2.resize(
                    right_color,
                    (0, 0),
                    fx=0.5,
                    fy=0.5,
                ),
            )

        # ----------------------------------------------------
        # Stage 1 paired sample: midpoint sensor pose expressed in marker
        # coordinates. Invert Board -> Sensor to get each sensor's pose in
        # the board frame, average their physical positions and orientations,
        # then retain the result as MidpointSensor -> Marker.
        # ----------------------------------------------------

        if stage1 and all(
            key in stage1FrameTransforms
            for key in ("Cv2CameraTop", "Cv2CameraBot")
        ):
            T_top_board = stage1FrameTransforms["Cv2CameraTop"]
            T_bottom_board = stage1FrameTransforms["Cv2CameraBot"]
            T_top_to_board = invert_transform(T_top_board)
            T_bottom_to_board = invert_transform(T_bottom_board)
            T_midpoint_to_board = average_transforms(
                [T_top_to_board, T_bottom_to_board]
            )
            eyeBoardTransforms.append(T_midpoint_to_board)

            print(
                f"\rPaired top/bottom board samples: "
                f"{len(eyeBoardTransforms)}/{args.samples}",
                end="",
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
            raise RuntimeError(
                "No paired valid ArUco board observations were recorded. "
                "Both Cv2CameraTop and Cv2CameraBot must see the board."
            )
        if not stage1SensorTransforms["Cv2CameraTop"] or not stage1SensorTransforms["Cv2CameraBot"]:
            raise RuntimeError("No valid board observations were recorded for one of the sensors.")

        print(f"{len(eyeBoardTransforms)} paired top/bottom board samples recorded.")

        # ----------------------------------------------------
        # First estimate
        # ----------------------------------------------------

        initial = average_transforms(eyeBoardTransforms)

        # ----------------------------------------------------
        # Reject rotational outliers.
        # ----------------------------------------------------

        filteredTransforms = []

        for T in eyeBoardTransforms:

            error = rotation_difference_degrees(
                initial[:3, :3],
                T[:3, :3],
            )

            if error <= maxRotationDeviation:

                filteredTransforms.append(T)

        print()

        print("Stage 1 rotation filtering:")

        print(f"    Input:    " f"{len(eyeBoardTransforms)}")

        print(f"    Accepted: " f"{len(filteredTransforms)}")

        print(f"    Rejected: " f"{len(eyeBoardTransforms) - len(filteredTransforms)}")

        if len(filteredTransforms) == 0:

            raise RuntimeError(
                "All Stage 1 observations were " "rejected by rotation filtering."
            )

        # ----------------------------------------------------
        # Final average. This is the midpoint sensor pose expressed in
        # marker coordinates, so its translation is the physical midpoint
        # between the two sensor origins (not the inverse-transform offset).
        # ----------------------------------------------------

        T_midpoint_to_board = average_transforms(filteredTransforms)
        T_eye_board = invert_transform(T_midpoint_to_board)

        print()

        print("==============================================")

        print(" Midpoint Sensor -> Marker")

        print("==============================================")

        print()

        print(
            np.array2string(
                T_eye_board,
                precision=6,
                suppress_small=True,
            )
        )

        # ----------------------------------------------------
        # Rotation statistics
        # ----------------------------------------------------

        rotation_errors = []

        for T in filteredTransforms:

            rotation_errors.append(
                rotation_difference_degrees(
                    T_midpoint_to_board[:3, :3],
                    T[:3, :3],
                )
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
                np.linalg.norm(T[:3, 3] - T_midpoint_to_board[:3, 3]) * 1000.0
            )

        print()

        print("Translation stability:")

        print(f"    Mean:   " f"{np.mean(translation_errors):.3f} mm")

        print(f"    Median: " f"{np.median(translation_errors):.3f} mm")

        print(f"    Max:    " f"{np.max(translation_errors):.3f} mm")

        # ----------------------------------------------------
        # Kabsch statistics
        # ----------------------------------------------------

        stage1_kabsch_errors = [
            error
            for cid in camerasId
            for error in kabschErrors[cid]
        ]

        if len(stage1_kabsch_errors) > 0:

            print()

            print("Kabsch 3D RMS:")

            print(f"    Mean:   " f"{np.mean(stage1_kabsch_errors) * 1000.0:.3f} mm")

            print(f"    Median: " f"{np.median(stage1_kabsch_errors) * 1000.0:.3f} mm")

            print(f"    Max:    " f"{np.max(stage1_kabsch_errors) * 1000.0:.3f} mm")

        # ----------------------------------------------------
        # Average each sensor pose and invert to Sensor -> Marker.
        # T_midpoint_to_board is the midpoint sensor pose expressed in the
        # marker frame; T_eye_board is its inverse for Stage 2 calculations.
        # ----------------------------------------------------

        T_top_board = average_transforms(stage1SensorTransforms["Cv2CameraTop"])
        T_bottom_board = average_transforms(stage1SensorTransforms["Cv2CameraBot"])
        T_top_to_marker = invert_transform(T_top_board)
        T_bottom_to_marker = invert_transform(T_bottom_board)

        def pose_dict(T):
            return {
                "translation": T[:3, 3].tolist(),
                "rotation": rotToQuat(T[:3, :3]).tolist(),
            }

        q = rotToQuat(T_midpoint_to_board[:3, :3])

        reference = {
            "format": "aruco_eye_board_reference",
            "version": 6,
            "transform": {
                "translation": T_midpoint_to_board[:3, 3].tolist(),
                "rotation": q.tolist(),
            },
            "TopSensorToMarker": pose_dict(T_top_to_marker),
            "BottomSensorToMarker": pose_dict(T_bottom_to_marker),
            "transform_description": "Midpoint between Cv2CameraTop and Cv2CameraBot, facing the ArUco marker; pose is expressed in marker coordinates (MidpointSensor -> Marker)",
        }
        with open(
            "./out/reference.json",
            "w",
        ) as f:

            json.dump(
                reference,
                f,
                indent=4,
            )

        print()

        print("Saved reference JSON to:")
        print("./out/reference.json")
        print()
        print("Reference transform:")
        print("    Midpoint between top/bottom sensor origins -> Marker")
        print("    Translation is the physical midpoint in marker coordinates")
        print("Stored sensor poses:")
        print("    TopSensorToMarker:    top sensor -> marker")
        print("    BottomSensorToMarker: bottom sensor -> marker")

        print()

        print("Stage 2 can now be performed using:")

        print()

        print(
            f"    python betweenSensorBoardKabsch_V1.py "
            f"-s OtherSensorA OtherSensorB "
            f"-rs True"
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

                error = rotation_difference_degrees(
                    initial[:3, :3],
                    T[:3, :3],
                )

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

            print(
                np.array2string(
                    T_other_to_eye,
                    precision=6,
                    suppress_small=True,
                )
            )

            # ------------------------------------------------
            # Rotation statistics
            # ------------------------------------------------

            final_rotation_errors = []

            for T in rotation_filtered:

                final_rotation_errors.append(
                    rotation_difference_degrees(
                        T_other_to_eye[:3, :3],
                        T[:3, :3],
                    )
                )

            print()

            print("Rotation stability:")

            print(f"    Mean:   " f"{np.mean(final_rotation_errors):.5f} deg")

            print(f"    Median: " f"{np.median(final_rotation_errors):.5f} deg")

            print(f"    Max:    " f"{np.max(final_rotation_errors):.5f} deg")

            # ------------------------------------------------
            # Kabsch statistics
            # ------------------------------------------------

            sensor_kabsch_errors = kabschErrors[cid]

            if len(sensor_kabsch_errors) > 0:

                print()

                print("Kabsch 3D RMS:")

                print(
                    f"    Mean:   " f"{np.mean(sensor_kabsch_errors) * 1000.0:.3f} mm"
                )

                print(
                    f"    Median: " f"{np.median(sensor_kabsch_errors) * 1000.0:.3f} mm"
                )

                print(f"    Max:    " f"{np.max(sensor_kabsch_errors) * 1000.0:.3f} mm")


            openxr_transform = opencv_to_openxr(T_other_to_eye)

            print()

            print("Unity")

            print()

            print("translation:")

            print("Vector3(" + ",".join(str(x) for x in openxr_transform[0]) + ")")

            print()

            print("rotation:")

            print("Quaternion(" + ",".join(str(x) for x in openxr_transform[1]) + ")")

            print()

            # ------------------------------------------------
            # Generic sensor offset
            # ------------------------------------------------

            calibration["sensor_offsets"][sensor_name] = openxr_transform

            # ------------------------------------------------
            # Preserve original fields
            # ------------------------------------------------

            if sensor_name == "LeapCamera":

                calibration["input_offset"] = openxr_transform

            elif sensor_name in (
                "T265Camera",
                "XvisioCamera",
            ):

                calibration["eye_offset"] = openxr_transform

            # ------------------------------------------------
            # Optional CSV
            # ------------------------------------------------

            if args.record:

                filename = f"points_{sensor_name}.csv"

                np.savetxt(
                    filename,
                    rawBoardPoses[cid],
                    delimiter=",",
                )

                print(f"Saved raw board positions to: " f"{filename}")

        # ----------------------------------------------------
        # Final JSON
        # ----------------------------------------------------

        print()

        print("==============================================")

        print(" Final calibration")

        print("==============================================")

        print()

        print(
            json.dumps(
                calibration,
                indent=4,
            )
        )

        with open(
            "./out/sensor_calibration.json",
            "w",
        ) as f:

            json.dump(
                calibration,
                f,
                indent=4,
            )

        print()

        print("Calibration saved to calibration.json! " "OwO 🐾🐾")
