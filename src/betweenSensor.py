from utils.cameras import T265Camera, XvisioCamera, LeapCamera, Cv2Camera
from utils.trackers import Alt
import time
import cv2
import json
import sys
import numpy as np
from utils.transformHelpers import rotToEuler, rotToQuat
import argparse


def kabsch(canonical_points, predicted_points):
    """
    canonical @ rotation.T + translation are close to predicted
    """
    canonical_mean = np.mean(canonical_points, axis=0)
    predicted_mean = np.mean(predicted_points, axis=0)

    canonical_centered = canonical_points - np.expand_dims(canonical_mean, axis=0)
    predicted_centered = predicted_points - np.expand_dims(predicted_mean, axis=0)

    cross_correlation = predicted_centered.T @ canonical_centered

    u, s, vt = np.linalg.svd(cross_correlation)

    rotation = u @ vt

    det = np.linalg.det(rotation)

    if det < 0.0:
        vt[-1, :] *= -1.0
        rotation = np.dot(u, vt)

    translation = predicted_mean - canonical_mean
    translation = (
        np.dot(rotation, translation)
        - np.dot(rotation, predicted_mean)
        + predicted_mean
    )

    return rotation, translation


def quat_mul(q1, q2):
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


def affine3D(canonical_points, predicted_points):
    res, scale = cv2.estimateAffine3D(
        np.array(canonical_points), np.array(predicted_points), force_rotation=True
    )
    return res[0:3, 0:3], res[0:3, 3:4].ravel() * scale


if __name__ == "__main__":

    alignmentFunc = affine3D  # affine3D (uses scaling) or kabsch (no scaling)
    arucoMarkerId = 854
    aprilTagId = 18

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
                "environmentData": "AntilatencyAltEnvironmentHorizontalGrid~AgAFBAAAAD-amZk-AAAAAM3MjD4AAAAAAAAAAADNzAw_AAIBAQEDAQE",
                "placementData": "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA",
            },
        }
    }

    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument(
        "-h", "--help", help="Show help message and exit", action="store_true"
    )
    parser.add_argument("-r", "--record", help="Record to csv", action="store_true")
    parser.add_argument(
        "-s",
        "--sensors",
        help=f"List of sensors ({'|'.join(list(supportedCameras.keys()) + list(supportedTrackers.keys()))})...",
        nargs="+",
        required=True,
    )
    parser.add_argument("-l", "--length", help="Marker length", type=float, default=0.1)
    if len(sys.argv) == 1:
        parser.print_help()
        sys.exit(1)
    args = parser.parse_args()

    arucoDict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_1000)
    arucoParams = cv2.aruco.DetectorParameters()
    arucoParams.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX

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

    while not all(sensors[camId].ready for camId in camerasId):
        time.sleep(1)

    allPositions = [[] for _ in range(len(sensors))]
    while True:
        waitedKey = cv2.waitKey(10)
        frames = [sensors[camId].read(peek=True)[1] for camId in camerasId]
        poses = [sensors[tId].getPose() for tId in trackersId]
        perSensorPosition = [None] * len(sensors)
        for i, cid in enumerate(camerasId):
            cam = sensors[cid]
            positions = []
            for j, frame in enumerate(np.hsplit(frames[i], 2)):
                color = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
                corners, ids, rejectedImgPoints = cv2.aruco.detectMarkers(
                    frame, arucoDict, parameters=arucoParams
                )
                corners = [
                    corner
                    for ic, corner in enumerate(corners)
                    if ids[ic] == arucoMarkerId
                ]
                if len(corners) > 0:
                    color = cv2.aruco.drawDetectedMarkers(
                        color, corners, borderColor=(0, 0, 255)
                    )
                    if undistortCorners[i] is True:
                        func = (
                            cam.leftPixelToRectilinear
                            if j == 0
                            else cam.rightPixelToRectilinear
                        )
                        corners = np.apply_along_axis(func, -1, corners)
                    cm = cam.getCameraMatrix(j)
                    dc = np.zeros(5)
                    rvecs, tvecs, objpts = cv2.aruco.estimatePoseSingleMarkers(
                        corners, args.length, cm, dc
                    )
                    for k, tvec in enumerate(tvecs):
                        rvec = rvecs[k]
                        print(tvec[0])
                        positions.append(tvec[0])
                    if undistortCorners[i] is not True:  # would not work
                        color = cv2.drawFrameAxes(color, cm, dc, rvec, tvec, 0.05)
                cv2.imshow(
                    f"{type(cam).__name__}_{j}",
                    cv2.resize(color, (0, 0), fx=0.5, fy=0.5),
                )
            if len(positions) == 2:
                perSensorPosition[cid] = cam.leftRightToDevice(positions)
        for i, tid in enumerate(trackersId):
            tracker = sensors[tid]
            valid, _, pos = poses[i]
            if valid is True:
                perSensorPosition[tid] = pos
        if all(pos is not None for pos in perSensorPosition):
            for i, position in enumerate(perSensorPosition):
                allPositions[i].append(position)
        if waitedKey == ord("q"):
            break

    for i, sensor in enumerate(sensors):
        sensor.release()

    print(f"{len(allPositions[0])} samples recorded")
    calibration = {"eye_offset": None, "input_offset": None, "ipd": 64.0}
    if len(allPositions[0]) > 0:
        for i, sensor in enumerate(sensors):
            if args.record is True:
                np.savetxt(
                    f"points_{type(sensor).__name__}.csv",
                    allPositions[i],
                    delimiter=",",
                )

            if i > 0:
                r, t = alignmentFunc(allPositions[0], allPositions[i])
                print(
                    "From:", type(sensors[0]).__name__, "to:", type(sensors[i]).__name__
                )
                print("Unity")
                ru = rotToEuler(r) * (-1, 1, -1)  # Flipped y OpenCV to Unity
                rqu = rotToQuat(r) * (-1, 1, -1, 1)  # Flipped y OpenCV to Unity
                tu = t * (1, -1, 1)  # Flipped y OpenCV to Unity
                print("r: ", f"Vector3({','.join(str(x) for x in ru)})")
                print("r: ", f"Quaternion({','.join(str(x) for x in rqu)})")
                print("t: ", f"Vector3({','.join(str(x) for x in tu)})")
                print("OpenCV")
                print("r =", np.array2string(r, separator=","))
                print("t =", np.array2string(t, separator=","))
                sensor_name = type(sensors[i]).__name__
                if sensor_name == "XvisioCamera":
                    rqu = quat_mul(rqu, np.array([0.0, 0.0, 1.0, 0.0]))
                transform = [tu.tolist(), rqu.tolist()]
                if sensor_name == "T265Camera":
                    calibration["eye_offset"] = transform
                if sensor_name == "XvisioCamera":

                    calibration["eye_offset"] = transform
                elif sensor_name == "LeapCamera":
                    calibration["input_offset"] = transform
    print(json.dumps(calibration, indent=4))
