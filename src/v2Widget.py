import numpy as np
import cv2
import abc
import typing
import sys
import os
import json

from PySide6.QtWidgets import QApplication, QWidget, QSizePolicy
from PySide6.QtCore import QTimer, Qt, QRect
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import QVBoxLayout, QLabel

from forms.v2Form import Ui_V2Form
from utils.polyHelpers import calcCoeffs
from utils.cameras import T265Camera, XvisioCamera, Cv2Camera
from utils.lut import LookupTable
from utils.transformHelpers import viewportToWorld, worldToPixel


def cachedArray(func):

    def inner(self, height, width, *args, **kwargs):

        if hasattr(self, "_cache") is not True:
            self._cache = {}

        cachedValue = self._cache.get(func.__name__)

        if cachedValue is None or cachedValue.shape != (height, width):
            self._cache[func.__name__] = func(self, height, width, *args, **kwargs)

        return self._cache[func.__name__]

    return inner


class Borg:

    _shared_state = {}

    def __init__(self):

        self.__dict__ = self._shared_state

        if getattr(self, "_initialized", False) is False:

            self.initialize()
            self._initialized = True

        return

    def initialize(self):
        return


class CalibrationHelpers(Borg):

    _shared_state = {}

    def __init__(self):

        Borg.__init__(self)

        self.continuum = self._continuum()

        return

    @cachedArray
    def allWhite(self, height, width):

        return np.ones((height, width), dtype=np.uint8) * 255

    @cachedArray
    def allDark(self, height, width):

        return np.zeros((height, width), dtype=np.uint8)

    def _continuum(self):

        c = np.arange(0, 256, dtype=np.uint8)

        c = np.bitwise_xor(c, c // 2)

        return c

    @cachedArray
    def widthContinuum(self, height, width, splitscreen):

        wc = self.allDark(height, width)

        c = self.continuum

        if splitscreen is False:

            wc = cv2.resize(
                c[None, :], (width, height), interpolation=cv2.INTER_NEAREST
            )

        else:

            halfWidth = int(width / 2)

            wc[:, :halfWidth] = cv2.resize(
                c[None, :], (halfWidth, height), interpolation=cv2.INTER_NEAREST
            )

            wc[:, halfWidth:] = wc[:, :halfWidth]

        return wc

    @cachedArray
    def heightContinuum(self, height, width):

        return cv2.resize(
            self.continuum[:, None], (width, height), interpolation=cv2.INTER_NEAREST
        )

    @cachedArray
    def widthBits(self, height, width, splitscreen=False):

        wc = self.widthContinuum(height, width, splitscreen)

        return np.unpackbits(wc[:, :, None].astype(np.uint8), axis=-1)

    @cachedArray
    def heightBits(self, height, width):

        hc = self.heightContinuum(height, width)

        return np.unpackbits(hc[:, :, None].astype(np.uint8), axis=-1)

    @staticmethod
    def calibration2GLSL(cal):

        glslStrs = []

        for key, coeffs in cal.items():

            glslStr = f"float[] {key} = " f"float[{len(coeffs)}] ("

            glslStr += ", ".join(map(str, coeffs))

            glslStr += ");"

            glslStrs.append(glslStr)

        return "\n".join(glslStrs)


class CalibrationManager(Borg):

    _shared_state = {}

    def __init__(self):

        Borg.__init__(self)

        return

    def initialize(self):

        self.helpers = CalibrationHelpers()
        self.frameBuffer = []

        return

    def captureNewFrameRoutine(self, camera):

        frame = None

        while True:

            ret, frame = camera.read()

            if ret is True:

                self.frameBuffer.append(frame)

                break

            else:

                yield

        return frame

    def clearFrameBuffer(self):

        self.frameBuffer.clear()

        return

    def createMonitorMaskRoutine(self, camera, screen, target, threshold):

        self.clearFrameBuffer()

        aw = self.helpers.allWhite(*screen.resolution)

        ad = self.helpers.allDark(*screen.resolution)

        screen.setImage(aw)

        yield

        yield from self.captureNewFrameRoutine(camera)

        screen.setImage(ad)

        yield

        yield from self.captureNewFrameRoutine(camera)

        self.screenMask = self.createMask(self.frameBuffer, threshold, True)

        target.setImage(self.screenMask * 255)

        return

    def erodeMask(self, mask, ksize=(21, 21)):

        maskcopy = mask.copy()

        for img in np.hsplit(maskcopy, 2):

            cv2.rectangle(img, (0, 0), img.shape[::-1], (0, 0, 0), 1)

        kernel = np.ones(ksize, np.uint8)

        return cv2.erode(maskcopy, kernel)

    def measureWidthBitsRoutine(self, mask, camera, screen, target, brightness=127):

        self.widthBits = yield from self.measureBitsRoutine(
            self.helpers.widthBits(*camera.resolution, True),
            mask,
            camera,
            screen,
            brightness,
        )

        target.setImage(self.widthBits)

        return

    def measureHeightBitsRoutine(self, mask, camera, screen, target, brightness=127):

        self.heightBits = yield from self.measureBitsRoutine(
            self.helpers.heightBits(*camera.resolution),
            mask,
            camera,
            screen,
            brightness,
            True,
        )

        target.setImage(self.heightBits)

        return

    def measureBitsRoutine(self, bits, mask, camera, screen, brightness, invert=False):

        self.clearFrameBuffer()

        displayedBuffer = bits[:, :, 0] * brightness

        for i in range(15):

            bitIndex = (i + 1) // 2

            screen.setImage(displayedBuffer)

            yield

            frame = yield from self.captureNewFrameRoutine(camera)

            if i % 2 == 0:

                displayedBuffer = (1 - bits[:, :, bitIndex]) * brightness

            else:

                displayedBuffer = bits[:, :, bitIndex] * brightness

        return self.createGradient(camera.resolution, self.frameBuffer, mask, invert)

    def createGradient(self, resolution, frames, mask, invert):

        measuredBits = np.ones(resolution + (8,), dtype=np.uint8)

        lastResult = np.full(resolution, invert, dtype=np.uint8)

        for i in range(15):

            bitIndex = (i + 1) // 2

            frame = frames[i]

            if i % 2 == 0:

                darkFrameBuffer = frame

            else:

                bitmask = self.createMask((frame, darkFrameBuffer), 1)

                lastResult = bitmask == lastResult

                measuredBits[:, :, bitIndex - 1] = lastResult

        return np.packbits(measuredBits, axis=-1)[:, :, 0] * mask

    def createMask(self, frames, threshold, erode=False):

        frame, darkFrame = frames

        mask = cv2.threshold(
            cv2.subtract(frame, darkFrame),
            thresh=threshold,
            maxval=1,
            type=cv2.THRESH_BINARY,
        )[1]

        if erode is True:

            mask = self.erodeMask(mask)

        return mask

    def calibrateGreycodes(self, camera, widthData, heightData, calibration=None):

        rawData = np.zeros((*widthData.shape, 3), dtype=np.uint8)

        rawData[..., 2] = widthData
        rawData[..., 1] = heightData

        leftData = rawData[:, : int(rawData.shape[1] / 2)]

        rightData = rawData[:, int(rawData.shape[1] / 2) :]

        leftCoeffs = calcCoeffs(0, leftData, camera.pixelsToRectilinear)

        rightCoeffs = calcCoeffs(1, rightData, camera.pixelsToRectilinear)

        return {
            "left_uv_to_rect_x": leftCoeffs[0].flatten().tolist(),
            "left_uv_to_rect_y": leftCoeffs[1].flatten().tolist(),
            "right_uv_to_rect_x": rightCoeffs[0].flatten().tolist(),
            "right_uv_to_rect_y": rightCoeffs[1].flatten().tolist(),
        }


class ImageArea(metaclass=abc.ABCMeta):

    @abc.abstractmethod
    def setImage(self, image: np.ndarray):
        return


class Screen(ImageArea):

    @abc.abstractmethod
    def setImage(self, image: np.ndarray):
        return

    @abc.abstractmethod
    def show(self):
        return

    @abc.abstractmethod
    def close(self):
        return

    @abc.abstractmethod
    def setGeometry(self, rect: QRect):
        return

    @property
    @abc.abstractmethod
    def resolution(self) -> typing.Tuple[int, int]:
        return


class QImageArea(ImageArea):

    def __init__(self, label, borderSize=0, borderColor=255):

        self.label = label
        self.borderSize = borderSize
        self.borderColor = borderColor

        return

    def setImage(self, image):

        height, width = image.shape

        if self.borderSize > 0:

            image[height - self.borderSize :] = self.borderColor

            image[: self.borderSize] = self.borderColor

            image[:, width - self.borderSize :] = self.borderColor

            image[:, : self.borderSize] = self.borderColor

            halfWidth = width >> 1

            image[:, halfWidth - self.borderSize : halfWidth + self.borderSize] = (
                self.borderColor
            )

        qImg = QImage(image.data, width, height, width, QImage.Format_Grayscale8)

        self.label.setPixmap(QPixmap(qImg))

        return


class QPatternScreen(QImageArea, Screen):

    def __init__(self, borderSize=0, borderColor=255):

        QImageArea.__init__(self, QLabel(), borderSize, borderColor)

        self.widget = QWidget()

        layout = QVBoxLayout()

        self.label.setPixmap(QPixmap(r"imgs\blank.png"))

        sizePolicy = QSizePolicy(QSizePolicy.Ignored, QSizePolicy.Ignored)

        self.label.setSizePolicy(sizePolicy)

        self.label.setScaledContents(True)

        layout.addWidget(self.label)

        layout.setContentsMargins(0, 0, 0, 0)

        self.widget.setLayout(layout)

        self._resolution = (0, 0)

        return

    def show(self):

        self.widget.showFullScreen()

        return

    def close(self):

        self.widget.close()

        return

    def setGeometry(self, rect: QRect):

        self.widget.setGeometry(rect)

        self._resolution = (rect.height(), rect.width())

        return

    @property
    def resolution(self):

        return self._resolution


class CalibrationWidget(QWidget):

    def __init__(self, parent=None):

        super().__init__(parent)

        self.ui = Ui_V2Form()
        self.ui.setupUi(self)

        self.selectedCamera = None

        self.supportedCameras = {
            "T26x": {
                "cls": T265Camera,
                "kwargs": {},
                "exposure": {
                    "minimum": 200,
                    "maximum": 30000,
                    "singleStep": 1,
                    "value": 10000,
                },
            },
            "Xvisio": {
                "cls": XvisioCamera,
                "kwargs": {},
                "exposure": {
                    "minimum": 200,
                    "maximum": 30000,
                    "singleStep": 1,
                    "value": 10000,
                },
            },
            "Cv2Camera": {
                "cls": Cv2Camera,
                "kwargs": {"index": 0},
                "exposure": {"minimum": -8, "maximum": 0, "singleStep": 1, "value": -5},
            },
        }

        self.cameraKeys = tuple(self.supportedCameras.keys())

        self.coroutines = {}

        # ---------------------------------------------------------
        # ArUco configuration
        # ---------------------------------------------------------

        self.arucoDictionary = cv2.aruco.getPredefinedDictionary(
            cv2.aruco.DICT_4X4_1000
        )

        self.arucoParameters = cv2.aruco.DetectorParameters()

        self.arucoParameters.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX

        self.arucoDetector = cv2.aruco.ArucoDetector(
            self.arucoDictionary, self.arucoParameters
        )

        self.arucoBoard = cv2.aruco.GridBoard(
            (5, 7), 0.031, 0.006, self.arucoDictionary
        )

        # ---------------------------------------------------------
        # Overlay state
        # ---------------------------------------------------------

        self.overlayActive = False

        self.targetWidth = 1440
        self.targetHeight = 1600

        self.latestCameraFrame = None

        # ---------------------------------------------------------
        # GUI
        # ---------------------------------------------------------

        deviceCB = self.ui.deviceComboBox

        deviceCB.addItems(self.cameraKeys)

        deviceCB.setCurrentIndex(-1)

        deviceCB.currentIndexChanged.connect(self.setupCamera)

        self.ui.createMaskPushButton.pressed.connect(self.onCreateMaskPressed)

        self.ui.widthBitsPushButton.pressed.connect(self.onWidthBitsPressed)

        self.ui.heightBitsPushButton.pressed.connect(self.onHeightBitsPressed)

        self.ui.polyFitPushButton.pressed.connect(self.onPolyFitPressed)

        self.ui.undistortCheckBox.stateChanged.connect(self.onUndistortStateChanged)

        self.ui.maskThresholdSlider.valueChanged.connect(self.onMaskThresholdChanged)

        self.ui.exposureSlider.valueChanged.connect(self.onExposureValueChanged)

        self.ui.displayIndexSpinBox.valueChanged.connect(self.onDisplayIndexChanged)

        self.ui.savePushButton.pressed.connect(self.onSavePressed)

        self.appTimer = QTimer(self)

        self.appTimer.timeout.connect(self.update)

        self.appTimer.start(20)

        QTimer.singleShot(self.ui.displayDelaySpinBox.value(), self.coroutineUpdate)

        self.patternScreen = QPatternScreen(borderSize=1)

        self.patternScreen.show()

        self.cameraFeed = QImageArea(self.ui.cameraFeedLabel)

        self.resultArea = QImageArea(self.ui.resultAreaLabel)

        self.app = QApplication.instance()

        self.onDisplayIndexChanged(self.ui.displayIndexSpinBox.value())

        self.calibrationManager = CalibrationManager()

        self.cal = None
        self.lut = None

        return

    # =============================================================
    # Timer / update
    # =============================================================

    def coroutineUpdate(self):

        for key in tuple(self.coroutines.keys()):

            try:

                next(self.coroutines[key])

            except StopIteration:

                self.coroutines.pop(key)

        QTimer.singleShot(self.ui.displayDelaySpinBox.value(), self.coroutineUpdate)

        return

    def update(self):

        self.ui.displayIndexSpinBox.setMaximum(len(self.app.screens()) - 1)

        self.updateCameraFeed()

        return

    # =============================================================
    # Camera feed + ArUco detection
    # =============================================================

    def updateCameraFeed(self):

        if self.selectedCamera is None:
            return

        if self.selectedCamera.isAlive is not True:

            self.ui.deviceComboBox.blockSignals(True)

            self.ui.deviceComboBox.setCurrentIndex(-1)

            self.ui.deviceComboBox.blockSignals(False)

            self.selectedCamera = None

            return

        # ---------------------------------------------------------
        # Always read the camera when ArUco overlay is active.
        #
        # This is important:
        # the camera view remains active in the GUI while the
        # projector simultaneously displays the overlay.
        # ---------------------------------------------------------

        shouldRead = self.ui.liveFeedCheckBox.isChecked() or self.overlayActive

        if not shouldRead:
            return

        ret, frame = self.selectedCamera.read(peek=True)

        if not ret:
            return

        self.latestCameraFrame = frame.copy()

        # ---------------------------------------------------------
        # Camera GUI view
        #
        # Keep the camera view visible at the top of the GUI.
        # During overlay validation we additionally draw the
        # detected ArUco markers on this camera image.
        # ---------------------------------------------------------

        cameraDisplay = frame.copy()

        if self.overlayActive:

            cameraDisplay = self.drawCameraDetections(cameraDisplay)

        if self.ui.liveFeedCheckBox.isChecked():

            self.cameraFeed.setImage(cameraDisplay)

        # ---------------------------------------------------------
        # Projector overlay
        # ---------------------------------------------------------

        if self.overlayActive:

            self.updateArucoOverlay(frame)

        return

    def drawCameraDetections(self, frame):

        if frame is None:
            return frame

        height, width = frame.shape[:2]

        if width < 2:
            return frame

        left, right = np.hsplit(frame, 2)

        outputLeft = left.copy()
        outputRight = right.copy()

        for cameraIndex, cameraImage in enumerate((left, right)):

            corners, ids, rejected = self.arucoDetector.detectMarkers(cameraImage)

            if ids is None:
                continue

            boardIds = set(int(x) for x in self.arucoBoard.getIds().flatten())

            for markerCorners, markerId in zip(corners, ids.flatten()):

                markerId = int(markerId)

                if markerId not in boardIds:
                    continue

                pts = np.round(markerCorners.reshape(4, 2)).astype(np.int32)

                if cameraIndex == 0:

                    cv2.polylines(
                        outputLeft, [pts.reshape(-1, 1, 2)], True, 255, 2, cv2.LINE_AA
                    )

                    center = np.mean(pts, axis=0).astype(np.int32)

                    cv2.putText(
                        outputLeft,
                        str(markerId),
                        tuple(center),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        255,
                        2,
                        cv2.LINE_AA,
                    )

                else:

                    cv2.polylines(
                        outputRight, [pts.reshape(-1, 1, 2)], True, 255, 2, cv2.LINE_AA
                    )

                    center = np.mean(pts, axis=0).astype(np.int32)

                    cv2.putText(
                        outputRight,
                        str(markerId),
                        tuple(center),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        255,
                        2,
                        cv2.LINE_AA,
                    )

        return np.hstack((outputLeft, outputRight))

    # =============================================================
    # LUT mapping
    # =============================================================

    def cameraPointsToProjector(self, cameraIndex, points, cameraWidth, cameraHeight):
        """
        Convert camera pixel coordinates into projector pixels.

        IMPORTANT:

        LookupTable.fillLuT() creates:

            LUT[camera][camera_y][camera_x][2]
                = projector viewport X

            LUT[camera][camera_y][camera_x][1]
                = projector viewport Y

        The LUT itself is therefore indexed by camera coordinates.

        The LUT resolution is normally 400x360, so the actual
        camera pixel coordinates must first be scaled into that
        coordinate system.
        """

        if self.lut is None:
            return None

        if points is None or len(points) == 0:
            return None

        lut = np.asarray(self.lut.lut[cameraIndex])

        lutHeight, lutWidth = lut.shape[:2]

        # ---------------------------------------------------------
        # Scale actual camera coordinates -> LUT coordinates
        # ---------------------------------------------------------

        if cameraWidth <= 1:
            scaleX = 0.0
        else:
            scaleX = (lutWidth - 1) / float(cameraWidth - 1)

        if cameraHeight <= 1:
            scaleY = 0.0
        else:
            scaleY = (lutHeight - 1) / float(cameraHeight - 1)

        lutX = points[:, 0] * scaleX
        lutY = points[:, 1] * scaleY

        # ---------------------------------------------------------
        # Use cv2.remap for bilinear interpolation of the LUT.
        #
        # This is preferable to nearest-neighbour sampling because
        # ArUco corners are subpixel locations.
        # ---------------------------------------------------------

        mapX = lutX.reshape(1, -1).astype(np.float32)

        mapY = lutY.reshape(1, -1).astype(np.float32)

        projectorX = cv2.remap(
            lut[:, :, 2].astype(np.float32),
            mapX,
            mapY,
            cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        ).reshape(-1)

        projectorY = cv2.remap(
            lut[:, :, 1].astype(np.float32),
            mapX,
            mapY,
            cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        ).reshape(-1)

        # ---------------------------------------------------------
        # LUT stores Unity viewport coordinates.
        #
        # Existing calibration code does:
        #
        #     lrx = lut[...,2]
        #     lry = 1 - lut[...,1]
        #
        #     lrx *= targetWidth - 1
        #     lry *= targetHeight - 1
        #
        # Do exactly the same thing here.
        # ---------------------------------------------------------

        projectorX *= self.targetWidth - 1

        projectorY = (1.0 - projectorY) * (self.targetHeight - 1)

        return np.column_stack((projectorX, projectorY))

    # =============================================================
    # ArUco projector overlay
    # =============================================================

    def updateArucoOverlay(self, frame):

        if self.lut is None:
            return

        if frame is None:
            return

        frameHeight, frameWidth = frame.shape[:2]

        if frameWidth < 2:
            return

        cameraWidth = frameWidth // 2
        cameraHeight = frameHeight

        left, right = np.hsplit(frame, 2)

        # ---------------------------------------------------------
        # Black projector canvas.
        #
        # The projector displays:
        #
        #     left eye  | right eye
        #
        # each at 1440 x 1600.
        # ---------------------------------------------------------

        projectorOverlay = np.zeros(
            (self.targetHeight, self.targetWidth * 2), dtype=np.uint8
        )

        boardIds = set(int(x) for x in self.arucoBoard.getIds().flatten())

        for cameraIndex, cameraImage in enumerate((left, right)):

            corners, ids, rejected = self.arucoDetector.detectMarkers(cameraImage)

            if ids is None:
                continue

            for markerCorners, markerId in zip(corners, ids.flatten()):

                markerId = int(markerId)

                # Only draw markers belonging to our GridBoard.
                if markerId not in boardIds:
                    continue

                cameraPoints = markerCorners.reshape(4, 2).astype(np.float32)

                # -------------------------------------------------
                # CAMERA PIXELS -> PROJECTOR PIXELS
                # -------------------------------------------------

                projectorPoints = self.cameraPointsToProjector(
                    cameraIndex, cameraPoints, cameraWidth, cameraHeight
                )

                if projectorPoints is None:
                    continue

                if not np.all(np.isfinite(projectorPoints)):
                    continue

                # -------------------------------------------------
                # Reject obviously invalid LUT values.
                #
                # Valid projector UVs should normally be inside
                # [0,1]. Give a small tolerance for edge pixels.
                # -------------------------------------------------

                projectorUV = projectorPoints / np.array(
                    [self.targetWidth - 1, self.targetHeight - 1], dtype=np.float32
                )

                if np.any(projectorUV < -0.05) or np.any(projectorUV > 1.05):

                    continue

                pts = np.round(projectorPoints).astype(np.int32)

                # -------------------------------------------------
                # Right eye occupies the right half of the
                # projector.
                # -------------------------------------------------

                if cameraIndex == 1:

                    pts[:, 0] += self.targetWidth

                # -------------------------------------------------
                # Draw marker outline.
                # -------------------------------------------------

                cv2.polylines(
                    projectorOverlay, [pts.reshape(-1, 1, 2)], True, 255, 4, cv2.LINE_AA
                )

                # -------------------------------------------------
                # Draw corner points.
                # -------------------------------------------------

                for point in pts:

                    cv2.circle(projectorOverlay, tuple(point), 6, 255, -1, cv2.LINE_AA)

                # -------------------------------------------------
                # Marker center.
                # -------------------------------------------------

                center = np.mean(pts, axis=0).astype(np.int32)

                cv2.putText(
                    projectorOverlay,
                    str(markerId),
                    tuple(center),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    255,
                    2,
                    cv2.LINE_AA,
                )

        # ---------------------------------------------------------
        # Display projector overlay.
        #
        # The camera GUI view is NOT changed here.
        # ---------------------------------------------------------

        self.patternScreen.setImage(projectorOverlay)

        # Show the same projected validation image in the result
        # panel so the mapping can also be inspected directly.
        self.resultArea.setImage(projectorOverlay.copy())

        return

    # =============================================================
    # Camera setup
    # =============================================================

    def setupCamera(self, cameraIndex):

        # Qt emits -1 when the combo box has no selection.
        if cameraIndex < 0:
            return

        self.overlayActive = False

        if self.selectedCamera is not None:

            self.selectedCamera.release()

        sc = self.supportedCameras[self.cameraKeys[cameraIndex]]

        self.selectedCamera = sc["cls"](**sc["kwargs"])

        # Adjust controls to camera.

        self.ui.exposureSlider.setMinimum(sc["exposure"]["minimum"])

        self.ui.exposureSlider.setMaximum(sc["exposure"]["maximum"])

        self.ui.exposureSlider.setValue(sc["exposure"]["value"])

        self.ui.exposureSlider.setSingleStep(sc["exposure"]["singleStep"])

        # Init camera according to GUI.

        self.onUndistortStateChanged(self.ui.undistortCheckBox.checkState().value)

        self.onExposureValueChanged(self.ui.exposureSlider.value())

        return

    # =============================================================
    # Close
    # =============================================================

    def closeEvent(self, event):

        self.overlayActive = False

        self.patternScreen.close()

        event.accept()

        if self.selectedCamera is not None:

            self.selectedCamera.release()

        return

    # =============================================================
    # Calibration controls
    # =============================================================

    def onCreateMaskPressed(self):

        self.overlayActive = False

        self.coroutines["createMask"] = (
            self.calibrationManager.createMonitorMaskRoutine(
                self.selectedCamera,
                self.patternScreen,
                self.resultArea,
                self.ui.maskThresholdSlider.value(),
            )
        )

        return

    def onUndistortStateChanged(self, value):

        if self.selectedCamera is not None:

            # The graycode LUT was generated against the raw
            # camera coordinate system. Therefore, while performing
            # the overlay test we must not introduce an additional
            # undistortion transform before ArUco coordinates are
            # looked up in the LUT.

            if self.overlayActive:
                return

            self.selectedCamera.undistort = value == 2

        return

    def onExposureValueChanged(self, value):

        if self.selectedCamera is not None:

            self.selectedCamera.exposure = value

        return

    def onDisplayIndexChanged(self, value):

        if value < 0:
            return

        if value >= len(self.app.screens()):
            return

        screen = self.app.screens()[value]

        self.displayResolution = (screen.size().width(), screen.size().height())

        self.patternScreen.setGeometry(screen.availableGeometry())

        self.patternScreen.show()

        return

    def onMaskThresholdChanged(self, value):

        self.calibrationManager.screenMask = self.calibrationManager.createMask(
            self.calibrationManager.frameBuffer, value, True
        )

        self.resultArea.setImage(self.calibrationManager.screenMask * 255)

        return

    def onWidthBitsPressed(self):

        self.overlayActive = False

        self.coroutines["measureWidthBits"] = (
            self.calibrationManager.measureWidthBitsRoutine(
                self.calibrationManager.screenMask,
                self.selectedCamera,
                self.patternScreen,
                self.resultArea,
            )
        )

        return

    def onHeightBitsPressed(self):

        self.overlayActive = False

        self.coroutines["measureHeightBits"] = (
            self.calibrationManager.measureHeightBitsRoutine(
                self.calibrationManager.screenMask,
                self.selectedCamera,
                self.patternScreen,
                self.resultArea,
            )
        )

        return

    # =============================================================
    # Graycode calibration
    # =============================================================

    def onPolyFitPressed(self):

        # Stop overlay while recalibrating.
        self.overlayActive = False

        if self.selectedCamera is None:
            print("No camera selected.")
            return

        if not hasattr(self.calibrationManager, "widthBits"):

            print("Width graycode data has not been captured.")

            return

        if not hasattr(self.calibrationManager, "heightBits"):

            print("Height graycode data has not been captured.")

            return

        # ---------------------------------------------------------
        # Perform the existing graycode calibration.
        # ---------------------------------------------------------

        self.cal = self.calibrationManager.calibrateGreycodes(
            self.selectedCamera,
            self.calibrationManager.widthBits,
            self.calibrationManager.heightBits,
        )

        # ---------------------------------------------------------
        # Build LUT exactly as the original implementation does.
        # ---------------------------------------------------------

        self.lut = LookupTable()

        self.lut.loadCameraProperties(r"data\CameraProperties.json")

        self.lut.fillLuT(self.cal)

        targetResolution = (self.targetWidth, self.targetHeight)

        targetWidth = self.targetWidth
        targetHeight = self.targetHeight

        # ---------------------------------------------------------
        # Existing Unity projection matrix.
        #
        # Keep this exactly as the original calibration used it.
        # ---------------------------------------------------------

        pm = np.array(self.lut.cameraProperties["projectionMatrix"]).reshape((4, 4))

        pixelRect = worldToPixel(
            viewportToWorld(pm, np.array(((0, 0), (0, 1), (1, 1), (1, 0))), -1),
            flipY=True,
        )

        img = cv2.imread(r"imgs\charuco.png", cv2.IMREAD_GRAYSCALE)

        if img is None:

            print("Could not load imgs\\charuco.png")

            return

        # ---------------------------------------------------------
        # Existing calibrated Charuco projection.
        #
        # This section is intentionally unchanged in concept from
        # your original v2Widget.py.
        # ---------------------------------------------------------

        ry, rx = np.indices(targetResolution[::-1])

        scaleX = abs(pixelRect[2, 0] - pixelRect[1, 0]) / targetWidth

        scaleY = abs(pixelRect[0, 1] - pixelRect[1, 1]) / targetHeight

        rx = rx * scaleX + pixelRect[1, 0]

        ry = (ry * scaleY + pixelRect[1, 1]).astype(np.float32)

        cameraOffset = self.selectedCamera.baseline * 500

        imgl = cv2.remap(
            img,
            (rx - cameraOffset).astype(np.float32),
            ry,
            cv2.INTER_LINEAR,
            cv2.BORDER_CONSTANT,
        )

        imgr = cv2.remap(
            img,
            (rx + cameraOffset).astype(np.float32),
            ry,
            cv2.INTER_LINEAR,
            cv2.BORDER_CONSTANT,
        )

        # ---------------------------------------------------------
        # LUT.
        # ---------------------------------------------------------

        lrx = self.lut.lut[0, :, :, 2]

        lry = 1 - self.lut.lut[0, :, :, 1]

        rrx = self.lut.lut[1, :, :, 2]

        rry = 1 - self.lut.lut[1, :, :, 1]

        lrx = cv2.resize(lrx, targetResolution)

        lry = cv2.resize(lry, targetResolution)

        rrx = cv2.resize(rrx, targetResolution)

        rry = cv2.resize(rry, targetResolution)

        lrx *= targetWidth - 1

        lry *= targetHeight - 1

        rrx *= targetWidth - 1

        rry *= targetHeight - 1

        img1 = cv2.remap(imgl, lrx, lry, cv2.INTER_LINEAR, cv2.BORDER_CONSTANT)

        img2 = cv2.remap(imgr, rrx, rry, cv2.INTER_LINEAR, cv2.BORDER_CONSTANT)

        # ---------------------------------------------------------
        # Keep the existing calibrated result visible immediately
        # after calibration.
        # ---------------------------------------------------------

        calibratedImage = np.hstack((img1, img2))

        self.resultArea.setImage(calibratedImage)

        self.patternScreen.setImage(calibratedImage)

        print(self.cal)

        print(CalibrationHelpers.calibration2GLSL(self.cal))

        self.ui.savePushButton.setEnabled(True)

        # ---------------------------------------------------------
        # IMPORTANT:
        #
        # The camera LUT was calibrated from the raw camera pixel
        # coordinates. Do not let the GUI's undistortion transform
        # alter those coordinates during the overlay test.
        #
        # The camera view itself remains active.
        # ---------------------------------------------------------

        self.overlayActive = True

        if self.selectedCamera is not None:

            self.selectedCamera.undistort = False

        print("Graycode calibration complete.")

        print("ArUco overlay validation active.")

        print("Camera view remains active in the GUI.")

        return

    # =============================================================
    # Save
    # =============================================================

    def onSavePressed(self):

        fileName = self.ui.fileNameLineEdit.text()

        baseName = os.path.splitext(fileName)[0]

        dirPath = os.path.dirname(fileName)

        absPath = os.path.abspath(dirPath)

        if dirPath:
            os.makedirs(dirPath, exist_ok=True)

        with open(fileName, "w") as f:

            json.dump(self.cal, f, indent=4)

        self.lut.export(f"{baseName}_left.png", 0)

        self.lut.export(f"{baseName}_right.png", 1)

        self.lut.export(f"{baseName}.exr")

        print(f"Calibration files saved at: {absPath}")

        return


if __name__ == "__main__":

    app = QApplication(sys.argv)

    widget = CalibrationWidget()

    widget.show()

    sys.exit(app.exec())
