python -m nuitka ^
    --mode=onefile ^
    --output-filename=V2Calibrator.exe ^
    --enable-plugin=pyside6 ^
    --include-qt-plugins=imageformats,styles ^
    --include-package=PIL ^
    --include-data-dir=imgs=imgs^
    ./src/v2Widget.py

python -m nuitka ^
    --mode=onefile ^
    --output-filename=CheckerboardCalibrator.exe ^
    ./src/stereoCameraCalibDamo.py

python -m nuitka ^
    --mode=onefile ^
    --output-filename=BetweenSensorAlignment.exe ^
    --include-package=PIL ^
    --windows-console-mode=force ^
    ./src/betweenSensorBoardKabsch_V2.py