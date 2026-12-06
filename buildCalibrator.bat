python -m nuitka ^
    --mode=onefile ^
    --output-filename=V2Calibrator.exe ^
    --enable-plugin=pyside6 ^
    --include-qt-plugins=imageformats,styles ^
    --include-package=PIL ^
    --include-data-dir=imgs=imgs^
    ./src/v2Widget.py