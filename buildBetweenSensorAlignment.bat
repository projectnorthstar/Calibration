python -m nuitka ^
    --mode=onefile ^
    --output-filename=BetweenSensorAlignment.exe ^
    --include-package=PIL ^
    --windows-console-mode=force ^
    ./src/betweenSensorBoardKabsch_V2.py