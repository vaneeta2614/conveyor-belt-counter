# Conveyor belt counter

## Run
    pip install -r requirements.txt
    python conveyor.py --source video.mp4 --width-cm 30 --length-cm 80

- Start the video with about 1 second of empty belt.
- Click the 4 belt corners once (TL, TR, BR, BL). Delete calib.json if the camera moves.
- The result is saved to output.mp4.

## Known limits
- The belt needs visible texture to measure its speed.
- Objects must differ in colour or brightness from the belt.
- Objects pressed flat against each other, or stacked, can be counted as one.
- Tall objects make speed slightly high, since calibration is on the belt surface.
