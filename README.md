# AI Face Camera 0.1.5

## Windows downloads

| Version | Highlights | Download |
| --- | --- | --- |
| 0.1.6 | Better face blending, GPU selection, profile and tilt tracking, lighting correction, and Head and Person coverage. | [Windows x64 ZIP](https://github.com/ejeyell/AI-F-Downloads/releases/download/v0.1.6/AI-Face-Camera-0.1.6-Windows-x64.zip) |
| 0.1.5 | Sharper previews and improved live eye, lip and nose tracking. | [Windows x64 ZIP](https://github.com/ejeyell/AI-F-Downloads/releases/download/v0.1.5/AI-Face-Camera-0.1.5-Windows-x64.zip) |

On Windows 10 or 11 x64, extract the entire ZIP to a writable folder and double-click **Run AI Face Camera.cmd**. Keep each version in its own folder. First run needs internet and sets up a folder-local Python 3.11 environment, libraries, and about 740–760 MB of model weights. It uses an installed 64-bit Python 3.11 when available. If Windows blocks the automatically downloaded runtime, install [Python 3.11 for Windows](https://www.python.org/downloads/windows/) with the Python launcher enabled and retry. Later launches work offline. See the model terms below before use.

The same launcher works from an extracted GitHub source ZIP. To repair the installation, run `"Run AI Face Camera.cmd" --setup` from the extracted folder.

AI Face Camera is a local Windows desktop app. The Original camera panel shows your webcam. The AI camera panel uses a portrait to generate a new face that follows your head position, gaze, blinks and mouth movements. All processing runs locally on the CPU.

## Run

Double-click **AI Face Camera** (`AI Face Camera.lnk`) in the project folder. The shortcut uses the project's Python 3.11 environment and opens the app without a console. You can copy the shortcut to your desktop. If you move the project folder, recreate the shortcut to update its paths.

## Change your face

1. Select your camera and keep the default at **640 × 480**. Click **Start camera**.
2. Click **Choose image**. Use a JPG, PNG, WebP or BMP with one person facing forward in even light. Keep the forehead, eyes, mouth and chin visible. Use a close-up for best detail.
3. Look for **1 face detected** and face the camera. **Preparing face…** appears while the first prediction runs. This can take a few seconds. When **Face swap active** appears, try blinking, smiling, speaking and turning slightly. The app follows the largest detected face. With no usable live face, the right panel shows the original feed.
4. Use **Replace image** to switch portraits or **Remove** to turn the effect off. If a replacement fails validation, the previous portrait stays active.

The Original camera header shows the delivered resolution and capture FPS. Stop the camera to change resolution or devices. If a requested size is unavailable, the app uses the closest advertised format.

## Preview quality

Version 0.1.5 locates the eyes, lips and nose directly on the enhanced face. Between model updates, the AI preview follows your eyelids, iris positions, inner and outer lip contours, nose bridge, tip and nostrils. It keeps the live pupils and mouth interior visible during gaze changes, blinks and speech. Both panels scale frames to the physical display pixels.

For more detail, use even light and move close enough that your face fills much of the frame. If your webcam supports **1280 × 720**, try that setting for a larger preview. Higher resolutions can lower the processing rate. The face generator works at 128 × 128, so enhancement can still miss fine details.

The app tracks 478 facial landmarks, including their depth, to follow sideways turns and up/down tilts. A background worker generates and enhances face textures. The app keeps several recent angles in memory while tracking a face. If you turn beyond the available views, **Matching angle…** appears while a new view is prepared. The original feed is visible during this interval. Full profiles, severe occlusion and very fast movement can interrupt tracking.

If a webcam does not appear, connect it and click **Refresh**. If Windows blocks access, open **Settings → Privacy & security → Camera** and check camera access for desktop apps.

Edit [config.py](config.py) and restart the app to tune the preview. Reduce `FACE_SHARPNESS` if edges look too strong, or lower `LIVE_TEXTURE` if the camera is noisy. Both range from 0 to 1. Set `ENHANCE_FACE = False` to skip super-resolution on slower machines. The same file controls capture settings, CPU threads, edge feathering, skin tone matching and the transition between predictions.

## Set up a fresh clone

Git excludes the environment and model weights. On a new Windows checkout with Python 3.11 installed, review the model terms below, then run these commands once in PowerShell. The model setup downloads about 740 MB and verifies the files. The camera app itself runs offline.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install numpy==2.4.6 opencv-python==5.1.0.95 onnxruntime==1.32.0 PySide6-Addons==6.12.1
.\.venv\Scripts\python.exe .\setup_models.py
.\launcher\Create-Launcher.ps1
```

After setup, double-click **AI Face Camera**. The setup creates the shortcut locally because it points to your checkout.

## Local models

The models folder contains [YuNet](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet), [MediaPipe Face Mesh converted to ONNX](https://huggingface.co/FreeHugsForRobots/ps-face-landmarks), and the [ArcFace and InSwapper weights](https://huggingface.co/facefusion/models-3.0.0/tree/728b9659bd9691bf32cbf7f61af478d94b7ba81e). Keep the files together. The projection matrix in `inswapper_projection.npy` comes from the final initializer of `inswapper_128.onnx`. The [InsightFace model terms](https://github.com/deepinsight/insightface#license) limit the pretrained weights to non-commercial research.

The optional [Real-ESRGAN general x4v3 model](https://huggingface.co/vlad-grig/realesr-general-x4v3-onnx) upscales generated face textures from 128 × 128 to 512 × 512 before blending. Its license is included in the models folder.
