<h1>NOTE: Not perfect due to lack of GPU power</h1>

<hr>
# AI Face Camera 0.1.10

note: This application is fully built by AI

## Windows downloads

| Version | Highlights | Download |
| --- | --- | --- |
| 0.1.10 | Native 512 x 512 SimSwap, improved skin tone matching, more responsive eyes and lips, and Face coverage by default. | [Windows x64 ZIP](https://github.com/ejeyell/AI-F-Downloads/releases/download/v0.1.10/AI-Face-Camera-0.1.10-Windows-x64.zip) |
| 0.1.9 | Native 256 x 256 HyperSwap, faster previews and a separate AI FPS counter. | [Windows x64 ZIP](https://github.com/ejeyell/AI-F-Downloads/releases/download/v0.1.9/AI-Face-Camera-0.1.9-Windows-x64.zip) |
| 0.1.8 | Steadier face tracking during motion, cleaner fine detail, and fewer jumps when another face appears. | [Windows x64 ZIP](https://github.com/ejeyell/AI-F-Downloads/releases/download/v0.1.8/AI-Face-Camera-0.1.8-Windows-x64.zip) |
| 0.1.7 | Matches skin color at face edges and prevents stretched pixels when a face moves out of frame and back. | [Windows x64 ZIP](https://github.com/ejeyell/AI-F-Downloads/releases/download/v0.1.7/AI-Face-Camera-0.1.7-Windows-x64.zip) |
| 0.1.6 | Better face blending, GPU selection, profile and tilt tracking, lighting correction, and Head and Person coverage. | [Windows x64 ZIP](https://github.com/ejeyell/AI-F-Downloads/releases/download/v0.1.6/AI-Face-Camera-0.1.6-Windows-x64.zip) |
| 0.1.5 | Sharper previews and improved live eye, lip and nose tracking. | [Windows x64 ZIP](https://github.com/ejeyell/AI-F-Downloads/releases/download/v0.1.5/AI-Face-Camera-0.1.5-Windows-x64.zip) |

On Windows 10 or 11 x64, extract the entire ZIP to a writable folder and double-click **Run AI Face Camera.cmd**. Keep each version in its own folder. First run needs internet and sets up a folder-local Python 3.11 environment, libraries, and about 462 MB of model weights for 0.1.10. It uses an installed 64-bit Python 3.11 when available. If Windows blocks the automatically downloaded runtime, install [Python 3.11 for Windows](https://www.python.org/downloads/windows/) with the Python launcher enabled and retry. Later launches work offline. See the model terms below before use.

The same launcher works from an extracted GitHub source ZIP. To repair the installation, run `"Run AI Face Camera.cmd" --setup` from the extracted folder.

AI Face Camera is a local Windows desktop app. The Original camera panel shows your webcam. The AI camera panel uses a portrait to generate a new face that follows your head position, gaze, blinks and mouth movements. Processing runs locally using the CPU or a selected Windows GPU.

## Run

Double-click **AI Face Camera** (`AI Face Camera.lnk`) in the project folder. The shortcut uses the project's Python 3.11 environment and opens the app without a console. You can copy the shortcut to your desktop. If you move the project folder, recreate the shortcut to update its paths.

## Change your face

1. Select your camera and keep the default at **640 × 480**. Click **Start camera**.
2. Click **Choose image**. Use a JPG, PNG, WebP or BMP with one person facing forward in even light. Keep the forehead, eyes, mouth and chin visible. Use a close-up for best detail.
3. Look for **1 face detected** and face the camera. **Preparing face…** appears while the first prediction runs. This can take a few seconds. When **Face swap active** appears, try turning to either side and looking up or down. The app starts with the largest detected face and follows it while tracking is reliable. With no usable live face, the right panel shows the original feed.
4. Use **Replace image** to switch portraits or **Remove** to turn the effect off. If a replacement fails validation, the previous portrait stays active.

The Original camera header shows the delivered resolution and capture FPS. The AI camera header counts completed face previews per second while a swap is active. This includes live expression tracking between neural texture updates. Stop the camera to change resolution or devices. If a requested size is unavailable, the app uses the closest advertised format.

The edge blend follows the local skin color on each side of your face. When you move partly out of frame, the app keeps a recent complete view at the same angle if available. Otherwise newly visible areas show the live camera until a fresh prediction is ready.

For a steadier preview, the app follows camera motion before smoothing small landmark changes. In [config.py](config.py), lower `TRACKING_RESPONSE` for less jitter or raise it for faster small movements. The default is 0.18. A larger camera resolution can supply finer live detail but may reduce frame rate.

## Choose coverage

Use **Coverage** next to **Remove** and **Choose image** or **Replace image**. You can change this while the camera runs.

| Setting | Effect |
| --- | --- |
| Face (default) | Swap the face through the forehead, cheeks and jaw. |
| Head | Also match skin and hair tones, with hair detail where the two hair regions overlap. |
| Person | Extend the match to exposed skin and clothing colors. |

For Head or Person, include hair or clothing in the same single-person portrait. Missing regions stay unchanged. The camera supplies the hairstyle outline, body shape, clothing cut, pose and background. These modes cannot reconstruct an unseen back of the head or replace an entire body. If the optional segmentation model is missing, the app uses Face mode.

## Turns and difficult lighting

The app uses a reflected view to recover difficult side profiles. It follows the visible 3D surface of the face while a better angle is being generated. Brief gaps can be bridged using measured image motion. Try starting face-on, then holding each side briefly to populate the local view cache.

Automatic exposure correction runs on the model inputs. The original camera preview stays unchanged. If you see **More light needed** or **Reduce glare**, adjust your lighting. Solid black, blown-out highlights, motion blur and full occlusion can remove the details required to track. You can change `AUTO_LIGHTING`, `DEFAULT_COVERAGE` and `COLOR_TRANSFER` in [config.py](config.py).

## Choose an AI processor

Use the **AI processor** menu in the header. You can switch while the camera runs. The app keeps the reference, clears cached views and shows the original feed while the selected models load. The first GPU load can take several seconds.

| Mode | Swap | Enhancement |
| --- | --- | --- |
| CPU · Standard (default) | One CPU pass | One CPU pass |
| Intel Iris Xe · Refined | Two GPU passes blended to preserve expression | Two GPU passes |
| NVIDIA MX330 + CPU · Hybrid | One CPU pass | Two GPU passes |

Try **Refined** first on this laptop for stronger reference likeness. Hybrid keeps the large generator off the MX330's limited video memory. Both GPU modes average normal and mirrored enhancements to reduce artifacts. The app uses CPU tracking and reference encoding in all modes. The selected mode changes the processing work and refresh rate. The webcam controls the captured resolution and focus.

Windows adapters are listed by name using their DirectML device indices. If GPU initialization or inference fails, the selector returns to **CPU** and shows **CPU fallback**. Hover over the processor controls for details. GPU entries are disabled when the optional runtime is missing.

## Preview quality

The app reads the portrait in its original and mirrored orientations and combines the two face descriptors. It preserves more of the generated eye, nose and lip shape, matching the surrounding skin near the boundary. Between model updates, the AI preview follows your eyelids, iris positions, inner and outer lip contours, nose bridge, tip and nostrils. It increases the live eye and mouth contribution during gaze changes, blinks and speech.

For more detail, use even light and move close enough that your face fills much of the frame. If your webcam supports **1280 × 720**, try that setting for a larger preview. Higher resolutions can lower the processing rate. SimSwap takes a 512 × 512 crop directly from the camera image and generates a native 512 × 512 face. The first result can appear while the optional 1024 × 1024 refinement runs in the background. On slower processors, a new angle may take a few seconds to refresh. Fine detail still depends on lighting, focus and the size of the face in the camera frame.

The app blends the previous frame while tracking the next. It keeps only the latest waiting camera frame and reuses full-quality textures when the aligned face, lighting, pose and expression remain nearly unchanged. Set `REUSE_STABLE_TEXTURE = False` to disable reuse. Adjust `ENHANCEMENT_STRENGTH` from 0 to 1 to control how much of the enhanced detail appears in the preview.

The app tracks 478 facial landmarks, including their depth, to follow sideways turns and up/down tilts. A background worker generates and enhances face textures. The app keeps several recent angles in memory while tracking a face. If you turn beyond the available views, **Matching angle…** appears while a new view is prepared. The original feed is visible during this interval. Full profiles, severe occlusion and very fast movement can interrupt tracking.

If a webcam does not appear, connect it and click **Refresh**. If Windows blocks access, open **Settings → Privacy & security → Camera** and check camera access for desktop apps.

For quicker blinks, gaze changes and lip movement, lower `EXPRESSION_MOTION` slightly from 0.008. Raise it if movement looks jittery. Increase `SKIN_TONE_MATCH` from 0.54 for a closer match to the camera complexion or reduce it to keep more of the generated color.

Edit [config.py](config.py) and restart the app to tune the preview. Reduce `FACE_SHARPNESS` if edges look too strong, or lower `LIVE_TEXTURE` if the camera is noisy. Both range from 0 to 1. Set `ENHANCE_FACE = False` to skip super-resolution on slower machines. The same file controls capture settings, CPU threads, edge feathering, skin tone matching and the transition between predictions.

Raise `REFERENCE_LIKENESS` toward 1 to preserve more reference proportions. Lower it for closer alignment with your own features. `LIVE_IDENTITY_SUPPRESSION` reduces traces of the camera face during generation using a temporary local descriptor. The effect fades as you turn. Set it to 0 to skip encoding the camera crop. `GPU_IDENTITY_REFINEMENT` controls the strength of the second swap in Refined mode. Hybrid mode requires the enhancer.

## Update from 0.1.9

For an existing source checkout, close the app and run `.\.venv\Scripts\python.exe .\setup_models.py` once. Setup verifies existing files and downloads the new 512 px generator and identity converter (about 261 MB total). Older model files can remain in the same folder. For a Windows ZIP, extract the new version into its own folder and use the included launcher.

## Set up a fresh clone

Git excludes the environment and model weights. On a new Windows checkout with Python 3.11 installed, review the model terms below, then run these commands once in PowerShell. The model setup downloads about 462 MB and verifies the files. The camera app itself runs offline.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install numpy==2.4.6 opencv-python==5.1.0.95 onnxruntime==1.32.0 PySide6-Addons==6.12.1
.\.venv\Scripts\python.exe .\setup_models.py
.\launcher\Create-Launcher.ps1
```

After setup, double-click **AI Face Camera**. The setup creates the shortcut locally because it points to your checkout.

For optional GPU support, close the app and install the [DirectML runtime](https://onnxruntime.ai/docs/execution-providers/DirectML-ExecutionProvider.html) in a separate folder inside the same environment. This leaves the original CPU package intact. The app uses the DirectML build's CPU provider for CPU work when that build is present.

```powershell
.\.venv\Scripts\python.exe -m pip install --no-deps --only-binary=:all: --target .\.venv\directml onnxruntime-directml==1.24.4
```

## Local models

The [MediaPipe canonical mesh](https://github.com/google-ai-edge/mediapipe/blob/e41c6b6251f5a469f031e876ccd7d287568b0e2b/mediapipe/modules/face_geometry/data/canonical_face_model.obj) supplies triangle connectivity and mirrored landmark correspondence. The [MediaPipe Selfie Multiclass ONNX conversion](https://huggingface.co/senty-au/selfie_multiclass_256x256-ONNX) supplies hair, skin and clothing masks. These MediaPipe assets use the [Apache 2.0 license](models/LICENSE-FaceMesh.txt). Existing installations can run `setup_models.py` again to add the segmenter.

The models folder contains [YuNet](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet), [MediaPipe Face Mesh converted to ONNX](https://huggingface.co/FreeHugsForRobots/ps-face-landmarks), and the [ArcFace identity encoder](https://huggingface.co/facefusion/models-3.0.0/tree/728b9659bd9691bf32cbf7f61af478d94b7ba81e). Keep the files together. The [InsightFace model terms](https://github.com/deepinsight/insightface#license) limit the pretrained weights to non-commercial research.

The [SimSwap 512 model](https://huggingface.co/facefusion/models-3.0.0/blob/728b9659bd9691bf32cbf7f61af478d94b7ba81e/simswap_unofficial_512.onnx) is an unofficial ONNX export. The [CrossFace converter](https://huggingface.co/facefusion/models-3.4.0/blob/048c61c265ba4dc737b43856e007c97be330c621/crossface_simswap.onnx) maps the ArcFace descriptor to the identity input expected by SimSwap. Review the [SimSwap license](https://github.com/neuralchen/SimSwap#license) before use.

The optional [Real-ESRGAN general x4v3 model](https://huggingface.co/vlad-grig/realesr-general-x4v3-onnx) adds a 1024 × 1024 detail layer from a half-size copy. The full 512 × 512 swap remains the base layer. The model license is included in the models folder.
