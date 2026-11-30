# Camo Detect

Two programs. The detector scores one side-view photo. The page draws the JSON and does not load a model.

`api/app.py` keeps one YOLO26s checkpoint and SAM 2.1 small in memory. `POST /analyze` returns the class, the confidence, the box, the contour, and one decision: `seen` from 0.5, `almost seen` between the threshold and 0.5, `unseen` when the box list is empty. SAM 2 runs only inside a box that already exists. `POST /segment` takes a box drawn by hand and does not call YOLO.

The checkpoint was trained on COD10K, CAMO, and MHCD. The frames are side views. NC4K was held out as test. Validation at epoch 50, image size 640: precision 0.76, recall 0.57, mAP50 0.64, mAP50-95 0.46.

`view/app.py` posts the photo to the detector and paints the reply. The detector always uses image size 640. A light red wash is the part of the box that is not the object. The box outline is red. Gold is a camouflaged target, blue is a camouflaged vehicle. Each example shows the original frame beside that drawing.

`main.py` only starts the two processes.

```powershell
uv run python main.py
```

The page is http://127.0.0.1:8011/ . The model card is http://127.0.0.1:8000/health .

Weight files stay in `api/weights` and are not committed: `yolo26s_5k.pt` and `sam2.1_s.pt`.
