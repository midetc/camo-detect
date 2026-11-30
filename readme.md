# Camo Detect

Two programs. The detector scores one side-view photo. The page draws the JSON and does not load a model.

`api/app.py` keeps one YOLO26s checkpoint and SAM 2.1 small in memory. `POST /analyze` returns the class, the confidence, the box, the contour, and one decision: `seen` from 0.5, `almost seen` between the threshold and 0.5, `unseen` when the box list is empty. SAM 2 runs only inside a box that already exists. `POST /segment` takes a box drawn by hand and does not call YOLO.

The checkpoint was trained on COD10K, CAMO, and MHCD. The frames are side views. NC4K was held out as test. Validation at epoch 50, image size 640: precision 0.76, recall 0.57, mAP50 0.64, mAP50-95 0.46.

`view/app.py` only serves the pages and the example photos. `page.html` and `frame.html` call the detector and draw its JSON. The detector always uses image size 640. A light red wash is the part of the box that is not the object. The box outline is red. Gold is a camouflaged target, blue is a camouflaged vehicle. Show opens the frame page first. The detector then runs there, with a progress bar. Manual box is only on the frame page. Nine frames are hits: the object still has an outline, an eye, or a vehicle shape. Six frames are misses: thin legs, a leaf-shaped body, a color that matches the ground, or one animal split into several boxes.

`main.py` only starts the two processes.

```powershell
uv run python main.py
```

The page is http://127.0.0.1:8011/ . The model card is http://127.0.0.1:8000/health .

Both weight files are in the repository, so a local clone can run without a download. `api/weights/yolo26s_5k.pt` is the trained YOLO26s. `api/weights/sam2.1_s.pt` is the public SAM 2.1 small checkpoint. There is no hosted demo: the two models are meant to run on the machine that cloned the project.
