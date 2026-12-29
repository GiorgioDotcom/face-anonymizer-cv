# Face Anonymizer CV

Automatic anonymisation of faces in images and video: the system finds every face and hides it
(blur, pixelation or solid fill) before the image is shared or stored.

Final project for *Introduction to Computer Vision* (BSc Computer Engineering & AI, EPICODE Institute of Technology).

## Problem

Photos and videos of public spaces, events and workplaces are shared every day, and under the GDPR a
recognisable face is personal data. Blurring faces by hand does not scale beyond a few images, and for
video it is practically impossible. An automatic anonymiser must above all **not miss faces**: one face
left visible is a privacy leak, while blurring a bit of background by mistake costs very little. This
asymmetry drives every design choice below, from the operating threshold to the video smoothing.

## Pipeline

```
image or video frame
   |
   v
preprocessing (bilateral denoise, CLAHE on the L channel; used only by HOG + SVM, see Results)
   |
   v
face detection
   classical (ours):      HOG + linear SVM, sliding window + image pyramid, hard negative mining
   classical (reference): Viola-Jones Haar cascade (OpenCV, pre-trained)
   deep:                  YOLOv8 pre-trained on COCO (no face class), fine-tuned on WIDER FACE,
                          run at 640 and 1280 px and merged
   |
   v
post-processing
   NMS, operating threshold chosen on validation, box margin (hair, ears, chin)
   video: temporal smoothing, a face missed for a few frames stays hidden
   |
   v
anonymisation: Gaussian blur (kernel proportional to face size) | pixelation | fill, elliptical mask
```

The detectors share one interface, so the same pipeline and the same metrics compare them.

## Repository structure

```
configs/     all parameters (default.yaml), each explained in DECISIONS.md
src/anoncv/  library code: preprocessing, features, detection/, postprocess, anonymize, evaluate, pipeline
scripts/     command line entry points (prepare data, train, predict, evaluate, analyze, run)
app/         Streamlit web demo with webcam
docs/        technical analysis document (PDF), figures and metrics
tests/       pytest smoke tests
data/        datasets (not versioned, see data/README.md)
models/      trained weights: best.pt (YOLOv8n) and hog_svm.joblib
```

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pytest -q
```

Python 3.12 was used. The trained weights are in the repository, so the demo runs without the dataset.

## Usage

Run it on your own material:

```bash
streamlit run app/streamlit_app.py                                      # web demo: photos or webcam
python scripts/run_pipeline.py photo.jpg --detector yolo --out photo_anon.jpg
python scripts/run_pipeline.py clip.mp4 --detector yolo --out clip_anon.mp4
python scripts/run_pipeline.py 0 --detector yolo                        # webcam, q to quit
```

`--detector` also accepts `hog-svm` and `viola-jones`.

Reproduce training and results (needs WIDER FACE, see `data/README.md`):

```bash
python scripts/prepare_wider.py                                         # YOLO format, split by event
python scripts/train_classical.py --max-images 1500 --mining-images 600 # HOG + SVM
python scripts/train_yolo.py                                            # two-phase fine-tuning
for s in val test; do
  python scripts/predict.py --detector viola-jones --split $s --raw
  python scripts/predict.py --detector hog-svm --split $s
  python scripts/predict.py --detector yolo --split $s --raw
done
python scripts/evaluate.py --split test                                 # metrics and curves
python scripts/analyze.py methods                                       # blur vs pixelation vs fill
python scripts/analyze.py speed
```

Training ran locally on the GPU of an Apple M4 (about 6 minutes per epoch, 28 epochs). CUDA is used when available.

## Data

- **WIDER FACE**: 32,203 images, 393,703 labelled faces in 61 event categories, with very different scale,
  pose, occlusion and lighting. The train/validation split is carved from the official training set **by
  event**, so the same scene never appears in both. The official validation set is the test set:
  every choice was made on our validation split.
See `data/README.md` for folder layout.

## Results

Test set: 3,226 images, 39,112 faces, half of them shorter than 20 pixels.

| | Viola-Jones | HOG + SVM | YOLOv8n, two scales |
|---|---|---|---|
| AP@0.5 | 0.142 | 0.114 | **0.769** |
| AP@0.5:0.95 | 0.052 | 0.036 | **0.392** |
| Faces left visible (leak rate) | 83.3% | 82.2% | **4.2%** |
| Same, faces of 20 px or more | 67.8% | 67.2% | **2.0%** |
| Background blurred by mistake | 1.2% | 2.3% | 2.1% |
| Time per image (Apple M4) | 29 ms | 514 ms | 113 ms |

![Detector comparison](docs/figures/comparison.jpg)

- **Threshold:** for each detector, the lowest one that blurs at most 2% of the background on validation.
- **Two scales:** the 1280 px pass alone has the best AP (0.775) but leaves 12.5% of the faces visible. Merged with the 640 px pass, limited to small faces, the share drops to 4.2%.
- **Preprocessing** slightly lowered the AP of Viola-Jones and YOLO, so only HOG + SVM uses it.
- **Main weaknesses:** covered faces (masks, goggles), upside-down or sideways faces, printed portraits.

## Technical report

[`docs/technical_report.pdf`](docs/technical_report.pdf): problem statement, methodology, experimental results,
failure analysis and ethical considerations. The reason behind each choice is in [`DECISIONS.md`](DECISIONS.md).

## Libraries

OpenCV and scikit-learn for the classical branch; PyTorch and Ultralytics YOLOv8 for the deep branch.
The course labs use TensorFlow/Keras: PyTorch was chosen because YOLOv8 is PyTorch-native, and both
frameworks are allowed by the exam guidelines.

## License

MIT for the code in this repository. The deep detector depends on Ultralytics YOLOv8, released under AGPL-3.0,
which also covers the fine-tuned weights. WIDER FACE has its own terms of use: the dataset is not redistributed
here, and faces are blurred in the few example figures.
