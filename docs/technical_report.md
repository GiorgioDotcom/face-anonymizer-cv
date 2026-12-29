# Face Anonymizer: automatic face hiding in images and video

**Technical Analysis Document** - Introduction to Computer Vision, BSc Computer Engineering & AI, EPICODE Institute of Technology

Author: Giorgio Giaffreda - Repository: github.com/GiorgioDotcom/face-anonymizer-cv

## 1. Problem statement

Photos and videos of streets, events and workplaces are published every day, and most of the people in them never agreed to it. Under the GDPR a recognisable face is personal data, so whoever shares this material often has to hide the faces first. Doing it by hand is slow for a photo of a crowd and practically impossible for a video.

This project builds a system that takes an image, a video or a webcam stream, finds every face and hides it before the material is shared. Three things make it harder than ordinary face detection:

- **The two errors have very different costs.** A missed face exposes a person. A false alarm only blurs a patch of background. Accuracy or F1 would treat them as equal, so the operating point and the main metric are built around this asymmetry.
- **Faces are small.** In the test set the median face is 20 pixels tall and 49% are shorter than that (Figure 1, left).
- **Conditions are uncontrolled.** Profiles, masks, helmets, motion blur and backlight are normal in real photos.

The scope is faces only. The system never identifies anyone: it answers "where is a face", not "whose face is it".

## 2. Methodology

### 2.1 Pipeline

| Stage | What it does |
|---|---|
| Acquisition | Image, video file or webcam frame |
| Preprocessing | Bilateral filter, then CLAHE on the lightness channel (only for the detector that benefits, see 3.3) |
| Detection | HOG + linear SVM (trained here), Viola-Jones (reference), YOLOv8n (fine-tuned here) |
| Post-processing | Two-scale merge, non-maximum suppression (NMS), operating threshold, box margin, temporal smoothing for video |
| Anonymisation | Gaussian blur, pixelation or solid fill inside an ellipse, applied to the original image |

All detectors share one interface (image in, boxes and scores out), so the same pipeline and the same metrics are used for the three of them.

### 2.2 Data

I used **WIDER FACE** [1]: 32,203 images and 393,703 annotated faces in 61 event categories, with labels for blur, occlusion, pose and illumination. The labels of the official test set are not public, so the splits are:

| Split | Source | Images | Faces |
|---|---|---|---|
| Train | official training set, 85% of the events | 11,095 | 135,411 |
| Validation | official training set, the other 15% of the events | 1,785 | 21,583 |
| Test | official validation set | 3,226 | 39,112 |

Training and validation are separated **by event**, not by image: pictures of the same event share people, places and light, and a random split would make the validation score too optimistic. Every choice in this document was made on validation. Faces marked as invalid in the annotations are ignored: finding them is neither rewarded nor punished.

![Figure 1](figures/overview.png)
*Figure 1. Left: distribution of face heights. Right: YOLO validation AP during the two training phases.*

### 2.3 Preprocessing and augmentation

The bilateral filter reduces sensor noise while keeping edges, which carry the information HOG relies on. CLAHE raises local contrast on the L channel of LAB, so dark or backlit faces gain contrast and colours do not shift. The filters only help the detector: the user gets back the original image, changed only where a face was hidden.

For YOLO, training uses horizontal flips, brightness changes, small rotations (5 degrees) and mosaic. Vertical flips are excluded because upside-down faces are rare; section 4 shows what this costs.

### 2.4 Classical detectors

**HOG + linear SVM** [2] is trained from scratch. Each 64x64 window becomes a histogram of oriented gradients (8x8 cells, 16x16 blocks, 9 bins) and a linear SVM scores it. At detection time the window slides over an image pyramid that starts at twice the original size, so faces from about 32 pixels can be found. Training uses 1,500 images: 6,763 face crops, 15,000 random background patches, and two rounds of **hard negative mining**, where the false alarms of the current model become new negatives (30,000 and then 20,201 patches). On an 80-image validation sample this raised AP@0.5 from 0.129 (one round on fewer images) to 0.163.

**Viola-Jones** [3] is the pre-trained frontal-face cascade shipped with OpenCV. It is not a contribution of this project: it shows where a well-known detector from 2001 stands on the same data.

### 2.5 Deep detector

**YOLOv8n** [4] is a one-stage detector small enough for video. It starts from COCO weights, whose 80 classes do not include faces: the generic visual features are reused and the face head is trained here. Fine-tuning has two phases:

1. **3 epochs with the backbone frozen**, so the large early gradients of the new head do not damage the pre-trained features.
2. **25 epochs with everything trainable** at half the learning rate (0.0005, AdamW).

Figure 1 (right) shows the expected drop when the backbone is unfrozen, the recovery within two epochs and a plateau around epoch 20. Training ran locally on the GPU of an Apple M4, about 6 minutes per epoch.

**Two-scale detection.** YOLO resizes the image to 640 pixels, and a 15-pixel face almost disappears. Running at 1280 pixels finds more small faces but also produces large false boxes. The system therefore runs both sizes, and the 1280 pass may only add faces shorter than 10% of the image. NMS (IoU 0.4) then removes the duplicates.

### 2.6 Operating point

The threshold is the **lowest one that hides at most 2% of the background on validation**. Blurring more never uncovers a face, so within an accepted cost the lowest threshold is the safest. The same budget applies to every detector, which makes their leak rates comparable. My first rule was "90% recall", but it hid the progress of the model: a better detector only received a stricter threshold and leaked about as much as before.

### 2.7 Anonymisation and video

Boxes grow by 20% per side, because hair, ears and chin also identify a person. The kernel of the Gaussian blur is half the face size: a fixed kernel would leave large faces readable. In video, a box that disappears is kept for 5 more frames, since one exposed frame is enough to recognise someone.

## 3. Experimental results

### 3.1 Metrics

- **AP@0.5 and AP@0.5:0.95**: area under the precision-recall curve at IoU 0.5, and averaged over IoU from 0.5 to 0.95. With a single class, mAP equals AP.
- **Leak rate**: share of true faces with less than half of their area hidden in the output. This is the metric that matters for privacy.
- **Background hidden**: share of the background blurred for nothing. The leak rate alone would reward blurring the whole image, so the two are always read together.

### 3.2 Detector comparison (test set)

| Test set, 39,112 faces | Viola-Jones | HOG + SVM | YOLOv8n, two scales |
|---|---|---|---|
| AP@0.5 | 0.142 | 0.114 | **0.769** |
| AP@0.5:0.95 | 0.052 | 0.036 | **0.392** |
| Precision at the operating point | 0.688 | 0.361 | 0.228 |
| Recall at the operating point | 0.153 | 0.130 | **0.830** |
| Leak rate, all faces | 83.3% | 82.2% | **4.2%** |
| Leak rate, faces of 20 px or more | 67.8% | 67.2% | **2.0%** |
| Background hidden | 1.2% | 2.3% | 2.1% |
| Time per image | 29 ms | 514 ms | 113 ms |

![Figure 2](figures/test_curves.png)
*Figure 2. Precision-recall curves and recall by face height at the operating point, test set.*

YOLO leaves about 1 face in 24 visible, and 1 in 51 among faces of at least 20 pixels. The low precision is a consequence of the operating rule: there are about 34 extra boxes per image, but three quarters of them are shorter than 20 pixels and together they cover about 2% of the background. When the threshold is set for 90% recall on validation faces of at least 20 pixels, precision is 0.83.

My HOG + SVM stays slightly below Viola-Jones in AP (0.114 against 0.142) and ends up with a similar leak rate, but it hides twice as much background and is 18 times slower, because it computes HOG features for every window of an enlarged pyramid. Both classical detectors are limited by design: they look for a rigid frontal pattern and cannot see faces much smaller than their window. Below 20 pixels they find practically nothing.

| Test recall by face height | under 10 px | 10-50 px | 50-300 px | over 300 px |
|---|---|---|---|---|
| Faces | 6,349 | 25,434 | 6,890 | 439 |
| Viola-Jones | 0.00 | 0.10 | 0.45 | 0.68 |
| HOG + SVM | 0.00 | 0.08 | 0.40 | 0.58 |
| YOLOv8n, two scales | 0.52 | 0.87 | 0.96 | 0.98 |

![Figure 3](figures/comparison.jpg)
*Figure 3. The three detectors on test images, and the final output. Faces are blurred in all figures of this document, because the report is public.*

### 3.3 What each design choice brings

**Input size** (YOLO, same 2% background budget set on validation):

| | Val AP@0.5 | Val leak rate | Test AP@0.5 | Test leak rate | Test leak, 20 px or more |
|---|---|---|---|---|---|
| 640 px | 0.638 | 12.9% | 0.652 | 9.0% | 2.8% |
| 1280 px | **0.756** | 14.9% | **0.775** | 12.5% | 6.6% |
| Two scales merged | 0.752 | **7.3%** | 0.769 | **4.2%** | **2.0%** |

The 1280 version has the best AP but the worst leak rate: its large false boxes use up the background budget and force a higher threshold. Choosing by AP alone would have picked the wrong system.

**Preprocessing.** I expected it to help every detector, and it did not. On validation, AP@0.5 went from 0.168 to 0.161 for Viola-Jones and from 0.638 to 0.631 for YOLO (640 px). A likely reason is that YOLO was trained on unprocessed images and already saw brightness changes in augmentation. Preprocessing is therefore used only for HOG + SVM, which was trained on preprocessed images.

**Box margin.** Without the 20% margin the test leak rate rises from 4.2% to 6.5%.

### 3.4 Anonymisation methods

Measured on 279 test faces at least 80 pixels tall, hidden using their true boxes, so detection errors play no role. SSIM [5] is the structural similarity with the original face (1 = identical). "Still detected" is the share of hidden faces in which YOLO still sees a face.

| Method | SSIM | Still detected as a face |
|---|---|---|
| None (original) | 1.00 | 97% |
| Weak Gaussian (kernel 0.15 of the face) | 0.74 | 96% |
| Gaussian (kernel 0.5 of the face, default) | 0.53 | 64% |
| Pixelation (8x8 blocks) | 0.45 | 48% |
| Solid fill | 0.03 | 37% |

A weak blur is almost useless: the face is detected as often as in the original. The last row explains how to read the last column. Solid fill leaves no facial information, yet at our very low threshold YOLO still fires on 37% of the filled ellipses, because hair, neck and shoulders say that a head is there. So "still detected" does not mean "recognisable". Whether an identity survives was not tested, because the project deliberately includes no recognition model. Gaussian is the default because the result looks natural; fill is the safe choice for sensitive material.

### 3.5 Speed

Times are per image on an Apple M4, one image at a time, preprocessing included where used (it takes 5 ms). The two-scale YOLO runs at about 9 images per second: comfortable for photos and recorded video, below real time for a 25 fps stream. Using the 640 pass alone is the obvious way to speed it up, at the cost of more visible small faces (3.3).

## 4. Failure analysis

On the test set 146 faces of at least 40 pixels stay visible. I looked at the largest ones, and at the most confident false alarms. Recall also changes with the attributes annotated in WIDER FACE (faces of at least 20 pixels):

| Attribute | Recall of YOLO at the operating point |
|---|---|
| Blur: none / normal / heavy | 0.98 / 0.96 / 0.88 |
| Occlusion: none / partial / heavy | 0.97 / 0.90 / **0.80** |
| Pose: typical / atypical | 0.94 / 0.87 |
| Illumination: normal / extreme | 0.94 / 0.95 |

![Figure 4](figures/failures.jpg)
*Figure 4. Failure cases. Red: missed face. Yellow: false alarm. Green: correct. Faces are blurred for publication.*

- **Occlusion** is the main weakness: surgical masks, swimming goggles, hands or signs in front of the face. The visible part is too small to look like the faces seen in training.
- **Unusual orientation.** Upside-down athletes and swimmers turned sideways are missed. Training had rotations of at most 5 degrees and no vertical flips, so this follows from my own augmentation choice.
- **Printed and drawn faces.** Billboards, portraits on banners and a coarse halftone photo filling the frame are missed. A portrait can still identify a person, so these count as leaks.
- **Very small faces.** Under 10 pixels recall is 0.52. These faces are hard to recognise for a person too, but someone could still enlarge the image with better tools.
- **False alarms** are often reasonable: masks, puppets, dolls and a tattoo of a face. Some are real faces missing from the annotations, so the measured precision is slightly pessimistic.
- **Illumination** is not a weakness: recall is no lower in extreme light.

**Limits of the evaluation.** Test images are different from the training ones but belong to the same 61 event categories, while validation events were never seen in training. This probably explains why the test scores are a little higher, and on new kinds of scenes the validation numbers are the safer estimate. Video smoothing was checked for correct behaviour but not measured, because WIDER FACE contains only still images.

## 5. Ethical considerations

**Dual use.** The system protects privacy, but its first half is a face detector, which could also feed surveillance. The project includes no identification, no matching and no storage of faces, and its output destroys the information an identification system would need.

**Bias.** WIDER FACE has no labels for skin tone, age or gender, so I could not measure whether recall changes between groups. This matters: if the detector misses one group more often, that group receives less protection. The measured gap on covered faces is a concrete warning, since it may affect people who wear medical masks or religious face coverings. A real deployment would need a test set with demographic labels.

**Residual risk.** Blurring a face is not full anonymisation. Clothes, tattoos, places and companions can still identify a person, and a weak blur can be partly reversed or matched. For sensitive material the solid fill is the right option, and a person should check the output: a 4.2% leak rate is low, but in a photo of a crowd it can still mean someone is visible.

**Data.** WIDER FACE consists of web images of people who did not choose to be in a dataset. It is used here for study only, the dataset is not in the repository, and faces are blurred in the few images shown as figures. The web demo processes images in memory and does not save them.

## 6. Conclusions and future work

Fine-tuning a small pre-trained network, detecting at two scales and choosing the threshold from the cost of errors cut the share of visible faces from 83% with a classical detector to 4.2%, blurring about 2% of the background by mistake. The most useful lesson was about evaluation: the version with the best AP was not the one that protects people best.

Next steps: stronger rotation and artificial occlusions in training, a labelled video to measure temporal smoothing, and a demographic audit before any real use.

## References

1. S. Yang, P. Luo, C. C. Loy, X. Tang, "WIDER FACE: A Face Detection Benchmark", CVPR 2016.
2. N. Dalal, B. Triggs, "Histograms of Oriented Gradients for Human Detection", CVPR 2005.
3. P. Viola, M. Jones, "Rapid Object Detection using a Boosted Cascade of Simple Features", CVPR 2001.
4. G. Jocher, A. Chaurasia, J. Qiu, "Ultralytics YOLOv8", 2023.
5. Z. Wang, A. C. Bovik, H. R. Sheikh, E. P. Simoncelli, "Image Quality Assessment: From Error Visibility to Structural Similarity", IEEE Transactions on Image Processing, 2004.
