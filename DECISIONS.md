# Decisions log

Every choice the oral exam can ask about ("why X and not Y?", "why this value?").
One entry per decision, written when the decision is made. Short.

| Date | Decision | Why | Alternatives rejected |
|---|---|---|---|
| 2026-11-24 | Theme: face anonymiser (images and video) | Real privacy problem (GDPR); a large public annotated dataset exists, so the time goes into methodology instead of data collection and manual annotation | Wine shelf inventory (needed own photos and dense manual box annotation); face + licence plate (second dataset and detector for little extra learning) |
| 2026-11-24 | Recall first | A missed face is a privacy leak, a false positive only blurs background: the operating threshold is chosen for 90% recall, then precision is reported | Threshold maximising F1 or accuracy |
| 2026-11-24 | WIDER FACE, split by event | Large, varied (scale, pose, occlusion, light) and the standard benchmark; images of the same event share scenes and people, so a random split would leak | FDDB (small, frontal only), random split |
| 2026-11-24 | Official WIDER val = our test set | WIDER test labels are not public; keeping val untouched gives an honest final number | Tuning on the test set |
| 2026-11-24 | HOG + linear SVM trained by us | Shows the full classical recipe (features, classifier, sliding window, pyramid, hard negative mining) with custom training, as in the course's pedestrian lab | Only a pre-trained detector (no custom logic) |
| 2026-11-24 | Viola-Jones as a reference, not as our model | Historic real-time face detector, built into OpenCV: a free baseline to place our results, but pre-trained, so not counted as our classical contribution | Training a Haar cascade ourselves (hours of opencv_traincascade, little to learn) |
| 2026-11-24 | YOLOv8n fine-tuned from COCO | Transfer learning: the backbone already knows generic visual features; COCO has no face class, so the face head is truly trained by us; one-stage and small = real-time video | Faster R-CNN (two-stage, slower), training from scratch (too slow), a ready face model such as RetinaFace (no custom training) |
| 2026-11-24 | CLAHE on L channel (LAB) | Dark and backlit faces have low local contrast and get missed; equalising lightness only keeps skin colours | Global histogram equalisation (amplifies noise, shifts the whole image) |
| 2026-11-24 | Bilateral denoise | Removes sensor noise but keeps face contours that HOG needs | Gaussian blur (softens contours) |
| 2026-11-24 | Detect on the preprocessed image, anonymise the original | Preprocessing helps the detector; the user must get back the original image with only the faces changed | Returning the preprocessed image |
| 2026-11-24 | vflip = 0 in augmentation | Upside-down faces are not a real case: the model would spend capacity on it | vflip 0.5 |
| 2026-11-24 | Box margin 20% | Detectors box the inner face; hair, ears and chin also identify a person | Raw detector boxes |
| 2026-11-24 | Gaussian kernel proportional to face size, elliptical mask | A fixed small kernel leaves large faces recognisable; the ellipse follows the face and destroys less background | Fixed kernel, rectangle |
| 2026-11-24 | Temporal smoothing in video (keep 5 frames) | Detectors flicker frame to frame; one exposed frame is enough to recognise someone | Independent frame-by-frame detection |
| 2026-11-24 | Leak rate as the main privacy metric | AP measures boxes; what matters is whether each true face ends up hidden (coverage < 50% = leaked) | Only AP |
| 2026-12-27 | YOLO trained locally on the Mac GPU (MPS), no Colab | The dataset is on this machine and one epoch takes about 6 minutes: 28 epochs fit in one evening, with no session limits | Google Colab free tier |
| 2026-12-27 | AdamW set explicitly | Ultralytics' default optimizer ("auto") ignores the learning rate we configure, so the two phases would not really use different rates | optimizer = auto |
| 2026-12-27 | Two phases: 3 epochs with frozen backbone, then 25 with everything unfrozen at half the learning rate | The new face head settles first, so its large early gradients do not damage the pre-trained backbone | Unfreezing everything from the start |
| 2026-12-27 | Rotation augmentation 5 degrees (was 10) | A rotated box is re-fitted as a larger upright box: more rotation gives looser training boxes | 10 degrees |
| 2026-12-27 | Image pyramid starts at 2x for HOG + SVM | The window is 64 px: without enlarging, no face under 64 px could be found, and most WIDER faces are smaller | Smaller HOG window (too few cells) |
| 2026-12-27 | Operating threshold: the lowest one that hides at most 2% of the background on validation (replaces "90% recall") | Hiding more never uncovers a face, so within an accepted cost the lowest threshold is the safest. Same budget for every detector = comparable leak rates. With 90% recall fixed, a better detector only got a stricter threshold and leaked as much as before. Precision at 90% recall is still reported | 90% recall, best F1, threshold tuned on the test set |
| 2026-12-27 | Leak rate always reported with the share of background hidden | Alone, the leak rate rewards a detector that blurs everything | Leak rate alone |
| 2026-12-27 | `max_det` 1000 | Some WIDER crowds have more than the usual limit of 300 detections | Ultralytics default (300) |
| 2026-12-27 | Our preprocessing only for HOG + SVM | Measured on validation: AP@0.5 drops from 0.168 to 0.161 for Viola-Jones and from 0.638 to 0.631 for YOLO, which was trained on unprocessed images. The SVM was trained on preprocessed ones | Same preprocessing for every detector |
| 2026-12-27 | YOLO runs at 640 and 1280 px and the boxes are merged; the 1280 pass only adds faces shorter than 10% of the image | Validation, same 2% background budget: faces left visible 12.9% (640), 14.9% (1280), 7.3% (merged). 1280 sees small faces better but produces large false boxes, so it is trusted for small faces only | One size only; 1280 for every box |
