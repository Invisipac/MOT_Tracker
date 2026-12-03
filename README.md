# Vehicle Multi-Object Tracking (Kalman + Hungarian, from scratch)

## Run (either using Docker or requirements.txt)

**Option A - Docker** (the container already runs `python track.py`, so pass only the flags; keep input in `data/`, output in `outputs/`)
```bash
docker compose run --rm tracker --input data/clip.mp4                 # CPU image, any machine
# optional, NVIDIA GPU only:
docker compose -f docker-compose.yml -f docker-compose.gpu.yml run --rm tracker --input data/clip.mp4
```
Note that ```clip.mp4``` is not the name of any real video that is in this project, and your own video file name will need to be passed. Several additional arguments can be passed as well that adjust parameters within the tracking, such as the minimum confidence to consider a match or the number of tentative matches before a match is confirmed. These would all be added after the ```docker compose -f docker-compose.yml -f docker-compose.gpu.yml run --rm tracker``` (or the other yaml file if not using a GPU) and all the possible arguments can be found by just passing ```--help``` or nothing at all (or by looking in the ```track.py``` file). I ran this on my computer with the GPU docker yaml and the non-GPU yaml, just set the appropriate video name.

**Option B - local Python**
```bash
pip install -r requirements.txt
python track.py --input custom_video.mp4  # -> outputs/custom_video_tracked.mp4 (+ _tracks.txt, _events.json)
python track.py --input clip.mp4 --output out/r.mp4 --weights yolov8l.pt --imgsz 1280 --max-age-sec 1.0
```

## Algorithm choices
- **Detector:** YOLOv8m @1280 px, conf 0.1.
- **Motion:** 8-D Kalman filter `(cx, cy, aspect, h, velocities)`, constant velocity.
- **Association:** cost `1 - IoU` + Hungarian (`scipy.linear_sum_assignment`), thresholded.
- **Two-stage matching:** high-confidence boxes first, then low-confidence boxes for tracks seen last frame, since partly occluded vehicles give weak detections.
- **Lifecycle:** tentative -> confirmed after 3 hits; deleted after `max_age` (seconds, converted via FPS) unmatched.

## Occlusion Analysis

There is a moment in the video where some cars pass underneath a highway. In most cases, after they come out the other side, their tracking is lost and are reacquired with a new ID.

The algorithm does try to keep track of the occluded car, but if it is occluded for longer than a certain time (specified by ```max_age```) the tracker stops looking for it. The algorithm does this by just repeatedly running the prediction step of the Kalman filter. This is because, while the car is occluded, the tracker cannot provide a measurement that the Kalman filter can use in its update step. As such, the Kalman filter only uses its prediction step, continually updating its predicted bounding box. Since this Kalman filter does a simple constant velocity update, the box keeps moving in the last known direction and its dimensions keep widening. If the occlusion is brief (less than ```max_age``` time), then the algorithm should reacquire the vehicle and keep tracking it properly. In the case that after this brief time the car reappears but in some highly unpredicatble location, the tracker would also lose its ID, since the Kalman prediction and the YOLO detection would be very far from each other.

In the case of the videos I used to test the algorithm, most of the occlusions were longer than ```max_age``` so they almost all get lost. 

## Future Improvements

There are a few glaring issues in this tracking that would be good to improve.

1. Many cars are just not being detected: This may be a problem with the YOLO model itself. The YOLO archicture is powerful for how simple it is, but it seems that the model does tend to frequently miss seemingly very simple detections. This might come from the architecture or from the quantity/quality of the training data. It would be good to try some other, more modern architectures, such as transformers, for object detection and see if they improve the ability of the algorithm to detect vehicles. It may also be worth testing out a world model for predicting where the car ends after it exits occlusion. This is because one use of world models is to learn the evolution of an environment. It could perhaps be trained to understand how cars are expected to move around a road system and then use this as a more advanced alternative to a simple Kalman prediction.

2. Problems with partial occlusion: There is a spot in the video with a street light that partially blocks some of the cars as they drive beneath. However, the cars are certainly still visible. Despite this, the detector starts to lose them, and since some are below the light for long enough, the tracker completely discards them. This issue could perhaps be solved by focusing the object detection onto the last predicted area or by following the Kalman filter predicted area. Namely, the part of the frame that is covered by the bounding box could be passed into the object detection algorithm directly, which might improve the success of the detection. An alternative or complementary approach could be to take the patch of the frame covered by the bounding box of the predicted location and compute some kind of similarity with the image patch covered by the last certain bounding box. If they are similar enough then the tracker could maybe accept the Kalman prediction as truth or pass the image patch through the detection model and somehow inform the model that there is likely an object in that location. This would not impede true occlusion detection since when an object is fully occluded then this similarity should be at its minimum possible value.
