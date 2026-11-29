# LiDAR Road Segmentation on SemanticKITTI

Road vs. non-road segmentation of LiDAR point clouds. I compare a classical
**RANSAC ground-plane baseline** with a small **PointNet** (PyTorch), using IoU and F1,
test how well it carries over to other drives, and analyze where each method fails.

## Task
For every point of a LiDAR scan, decide: road (including parking) or not road.
Evaluation is limited to the area around the car (40 m forward/backward, 20 m left/right).

## Data
[SemanticKITTI](https://semantic-kitti.org/) (Velodyne HDL-64E). I use sequences 04, 00 and 07.
The full velodyne download is about 80 GB, so `get_sequence.py` extracts only the scans I need
from the KITTI odometry zip. Labels come from the SemanticKITTI label download.
The data is not part of this repo (license). You need your own KITTI download link,
put on one line into a file named `kitti_url.txt`.

## Methods
1. **RANSAC baseline:** fit one ground plane to points below z = -1 m and predict
   everything within 20 cm of the plane as road.
2. **PointNet:** a shared per-point network, max-pooling for a global scene feature,
   and a per-point classification head. Trained on 4096 random points per scan
   (30 epochs, Adam, learning rate 1e-3, batch size 16, random left/right mirroring).
3. **Three training setups** (3 seeds each):
   - 186 scans of sequence 04 (scans 0-185)
   - 186 scans of sequence 04 + 186 scans of sequence 00
   - 300 scans of sequence 00 only (control run)
4. **Testing:** sequence 04, scans 200-270 (later in the same drive, with a gap of 14 scans after the
   training scans; for the 00-only models this is an unseen drive), and sequence 07, first 300 scans
   (never used in training). Both methods are scored on exactly the same points.

## Results (mean ± std over 3 training seeds, IoU / F1)

| PointNet trained on | Seq 04, scans 200-270 | Seq 07, first 300 scans |
|---|---|---|
| 186 scans of seq 04 | 0.874 ± 0.007 / 0.931 ± 0.004 | 0.599 ± 0.055 / 0.741 ± 0.040 |
| 186 scans of seq 04 + 186 of seq 00 | 0.798 ± 0.065 / 0.885 ± 0.041 | 0.718 ± 0.012 / 0.831 ± 0.006 |
| 300 scans of seq 00 only | 0.503 ± 0.108 / 0.662 ± 0.095 | 0.783 ± 0.035 / 0.873 ± 0.024 |
| RANSAC baseline (no training) | 0.538 / 0.699 | 0.464 / 0.628 |

- PointNet beats RANSAC on its own drive and on sequence 07 in every run. The exception is
  sequence 04 for the models trained on sequence 00 alone (0.503 ± 0.108 against 0.538,
  with two of three seeds below RANSAC).
- Each model scores well on drives similar to its training drive and poorly on others
  (04-only: 0.87 on 04, 0.60 on 07; 00-only: 0.78 on 07, 0.50 on 04).
- Adding sequence 00 to the training set raised the score on sequence 07 from 0.60 to 0.72,
  but sequence 00 alone gives 0.78. The gain is therefore not shown to come from data variety.
  A likelier explanation is that sequence 00 resembles sequence 07 more than sequence 04 does:
  its road is narrower and closer to the car (see the layout table below). This is consistent
  with the results, but not proven.

Experiments that gave no clear effect (single seed, sequence 07 IoU):
- Random shifts of each training scan up to 4 m: 0.577, against 0.609 for the same seed without shifts.
- 93 scans from each of sequences 04 and 00 (the same number of training scans as the one-drive model): 0.515.

![Ground truth vs RANSAC vs PointNet](results/compare_scan_seed0.png)

## Road layout per sequence (first scans, within 40 m x 20 m of the car)

| Sequence | Road points per scan | Road at \|y\| 0-3 m | 3-6 m | 6-10 m | 10-20 m |
|---|---|---|---|---|---|
| 04 | 42,266 | 38% | 39% | 20% | 3% |
| 00 | 25,767 | 60% | 30% | 8% | 3% |
| 07 | 19,398 | 76% | 16% | 6% | 2% |

## Failure analysis
**RANSAC** (sequence 04, all 271 scans, mean IoU about 0.60): about 90% of its false alarms
are terrain, sidewalk and vegetation next to the road, because a flat plane cannot tell where
the road ends. Missed road is mostly far from the car (median about 19 m, against about 7 m
for the road it found).

**PointNet trained on seq 04 only (seed 0), tested on seq 07:** its false alarms are mostly
sidewalk (87%), and it misses about 21% of the road points. Its score at 3-10 m sideways from
the car is very low (about 0.14-0.19 IoU), which fits a model that learned the road layout
of sequence 04.

![Three worst RANSAC scans](results/worst3.png)

## Limitations
- Only sequences 04, 00 and 07 were used, and only the first 300 scans of 07 for testing.
- Sequence 07 was used repeatedly to choose experiments, so its scores are slightly optimistic.
- The 00-only control run (3 seeds) beat the two-drive model on sequence 07, so neither extra data
  nor data variety explains the two-drive gain. Which drive the model trains on seems to matter most.
  The layout comparison covers three sequences and one simple measure, so it is only suggestive,
  and the seed-to-seed variation on sequence 04 is large.
- I do not know whether any places overlap between the sequences.
- The models see only point coordinates (no intensity, no neighbourhood information).
- RANSAC parameters were not tuned.

Planned: intensity as an extra input, a test on a sequence not used so far.

## How to run
```bash
pip install -r requirements.txt
python get_sequence.py 04 271  # any sequence: name and number of scans (needs kitti_url.txt)
python step2_view_scan.py      # look at one scan
python step3_ransac.py         # baseline + scores
python step5_failures.py       # baseline failure analysis
python step6_pointnet.py 0     # train and test PointNet (argument = seed)
python step7_transfer.py 0 07  # test a trained model on sequence 07
python step8_error_analysis.py 0 07   # errors by distance, sideways position and class
python step9_train_multi.py 0 186     # train on sequences 04 + 00, test on 04 and 07
python step9_train_multi.py 0 300 00  # control run: train on sequence 00 only
python step10_layout.py        # road layout per sequence
```
Labels go to `data/dataset/sequences/<sequence>/labels/`.