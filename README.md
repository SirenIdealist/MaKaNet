# MaKaNet

The official implementation of `MaKaNet: Mask-aware Keypoint alignment Network for robust stem-peduncle skeletonization in cherry tomato harvesting`.

## 1. Stem–peduncle skeletonization

[![Kpt-only, Mask-only, and Mask-Kpt predictions and 2D skeletons for the same stem–peduncle junction](docs/three_workflow.png)](docs/schematic_workflow_comparison.md)

Robust stem-peduncle skeletonization is important in whole-truss cherry tomato harvesting. MaKaNet predicts an instance mask and five keypoints in a single forward pass. The **Mask-Kpt** workflow uses the keypoints to define which landmarks to connect and the mask to guide the paths between them. The figure compares this approach with **Kpt-only** and **Mask-only** on the same tomato truss.

![Ground truth and skeletons from Mask-Kpt, Kpt-only, and Mask-only under branch occlusion (a) and fruit occlusion (b)](docs/three_workflow_results_comparison.png)

By combining MaKaNet’s joint mask and keypoint predictions with topology-constrained signed distance field planning (TCSP), **Mask-Kpt** recovers a connected stem–peduncle skeleton even when branches overlap (a) or fruit partially obscures the peduncle (b). In both examples, MaKaNet also assigns higher class confidence scores  than either single-task model.

---

## 2. Quick start in single-pass multi-task MaKaNet

- Step 1: Clone this repository
```bash
git clone https://github.com/SirenIdealist/MaKaNet.git
cd MaKaNet
```

- Step 2: Create conda environment

```bash
conda create --name=makanet python=3.10 -y
conda activate makanet
```
- Step 3: Install dependences and build this repository

```bash
pip install -v -e .
```
- Step 4: Run a one-epoch smoke test with `data_demo` (18 training images, 10 validation images)
```bash
python train.py --epochs 1
```

### Hybrid segmentation loss definition

Set `seg_bce_weight` in [makanet/cfg/default.yaml](makanet/cfg/default.yaml) or override it for one run with
`python train.py --seg-bce-weight SELF_DEFINITION`. Use `1` for BCE alone or `0` for Dice alone.

### Mask-aware Keypoint loss definition

Set `mask_kpt_constraint` in [makanet/cfg/default.yaml](makanet/cfg/default.yaml) to control the weight of this loss. The default is `2.0`. Use `0` to disable the consistency loss while keeping both tasks active.

---
<a id="quantitative-evaluation-of-skeletons"></a>

## 3. Quantitative Evaluation of Skeletons
Taking the `group_id = 2` entity in [test_image.jpg](test_demo/test_image.jpg) as an example, the Kpt-only workflow detects `stem_top`, `stem_bottom`, `peduncle_top`, and `peduncle_bottom`, but lacks `join_point`, resulting in a missing junction and only one predicted chain. Consequently, it yields the highest MHD and HD95 scores, demonstrating the worst performance in whole-skeleton accuracy.

![quantitative_evaluation_of_skeletons](docs/skeleton_evaluation-pipeline.png)

<details>
<summary><b>Calculation details of the above example (click to expand)</b></summary>

The [example](docs/skeleton_evaluation-pipeline.png) follows **GT 2** (`group_id = 2`) in `test_image.jpg`. The [demo JSON](test_demo/test_demo.json) contains the multi-task and skeleton ground truth for all four instances in this image, along with detections and predicted skeletons from all three workflows. To reproduce the scores and export the nearest-neighbor distances for GT 2, run

```bash
python makanet/tools/evaluate_skeleton.py test_demo --mode independent --protocol available --trace test_image.jpg 2 all
```

All calculations use full precision. Measurements and scores are rounded to four decimal places for display.

### Step 1. Filter by class confidence

$$
\mathrm{keep}(i) \iff c_i \ge 0.5000
$$

**Code** · [`_candidates()`](makanet/tools/skeleton_matching.py#L49-L87) checks the detection’s `confidence` and keeps its original `detection_index` to retrieve the saved skeleton.

**Calculation in demo_data** · Kpt-only keeps detection 4 ($0.6837 \ge 0.5000$) and drops detection 5 ($0.3626 < 0.5000$). In this image, Kpt-only retains **5 of 13** detections, Mask-only **7 of 9** and Mask-Kpt **6 of 11**.

### Step 2. Match boxes one-to-one

$$
\mathrm{IoU}(B_P,B_G)=\frac{\mathrm{area}(B_P\cap B_G)}{\mathrm{area}(B_P\cup B_G)}\ge 0.5000,
\qquad D=\sqrt{w^2+h^2}
$$

**Code** · [`pairwise_iou()`](makanet/tools/skeleton_matching.py#L16-L29) computes overlaps within each image and category. [`assign()`](makanet/tools/skeleton_matching.py#L32-L41) maximizes the number of one-to-one matches, breaking ties by total IoU. [`_diagonal()`](makanet/tools/evaluate_skeleton.py#L52-L53) computes each box diagonal in pixels.

**Calculation in demo_data** · Kpt-only detection 4 encloses GT 2. The GT box measures approximately $104.1216 \times 92.6240$ px. Their intersection is the GT area and their union is the prediction area.

$$
\mathrm{IoU}=\frac{w_G h_G}{109\times101}=\frac{9644.1632}{109\times101}=0.8760
$$

$$
D_G\approx\sqrt{104.1216^2+92.6240^2} = 139.3575\ \mathrm{px},
\quad D_P=\sqrt{109^2+101^2}=148.6001\ \mathrm{px}
$$

| Workflow | Detection matched to GT 2 | Confidence | Box IoU | Prediction diagonal (px) |
| --- | ---: | ---: | ---: | ---: |
| Kpt-only | 4 | 0.6837 | 0.8760 | 148.6001 |
| Mask-only | 4 | 0.5601 | 0.8938 | 134.5465 |
| Mask-Kpt | 2 | 0.6544 | 0.8815 | 148.3724 |

### Step 3. Sample the full GT and all available prediction paths

$$
s_k^{\mathrm{branch}}=\frac{kL}{n-1},\qquad
s_k^{\mathrm{ridge}}=\frac{(k+0.5000)L}{4000}
$$

**Code** · [`references()`](makanet/tools/skeleton_data.py#L90-L113) samples the four GT branches. [`sample_semantic()`](makanet/tools/skeleton_metrics.py#L70-L79) divides 4000 points evenly among available prediction branches. [`sample_branch()`](makanet/tools/skeleton_metrics.py#L60-L67) places $n$ samples along length $L$, including both endpoints. [`sample_ridges()`](makanet/tools/skeleton_metrics.py#L82-L102) uses the combined ridge length $L$ and samples interval midpoints without bridging gaps. Both formulas start at $k=0$.

**Calculation in demo_data** · The missing junction leaves Kpt-only with one branch. Its sample spacing is $26.8602/3999 \approx 0.0067$ px. The reference still contains all four branches.

| Skeleton | Saved paths for GT 2 | Sample allocation |
| --- | --- | --- |
| GT | 4 manual branches | 4 × 1000 |
| Kpt-only | 1 terminal peduncle branch | 1 × 4000 |
| Mask-only | 8 ridge polylines totaling 180.0366 px | 4000 points, spacing = 0.0450 px |
| Mask-Kpt | 4 TCSP paths | 4 × 1000 |

### Step 4. Measure GT → prediction

$$
a_i=\min_{p\in P}\lVert g_i-p\rVert_2,\qquad \bar a=\frac{\sum_i a_i}{4000}
$$

**Code** · [`nearest_neighbors()`](makanet/tools/skeleton_metrics.py#L114-L119) runs `cKDTree(pred).query(gt, k=1)`. Each GT point searches all 4,000 predicted points.

**Calculation in demo_data** · From the GT junction to its nearest Kpt-only point, the horizontal and vertical offsets are 20.9690 and −3.8474 px.

$$
a_0=\sqrt{20.9690^2+(-3.8474)^2}=21.3190\ \mathrm{px},
\qquad \bar a=\frac{66752.3021}{4000}=16.6881\ \mathrm{px}.
$$

### Step 5. Measure prediction → GT

$$
b_j=\min_{g\in G}\lVert p_j-g\rVert_2,\qquad \bar b=\frac{\sum_j b_j}{4000}
$$

**Code** · [`nearest_neighbors()`](makanet/tools/skeleton_metrics.py#L114-L119) runs `cKDTree(gt).query(pred, k=1)` independently. Multiple points can share a nearest neighbor.

**Calculation in demo_data** · From the first Kpt-only point to its nearest GT point, the offsets are −2.5894 and 1.4387 px.

$$
b_0=\sqrt{\Delta x^2+\Delta y^2}=\sqrt{8.7752}=2.9623\ \mathrm{px},
\qquad \bar b=\frac{6979.0099}{4000}=1.7448\ \mathrm{px}.
$$

The surviving branch lies close to the GT. The three missing branches explain the larger GT → prediction mean.

### Step 6. Calculate MHD and HD95 for GT 2

$$
\mathrm{MHD}=\frac{1}{2}\left(\frac{\bar a}{D_G}+\frac{\bar b}{D_P}\right),
\qquad \mathrm{HD95}=\frac{P_{95}([a,b])}{D_G}
$$

**Code** · [`normalized_scores()`](makanet/tools/skeleton_metrics.py#L122-L135) divides each mean by its source box diagonal. For HD95, `np.percentile(np.concatenate([a, b]), 95)` pools all 8,000 pixel distances before normalization.

**Calculation in demo_data** · For Kpt-only, the zero-based percentile position is $0.9500\times(8000-1)=7599.0500$. 

$$
P_{95}=37.0273+0.0500(37.0312-37.0273)=37.0275\ \mathrm{px}.
$$

$$
\mathrm{MHD}=\frac{1}{2}\left(\frac{16.6881}{139.3575}+\frac{1.7448}{148.6001}\right)=0.0657.
$$

$$
\mathrm{HD95}=\frac{37.0275}{139.3575}=0.2657.
$$

| Workflow | GT → P mean (px) | P → GT mean (px) | Pooled P95 (px) | MHD ↓ | HD95 ↓ |
| --- | ---: | ---: | ---: | ---: | ---: |
| Kpt-only | 16.6881 | 1.7448 | 37.0275 | 0.0657 | 0.2657 |
| Mask-only | 2.3779 | 3.5802 | 5.8192 | 0.0218 | 0.0418 |
| Mask-Kpt | 1.7536 | 1.8768 | 4.2697 | **0.0126** | **0.0306** |

### Step 7. Average the four instances in `test_image.jpg`

$$
\mathrm{Coverage}=\frac{N_{\mathrm{matched}}}{N_{\mathrm{GT}}},\qquad
\overline{m}=\frac{\sum_{r=1}^{n}m_r}{n},\quad m\in\{\mathrm{MHD},\mathrm{HD95}\}
$$

**Code** · [`evaluate()`](makanet/tools/evaluate_skeleton.py#L130-L159) identifies the instances scored by all workflows. [`summarize()`](makanet/tools/skeleton_report.py#L40-L74) averages the $n$ scored instances equally. Unmatched GTs (FN), unmatched retained detections (FP) and matched empty skeletons receive no distance score.

All three workflows matched and scored the same four GT instances, giving each workflow $4/4 = 100.0000\%$ coverage. For Kpt-only, the mean scores are

$$
\overline{\mathrm{MHD}}=\frac{0.0151+0.0169+0.0657+0.0133}{4}=0.0278.
$$

$$
\overline{\mathrm{HD95}}=\frac{0.0465+0.0436+0.2657+0.0370}{4}=0.0982.
$$

| Workflow | MHD ↓ | HD95 ↓ |
| --- | ---: | ---: |
| Kpt-only | 0.0278 | 0.0982 |
| Mask-only | 0.0226 | 0.0432 |
| Mask-Kpt | **0.0177** | **0.0408** |

For each workflow, we averaged the per-image MHD and HD95 scores separately across the test set to obtain the values reported in the manuscript.

</details>

## Data format

We provide a [`test_demo.json`](test_demo/test_demo.json). This demo has inference results and predicted skeleton from the Mask-only, Kpt-only, and Mask-Kpt workflow, along with manual-annotated skeleton GT and COCO-type multi-task GT labels of the [`test_demo.jpg`](test_demo/test_image.jpg).
**We will release `model_inference.json` for the full test set once the paper is accepted and published online.**

```text
<image>/
├── kpt-only/               # detections (confidence, box, keypoints) and predicted_skeletons
├── mask-only/              # detections (confidence, box, segments) and predicted_skeletons
├── mask-kpt/               # detections (confidence, box, segments, keypoints) and predicted_skeletons
├── skeleton_gt/            # manual paths keyed by group_id
└── multi-task_GT/          # COCO-type image, annotations and categories
```


<details>
<summary><b>JSON schema (click to expand)</b></summary>

Each workflow stores one skeleton record per detection. The zero-based `detection_index` links it to `detections`. The `status` is `ok` or `below_threshold`. Detections below the threshold have no paths. Each path has a `label` and a list of `[x, y]` pixel coordinates in `points`.

### `kpt-only`

- `detections`
  - `name` and `class` — class name (`tomato_peduncle`) and ID (`0`)
  - `confidence` — detection confidence score
  - `box` — normalised top-left `(x1, y1)` and bottom-right `(x2, y2)` corners
  - `keypoints` — normalised `x` and `y` coordinates and confidence scores (`visible`) for five landmarks
- `skeletons`
  - `paths` — straight lines between keypoints, omitting branches with a missing endpoint

### `mask-only`

- `detections`
  - `name`, `class`, `confidence` and `box` — same as in `kpt-only`
  - `segments` — normalised `x` and `y` coordinates of the mask polygon vertices
- `skeletons`
  - `paths` — polylines tracing the mask’s medial axis, each labelled `ridge`

### `mask-kpt`

- `detections`
  - `name`, `class`, `confidence` and `box` — same as in `kpt-only`
  - `segments` and `keypoints` — the mask polygon and five landmarks for the same instance
- `skeletons`
  - `paths` — TCSP paths connecting keypoint pairs using the predicted mask

### `skeleton_gt`

- `checked` — manual review flag
- `skeletons`
  - `group_id` — links the skeleton to its annotation in `multi-task_GT`
  - `paths` — four hand-traced branches, each with a `label`, pixel `points` and a `difficult` flag

### `multi-task_GT`

- `images` — image ID, filename, width and height in pixels
- `annotations` — one COCO annotation per `group_id`
  - `bbox` — `[x, y, width, height]` in pixels
  - `segmentation` and `area` — mask polygons in pixels and area in square pixels
  - `keypoints` — five `[x, y, v]` triples with pixel coordinates and a COCO visibility flag
- `categories` — class definitions, keypoint order and one-based keypoint pairs in `skeleton`

</details>


