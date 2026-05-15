# Pose-to-Video Generation via Textual Pose Descriptions

This repository contains the implementation artifacts for **Pose-to-Video Generation via Intermediate Textual Representation with Evaluation-Guided Optimization**, a master's thesis project by Zhihua Gong at the University of Illinois Urbana-Champaign.

The project studies a practical question: can structured human pose data be used to control modern black-box text-to-video generators without retraining the video model? Instead of feeding SMPL/AMASS pose parameters directly into a video diffusion model, the pipeline converts poses into natural language, uses those descriptions as a semantic bridge to a text-to-video model, and then evaluates the generated video along pose-specific axes.

The core pipeline is:

```text
3D pose sequence -> pose descriptions -> video prompt -> generated video
                 -> multi-axis evaluation -> refined prompt -> regenerated video
```

The thesis focuses on short three-pose sequences. Three poses provide a compact temporal structure: a start pose, an intermediate transition pose, and an end pose. This repository includes the scripts used to build pose-sequence examples, evaluate generated videos, and refine prompts from evaluation feedback.

## Relationship to PoseScript

The ground-truth pose descriptions used in this project come from the **PoseScript** project. PoseScript links 3D human poses from AMASS with natural-language descriptions of body-part configurations and spatial relationships. The PoseScript paper introduces both human-written annotations and an automatic captioning pipeline that converts 3D keypoints into natural-language pose descriptions using posecodes and syntactic composition rules.

Useful PoseScript links:

- Paper: [PoseScript: Linking 3D Human Poses and Natural Language](https://arxiv.org/abs/2210.11795)
- Project page: [NAVER LABS Europe PoseScript page](https://europe.naverlabs.com/research/publications/posescript-3d-human-poses-from-natural-language/)
- Official code and dataset instructions: [naver/posescript](https://github.com/naver/posescript)

In this repository, PoseScript-derived pose descriptions are treated as ground-truth text for individual static poses. This project then builds a video-generation prompt by combining three such descriptions into a temporally ordered sequence.

## What This Repository Adds

PoseScript focuses on connecting static 3D human poses and language. This project uses that pose-language bridge as the first stage of a pose-to-video system.

The additional contributions implemented here are:

- Construction of three-pose text-to-video prompts from PoseScript-style pose descriptions.
- Prompt rewriting for black-box text-to-video generation.
- Multi-axis evaluation of generated videos:
  - CLIP-based text-video semantic alignment
  - SSIM-based image-level pose similarity
  - pose ordering verification
  - MediaPipe-based anatomical validity
  - temporal smoothness from joint acceleration statistics
- Evaluation-guided prompt refinement that converts metric failures into explicit corrective constraints.

The thesis experiments found that prompt refinement improved anatomical validity, pose-level structural similarity, and temporal smoothness, while pose ordering remained difficult for black-box text-to-video models.

## Repository Structure

```text
.
├── prompts/
│   └── pose_sequence_refinement.txt
├── scripts/
│   ├── make_examples.py
│   ├── prompt_refine.py
│   ├── merge_images.py
│   └── inspect_npz.py
├── src/text2video_pose_eval/
│   └── evaluation/
│       ├── run_original.py
│       ├── run_refined.py
│       └── methods/
├── results/result_csv/
├── requirements.txt
└── pyproject.toml
```

Large generated videos, local model weights, `.npy` artifacts, and private API keys are intentionally excluded from Git.

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
pip install -e .
```

The evaluation code uses:

- `openai/clip-vit-base-patch32` through HuggingFace Transformers
- MediaPipe Pose for 2D skeleton detection
- SSIM-style image comparison for pose-frame matching
- OpenCV or ImageIO for video frame extraction

## Using PoseScript Ground Truth

This repository does not redistribute the full PoseScript or AMASS datasets. To reproduce the pose-description source data:

1. Clone the official PoseScript repository:

```bash
git clone https://github.com/naver/posescript.git
cd posescript
pip install -r requirements.txt
python setup.py develop
```

2. Follow the official PoseScript README to download:

- the PoseScript dataset
- AMASS pose data
- required SMPL-H / SMPL-X body models, depending on the PoseScript workflow you use

3. Export or collect pose-description pairs into this repository using the following local format:

```text
data/poses/
  prompt.txt
  0.png
  0.txt
  645.png
  645.txt
  3442.png
  3442.txt
  ...
```

Each `<id>.txt` should contain the natural-language description for one pose. Each `<id>.png` should be a rendered reference image of the same pose. In the thesis experiments, the pose source is AMASS data distributed and used through PoseScript; the images serve as ground-truth pose appearance references for SSIM-based evaluation.

## Creating Three-Pose Examples

Dry run without calling the prompt rewriting API:

```bash
python scripts/make_examples.py ^
  --src-dir data/poses ^
  --out-dir data/examples ^
  --num-examples 10 ^
  --dry-run
```

To use the chat API prompt rewriting stage, set:

```bash
set CHAT_API_KEY=your-key
```

Then run:

```bash
python scripts/make_examples.py ^
  --src-dir data/poses ^
  --out-dir data/examples ^
  --num-examples 10
```

Each generated example has this structure:

```text
data/examples/example1/
  pose1.png
  pose2.png
  pose3.png
  modified_text.txt
  video.mp4
  refined_text.txt
  new_video.mp4
```

`video.mp4` is the first generated video from `modified_text.txt`. `new_video.mp4` is the regenerated video from `refined_text.txt`.

## Evaluating Original Videos

After adding generated `video.mp4` files to each example folder:

```bash
python -m text2video_pose_eval.evaluation.run_original ^
  --examples-dir data/examples ^
  --results-dir results
```

By default, CLIP is loaded from HuggingFace:

```bash
--clip-model openai/clip-vit-base-patch32
```

For offline evaluation with a local model directory:

```bash
python -m text2video_pose_eval.evaluation.run_original ^
  --examples-dir data/examples ^
  --results-dir results ^
  --clip-model models/clip-vit-base-patch32 ^
  --local-files-only
```

## Refining Prompts from Evaluation Feedback

The refinement script reads metric summaries from `results/` and writes `refined_text.txt` into each example folder.

```bash
python scripts/prompt_refine.py ^
  --examples-dir data/examples ^
  --results-dir results
```

The rule engine maps metric failures to corrective prompt constraints. For example:

- low anatomical validity -> enforce exactly one human subject and prohibit duplicate limbs
- failed pose ordering -> enforce Pose 1 -> Pose 2 -> Pose 3
- low per-pose similarity -> emphasize the corresponding pose block
- unstable motion -> require continuous, physically natural transitions

## Evaluating Refined Videos

After generating `new_video.mp4` from each refined prompt:

```bash
python -m text2video_pose_eval.evaluation.run_refined ^
  --examples-dir data/examples ^
  --results-dir results
```

The refined evaluation writes `_refined.csv` summaries for direct comparison against the original generation pass.

## Included Results

`results/result_csv/` contains compact CSV summaries from the thesis experiments. The full generated videos and intermediate arrays are excluded because they are large generated artifacts.

The thesis reports the following aggregate trends over 10 examples:

- anatomical validity improved from 77.33% to 99.50%
- average pose-level SSIM improved across all three target poses
- temporal smoothness nearly doubled
- CLIP alignment remained broadly stable
- strict pose ordering accuracy remained difficult and did not improve

## Notes on Data and Licensing

This repository contains code and small result summaries only. It does not redistribute the full PoseScript dataset, AMASS data, SMPL body models, Sora outputs, or private API credentials.

If you use PoseScript-derived data, follow the official PoseScript, AMASS, and SMPL license terms. The official PoseScript repository is distributed under CC BY-NC-SA 4.0 at the time this README was written.

## Citation

If you use the PoseScript data or captioning pipeline, cite PoseScript:

```bibtex
@inproceedings{delmas2022posescript,
  title={{PoseScript: 3D Human Poses from Natural Language}},
  author={{Delmas, Ginger and Weinzaepfel, Philippe and Lucas, Thomas and Moreno-Noguer, Francesc and Rogez, Grégory}},
  booktitle={{ECCV}},
  year={2022}
}
```

