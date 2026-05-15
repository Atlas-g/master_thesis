import argparse
import os
import time
from pathlib import Path

from .methods.anatomical_validity_refined import (
    AnatomicalValidityRefinedConfig,
    evaluate_all_examples_anatomical_refined,
)
from .methods.clip_alignment_refined import (
    ClipAlignRefinedConfig,
    evaluate_all_examples_refined as evaluate_all_examples_clip_refined,
)
from .methods.image_level_similarity_refined import (
    ImageSimilarityRefinedConfig,
    evaluate_all_examples_image_similarity_refined,
)
from .methods.pose_ordering_refined import (
    PoseOrderingRefinedConfig,
    evaluate_all_examples_pose_ordering_refined,
)
from .methods.temporal_smoothness_refined import (
    TemporalSmoothnessRefinedConfig,
    evaluate_all_examples_temporal_refined,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate refined text-to-video outputs against refined prompts."
    )
    parser.add_argument("--examples-dir", default="data/examples", help="Folder containing example*/ directories.")
    parser.add_argument("--results-dir", default="results", help="Folder for evaluation artifacts.")
    parser.add_argument("--clip-model", default="openai/clip-vit-base-patch32", help="CLIP model name or local path.")
    parser.add_argument("--local-files-only", action="store_true", help="Load CLIP from local files only.")
    parser.add_argument("--video-name", default="new_video.mp4", help="Refined generated video filename.")
    parser.add_argument("--text-name", default="refined_text.txt", help="Refined prompt filename.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    t0 = time.time()
    examples_dir = Path(args.examples_dir).resolve()
    results_dir = Path(args.results_dir).resolve()
    results_dir.mkdir(parents=True, exist_ok=True)

    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"

    clip_cfg = ClipAlignRefinedConfig(
        clip_name=args.clip_model,
        sample_fps=6.0,
        batch_size=8,
        local_files_only=args.local_files_only,
    )
    evaluate_all_examples_clip_refined(
        project_root=str(examples_dir),
        results_root=str(results_dir),
        example_glob="example*",
        video_name=args.video_name,
        text_name=args.text_name,
        cfg=clip_cfg,
    )

    ts_cfg = TemporalSmoothnessRefinedConfig(sample_fps=15.0, video_name=args.video_name)
    evaluate_all_examples_temporal_refined(
        project_root=str(examples_dir),
        results_root=str(results_dir),
        example_glob="example*",
        cfg=ts_cfg,
        numeric_sort=True,
        numeric_only=True,
    )

    ssim_cfg = ImageSimilarityRefinedConfig(sample_fps=6.0, video_name=args.video_name)
    evaluate_all_examples_image_similarity_refined(project_root=str(examples_dir), results_root=str(results_dir), cfg=ssim_cfg)

    order_cfg = PoseOrderingRefinedConfig(sample_fps=6.0, ambiguous_margin=0.03, video_name=args.video_name)
    evaluate_all_examples_pose_ordering_refined(project_root=str(examples_dir), results_root=str(results_dir), cfg=order_cfg)

    anat_cfg = AnatomicalValidityRefinedConfig(sample_fps=6.0, video_name=args.video_name)
    evaluate_all_examples_anatomical_refined(project_root=str(examples_dir), results_root=str(results_dir), cfg=anat_cfg)

    print(f"[DONE] refined evaluation finished in {time.time() - t0:.2f}s")


if __name__ == "__main__":
    main()
