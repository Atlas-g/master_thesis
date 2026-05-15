"""Create pose-sequence examples and optionally refine prompts with a chat API."""

import argparse
import itertools
import os
import random
import shutil
from pathlib import Path
from typing import List, Optional, Set, Tuple

import requests


DEFAULT_MODEL = "Qwen/Qwen2.5-VL-72B-Instruct"
DEFAULT_URL = "https://chat.illinois.edu/api/chat-api/chat"


def collect_pose_ids(src_dir: Path) -> List[str]:
    png_ids = {p.stem for p in src_dir.glob("*.png")}
    txt_ids = {p.stem for p in src_dir.glob("*.txt") if p.name != "prompt.txt"}
    return sorted(png_ids & txt_ids, key=lambda x: int(x) if x.isdigit() else x)


def read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="replace")


def sample_unique_ordered_triples(ids: List[str], k: int, seed: Optional[int] = None) -> List[Tuple[str, str, str]]:
    rng = random.Random(seed)
    max_examples = len(ids) * (len(ids) - 1) * (len(ids) - 2)
    if k > max_examples:
        raise ValueError(f"Requested {k} examples, but only {max_examples} possible.")

    if max_examples <= 200_000:
        triples = list(itertools.permutations(ids, 3))
        rng.shuffle(triples)
        return triples[:k]

    chosen: Set[Tuple[str, str, str]] = set()
    result: List[Tuple[str, str, str]] = []
    while len(result) < k:
        triple = tuple(rng.sample(ids, 3))
        if triple not in chosen:
            chosen.add(triple)
            result.append(triple)
    return result


def refine_with_chat_api(prompt: str, api_url: str, api_key: str, model: str) -> str:
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": "You are a helpful AI assistant. Follow instructions carefully."},
            {"role": "user", "content": prompt},
        ],
        "api_key": api_key,
        "course_name": "pose",
        "stream": True,
        "temperature": 0.1,
        "retrieval_only": False,
    }
    response = requests.post(
        api_url,
        headers={"Content-Type": "application/json"},
        json=payload,
        timeout=120,
    )
    response.raise_for_status()
    return "".join(chunk.decode() for chunk in response.iter_lines() if chunk).strip()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build example folders from pose image/text pairs.")
    parser.add_argument("--src-dir", default="data/poses", help="Folder containing <id>.png, <id>.txt, and prompt.txt.")
    parser.add_argument("--out-dir", default="data/examples", help="Output folder for example*/ directories.")
    parser.add_argument("--num-examples", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--api-url", default=os.getenv("CHAT_API_URL", DEFAULT_URL))
    parser.add_argument("--api-key", default=os.getenv("CHAT_API_KEY"))
    parser.add_argument("--model", default=os.getenv("CHAT_API_MODEL", DEFAULT_MODEL))
    parser.add_argument("--dry-run", action="store_true", help="Write concatenated prompts without calling the chat API.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    src_dir = Path(args.src_dir).resolve()
    out_dir = Path(args.out_dir).resolve()
    prompt_path = src_dir / "prompt.txt"

    if not prompt_path.exists():
        raise FileNotFoundError(f"Missing prompt template: {prompt_path}")
    if not args.dry_run and not args.api_key:
        raise RuntimeError("Set CHAT_API_KEY or pass --api-key, or use --dry-run.")

    ids = collect_pose_ids(src_dir)
    if len(ids) < 3:
        raise ValueError("Need at least 3 pose image/text pairs.")

    out_dir.mkdir(parents=True, exist_ok=True)
    triples = sample_unique_ordered_triples(ids, args.num_examples, seed=args.seed)
    prompt_text = read_text(prompt_path).rstrip()

    for i, (id1, id2, id3) in enumerate(triples, start=1):
        ex_dir = out_dir / f"example{i}"
        ex_dir.mkdir(parents=True, exist_ok=False)

        shutil.copy2(src_dir / f"{id1}.png", ex_dir / "pose1.png")
        shutil.copy2(src_dir / f"{id2}.png", ex_dir / "pose2.png")
        shutil.copy2(src_dir / f"{id3}.png", ex_dir / "pose3.png")

        pose_text = "\n".join(
            [
                prompt_text,
                read_text(src_dir / f"{id1}.txt").rstrip(),
                read_text(src_dir / f"{id2}.txt").rstrip(),
                read_text(src_dir / f"{id3}.txt").rstrip(),
            ]
        ).rstrip()

        output = pose_text if args.dry_run else refine_with_chat_api(pose_text, args.api_url, args.api_key, args.model)
        (ex_dir / "modified_text.txt").write_text(output + "\n", encoding="utf-8")

    print(f"Created {len(triples)} examples in {out_dir}")
    print(f"Pose IDs found: {len(ids)}")


if __name__ == "__main__":
    main()
