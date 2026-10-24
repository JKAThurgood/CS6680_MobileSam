#!/usr/bin/env python3
"""CPU MobileSAM / Oxford Pets benchmark.
Run from your MobileSAM folder:
  python benchmark.py --download --images 20 --clicks 1 --output baseline
  python benchmark.py --images 20 --clicks 1 3 5 --output click_experiment
Downloads the full Oxford Pets dataset (~800 MB compressed), not just the subset.
Uses test images, simulated foreground clicks, and ignores trimap boundary pixels.
No training. Not a reproduction of the paper's complete evaluation.
"""
import argparse
import csv
import hashlib
import json
import platform
import statistics
import time
from pathlib import Path


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--data', type=Path, default=Path('data'))
    p.add_argument('--checkpoint', type=Path, default=Path('weights/mobile_sam.pt'))
    p.add_argument('--download', action='store_true', help='Download Oxford Pets if missing')
    p.add_argument('--images', type=int, default=20)
    p.add_argument('--clicks', type=int, nargs='+', default=[1])
    p.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 2, 3, 4])
    p.add_argument('--subset-seed', type=int, default=42)
    p.add_argument('--threads', type=int, default=4)
    p.add_argument('--output', type=Path, default=Path('baseline'))
    p.add_argument('--save-examples', type=int, default=5, help='Number of images with overlay examples')
    a = p.parse_args()
    if a.images < 1 or min(a.clicks) < 1 or a.threads < 1 or not a.seeds or min(a.seeds) < 0:
        p.error('Images, clicks, and threads must be positive; seeds must be nonnegative.')
    return a


def iou(predicted, annotation):
    import numpy as np
    valid = annotation != 3
    truth = annotation == 1
    intersection = np.count_nonzero(predicted & truth & valid)
    union = np.count_nonzero((predicted | truth) & valid)
    return float(intersection / union) if union else 1.0


def sample_points(annotation, count, image_index, seed):
    import numpy as np
    y, x = np.where(annotation == 1)
    if len(y) < count:
        raise ValueError('Not enough foreground pixels to sample clicks.')
    rng = np.random.default_rng(np.random.SeedSequence([seed, image_index]))
    # Permutation makes 1/3/5-click conditions use nested points for fair comparisons.
    chosen = rng.permutation(len(y))[:count]
    return np.column_stack((x[chosen], y[chosen])).astype(np.float32)


def save_overlay(image, mask, points, path):
    import numpy as np
    from PIL import Image, ImageDraw
    overlay = image.copy()
    overlay[mask] = (0.55 * overlay[mask] + 0.45 * np.array([0, 220, 80])).astype(np.uint8)
    canvas = Image.fromarray(overlay)
    draw = ImageDraw.Draw(canvas)
    for x, y in points:
        draw.ellipse((x-4, y-4, x+4, y+4), fill='red', outline='white')
    canvas.save(path)


def main():
    args = parse_args()
    try:
        import numpy as np
        import torch
        import torchvision
        from torchvision.datasets import OxfordIIITPet
        from mobile_sam import sam_model_registry, SamPredictor
    except ImportError as e:
        raise SystemExit(f'Missing dependency: {e}\nActivate mobilesam-env, install MobileSAM with pip install -e ., and install timm pillow numpy.') from e
    if not args.checkpoint.is_file():
        raise SystemExit(f'Checkpoint missing: {args.checkpoint}\nRun from the MobileSAM folder or pass --checkpoint /path/to/mobile_sam.pt')
    args.output.mkdir(parents=True, exist_ok=True)
    if (args.output / 'results.csv').exists():
        raise SystemExit('This output already has results.csv. Choose a new --output folder to preserve earlier results.')
    torch.set_num_threads(args.threads)
    torch.manual_seed(0)
    print('Loading Oxford Pets test split (first download can take several minutes)...', flush=True)
    dataset = OxfordIIITPet(root=str(args.data), split='test', target_types='segmentation', download=args.download)
    if args.images > len(dataset):
        raise SystemExit(f'Only {len(dataset)} test images are available.')
    indices = np.random.default_rng(args.subset_seed).permutation(len(dataset))[:args.images]
    names = [line.split()[0] for line in (args.data / 'oxford-iiit-pet/annotations/test.txt').read_text().splitlines() if line.strip() and not line.startswith('#')]
    model = sam_model_registry['vit_t'](checkpoint=str(args.checkpoint))
    model.to('cpu').eval()
    predictor = SamPredictor(model)
    checkpoint_hash = hashlib.sha256(args.checkpoint.read_bytes()).hexdigest()
    config = {**vars(args), 'device': 'cpu', 'split': 'test', 'boundary_policy': 'ignore trimap label 3',
              'mask_selection': 'highest model-predicted score, not ground-truth IoU',
              'guidance': 'simulated foreground clicks using ground truth',
              'checkpoint_sha256': checkpoint_hash, 'python': platform.python_version(),
              'torch': torch.__version__, 'torchvision': torchvision.__version__,
              'numpy': np.__version__, 'selected_images': [names[int(i)] for i in indices],
              'timing': 'set_image plus predict; excludes loading/model startup; encoding reused across prompts'}
    (args.output / 'config.json').write_text(json.dumps(config, indent=2, default=str))
    rows = []
    fields = ['image', 'dataset_index', 'seed', 'click_count', 'iou', 'model_score', 'encode_seconds', 'predict_seconds', 'total_seconds', 'points_xy']
    print('Warming up CPU model...', flush=True)
    with torch.inference_mode():
        im, ann = dataset[int(indices[0])]
        arr = np.asarray(im.convert('RGB')).copy()
        predictor.set_image(arr)
        predictor.predict(point_coords=sample_points(np.asarray(ann), 1, int(indices[0]), args.seeds[0]), point_labels=np.ones(1, dtype=int), multimask_output=True)
        with (args.output / 'results.csv').open('w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            for position, index in enumerate(indices):
                index = int(index)
                image, annotation = dataset[index]
                image = np.asarray(image.convert('RGB')).copy()
                annotation = np.asarray(annotation)
                if image.shape[:2] != annotation.shape:
                    raise ValueError(f'Image/annotation size mismatch for {names[index]}')
                start = time.perf_counter()
                predictor.set_image(image)
                encode = time.perf_counter() - start
                for seed in args.seeds:
                    all_points = sample_points(annotation, max(args.clicks), index, seed)
                    for count in sorted(set(args.clicks)):
                        points = all_points[:count]
                        start = time.perf_counter()
                        masks, scores, _ = predictor.predict(point_coords=points, point_labels=np.ones(count, dtype=int), multimask_output=True)
                        predict = time.perf_counter() - start
                        best = int(np.argmax(scores))
                        mask = masks[best].astype(bool)
                        row = dict(image=names[index], dataset_index=index, seed=seed, click_count=count,
                                   iou=iou(mask, annotation), model_score=float(scores[best]),
                                   encode_seconds=encode, predict_seconds=predict, total_seconds=encode+predict,
                                   points_xy=json.dumps(points.astype(int).tolist()))
                        writer.writerow(row)
                        rows.append(row)
                        if position < args.save_examples and seed == args.seeds[0]:
                            save_overlay(image, mask, points, args.output / f'{names[index]}_{count}_clicks.png')
                f.flush()
                print(f'[{position+1}/{len(indices)}] {names[index]} complete', flush=True)
    summaries = []
    for count in sorted(set(args.clicks)):
        group = [r for r in rows if r['click_count'] == count]
        per_image = [statistics.mean(r['iou'] for r in group if r['dataset_index'] == int(i)) for i in indices]
        summary = {'click_count': count, 'images': len(indices), 'trials': len(group),
                   'mean_iou': statistics.mean(per_image),
                   'std_iou_across_image_means': statistics.stdev(per_image) if len(per_image) > 1 else 0.0,
                   'mean_encode_seconds': statistics.mean(r['encode_seconds'] for r in group),
                   'mean_predict_seconds': statistics.mean(r['predict_seconds'] for r in group),
                   'mean_total_seconds': statistics.mean(r['total_seconds'] for r in group)}
        summaries.append(summary)
        print(f"{count} clicks: mean IoU={summary['mean_iou']:.4f}; mean total={summary['mean_total_seconds']:.3f}s")
    (args.output / 'summary.json').write_text(json.dumps(summaries, indent=2))
    print(f'Results saved to {args.output.resolve()}')


if __name__ == '__main__':
    main()
