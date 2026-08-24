import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from my_test_scene import detection_metrics as dm


def parse_args():
    p = argparse.ArgumentParser(description='Create presentation-friendly detection metric summaries.')
    p.add_argument('--gt', required=True)
    p.add_argument('--pred', required=True)
    p.add_argument('--name', required=True, help='Short model name, e.g. 3k, 30k, 50k')
    p.add_argument('--out-dir', required=True)
    p.add_argument('--iou', type=float, default=0.50)
    p.add_argument('--all-gt-frames', action='store_true')
    return p.parse_args()


def main():
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    gts, obj_ids, image_key_to_name = dm.load_gt(args.gt)
    preds = dm.load_predictions(args.pred)
    allowed_keys = set(image_key_to_name)
    if args.all_gt_frames:
        frame_keys = set(gts) & allowed_keys
    else:
        frame_keys = set(preds) & allowed_keys

    per_obj, details = dm.evaluate_at_iou(gts, preds, frame_keys, obj_ids, args.iou)
    thresholds = [round(0.50 + i * 0.05, 2) for i in range(10)]
    aps = dm.mean_ap(gts, preds, frame_keys, obj_ids, thresholds)

    rows = []
    total = {'gt': 0, 'pred': 0, 'tp': 0, 'fp': 0, 'fn': 0}
    all_ious = []
    for obj_id in sorted(per_obj):
        s = per_obj[obj_id]
        if s['gt'] == 0 and s['pred'] == 0:
            continue
        precision = s['tp'] / max(s['tp'] + s['fp'], 1)
        recall = s['tp'] / max(s['tp'] + s['fn'], 1)
        f1 = 2 * precision * recall / max(precision + recall, 1e-12)
        mean_iou = sum(s['ious']) / len(s['ious']) if s['ious'] else 0.0
        ap50 = dm.ap_for_class(gts, preds, frame_keys, obj_id, 0.50)
        row = {
            'obj_id': obj_id,
            'gt': s['gt'],
            'pred': s['pred'],
            'tp': s['tp'],
            'fp': s['fp'],
            'fn': s['fn'],
            'precision': precision,
            'recall': recall,
            'f1': f1,
            'mean_iou': mean_iou,
            'ap50': 0.0 if ap50 is None else ap50,
        }
        rows.append(row)
        for k in total:
            total[k] += s[k]
        all_ious.extend(s['ious'])

    total_precision = total['tp'] / max(total['tp'] + total['fp'], 1)
    total_recall = total['tp'] / max(total['tp'] + total['fn'], 1)
    total_f1 = 2 * total_precision * total_recall / max(total_precision + total_recall, 1e-12)
    total_mean_iou = sum(all_ious) / len(all_ious) if all_ious else 0.0

    summary = {
        'name': args.name,
        'frames': len(frame_keys),
        'gt': total['gt'],
        'pred': total['pred'],
        'tp': total['tp'],
        'fp': total['fp'],
        'fn': total['fn'],
        'precision': total_precision,
        'recall': total_recall,
        'f1': total_f1,
        'mean_iou': total_mean_iou,
        'map50': aps.get(0.50, 0.0),
        'map50_95': sum(aps.values()) / len(aps) if aps else 0.0,
    }

    prefix = out_dir / args.name
    with (prefix.with_suffix('.summary.json')).open('w') as f:
        json.dump({'summary': summary, 'per_object': rows, 'aps': aps, 'details': details}, f, indent=2)

    with (prefix.with_suffix('.per_object.csv')).open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else ['obj_id'])
        writer.writeheader()
        writer.writerows(rows)

    md = []
    md.append(f'# Detection Metrics - {args.name}')
    md.append('')
    md.append(f'- Frames evaluated: {summary["frames"]}')
    md.append(f'- GT boxes: {summary["gt"]}')
    md.append(f'- Predicted boxes: {summary["pred"]}')
    md.append(f'- TP / FP / FN: {summary["tp"]} / {summary["fp"]} / {summary["fn"]}')
    md.append(f'- Precision: {summary["precision"]:.4f}')
    md.append(f'- Recall: {summary["recall"]:.4f}')
    md.append(f'- F1: {summary["f1"]:.4f}')
    md.append(f'- mAP@50: {summary["map50"]:.4f}')
    md.append(f'- mAP@50:95: {summary["map50_95"]:.4f}')
    md.append('')
    md.append('| obj_id | gt | pred | tp | fp | fn | precision | recall | AP50 |')
    md.append('|---:|---:|---:|---:|---:|---:|---:|---:|---:|')
    for r in rows:
        md.append(f'| {r["obj_id"]} | {r["gt"]} | {r["pred"]} | {r["tp"]} | {r["fp"]} | {r["fn"]} | {r["precision"]:.3f} | {r["recall"]:.3f} | {r["ap50"]:.3f} |')
    (prefix.with_suffix('.summary.md')).write_text('\n'.join(md))

    labels = [str(r['obj_id']) for r in rows]
    if rows:
        x = range(len(rows))
        fig, ax = plt.subplots(figsize=(10, 5))
        ax.bar([i - 0.25 for i in x], [r['tp'] for r in rows], width=0.25, label='TP')
        ax.bar(x, [r['fp'] for r in rows], width=0.25, label='FP')
        ax.bar([i + 0.25 for i in x], [r['fn'] for r in rows], width=0.25, label='FN')
        ax.set_xticks(list(x))
        ax.set_xticklabels(labels)
        ax.set_xlabel('Object ID')
        ax.set_ylabel('Count')
        ax.set_title(f'TP / FP / FN by Object - {args.name}')
        ax.legend()
        ax.grid(axis='y', alpha=0.25)
        fig.tight_layout()
        fig.savefig(prefix.with_suffix('.tp_fp_fn.png'), dpi=180)
        plt.close(fig)

        fig, ax = plt.subplots(figsize=(10, 5))
        ax.bar([i - 0.2 for i in x], [r['precision'] for r in rows], width=0.4, label='Precision')
        ax.bar([i + 0.2 for i in x], [r['recall'] for r in rows], width=0.4, label='Recall')
        ax.set_ylim(0, 1.05)
        ax.set_xticks(list(x))
        ax.set_xticklabels(labels)
        ax.set_xlabel('Object ID')
        ax.set_ylabel('Score')
        ax.set_title(f'Precision / Recall by Object - {args.name}')
        ax.legend()
        ax.grid(axis='y', alpha=0.25)
        fig.tight_layout()
        fig.savefig(prefix.with_suffix('.precision_recall.png'), dpi=180)
        plt.close(fig)

    print('Saved:')
    print(prefix.with_suffix('.summary.json'))
    print(prefix.with_suffix('.summary.md'))
    print(prefix.with_suffix('.per_object.csv'))
    if rows:
        print(prefix.with_suffix('.tp_fp_fn.png'))
        print(prefix.with_suffix('.precision_recall.png'))


if __name__ == '__main__':
    main()
