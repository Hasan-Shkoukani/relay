"""Read saved detector results; derive chart values from confusion counts."""
import json
from pathlib import Path

REPORT = Path(__file__).parent / 'report_eval/dentra_training/colab_results_v2/comparison.json'


def evaluation_data():
    report = json.loads(REPORT.read_text())
    models = []
    for name, model in report['models'].items():
        classes = {}
        for cls, counts in model['classes'].items():
            tp, fp, fn, tn = (counts[k] for k in ('tp', 'fp', 'fn', 'tn'))
            total = tp + fp + fn + tn
            if total != report['images']:
                raise ValueError('Confusion counts do not match test image count.')
            classes[cls] = {
                'accuracy': (tp + tn) / total,
                'precision': tp / (tp + fp) if tp + fp else 0,
                'recall': tp / (tp + fn) if tp + fn else 0,
                'f1': 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0,
            }
        overall = {metric: sum(c[metric] for c in classes.values()) / len(classes)
                   for metric in ('accuracy', 'precision', 'recall', 'f1')}
        rows = model['predictions']
        if len(rows) != report['images']:
            raise ValueError('Prediction count does not match test image count.')
        overall['exact_match'] = sum(set(r['truth']) == set(r['predicted']) for r in rows) / len(rows)
        overall['latency'] = model['ms_per_image']
        models.append({'name': name, 'classes': classes, 'overall': overall})
    return {'images': report['images'], 'confidence': report['confidence'],
            'classes': list(models[0]['classes']), 'models': models}
