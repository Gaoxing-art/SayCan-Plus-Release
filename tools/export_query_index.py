"""Export one browseable row per IntentVideo query from the original annotations."""
import argparse
import csv
from pathlib import Path
import sys

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from core.data_preparation.benchmark import _video, read
from core.evaluation import official_evaluator
from core.preparation import staged_directory


SPLITS = {'train': 'train', 'val': 'validation', 'test': 'test'}
SOURCES = {'ego4D': 'Ego4D', 'epic-kitchen': 'EPIC-KITCHENS', 'hd-epic': 'HD-EPIC'}
FIELDS = ['intention', 'task_id', 'query_id', 'query_time_s', 'scene', 'source', 'video_path']


def export(root, output):
    schema = official_evaluator.build_label_schema(root / 'labels.json')
    tasks = read(root / 'tasks.json')['results']
    with (root / 'queries.csv').open(encoding='utf-8-sig', newline='') as stream:
        scenes = {}
        for row in csv.DictReader(stream):
            key = (int(row['task_id']), int(row['query_id']))
            if key in scenes:
                raise ValueError(f'Duplicate query in queries.csv: {key}')
            scenes[key] = row

    by_split = {split: [] for split in SPLITS.values()}
    for task in sorted(tasks, key=lambda task: task['task_id']):
        task_id = task['task_id']
        video = _video(task, read(root / task['data_meta_path']), None)
        queries, _, _ = official_evaluator.parse_annotations(
            [root / task['annotation_path']], schema, {task_id: video}, False, [])
        split = task['split'].lower()
        path = task['video_path']
        for query in sorted(queries, key=lambda query: int(query.query_id)):
            query_id = int(query.query_id)
            scene = scenes.pop((task_id, query_id))
            if scene['split'].lower() != split:
                raise ValueError(f'Split mismatch for task {task_id} query {query_id}')
            by_split[SPLITS[split]].append({
                'intention': query.query_text, 'task_id': task_id, 'query_id': query_id,
                'query_time_s': query.query_timestamp, 'scene': scene['scene'],
                'source': SOURCES[Path(path).parts[1]], 'video_path': path,
            })
    if scenes:
        raise ValueError(f'{len(scenes)} indexed queries were missing from the annotations')
    with staged_directory(output) as stage:
        for split, rows in by_split.items():
            with (stage / f'{split}.csv').open('w', encoding='utf-8', newline='') as stream:
                writer = csv.DictWriter(stream, fieldnames=FIELDS, lineterminator='\n')
                writer.writeheader()
                writer.writerows(rows)
    return {split: len(rows) for split, rows in by_split.items()}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--benchmark-root', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    print(export(args.benchmark_root, args.output))
