"""Pinned dataset download, resume and offline verification without network access."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from tools.download_dataset import SMOKE_LABELS, SMOKE_TASK_IDS, download


class DatasetDownload(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(); self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name); self.destination = self.root/'dataset'
        self.config = self.root/'dataset.json'; self.calls = []
        self.files = {name: b'fixture\n' for name in ['tasks.json','queries.csv','videos.csv',
            'labels.json','annotation_provenance/manifest.json','annotation_provenance/task_0001.json',
            'annotations/task_0001.json','data_meta/task_0001.json','videos/example.mp4']}
        self.pin()

    def pin(self):
        manifest = dict(schema_version=1, files={name:dict(bytes=len(data),
            sha256=hashlib.sha256(data).hexdigest()) for name,data in self.files.items() if name!='checksums.json'})
        self.files['checksums.json'] = json.dumps(manifest).encode()
        self.config.write_text(json.dumps(dict(repo_id='fixture/IntentVideo', revision='a'*40,
            checksums_sha256=hashlib.sha256(self.files['checksums.json']).hexdigest())))

    def fetch(self, config, root, names):
        self.assertEqual(config['revision'], 'a'*40)
        self.calls.append(list(names))
        for name in names:
            path = root/name; path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(self.files[name])

    def test_metadata_default_preserves_hf_paths_and_offline_rerun_never_downloads(self):
        result = download(self.config, self.destination, fetcher=self.fetch)
        self.assertEqual(result['status'], 'VERIFIED')
        self.assertTrue((self.destination/'annotations/task_0001.json').is_file())
        self.assertFalse((self.destination/'videos/example.mp4').exists())
        calls = list(self.calls)
        result = download(self.config, self.destination, verify_only=True, fetcher=self.fetch)
        self.assertEqual(self.calls, calls); self.assertEqual(result['downloaded_files'], 0)
        download(self.config, self.destination, include_videos=True, fetcher=self.fetch)
        self.assertEqual(self.calls[-1], ['videos/example.mp4'])

    def test_task_subset_fetches_the_referenced_files_and_can_verify_offline(self):
        task = dict(task_id=1, split='train', annotation_path='annotations/task_0001.json',
                    data_meta_path='data_meta/task_0001.json', video_path='videos/example.mp4')
        self.files['tasks.json'] = json.dumps({'results': [task]}).encode()
        self.files['annotation_provenance/manifest.json'] = json.dumps(
            {'tasks': [{'task_id': 1, 'path': 'task_0001.json'}]}).encode()
        self.files['videos/unrelated.mp4'] = b'another task'
        self.pin()
        result = download(self.config, self.destination, task_ids=[1], include_videos=True, fetcher=self.fetch)
        self.assertEqual(result['task_ids'], [1])
        self.assertFalse((self.destination / 'videos/unrelated.mp4').exists())
        self.assertTrue((self.destination / 'videos/example.mp4').is_file())
        offline = download(self.config, self.destination, task_ids=[1], include_videos=True, verify_only=True)
        self.assertEqual(offline['downloaded_files'], 0)
        with self.assertRaisesRegex(ValueError, 'Unknown task'):
            download(self.config, self.destination, task_ids=[2], verify_only=True)

    def test_smoke_bundle_selects_its_seven_videos_and_checks_the_cache(self):
        tasks, origins = [], []
        for tid in SMOKE_TASK_IDS:
            train = tid in (70, 73, 82, 119)
            row = dict(task_id=tid, split='train' if train else 'test',
                       annotation_path=f'annotations/{tid}.json', data_meta_path=f'data_meta/{tid}.json',
                       video_path=f'videos/{tid}.mp4')
            tasks.append(row)
            for key in ('annotation_path', 'data_meta_path', 'video_path'):
                self.files[row[key]] = b'fixture'
            if train:
                origins.append(dict(task_id=tid, path=f'{tid}.json'))
                self.files[f'annotation_provenance/{tid}.json'] = b'fixture'
        self.files['tasks.json'] = json.dumps(tasks).encode()
        self.files['annotation_provenance/manifest.json'] = json.dumps({'tasks': origins}).encode()
        self.files[SMOKE_LABELS] = b'[]'
        image = 'smoke/a100-7/image_cache/example.png'
        self.files[image] = b'cached pixels'
        self.pin()
        download(self.config, self.destination, fetcher=self.fetch)
        self.assertFalse((self.destination / image).exists())
        receipt = download(self.config, self.destination, include_smoke_cache=True, fetcher=self.fetch)
        self.assertEqual(receipt['task_ids'], list(SMOKE_TASK_IDS))
        self.assertTrue((self.destination / image).is_file())
        self.assertFalse((self.destination / 'videos/example.mp4').exists())
        with self.assertRaisesRegex(ValueError, 'exactly the seven'):
            download(self.config, self.destination, include_smoke_cache=True, task_ids=[70])
        (self.destination / image).write_bytes(b'changed')
        with self.assertRaisesRegex(ValueError, 'Existing dataset file differs'):
            download(self.config, self.destination, include_smoke_cache=True, verify_only=True)

    def test_interrupted_download_resumes_only_missing_files(self):
        def interrupt(config, root, names):
            self.fetch(config, root, names[:1])
            if names != ['checksums.json']: raise ConnectionError('interrupted')
        with self.assertRaises(ConnectionError):
            download(self.config, self.destination, fetcher=interrupt)
        existing = {p.relative_to(self.destination).as_posix() for p in self.destination.rglob('*') if p.is_file()}
        download(self.config, self.destination, fetcher=self.fetch)
        self.assertTrue(existing.isdisjoint(self.calls[-1]))

    def test_corrupt_existing_files_are_not_silently_replaced(self):
        download(self.config, self.destination, fetcher=self.fetch)
        path = self.destination/'labels.json'; path.write_bytes(b'locally edited')
        calls = list(self.calls)
        with self.assertRaisesRegex(ValueError, 'Existing dataset file differs'):
            download(self.config, self.destination, fetcher=self.fetch)
        self.assertEqual(self.calls, calls); self.assertEqual(path.read_bytes(), b'locally edited')

    def test_wrong_manifest_and_unsafe_paths_fail_before_dataset_fetch(self):
        config = json.loads(self.config.read_text()); config['checksums_sha256'] = '0'*64
        self.config.write_text(json.dumps(config))
        with self.assertRaisesRegex(ValueError, 'checksums.json differs'):
            download(self.config, self.destination, fetcher=self.fetch)
        self.assertEqual(self.calls, [['checksums.json']])
        self.files['../escape.json'] = b'bad'; self.pin()
        with self.assertRaisesRegex(ValueError, 'Unsafe dataset path'):
            download(self.config, self.root/'another', fetcher=self.fetch)
        self.assertEqual(self.calls[-1], ['checksums.json'])
        self.assertFalse((self.root/'escape.json').exists())

    def test_corrupt_download_is_detected_and_verification_needs_no_hf_client(self):
        def corrupt(config, root, names):
            self.fetch(config, root, names)
            if 'labels.json' in names: (root/'labels.json').write_bytes(b'bad')
        with self.assertRaisesRegex(ValueError, 'failed verification'):
            download(self.config, self.destination, fetcher=corrupt)
        with self.assertRaises(FileNotFoundError):
            download(self.config, self.root/'missing', verify_only=True,
                     fetcher=lambda *_: self.fail('network called'))
