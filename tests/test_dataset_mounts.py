"""Read provider CSVs through data-volume links and verify their contents."""

import hashlib
import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from src.dataset_preparation import locate_raw_sources, raw_source_paths


def link_directory(target, link):
    if os.name == 'nt':
        from _winapi import CreateJunction

        CreateJunction(str(target), str(link))
    else:
        link.symlink_to(target, target_is_directory=True)


class DatasetMountTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        self.volume = self.root / 'volume'
        self.volume.mkdir()
        self.raw = self.volume / 'provider.csv'
        self.raw.write_bytes(b'v,label\n1,A\n')
        self.source = {
            'filename': 'sample.csv',
            'bytes': self.raw.stat().st_size,
            'sha256': hashlib.sha256(self.raw.read_bytes()).hexdigest(),
        }
        self.recipe = {'name': 'CIC-UNSW-NB15', 'source_files': [self.source]}

    def test_mounted_provider_directory_is_hash_checked(self):
        dataset = self.root / 'dataset'
        dataset.mkdir()
        link_directory(self.volume, dataset / 'CIC-UNSW-NB15')
        self.raw.rename(self.volume / 'sample.csv')
        source = locate_raw_sources(self.recipe, dataset)[0]['path']
        self.assertEqual(source, dataset / 'CIC-UNSW-NB15' / 'sample.csv')
        (self.volume / 'sample.csv').write_bytes(b'v,label\n2,A\n')
        with self.assertRaisesRegex(ValueError, 'SHA256'):
            locate_raw_sources(self.recipe, dataset)

    def test_whole_dataset_mount_preserves_documented_missing_paths(self):
        dataset = self.root / 'dataset'
        link_directory(self.volume, dataset)
        paths = raw_source_paths('CIC-UNSW-NB15', dataset)
        self.assertEqual(paths, (dataset / 'CIC-UNSW-NB15' / 'CICFlowMeter_out.csv',))

    def test_individual_link_preserves_documented_filename(self):
        dataset = self.root / 'dataset'
        directory = dataset / 'CIC-UNSW-NB15'
        directory.mkdir(parents=True)
        csv = directory / 'sample.csv'
        try:
            csv.symlink_to(self.raw)
        except OSError as error:
            if getattr(error, 'winerror', None) == 1314:
                self.skipTest('Windows file symlinks require Developer Mode or symlink privileges')
            raise
        source = locate_raw_sources(self.recipe, dataset)[0]['path']
        self.assertEqual(source.name, 'sample.csv')
        self.assertTrue(source.samefile(self.raw))
