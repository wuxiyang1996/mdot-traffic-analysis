import tempfile
import unittest
from pathlib import Path

from .evidence import SourceStore
from .prepare import digest


class BoundDatasetTests(unittest.TestCase):
    def test_new_dataset_artifact_cannot_fall_back_to_archived_ledger(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);current=root/'current.csv';old=root/'archive.csv'
            current.write_text('new session\n');old.write_text('old session\n')
            store=SourceStore.__new__(SourceStore);store.root=root
            store.source={'artifacts':{'speeds':{'path':'current.csv','sha256':digest(current)}}}
            self.assertEqual(store.artifact_path('speeds','archive.csv'),current)
            current.write_text('changed current session\n')
            with self.assertRaisesRegex(ValueError,'checksum mismatch'):
                store.artifact_path('speeds','archive.csv')

    def test_bound_artifact_outside_dataset_root_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);inside=root/'inside';inside.mkdir();outside=root/'outside.csv';outside.write_text('x')
            store=SourceStore.__new__(SourceStore);store.root=inside
            store.source={'artifacts':{'pose':{'path':'../outside.csv','sha256':digest(outside)}}}
            with self.assertRaises(ValueError):store.artifact_path('pose','unused.csv')


if __name__=='__main__':unittest.main()
