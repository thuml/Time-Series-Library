import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
import pandas as pd

from data_provider.data_factory import data_provider
from data_provider.data_loader import Dataset_Custom, Dataset_ETT_hour, Dataset_ETT_minute
from utils.timefeatures import time_features


# Each target is its original row number so that repeated observations are detectable.
CASES = {
    Dataset_ETT_hour: ('h', (0, 8640, 11520, 14400)),
    Dataset_ETT_minute: ('15min', (0, 34560, 46080, 57600)),
    Dataset_Custom: ('h', (0, 702, 803, 1003)),
}


class TestImputationSplit(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        root = TemporaryDirectory()
        cls.addClassCleanup(root.cleanup)
        cls.root = Path(root.name)
        for loader, (freq, bounds) in CASES.items():
            dates = pd.date_range('2020-01-01', periods=bounds[-1], freq=freq)
            frame = pd.DataFrame({'date': dates, 'OT': np.arange(len(dates))})
            frame.to_csv(cls.root / (loader.__name__ + '.csv'), index=False)

    def dataset(self, loader, flag, split=None, seq_len=96, task='imputation', pred_len=0, timeenc=1):
        args = SimpleNamespace(task_name=task, augmentation_ratio=0)
        if split is not None:
            args.imputation_split = split
        return loader(args, root_path=self.root, data_path=loader.__name__ + '.csv',
                      flag=flag, size=[seq_len, 0, pred_len], timeenc=timeenc, freq=CASES[loader][0])

    def test_strict_windows_cover_only_their_own_split(self):
        for loader, (freq, bounds) in CASES.items():
            dates = pd.date_range('2020-01-01', periods=bounds[-1], freq=freq)
            for flag, start, end in zip(('train', 'val', 'test'), bounds, bounds[1:]):
                with self.subTest(loader=loader.__name__, flag=flag):
                    ds = self.dataset(loader, flag, 'strict')
                    self.assertEqual(len(ds), end - start - 96 + 1)
                    self.assertEqual(ds.scaler.n_samples_seen_, bounds[1])
                    self.assertAlmostEqual(ds.scaler.mean_[0], (bounds[1] - 1) / 2)
                    np.testing.assert_allclose(ds.inverse_transform(ds.data_x)[:, 0],
                                               np.arange(start, end), atol=1e-8)
                    np.testing.assert_array_equal(ds.data_x, ds.data_y)
                    for i in (0, len(ds) - 1):
                        x, _, x_mark, _ = ds[i]
                        rows = slice(start + i, start + i + 96)
                        np.testing.assert_allclose(ds.inverse_transform(x)[:, 0],
                                                   np.arange(rows.start, rows.stop), atol=1e-8)
                        np.testing.assert_allclose(x_mark, time_features(dates[rows], freq).T)

    def test_default_and_legacy_keep_the_lookback(self):
        for loader, (_, bounds) in CASES.items():
            for flag, start, end in zip(('val', 'test'), bounds[1:], bounds[2:]):
                with self.subTest(loader=loader.__name__, flag=flag):
                    default = self.dataset(loader, flag)
                    legacy = self.dataset(loader, flag, 'legacy')
                    self.assertEqual(len(default), end - start + 1)
                    self.assertEqual(len(legacy), len(default))
                    np.testing.assert_allclose(default.inverse_transform(default[0][0])[:, 0],
                                               np.arange(start - 96, start))
                    np.testing.assert_array_equal(default.data_x, legacy.data_x)
                    np.testing.assert_array_equal(default.data_stamp, legacy.data_stamp)

    def test_calendar_features_follow_the_same_split(self):
        for loader in CASES:
            with self.subTest(loader=loader.__name__):
                default = self.dataset(loader, 'val', timeenc=0)
                strict = self.dataset(loader, 'val', 'strict', timeenc=0)
                np.testing.assert_array_equal(strict.data_stamp, default.data_stamp[96:])

    def test_forecasting_keeps_history_before_the_first_target(self):
        for task in ('long_term_forecast', 'short_term_forecast'):
            for loader, (_, bounds) in CASES.items():
                for flag, start in zip(('val', 'test'), bounds[1:3]):
                    with self.subTest(task=task, loader=loader.__name__, flag=flag):
                        ds = self.dataset(loader, flag, 'strict', task=task, seq_len=24, pred_len=12)
                        x, y, _, _ = ds[0]
                        np.testing.assert_allclose(ds.inverse_transform(x)[:, 0],
                                                   np.arange(start - 24, start))
                        np.testing.assert_allclose(ds.inverse_transform(y)[:, 0],
                                                   np.arange(start, start + 12))

    def test_strict_split_must_fit_at_least_one_window(self):
        # The 1003-row custom series has 101 validation rows after rounding.
        ds = self.dataset(Dataset_Custom, 'val', 'strict', seq_len=101)
        self.assertEqual(len(ds), 1)
        with self.assertRaises(ValueError):
            self.dataset(Dataset_Custom, 'val', 'strict', seq_len=102)

    def test_invalid_imputation_options(self):
        with self.assertRaisesRegex(ValueError, 'imputation_split'):
            self.dataset(Dataset_Custom, 'test', 'strcit')
        for length in (0, -1):
            with self.subTest(seq_len=length), self.assertRaisesRegex(ValueError, 'seq_len'):
                self.dataset(Dataset_Custom, 'test', 'strict', seq_len=length)
        with self.assertRaisesRegex(ValueError, 'pred_len=0'):
            self.dataset(Dataset_Custom, 'test', 'strict', pred_len=12)

    def test_strict_rejects_duplicate_or_unordered_timestamps_at_a_boundary(self):
        args = SimpleNamespace(task_name='imputation', imputation_split='strict', augmentation_ratio=0)
        for offset in (0, -1):
            with self.subTest(offset=offset):
                frame = pd.DataFrame({'date': pd.date_range('2020-01-01', periods=100, freq='h'),
                                      'OT': np.arange(100)})
                frame.loc[70, 'date'] = frame.loc[69, 'date'] + pd.Timedelta(minutes=offset)
                frame.to_csv(self.root / 'invalid.csv', index=False)
                with self.assertRaisesRegex(ValueError, 'timestamps'):
                    Dataset_Custom(args, self.root, flag='val', size=[10, 0, 0],
                                   data_path='invalid.csv', timeenc=1)

    def test_strict_rejects_unsupported_datasets(self):
        args = SimpleNamespace(task_name='imputation', imputation_split='strict', data='m4')
        with self.assertRaisesRegex(ValueError, 'ETT and custom'):
            data_provider(args, 'train')


if __name__ == '__main__':
    unittest.main()
