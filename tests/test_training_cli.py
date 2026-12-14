"""CPU training and held-out evaluation using disposable synthetic pairs."""
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from PIL import Image
import torch

from RGANet import split_path
from utils.validate import Metrics


class TrainingCLI(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.data = self.root / "dataset/suction-based-grasping-dataset/data"
        self.images = self.data / "color-input"
        self.images.mkdir(parents=True)
        (self.data / "label").mkdir()
        (self.data / "train-split.txt").write_text("a\nb\n")
        (self.data / "test-split.txt").write_text("c\n")

    def configure(self, options):
        with (self.root / "utils/configuration.py").open("a") as config:
            config.write(f"\nCONFIG.update({options})\n")

    def cli(self, *args):
        result = subprocess.run([sys.executable, "-B", "RGANet.py", *args],
                                cwd=self.root, capture_output=True, text=True, timeout=120,
                                env=dict(os.environ, CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1"))
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        return result.stdout

    def checkpoint(self, epoch):
        path, = (self.root / "checkpoint").glob(f"*Epoch-{epoch}_*.pt")
        state = torch.load(path, map_location="cpu", weights_only=True)
        self.assertEqual(state["epoch"], epoch)
        step = next(iter(state["optimizer_state_dict"]["state"].values()))["step"]
        self.assertEqual(step.item(), epoch)
        return path

    def train_pair(self, name, color):
        Image.new("RGB", (64, 64), color).save(self.images / (name + ".png"))
        mask = Image.new("L", (64, 64), 128)
        mask.paste(255, (0, 0, 32, 64))
        mask.save(self.data / "label" / (name + ".png"))

    def exercise(self, amp):
        source = Path(__file__).resolve().parents[1]
        shutil.copy(source / "RGANet.py", self.root)
        shutil.copytree(source / "utils", self.root / "utils",
                        ignore=shutil.ignore_patterns("__pycache__"))
        self.configure(f"HAS_AMP={amp}, SIZE=(64,64), EPOCHS=1, BATCHSIZE=2, "
                       "SAVE_MODEL=1, SHOW_LOSS=1, NUM_WORKERS=0, PIN_MEMORY=False, "
                       "AUGMENT=False, TEST_BATCH=1, TEST_PIN=False, TEST_RUNTIME=True, TEST_MUL=1")
        if not amp:
            for path in self.data.glob("*-split.txt"):
                path.rename(self.data.parent / path.name)
        self.train_pair("a", "red")
        self.train_pair("b", "green")
        # No test image exists during training. Training samples are removed before testing.
        self.cli("-train")
        first = self.checkpoint(1)
        self.configure("EPOCHS=2")
        self.cli("-train", "-r", "-c", first)
        last = self.checkpoint(2)
        if not amp:
            return
        for path in self.data.glob("*/*.png"):
            path.unlink()
        self.train_pair("c", "blue")
        self.cli("-test", "-v", "-c", last)
        results = self.root / "results_acrt_suction"
        self.assertEqual([p.name for p in (results / "output").iterdir()], ["1.png"])
        with Image.open(results / "images/1.png") as image:
            self.assertEqual(image.getpixel((0, 0)), (0, 0, 255))
        self.assertIn("1.png", (results / "evaluation/evaluation.txt").read_text())
        self.configure("ONLINE_VAL=True")
        self.cli("-v", "-c", first.parent)
        report = (results / "evaluation/checkpoints.txt").read_text()
        for path in (first, last):
            self.assertIn(path.name, report)

    def test_cpu_resume_and_validation(self):
        self.exercise(True)

    def test_non_amp_resume_with_root_splits(self):
        self.exercise(False)

    def test_mixed_and_overlapping_splits(self):
        test = self.data / "test-split.txt"
        test.rename(self.data.parent / test.name)
        with self.assertRaisesRegex(FileNotFoundError, "test-split.txt"):
            split_path(self.images, "test")
        test.write_text("./b\n")
        for mode in ("train", "test"):
            with self.assertRaisesRegex(ValueError, "overlap"):
                split_path(self.images, mode)

    def test_offline_grid(self):
        gt = np.zeros((4, 5), dtype=np.uint8)
        pred = gt.copy()
        pred[0, 0] = 1
        metrics = Metrics(pred, gt, cls=0)
        self.assertAlmostEqual(metrics.ACC(), 19 / 20)
        self.assertTrue(np.isfinite(metrics.MGRID()))
        with self.assertRaisesRegex(ValueError, "dimensions"):
            Metrics(pred[:-1], gt)
