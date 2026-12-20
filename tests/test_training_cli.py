"""CPU training and held-out evaluation using disposable synthetic pairs."""
import hashlib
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

from RGANet import evaluation_model, split_path
from utils.network import GANet_dense_ga_accurate_small_link, add_fp16_bn_wrapper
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

    def cli(self, *args, observe=False):
        command = [sys.executable, "-B"]
        if observe:
            # Capture the actual class decisions before PNG resizing or encoding.
            command += ["-c", """
import runpy, sys, torch
from utils.network import BatchNormWrapper, GANet_dense_ga_accurate_small_link
from utils.configuration import CONFIG
assert CONFIG["LAB_CLS"] == 0
samples = []
def record(module, inputs, output):
    if isinstance(module, GANet_dense_ga_accurate_small_link):
        wrapped = any(isinstance(m, BatchNormWrapper) for m in module.modules())
        samples.append((wrapped, inputs[0][:, :, 0, 0].clone(), output.argmax(1)))
torch.nn.modules.module.register_module_forward_hook(record)
sys.argv = sys.argv[1:]
runpy.run_path(sys.argv[0], run_name="__main__")
torch.save(samples, "observed.pt")
"""]
        result = subprocess.run(command + ["RGANet.py", *args],
                                cwd=self.root, capture_output=True, text=True, timeout=120,
                                env=dict(os.environ, CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1",
                                         TORCH_FORCE_WEIGHTS_ONLY_LOAD="1"))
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

    def prepare(self, amp):
        source = Path(__file__).resolve().parents[1]
        shutil.copy(source / "RGANet.py", self.root)
        shutil.copytree(source / "utils", self.root / "utils",
                        ignore=shutil.ignore_patterns("__pycache__"))
        self.configure(f"HAS_AMP={amp}, SIZE=(64,64), EPOCHS=1, BATCHSIZE=2, "
                       "SAVE_MODEL=1, SHOW_LOSS=1, NUM_WORKERS=0, PIN_MEMORY=False, "
                       "AUGMENT=False, TEST_BATCH=1, TEST_PIN=False, TEST_RUNTIME=True, TEST_MUL=1")

    def exercise(self, amp):
        self.prepare(amp)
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
        results = self.root / "timed"
        results.mkdir()
        self.cli("-test", "-v", "-c", last, "-d", results)
        self.assertEqual([p.name for p in (results / "output").iterdir()], ["1.png"])
        with Image.open(results / "images/1.png") as image:
            self.assertEqual(image.getpixel((0, 0)), (0, 0, 255))
        self.assertIn("1.png", (results / "evaluation/evaluation.txt").read_text())
        self.compare_layouts(last)

    def compare_layouts(self, checkpoint):
        self.train_pair("d", "yellow")
        (self.data / "test-split.txt").write_text("c\nd\n")
        self.configure("TEST_RUNTIME=False")
        mixed = self.root / "mixed"
        mixed.mkdir()
        wrapped, plain = mixed / "wrapped.pt", mixed / "plain.pt"
        shutil.copy(checkpoint, wrapped)
        weights = torch.load(wrapped, map_location="cpu", weights_only=True)["model_state_dict"]
        # Represent the same trained parameters without the BatchNorm wrappers.
        torch.save({"model_state_dict": {k.replace(".m.", "."): v for k, v in weights.items()}}, plain)
        colors = [(0, 0, 255), (255, 255, 0)]
        masks = {}
        for path in (plain, wrapped):
            out = self.root / path.stem
            out.mkdir()
            self.cli("-test", "-v", "-c", path, "-d", out, observe=True)
            for part in ("images", "annotations", "output"):
                self.assertEqual(sorted(p.name for p in (out / part).iterdir()), ["1.png", "2.png"])
            lines = (out / "evaluation/evaluation.txt").read_text().splitlines()
            self.assertCountEqual([line.split()[0] for line in lines if line.strip()], ["1.png", "2.png"])
            records = torch.load(self.root / "observed.pt", weights_only=True)
            self.assertEqual(len(records), 2)
            for i, (has_wrapper, rgb, mask) in enumerate(records):
                self.assertEqual(has_wrapper, path == wrapped)
                self.assertEqual(tuple((rgb[0] * 255).tolist()), colors[i])
                with Image.open(out / "images" / f"{i + 1}.png") as image:
                    self.assertEqual(image.getpixel((0, 0)), colors[i])
            masks[path] = torch.cat([row[2] for row in records])
        self.assertTrue(torch.equal(masks[plain], masks[wrapped]))

        self.configure("ONLINE_VAL=True, HAS_AMP=False")
        out = self.root / "online"
        out.mkdir()
        self.cli("-v", "-c", mixed, "-d", out, observe=True)
        lines = (out / "evaluation/checkpoints.txt").read_text().splitlines()
        self.assertCountEqual([line.split()[0] for line in lines if ".pt iou:" in line],
                              [plain.name, wrapped.name])
        records = torch.load(self.root / "observed.pt", weights_only=True)
        self.assertEqual(len(records), 4)
        for layout in (False, True):
            batch = [(rgb, mask) for flag, rgb, mask in records if flag == layout]
            self.assertEqual([tuple((rgb[0] * 255).tolist()) for rgb, _ in batch], colors)
            self.assertTrue(torch.equal(torch.cat([mask for _, mask in batch]), masks[plain]))

    def test_final_checkpoint_and_resume(self):
        self.prepare(True)
        self.train_pair("a", "red")
        self.train_pair("b", "green")
        self.configure("EPOCHS=5, SAVE_MODEL=3, LR_STEP=[2,5], SHUFFLE=False")
        self.cli("-train")
        folder = self.root / "checkpoint"
        self.assertEqual(len(list(folder.glob("*.pt"))), 3)
        self.checkpoint(1)
        fourth = self.checkpoint(4)
        last = self.checkpoint(5)
        expected = torch.load(last, map_location="cpu", weights_only=True)
        self.assertEqual(expected["scaler"], {})  # CUDA scaling is disabled on CPU.
        self.assertEqual(expected["scheduler_state_dict"]["last_epoch"], 5)
        self.assertAlmostEqual(expected["optimizer_state_dict"]["param_groups"][0]["lr"],
                               0.00015 * 0.5**2)
        # Save the uninterrupted result outside the training destination.
        last.rename(self.root / "reference.pt")
        self.cli("-train", "-r", "-c", fourth)
        resumed = self.checkpoint(5)
        actual = torch.load(resumed, map_location="cpu", weights_only=True)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)

        def snapshot():
            return {p.name: (p.stat().st_mtime_ns, hashlib.sha256(p.read_bytes()).hexdigest())
                    for p in folder.iterdir()}

        before = snapshot()
        log = self.cli("-train", "-r", "-c", resumed)
        self.assertIn("Already reached", log)
        self.assertNotIn("Epoch:", log)
        self.assertEqual(snapshot(), before)

    def test_strict_evaluation_keys(self):
        model = GANet_dense_ga_accurate_small_link(k=15)
        add_fp16_bn_wrapper(model)
        path = self.root / "invalid.pt"
        for problem in ("Missing", "Unexpected"):
            state = model.state_dict()
            if problem == "Missing":
                del state[next(iter(model.named_parameters()))[0]]
            else:
                state["spurious.weight"] = torch.ones(1)
            torch.save({"model_state_dict": state}, path)
            with self.assertRaisesRegex(RuntimeError, problem + " key"):
                evaluation_model(path, torch.device("cpu"))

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
