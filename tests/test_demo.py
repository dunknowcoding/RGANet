"""Run the demo on CPU with synthetic weights and duplicate nested filenames."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from PIL import Image
import torch

import demo


class DemoTest(unittest.TestCase):
    def test_nested_outputs(self):
        torch.set_num_threads(1)
        model = demo.GANet_dense_ga_accurate_small_link(k=15)
        demo.add_fp16_bn_wrapper(model)
        with TemporaryDirectory() as folder:
            root = Path(folder)
            weights = root / "test.pt"
            torch.save({"model_state_dict": model.state_dict()}, weights)
            for directory in ("a", "b"):
                (root / directory).mkdir()
                Image.new("RGB", (41, 29)).save(root / directory / "predict.jpg")
            Image.new("RGB", (20, 20)).save(root / "existing_predict.jpg")
            with patch("sys.argv", ["demo.py", "-d", folder, "-c", str(weights)]), \
                    patch("torch.cuda.is_available", return_value=False):
                demo.main()
            self.assertFalse((root / "existing_predict_predict.jpg").exists())
            for directory in ("a", "b"):
                with Image.open(root / directory / "predict_predict.jpg") as image:
                    self.assertEqual(image.size, (41, 29))

    def test_plain_checkpoint(self):
        model = demo.GANet_dense_ga_accurate_small_link(k=15)
        with TemporaryDirectory() as folder:
            root = Path(folder)
            weights = root / "plain.pt"
            torch.save({"model_state_dict": model.state_dict()}, weights)
            Image.new("RGB", (47, 35), "green").save(root / "heldout.jpg")
            with patch("sys.argv", ["demo.py", "-d", folder, "-c", str(weights)]), \
                    patch("torch.cuda.is_available", return_value=False):
                demo.main()
            with Image.open(root / "heldout_predict.jpg") as output:
                self.assertEqual(output.size, (47, 35))

    def test_missing_weight_rejected(self):
        model = demo.GANet_dense_ga_accurate_small_link(k=15)
        demo.add_fp16_bn_wrapper(model)
        state = model.state_dict()
        del state[next(iter(model.named_parameters()))[0]]
        with TemporaryDirectory() as folder:
            root = Path(folder)
            weights = root / "incomplete.pt"
            torch.save({"model_state_dict": state}, weights)
            Image.new("RGB", (47, 35)).save(root / "heldout.jpg")
            with patch("sys.argv", ["demo.py", "-d", folder, "-c", str(weights)]), \
                    patch("torch.cuda.is_available", return_value=False), \
                    self.assertRaisesRegex(RuntimeError, "Missing key"):
                demo.main()
            self.assertFalse((root / "heldout_predict.jpg").exists())
