# RGANet
**Official Pytorch implementation for the journal article:**
```
    @article{mo2022rganet,  
        title = {Realtime Global Attention Network for Semantic Segmentation},
        author = {Mo, Xi and Chen, Xiangyu},
        journal = {IEEE Robotics and Automation Letters with ICRA 2022 Presentation},
        year = {2022},
        month = jan,
        volumn = {7},
        number = {2},
        pages = {1574-1580},
        publisher = {IEEE},
        doi = {10.1109/LRA.2022.3140443}
    }
```  

<img src="https://drive.google.com/uc?export=view&id=1omq84eEIY5sjruHC3MZFUU0ZZ57fbaId" style="width: 900px; max-width: 100%; height: auto" title="Click to enlarge picture"/> 

## Requirements
python >= 3.5  
pytorch >= 1.0.0  
**(optional)** [thop](https://github.com/Lyken17/pytorch-OpCounter), [apex](https://github.com/NVIDIA/apex), [tqdm](https://github.com/tqdm/tqdm)
### CPU smoke test
Run `python RGANet.py --help` and `python -m unittest discover -v -s tests`
from the repository root. CI uses Python 3.12, PyTorch 2.15.0 (CPU),
torchvision 0.29.2, Pillow and NumPy. It generates local images, masks and
checkpoints. No pretrained model or external dataset is needed for the tests.

## Demo

Run the demo on JPEG images using a trusted local RGANet-NB checkpoint.

```sh
python demo.py -c checkpoint/example.pt -d samples
```

Replace the example filename with your own training output. Without `-c`,
the demo selects the latest `.pt` in `checkpoint/`. The default demo reads
both plain and AMP-wrapped BatchNorm layouts. Model keys and tensor shapes
are still checked strictly. This does not change the settings required for
resuming training. Predictions are saved beside the inputs as
`*_predict.jpg`.

The original [53.1 MB checkpoint](https://drive.google.com/file/d/1RhP3PK2sjW0Xsh0tOGGya_wz8EcOfOtV/view?usp=sharing)
returned HTTP 404 on 2026-12-14. Use a local checkpoint or run the synthetic
CPU tests without downloading weights.

## Training
* Prepare dataset and train from scratch  
>Please consult `utils/configuration.py` if you want to customize training setup, then download [suction-based-grasping-dataset.zip](https://vision.princeton.edu/projects/2017/arc/) (1.6GB), create the folder `dataset` in the root directory. There are two ways to train RGANet-NB:
>>Extract the main folder `suction-based-grasping-dataset` to `dataset`, run
>```
>(default) > python RGANet.py -train
>```
>>Extract the main folder to somewhere else and specify the paths:
>```
>(customized) > python RGANet.py -train -i path/to/color-input -l path/to/label
>```
Use one ID per line without the PNG extension in `train-split.txt` and
`test-split.txt`. Put both beside the `color-input` and `label` directories
in `data/`. If neither list exists there, the CLI also looks one level above
`data/`. It never combines directories. When both lists exist, their image
paths must be disjoint. Keep both lists available for this check.

* Restore training from checkpoint
>By default, RGANet read the latest checkpoint from the folder `checkpoint`, you can also specify the checkpoint using arg `-c`:
>```
> python RGANet.py -train -r -c path/to/checkpoint
>``` 

Training saves at epoch 1 and then every `SAVE_MODEL` epochs from there.
It also saves the last epoch once, even when it falls between scheduled
saves. For example, `SAVE_MODEL=3` and `EPOCHS=5` produce epochs 1, 4 and 5.
Resuming at or past the target leaves the checkpoints unchanged.

Keep the same `SIZE` and `HAS_AMP` settings when resuming. Increase `EPOCHS`
past the saved epoch and use a trusted local `.pt` file. On CPU, the default
configuration keeps the batch normalization wrapper for checkpoint keys
and performs computation in full precision.

## Test and validation

Testing and online validation detect plain or wrapped BatchNorm keys for
each checkpoint. Both require a complete model with matching shapes.
Training resume still requires compatible training settings.

Use a trusted local checkpoint and a new, empty output directory for each
evaluation. Replace the example paths below. With `ONLINE_VAL=False` in
`utils/configuration.py`, save predictions and score their paired annotations.

```sh
mkdir test-results
python RGANet.py -test -v -c checkpoint/example.pt -d test-results
```

For offline evaluation keep the annotations written by `-test` and the
default `LAB_CLS=0`. For online evaluation set `ONLINE_VAL=True` and pass
a directory containing only the checkpoints to compare. The directory
may contain both layouts.

```sh
mkdir online-results
python RGANet.py -v -c selected-checkpoints -d online-results
```

## Scripts
* In addition to the functions provided above, we also provide useful tools:

| name | illustration|
| :-----:| :----: |
| calculator.py | evaluation statistics, calculate model parameters | 
| eval_adaptor.py | split items of validation result to separate files | 
| models.py | standalone training, validation of segmentation models| 
| pred_transform.py | convert other predictions to processable images|
| proportion.py | compute adaptive weights for CE loss and focal loss|
| seg_models.py | standalone runtime test for segmentation models|
# License
Apache 2.0
