# Official code for "Cross-Class Feature Augmentation for Class Incremental Learning"

Paper: https://arxiv.org/abs/2304.01899

## 1. Environment

```bash
conda env create -f environment.yaml
conda activate afc
```

Notes:
- `environment.yaml` is pinned to Python 3.6 / PyTorch 1.2.0.
- For reproducibility, run on Linux + CUDA GPU.

## 2. Repository Structure

```text
inclearn/            # training entrypoint, models, dataloaders, metrics
options/AFC/         # method configs
options/data/        # dataset/order configs
imagenet_split/      # ImageNet split metadata txt files
environment.yaml     # conda environment
```

## 3. Data Preparation

- CIFAR-100: automatically downloaded by `torchvision` under `--data-path`.
- ImageNet-100 / ImageNet-1000: provide ImageNet root path and keep split files in `imagenet_split/`.

Example ImageNet path layout:

```text
<DATA_PATH>/train/...jpg
<DATA_PATH>/val/...jpg
```

## 4. Run Experiments

`python -minclearn` and `python -m inclearn` are equivalent in Python CLI.
For readability, this README uses `python -m inclearn`.

### CIFAR-100 (CNN, 50 initial classes, 1 class/step)

```bash
python -m inclearn \
  --options options/AFC/AFC_cnn_cifar100.yaml options/data/cifar100_3orders.yaml \
  --initial-increment 50 --increment 1 --fixed-memory \
  --device 0 --label AFC_cnn_cifar100_50steps \
  --data-path <PATH_TO_DATA>
```

### CIFAR-100 (NME)

```bash
python -m inclearn \
  --options options/AFC/AFC_nme_cifar100.yaml options/data/cifar100_3orders.yaml \
  --initial-increment 50 --increment 1 --fixed-memory \
  --device 0 --label AFC_nme_cifar100_50steps \
  --data-path <PATH_TO_DATA>
```

### ImageNet-100

```bash
python -m inclearn \
  --options options/AFC/AFC_cnn_imagenet100.yaml options/data/imagenet100_1order.yaml \
  --initial-increment 50 --increment 1 --fixed-memory \
  --device 0 --label AFC_cnn_imagenet100_50steps \
  --data-path <PATH_TO_DATA>
```

### ImageNet-1000

```bash
python -m inclearn \
  --options options/AFC/AFC_cnn_imagenet1000.yaml options/data/imagenet1000_1order.yaml \
  --initial-increment 500 --increment 50 --fixed-memory --memory-size 20000 \
  --device 0 --label AFC_cnn_imagenet1000_10steps \
  --data-path <PATH_TO_DATA>
```

## 5. Output

When `--label` is set, logs/results are saved under:

```text
results/<model>/<date>/<label>/
```

(Exact folder creation logic is implemented in `inclearn/lib/results_utils.py`.)

## 6. Citation

If you use this code for your research, please cite our paper:

```bibtex
@inproceedings{kim2024cross,
  title={Cross-class feature augmentation for class incremental learning},
  author={Kim, Taehoon and Park, Jaeyoo and Han, Bohyung},
  booktitle={Proceedings of the AAAI Conference on Artificial Intelligence},
  volume={38},
  number={12},
  pages={13168--13176},
  year={2024}
}
```

## 7. Acknowledgements

This codebase is based on the PODNet and AFC incremental learning repository:
- https://github.com/arthurdouillard/incremental_learning.pytorch
- https://github.com/kminsoo/AFC
