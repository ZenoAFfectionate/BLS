"""Extensible dataset registry and image dataset loading utilities.

Torch/torchvision are imported lazily inside loading functions so that the
registry, metrics and CLI parser can be imported in lightweight environments.
"""

import importlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from utils.registry import Registry


DATASET_REGISTRY = Registry("dataset")


@dataclass(frozen=True)
class DatasetSpec:
    name: str
    n_classes: int
    mean: object = None
    std: object = None
    input_shape: tuple = None
    loader: object = None
    loader_path: str = ""


def register_dataset(
    name,
    loader=None,
    n_classes=None,
    mean=None,
    std=None,
    input_shape=None,
    loader_path=None,
    override=False,
):
    """Register a dataset specification.

    ``loader`` may be a callable or a dotted import path such as
    ``"torchvision.datasets.MNIST"``. A callable is instantiated as
    ``loader(root=..., train=..., download=..., transform=...)`` (with a
    fallback that omits ``download`` for custom loaders).
    """
    if isinstance(loader, str):
        loader_path = loader
        loader = None
    if loader_path is None and loader is None:
        raise ValueError("Either loader or loader_path must be provided.")
    if n_classes is None:
        raise ValueError("n_classes must be provided when registering a dataset.")
    if loader_path is None and callable(loader):
        loader_path = ""
    spec = DatasetSpec(
        name=name,
        n_classes=int(n_classes),
        mean=mean,
        std=std,
        input_shape=tuple(input_shape) if input_shape is not None else None,
        loader=loader,
        loader_path=loader_path or "",
    )
    DATASET_REGISTRY.register(name, spec, override=override or None)
    return spec


def available_datasets():
    return DATASET_REGISTRY.keys()


def get_dataset_info(dataset_name):
    """Return metadata for a registered dataset as a plain dict."""
    try:
        spec = DATASET_REGISTRY.get(dataset_name)
    except KeyError as exc:
        raise ValueError(
            f"Unknown dataset '{dataset_name}'. Available: {available_datasets()}"
        ) from exc
    return {
        "name": spec.name,
        "n_classes": spec.n_classes,
        "mean": spec.mean,
        "std": spec.std,
        "input_shape": spec.input_shape,
    }


def get_dataset_spec(dataset_name):
    try:
        return DATASET_REGISTRY.get(dataset_name)
    except KeyError as exc:
        raise ValueError(
            f"Unknown dataset '{dataset_name}'. Available: {available_datasets()}"
        ) from exc


# Built-in torchvision datasets (resolved lazily to avoid importing torch).
register_dataset(
    "MNIST",
    loader_path="torchvision.datasets.MNIST",
    n_classes=10,
    mean=0.1307,
    std=0.3081,
    input_shape=(1, 28, 28),
)
register_dataset(
    "FashionMNIST",
    loader_path="torchvision.datasets.FashionMNIST",
    n_classes=10,
    mean=0.2860,
    std=0.3530,
    input_shape=(1, 28, 28),
)
register_dataset(
    "CIFAR10",
    loader_path="torchvision.datasets.CIFAR10",
    n_classes=10,
    mean=[0.4914, 0.4822, 0.4465],
    std=[0.2470, 0.2435, 0.2616],
    input_shape=(3, 32, 32),
)
register_dataset(
    "CIFAR100",
    loader_path="torchvision.datasets.CIFAR100",
    n_classes=100,
    mean=[0.5071, 0.4867, 0.4408],
    std=[0.2675, 0.2565, 0.2761],
    input_shape=(3, 32, 32),
)


def _resolve_loader(spec):
    if callable(spec.loader):
        return spec.loader
    if not spec.loader_path:
        raise ImportError(f"Dataset '{spec.name}' has no loader configured.")
    try:
        import torchvision  # noqa: F401
    except ImportError as exc:
        raise ImportError(
            f"Loading dataset '{spec.name}' requires torch and torchvision."
        ) from exc
    module_name, _, attr = spec.loader_path.rpartition(".")
    if not module_name:
        raise ImportError(f"Invalid loader path: {spec.loader_path}")
    module = importlib.import_module(module_name)
    return getattr(module, attr)


def _instantiate_dataset(loader, data_root, train, download, transform):
    kwargs = dict(root=data_root, train=train, transform=transform)
    try:
        return loader(download=download, **kwargs)
    except TypeError:
        return loader(**kwargs)


def get_dataset(
    dataset_name="MNIST",
    data_root=None,
    batch_size=None,
    imbalance_factor=None,
    train=True,
    preprocess="flat",
    shuffle=True,
    download=True,
    num_workers=0,
):
    """Load a registered dataset with optional long-tail imbalance.

    Parameters
    ----------
    dataset_name : str
        Registered dataset name, e.g. ``"MNIST"``, ``"CIFAR10"``.
    data_root : str or Path, optional
        Root directory for dataset storage.
    batch_size : int, optional
        DataLoader batch size (``None`` = whole split in one batch).
    imbalance_factor : float, optional
        Long-tail imbalance factor applied to the training split.
    train : bool
        Whether to build the training split with imbalance sampling.
    preprocess : {"flat", "raw"}
        ``"flat"`` returns normalized flattened vectors (legacy BLS input);
        ``"raw"`` returns raw image tensors ``[0, 1]`` for backbone models.
    shuffle : bool
        Shuffle the training loader (default True as in the legacy loader).
    download : bool
        Passed to torchvision datasets.
    num_workers : int
        DataLoader worker count.

    Returns
    -------
    train_loader, test_loader, n_classes
    """
    try:
        spec = DATASET_REGISTRY.get(dataset_name)
    except KeyError as exc:
        raise ValueError(
            f"Unknown dataset '{dataset_name}'. Available: {available_datasets()}"
        ) from exc

    preprocess = str(preprocess).strip().lower()
    if preprocess in ("image", "tensor", "raw"):
        preprocess = "raw"
    elif preprocess in ("flat", "vector", "flatten"):
        preprocess = "flat"
    else:
        raise ValueError("preprocess must be 'flat' or 'raw'.")
    if imbalance_factor is not None and float(imbalance_factor) < 1.0:
        raise ValueError("imbalance_factor must be >= 1.0 or None.")

    try:
        import torch
        from torchvision import transforms
    except ImportError as exc:
        raise ImportError(
            f"Loading dataset '{dataset_name}' requires torch and torchvision."
        ) from exc

    if data_root is None:
        data_root = Path(__file__).resolve().parents[2] / "data"
    data_root = str(Path(data_root))

    if preprocess == "flat" and spec.mean is not None and spec.std is not None:
        base_transform = transforms.Compose(
            [
                transforms.ToTensor(),
                transforms.Normalize(spec.mean, spec.std),
                transforms.Lambda(lambda x: x.view(-1)),
            ]
        )
    elif preprocess == "raw":
        base_transform = transforms.Compose([transforms.ToTensor()])
    else:
        base_transform = transforms.Compose([transforms.ToTensor()])

    loader_cls = _resolve_loader(spec)
    n_classes = spec.n_classes

    test_set = _instantiate_dataset(
        loader_cls, data_root, False, download, base_transform
    )
    test_loader = torch.utils.data.DataLoader(
        test_set,
        batch_size=batch_size if batch_size is not None else len(test_set),
        shuffle=False,
        num_workers=num_workers,
    )

    train_set = _instantiate_dataset(
        loader_cls, data_root, True, download, base_transform
    )
    if imbalance_factor is not None and train:
        train_set = _make_imbalanced(train_set, n_classes, imbalance_factor)

    train_loader = torch.utils.data.DataLoader(
        train_set,
        batch_size=batch_size if batch_size is not None else max(1, len(train_set)),
        shuffle=shuffle and train,
        num_workers=num_workers,
    )
    return train_loader, test_loader, n_classes


def _dataset_targets(dataset):
    targets = getattr(dataset, "targets", None)
    if targets is None:
        targets = getattr(dataset, "labels", None)
    if targets is None:
        try:
            targets = [dataset[i][1] for i in range(len(dataset))]
        except TypeError:
            targets = [y for _, y in dataset]
    targets = np.asarray(
        [t.item() if hasattr(t, "item") else t for t in targets]
    ).astype(np.int64, copy=False).reshape(-1)
    return targets


def _make_imbalanced(dataset, n_classes, imb_factor):
    """Subsample a dataset to create a long-tail class distribution."""
    import torch

    targets = _dataset_targets(dataset)
    cls_num_list = get_cls_num_list(targets, n_classes, imb_factor)
    indices = []
    for c in range(n_classes):
        c_indices = np.where(targets == c)[0]
        np.random.shuffle(c_indices)
        indices.append(c_indices[: cls_num_list[c]])
    indices = np.concatenate(indices)
    np.random.shuffle(indices)
    return torch.utils.data.Subset(dataset, indices)


def get_cls_num_list(targets, n_classes, imb_factor):
    """Compute per-class sample counts for long-tail distribution."""
    targets = np.asarray(targets).reshape(-1)
    max_num = int(np.bincount(targets).max())
    if n_classes <= 1:
        return [max_num]
    return [
        int(max_num * (1.0 / imb_factor) ** (c / (n_classes - 1.0)))
        for c in range(n_classes)
    ]


def extract_data(data_loader):
    """Extract numpy arrays from a DataLoader (or any iterable of batches)."""
    xs, ys = [], []
    for batch in data_loader:
        x, y = batch[0], batch[1]
        if hasattr(x, "detach"):
            x = x.detach().cpu().numpy()
        if hasattr(y, "detach"):
            y = y.detach().cpu().numpy()
        xs.append(np.asarray(x))
        ys.append(np.asarray(y))
    if not xs:
        raise ValueError("Cannot extract data from an empty loader.")
    return np.concatenate(xs, axis=0), np.concatenate(ys, axis=0)


def count_classes(y, n_classes=None):
    """Count samples per class. Returns list of counts."""
    y = np.asarray(y).flatten()
    if n_classes is None:
        n_classes = len(np.unique(y))
    return [int((y == c).sum()) for c in range(n_classes)]


__all__ = [
    "DATASET_REGISTRY",
    "DatasetSpec",
    "register_dataset",
    "available_datasets",
    "get_dataset_info",
    "get_dataset_spec",
    "get_dataset",
    "get_cls_num_list",
    "extract_data",
    "count_classes",
]
