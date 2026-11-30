# loader.py
from torch.utils.data import DataLoader

from config import settings
from dataset import create_dataset


def create_dataloader(text: str, batch_size:int|None=None, shuffle:bool=False, drop_last:bool=True):
    """
    Создает DataLoader для обучения.
    """
    if batch_size is None:
        batch_size = settings.batch_size

    dataset = create_dataset(text)

    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        drop_last=drop_last,  # Отбрасываем последний неполный батч
    )

    return dataloader
