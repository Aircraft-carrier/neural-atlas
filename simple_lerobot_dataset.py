"""Minimal local LeRobotDataset loading example."""

from torch.utils.data import DataLoader

from lerobot.datasets.lerobot_dataset import LeRobotDataset


class SimpleLeRobotDataset(LeRobotDataset):
    """A minimal extension point that keeps LeRobotDataset's behavior unchanged."""

    pass


def main() -> None:
    dataset = SimpleLeRobotDataset(
        repo_id="libero",
        root="/zsh/cache/data/Lerobot/libero",
        download_videos=False,
    )
    dataloader = DataLoader(dataset, batch_size=16, shuffle=False)
    batch = next(iter(dataloader))

    for key, value in batch.items():
        shape = getattr(value, "shape", None)
        if shape is None:
            print(f"{key}: {type(value).__name__}")
        else:
            print(f"{key}: {tuple(shape)}")


if __name__ == "__main__":
    main()
