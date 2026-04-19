from datasets import load_dataset
from torch.utils.data import Dataset
from PIL import Image
import torchvision.transforms as transforms

class IAMLineDataset(Dataset):
    def __init__(self, split="train", transform=None):
        # Load Teklia IAM-line dataset from Hugging Face
        self.dataset = load_dataset("Teklia/IAM-line", split=split)
        self.transform = transform

        # Build charset from dataset labels
        self.charset = set()
        for example in self.dataset:
            self.charset.update(list(example["text"]))
        self.charset = sorted(list(self.charset))
        self.char_to_idx = {c: i+1 for i, c in enumerate(self.charset)}  # +1 for blank
        self.idx_to_char = {i+1: c for i, c in enumerate(self.charset)}

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        example = self.dataset[idx]
        image = Image.open(example["image"]).convert("L")  # grayscale
        if self.transform:
            image = self.transform(image)

        label = [self.char_to_idx[c] for c in example["text"]]
        return image, torch.tensor(label), len(label)