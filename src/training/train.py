import torch
import pandas as pd
from transformers import DistilBertTokenizer
from torch.utils.data import DataLoader, Dataset
from src.models.bert_model import BotDetector

class CommentDataset(Dataset):
    def __init__(self, texts, labels, tokenizer):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        enc = self.tokenizer(
            self.texts[idx],
            truncation=True,
            padding="max_length",
            max_length=64,
            return_tensors="pt"
        )
        return {
            "input_ids": enc["input_ids"].squeeze(),
            "attention_mask": enc["attention_mask"].squeeze(),
            "labels": torch.tensor(self.labels[idx], dtype=torch.float)
        }

def main():
    df = pd.read_csv("data/raw/comments.csv")
    tokenizer = DistilBertTokenizer.from_pretrained(
        "distilbert-base-uncased"
    )

    dataset = CommentDataset(
        df.comment_text.tolist(),
        df.label.tolist(),
        tokenizer
    )

    loader = DataLoader(dataset, batch_size=2, shuffle=True)

    model = BotDetector()
    optimizer = torch.optim.Adam(model.parameters(), lr=2e-5)
    loss_fn = torch.nn.BCEWithLogitsLoss()

    model.train()
    for batch in loader:
        optimizer.zero_grad()
        outputs = model(
            batch["input_ids"],
            batch["attention_mask"]
        ).view(-1)
        loss = loss_fn(outputs, batch["labels"])
        loss.backward()
        optimizer.step()

    torch.save(model.state_dict(), "model.pth")
    print("Training complete")

if __name__ == "__main__":
    main()
