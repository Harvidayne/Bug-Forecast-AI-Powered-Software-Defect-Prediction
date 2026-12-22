"""Optional CodeBERT experiment using the same chronological split."""
import numpy as np
import torch
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
)

from train import load, split, precision_at_10

MODEL_NAME = "microsoft/codebert-base"


class DiffDataset(torch.utils.data.Dataset):
    def __init__(self, frame, tokenizer):
        self.encodings = tokenizer(
            frame["diff"].fillna("").tolist(),
            truncation=True, max_length=512, padding="max_length"
        )
        self.labels = frame["buggy"].astype(int).tolist()

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        item = {
            key: torch.tensor(value[idx])
            for key, value in self.encodings.items()
        }
        item["labels"] = torch.tensor(self.labels[idx], dtype=torch.long)
        return item


def main():
    data = load()
    if len(data) < 30 or data.buggy.nunique() < 2:
        raise SystemExit("Not enough labeled examples/classes for CodeBERT.")
    train, test = split(data)
    if train.buggy.nunique() < 2:
        raise SystemExit("Training period contains only one class.")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME, num_labels=2
    )
    args = TrainingArguments(
        output_dir="codebert_out",
        num_train_epochs=2,
        per_device_train_batch_size=4,
        per_device_eval_batch_size=4,
        learning_rate=2e-5,
        weight_decay=0.01,
        report_to="none",
        save_strategy="no",
        logging_steps=25,
    )
    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=DiffDataset(train, tokenizer),
    )
    trainer.train()
    output = trainer.predict(DiffDataset(test, tokenizer))
    scores = torch.tensor(output.predictions).softmax(dim=1)[:, 1].cpu().numpy()
    print(f"CodeBERT Precision@10%: {precision_at_10(test.buggy, scores):.3f}")
    trainer.save_model("codebert_out")
    tokenizer.save_pretrained("codebert_out")


if __name__ == "__main__":
    main()
