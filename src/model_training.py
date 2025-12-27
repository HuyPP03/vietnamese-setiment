import torch
import numpy as np
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
    EarlyStoppingCallback,
)
from datasets import load_from_disk
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    confusion_matrix,
)
import wandb
import os


class SentimentModelTrainer:
    def __init__(self, model_name="vinai/phobert-base", num_labels=2):
        self.model_name = model_name
        self.num_labels = num_labels
        self.model = None
        self.tokenizer = None

    def load_model(self):
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            self.model_name, num_labels=self.num_labels
        )

        print(f"✅ Model loaded: {self.model.config.model_type}")
        print(f"   Parameters: {self.model.num_parameters():,}")

        return self.model, self.tokenizer

    def compute_metrics(self, pred):
        labels = pred.label_ids
        preds = pred.predictions.argmax(-1)

        acc = accuracy_score(labels, preds)

        precision, recall, f1, _ = precision_recall_fscore_support(
            labels, preds, average="weighted", zero_division=0
        )

        precision_per_class, recall_per_class, f1_per_class, _ = (
            precision_recall_fscore_support(
                labels, preds, average=None, zero_division=0
            )
        )

        metrics = {
            "accuracy": acc,
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "precision_negative": precision_per_class[0],
            "precision_neutral": precision_per_class[1],
            "precision_positive": precision_per_class[2],
            "f1_negative": f1_per_class[0],
            "f1_neutral": f1_per_class[1],
            "f1_positive": f1_per_class[2],
        }

        return metrics

    def setup_training_args(
        self, output_dir="results", experiment_name="phobert-sentiment"
    ):
        training_args = TrainingArguments(
            output_dir=output_dir,
            num_train_epochs=5,
            per_device_train_batch_size=16,
            per_device_eval_batch_size=32,
            learning_rate=2e-5,
            weight_decay=0.01,
            warmup_steps=500,
            eval_strategy="epoch",
            save_strategy="epoch",
            load_best_model_at_end=True,
            metric_for_best_model="f1",
            greater_is_better=True,
            logging_dir=f"{output_dir}/logs",
            logging_steps=100,
            report_to="wandb",  # W&B integration
            run_name=experiment_name,
            fp16=torch.cuda.is_available(),  # Mixed precision nếu có GPU
            dataloader_num_workers=2,
            save_total_limit=2,  # Chỉ giữ 2 checkpoint tốt nhất
        )

        return training_args

    def train(self, train_dataset, val_dataset, training_args):
        print("\n🚀 BẮT ĐẦU TRAINING")
        print("=" * 50)

        trainer = Trainer(
            model=self.model,
            args=training_args,
            train_dataset=train_dataset,
            eval_dataset=val_dataset,
            compute_metrics=self.compute_metrics,
            callbacks=[EarlyStoppingCallback(early_stopping_patience=3)],
        )

        train_result = trainer.train()

        trainer.save_model()

        print("\n📊 Training Results:")
        print(f"   Train Loss: {train_result.training_loss:.4f}")
        print(f"   Train Runtime: {train_result.metrics['train_runtime']:.2f}s")

        return trainer, train_result

    def evaluate(self, trainer, test_dataset):
        metrics = trainer.evaluate(test_dataset)

        print("\n📊 Test Metrics:")
        for key, value in metrics.items():
            if key.startswith("eval_"):
                print(f"   {key[5:]}: {value:.4f}")

        return metrics

    def predict(self, trainer, test_dataset):
        predictions = trainer.predict(test_dataset)
        preds = predictions.predictions.argmax(-1)
        labels = predictions.label_ids

        cm = confusion_matrix(labels, preds)

        print("\n🎯 Confusion Matrix:")
        print("    Pred:  Neg  Neu  Pos")
        label_names = ["Neg", "Neu", "Pos"]
        for i, label in enumerate(label_names):
            print(f"True {label}: {cm[i]}")

        return preds, labels, cm


if __name__ == "__main__":
    torch.manual_seed(42)
    np.random.seed(42)

    wandb.init(
        project="vietnamese-sentiment",
        name="phobert-uitvsfc-v1",
        config={
            "model": "vinai/phobert-base",
            "dataset": "sepidmnorozy/Vietnamese_sentiment",
            "task": "sentiment-analysis",
        },
    )

    print("📂 Loading processed data...")
    dataset = load_from_disk("data")
    train_dataset = dataset["train"]
    val_dataset = dataset["validation"]
    test_dataset = dataset["test"]

    trainer_obj = SentimentModelTrainer(model_name="vinai/phobert-base", num_labels=3)

    model, tokenizer = trainer_obj.load_model()

    training_args = trainer_obj.setup_training_args(
        output_dir="phobert-sentiment-model", experiment_name="phobert-uitvsfc-v1"
    )

    trainer, train_result = trainer_obj.train(train_dataset, val_dataset, training_args)

    test_metrics = trainer_obj.evaluate(trainer, test_dataset)

    preds, labels, cm = trainer_obj.predict(trainer, test_dataset)

    wandb.finish()

    print("\n🎉 TRAINING HOÀN TẤT!")
    print(f"   Model saved to: ./phobert-sentiment-model")
