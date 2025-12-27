import pandas as pd
from datasets import load_dataset, Dataset, DatasetDict
from transformers import AutoTokenizer
from sklearn.model_selection import train_test_split


class VietnameseSentimentDataProcessor:
    def __init__(self, model_name="vinai/phobert-base"):
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.dataset = None

    def load_data(self):
        dataset = load_dataset("sepidmnorozy/Vietnamese_sentiment")

        train_df = pd.DataFrame(dataset["train"])
        val_df = pd.DataFrame(dataset["validation"])
        test_df = pd.DataFrame(dataset["test"])

        print(f"✅ Train size: {len(train_df)}")
        print(f"✅ Validation size: {len(val_df)}")
        print(f"✅ Test size: {len(test_df)}")

        return train_df, val_df, test_df

    def explore_data(self, df):
        print("\n📊 PHÂN TÍCH DỮ LIỆU")
        print("=" * 50)

        print("\n1. Cấu trúc dữ liệu:")
        print(df.head())
        print(f"\nColumns: {df.columns.tolist()}")

        print("\n2. Phân bố nhãn (Label Distribution):")
        label_counts = df["label"].value_counts()
        print(label_counts)

        label_map = {0: "Negative", 1: "Positive"}
        print("\n3. Label mapping:")
        for k, v in label_map.items():
            print(f"   {k}: {v}")

        df["text_length"] = df["text"].apply(len)
        print(f"\n4. Thống kê độ dài text:")
        print(f"   Mean: {df['text_length'].mean():.2f}")
        print(f"   Median: {df['text_length'].median():.2f}")
        print(f"   Max: {df['text_length'].max()}")
        print(f"   Min: {df['text_length'].min()}")

        return df

    def tokenize_function(self, examples):
        return self.tokenizer(
            examples["text"],
            padding="max_length",
            truncation=True,
            max_length=256,
            return_tensors="pt",
        )

    def prepare_dataset(self, train_df, val_df, test_df):
        train_df = train_df.rename(columns={"text": "text", "label": "labels"})
        val_df = val_df.rename(columns={"text": "text", "label": "labels"})
        test_df = test_df.rename(columns={"text": "text", "label": "labels"})

        train_dataset = Dataset.from_pandas(train_df[["text", "labels"]])
        val_dataset = Dataset.from_pandas(val_df[["text", "labels"]])
        test_dataset = Dataset.from_pandas(test_df[["text", "labels"]])

        print("\n🔤 Đang tokenize dữ liệu...")
        train_dataset = train_dataset.map(self.tokenize_function, batched=True)
        val_dataset = val_dataset.map(self.tokenize_function, batched=True)
        test_dataset = test_dataset.map(self.tokenize_function, batched=True)

        train_dataset.set_format(
            "torch", columns=["input_ids", "attention_mask", "labels"]
        )
        val_dataset.set_format(
            "torch", columns=["input_ids", "attention_mask", "labels"]
        )
        test_dataset.set_format(
            "torch", columns=["input_ids", "attention_mask", "labels"]
        )

        print("✅ Tokenization hoàn tất!")

        return train_dataset, val_dataset, test_dataset

    def save_processed_data(
        self, train_dataset, val_dataset, test_dataset, output_dir="data"
    ):
        import os

        os.makedirs(output_dir, exist_ok=True)

        dataset_dict = DatasetDict(
            {"train": train_dataset, "validation": val_dataset, "test": test_dataset}
        )

        dataset_dict.save_to_disk(output_dir)
        print(f"\n💾 Đã lưu processed data vào {output_dir}")


if __name__ == "__main__":
    processor = VietnameseSentimentDataProcessor(model_name="vinai/phobert-base")

    train_df, val_df, test_df = processor.load_data()

    processor.explore_data(train_df)

    train_dataset, val_dataset, test_dataset = processor.prepare_dataset(
        train_df, val_df, test_df
    )

    processor.save_processed_data(train_dataset, val_dataset, test_dataset)

    print("\n🎉 DATA PREPROCESSING HOÀN TẤT!")
