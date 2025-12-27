import os
import boto3
from pathlib import Path
import shutil
from typing import Optional
import json
from datetime import datetime


class ModelRegistry:

    def __init__(self, storage_type: str = "s3"):
        """
        Args:
            storage_type: 's3', 'gcs', 'azure', 'huggingface'
        """
        self.storage_type = storage_type

    def upload_to_s3(
        self,
        model_path: str,
        bucket_name: str,
        s3_key: str,
        aws_access_key: Optional[str] = None,
        aws_secret_key: Optional[str] = None,
        region: str = "us-east-1",
    ):
        print(f"📤 Uploading model to S3: s3://{bucket_name}/{s3_key}")

        if aws_access_key and aws_secret_key:
            s3 = boto3.client(
                "s3",
                aws_access_key_id=aws_access_key,
                aws_secret_access_key=aws_secret_key,
                region_name=region,
            )
        else:
            s3 = boto3.client("s3", region_name=region)

        zip_path = f"{model_path}.zip"
        shutil.make_archive(model_path, "zip", model_path)

        s3.upload_file(zip_path, bucket_name, s3_key)

        metadata = {
            "upload_time": datetime.now().isoformat(),
            "model_path": model_path,
            "s3_uri": f"s3://{bucket_name}/{s3_key}",
            "size_mb": os.path.getsize(zip_path) / (1024 * 1024),
        }

        metadata_key = s3_key.replace(".zip", "_metadata.json")
        s3.put_object(
            Bucket=bucket_name, Key=metadata_key, Body=json.dumps(metadata, indent=2)
        )

        print(f"✅ Uploaded to s3://{bucket_name}/{s3_key}")
        print(f"   Size: {metadata['size_mb']:.2f} MB")

        os.remove(zip_path)

        return metadata

    def download_from_s3(
        self,
        bucket_name: str,
        s3_key: str,
        output_path: str = "./downloaded_model",
        aws_access_key: Optional[str] = None,
        aws_secret_key: Optional[str] = None,
        region: str = "us-east-1",
    ):
        print(f"📥 Downloading model from S3: s3://{bucket_name}/{s3_key}")

        if aws_access_key and aws_secret_key:
            s3 = boto3.client(
                "s3",
                aws_access_key_id=aws_access_key,
                aws_secret_access_key=aws_secret_key,
                region_name=region,
            )
        else:
            s3 = boto3.client("s3", region_name=region)

        zip_path = f"{output_path}.zip"
        s3.download_file(bucket_name, s3_key, zip_path)

        shutil.unpack_archive(zip_path, output_path)

        print(f"✅ Downloaded to {output_path}")

        os.remove(zip_path)

        return output_path

    def upload_to_huggingface(
        self, model_path: str, repo_name: str, token: str, private: bool = True
    ):
        from huggingface_hub import HfApi, create_repo

        print(f"📤 Uploading to HuggingFace: {repo_name}")

        api = HfApi(token=token)

        try:
            create_repo(repo_name, token=token, private=private, repo_type="model")
        except Exception as e:
            print(f"Repo already exists or error: {e}")

        api.upload_folder(
            folder_path=model_path, repo_id=repo_name, repo_type="model", token=token
        )

        print(f"✅ Uploaded to https://huggingface.co/{repo_name}")

        return f"https://huggingface.co/{repo_name}"

    def download_from_huggingface(
        self,
        repo_name: str,
        output_path: str = "./downloaded_model",
        token: Optional[str] = None,
    ):
        from transformers import AutoModel, AutoTokenizer

        print(f"📥 Downloading from HuggingFace: {repo_name}")

        model = AutoModel.from_pretrained(repo_name, token=token, cache_dir=output_path)

        tokenizer = AutoTokenizer.from_pretrained(repo_name, token=token)

        model.save_pretrained(output_path)
        tokenizer.save_pretrained(output_path)

        print(f"✅ Downloaded to {output_path}")

        return output_path

    def upload_to_gcs(
        self,
        model_path: str,
        bucket_name: str,
        blob_name: str,
        credentials_path: Optional[str] = None,
    ):
        """Upload model lên Google Cloud Storage"""

        from google.cloud import storage

        print(f"📤 Uploading to GCS: gs://{bucket_name}/{blob_name}")

        if credentials_path:
            client = storage.Client.from_service_account_json(credentials_path)
        else:
            client = storage.Client()

        bucket = client.bucket(bucket_name)

        zip_path = f"{model_path}.zip"
        shutil.make_archive(model_path, "zip", model_path)

        # Upload
        blob = bucket.blob(blob_name)
        blob.upload_from_filename(zip_path)

        print(f"✅ Uploaded to gs://{bucket_name}/{blob_name}")

        os.remove(zip_path)

        return f"gs://{bucket_name}/{blob_name}"

    def download_from_gcs(
        self,
        bucket_name: str,
        blob_name: str,
        output_path: str = "./downloaded_model",
        credentials_path: Optional[str] = None,
    ):
        from google.cloud import storage

        print(f"📥 Downloading from GCS: gs://{bucket_name}/{blob_name}")

        if credentials_path:
            client = storage.Client.from_service_account_json(credentials_path)
        else:
            client = storage.Client()

        bucket = client.bucket(bucket_name)
        blob = bucket.blob(blob_name)

        zip_path = f"{output_path}.zip"
        blob.download_to_filename(zip_path)

        shutil.unpack_archive(zip_path, output_path)

        print(f"✅ Downloaded to {output_path}")

        os.remove(zip_path)

        return output_path


def upload_model_after_training():
    registry = ModelRegistry()

    registry.upload_to_huggingface(
        model_path="./phobert-sentiment-model",
        repo_name="phuhuyqhqb/phobert-sentiment-vietnamese",
        token=os.getenv("HF_TOKEN"),
        private=True,
    )

    # Option 2: AWS S3
    # registry.upload_to_s3(
    #     model_path="./phobert-sentiment-model",
    #     bucket_name="my-ml-models",
    #     s3_key="models/phobert-sentiment-v1.zip"
    # )

    print("✅ Model uploaded to cloud!")


def download_model_for_deployment():
    registry = ModelRegistry()

    if not os.path.exists("./phobert-sentiment-model"):
        print("🔍 Model not found locally. Downloading from cloud...")

        # Option 1: HuggingFace
        registry.download_from_huggingface(
            repo_name="your-username/phobert-sentiment-vietnamese",
            output_path="./phobert-sentiment-model",
            token=os.getenv("HF_TOKEN"),
        )

        # Option 2: AWS S3
        # registry.download_from_s3(
        #     bucket_name="my-ml-models",
        #     s3_key="models/phobert-sentiment-v1.zip",
        #     output_path="./phobert-sentiment-model"
        # )


if __name__ == "__main__":

    registry = ModelRegistry()

    registry.upload_to_huggingface(
        model_path="phobert-sentiment-model",
        repo_name="phuhuyqhqb/phobert-sentiment-vi",
        token=os.getenv("HF_TOKEN"),
        private=False,
    )

    # Example 2: Upload to S3
    # registry.upload_to_s3(
    #     model_path="./phobert-sentiment-model",
    #     bucket_name="my-models-bucket",
    #     s3_key="sentiment/phobert-v1.zip",
    #     aws_access_key=os.getenv("AWS_ACCESS_KEY"),
    #     aws_secret_key=os.getenv("AWS_SECRET_KEY")
    # )

    # Example 3: Download for deployment
    # registry.download_from_huggingface(
    #     repo_name="yourusername/phobert-sentiment-vi",
    #     output_path="./phobert-sentiment-model"
    # )
