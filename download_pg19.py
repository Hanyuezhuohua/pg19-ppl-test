#!/usr/bin/env python3
"""
Download PG19 test dataset.

Usage:
    python download_pg19.py [--output-dir <dir>] [--split test]
"""

import argparse
import os
from datasets import load_dataset
from pathlib import Path


def download_pg19(output_dir: str = "./pg19_data", split: str = "test", dataset_name: str = "emozilla/pg19-test"):
    """
    Download PG19 dataset.
    
    Args:
        output_dir: Directory to save the dataset
        split: Dataset split to download (test, train, validation) - only used if dataset_name is "pg19"
        dataset_name: HuggingFace dataset name (default: "emozilla/pg19-test")
    """
    print(f"Downloading dataset: {dataset_name}")
    print(f"Output directory: {output_dir}")
    
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    
    try:
        # Load dataset
        print(f"Loading dataset from HuggingFace...")
        if dataset_name == "pg19":
            # Original pg19 dataset with splits
            dataset = load_dataset("pg19", split=split, trust_remote_code=True)
        else:
            # Direct dataset (like emozilla/pg19-test)
            dataset = load_dataset(dataset_name, trust_remote_code=True)
        
        # Handle DatasetDict (multiple splits)
        if hasattr(dataset, 'keys'):
            # It's a DatasetDict
            print(f"Dataset has multiple splits: {list(dataset.keys())}")
            # Use 'test' split if available, otherwise use the first split
            if 'test' in dataset:
                dataset = dataset['test']
                print(f"Using 'test' split")
            else:
                first_key = list(dataset.keys())[0]
                dataset = dataset[first_key]
                print(f"Using '{first_key}' split")
        
        print(f"Dataset loaded successfully!")
        print(f"Number of examples: {len(dataset)}")
        print(f"Features: {dataset.features}")
        
        # Show a sample
        if len(dataset) > 0:
            print("\nSample example:")
            sample = dataset[0]
            print(f"  Keys: {sample.keys()}")
            for key in sample.keys():
                value = sample[key]
                if isinstance(value, str):
                    print(f"  {key}: {value[:100]}..." if len(value) > 100 else f"  {key}: {value}")
                else:
                    print(f"  {key}: {value}")
        
        # Save dataset to disk
        print(f"\nSaving dataset to {output_dir}...")
        dataset.save_to_disk(output_dir)
        
        print(f"Dataset saved successfully to {output_dir}")
        print(f"\nYou can now load it with:")
        print(f"  from datasets import load_from_disk")
        print(f"  dataset = load_from_disk('{output_dir}')")
        
        # Also save as JSON for easy inspection
        json_file = os.path.join(output_dir, f"pg19_{split}.json")
        print(f"\nSaving as JSON to {json_file}...")
        dataset.to_json(json_file)
        print(f"JSON file saved to {json_file}")
        
        return dataset
        
    except Exception as e:
        print(f"Error downloading dataset: {e}")
        print("\nMake sure you have the 'datasets' library installed:")
        print("  pip install datasets")
        raise


def main():
    parser = argparse.ArgumentParser(description="Download PG19 dataset")
    parser.add_argument(
        "--output-dir",
        type=str,
        default="./pg19_data",
        help="Output directory for the dataset",
    )
    parser.add_argument(
        "--split",
        type=str,
        default="test",
        choices=["test", "train", "validation"],
        help="Dataset split to download (only used for 'pg19' dataset)",
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default="emozilla/pg19-test",
        help="HuggingFace dataset name (default: emozilla/pg19-test)",
    )
    parser.add_argument(
        "--all-splits",
        action="store_true",
        help="Download all splits (test, train, validation) - only for 'pg19' dataset",
    )
    
    args = parser.parse_args()
    
    if args.all_splits and args.dataset == "pg19":
        # Download all splits (only for original pg19 dataset)
        for split in ["test", "train", "validation"]:
            split_dir = os.path.join(args.output_dir, split)
            print(f"\n{'='*60}")
            print(f"Downloading {split} split...")
            print(f"{'='*60}")
            download_pg19(output_dir=split_dir, split=split, dataset_name=args.dataset)
    else:
        # Download specified dataset
        download_pg19(output_dir=args.output_dir, split=args.split, dataset_name=args.dataset)


if __name__ == "__main__":
    main()

