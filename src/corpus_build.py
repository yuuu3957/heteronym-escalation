"""Step 1: parse the raw corpus into data/interim/sentences.jsonl."""

from pathlib import Path

from src.corpus import dump_jsonl, iter_corpus


def main():
    n = dump_jsonl(iter_corpus(Path("data/raw/aozora_dataset")), Path("data/interim/sentences.jsonl"))
    print("sentences:", n)


if __name__ == "__main__":
    main()
