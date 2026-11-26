"""Orbit Notes entry point."""

import argparse

from src.config_loader import load_config
from src.utils import normalise_title, tokenize


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/settings.yaml")
    args = parser.parse_args()
    cfg = load_config(args.config)
    print("importing from", cfg["import_dir"])
    for title in ["  Weekly Sync ", "Roadmap"]:
        print(normalise_title(title), tokenize(title))


if __name__ == "__main__":
    main()
