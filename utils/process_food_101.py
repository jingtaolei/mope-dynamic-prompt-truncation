#!/usr/bin/env python3
#
# Copyright (c) Facebook, Inc. and its affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#

import json
import os
import re
import csv
# import shutil
# import sys

from os.path import join
from sklearn.model_selection import train_test_split
from tqdm.autonotebook import tqdm


def format_food101_dataset(dataset_root_path):
    print("Parsing data...")
    data = parse_data(dataset_root_path)
    n_train = len(data["train"])
    if n_train < 2:
        raise ValueError(
            f"Need at least 2 training samples, found {n_train}. "
            "Check dataset paths and title csv files."
        )

    dev_size = 5000 if n_train > 5000 else max(1, int(0.1 * n_train))
    if dev_size >= n_train:
        dev_size = n_train - 1

    labels = [x["label"] for x in data["train"]]
    try:
        data["train"], data["dev"] = train_test_split(
            data["train"],
            test_size=dev_size,
            stratify=labels,
        )
    except ValueError:
        data["train"], data["dev"] = train_test_split(
            data["train"],
            test_size=dev_size,
        )
    print("Saving everything into format...")
    save_in_format(data, dataset_root_path)


def format_txt_file(content):
    for c in '<>/\\+=-_[]{}\'\";:.,()*&^%$#@!~`':
        content = content.replace(c, ' ')
    content = re.sub(r"\s\s+", ' ', content)
    return content.lower().replace("\n", " ")


def get_titles_dir(source_dir):
    for candidate in ["texts", "text"]:
        candidate_dir = join(source_dir, candidate)
        if os.path.exists(join(candidate_dir, "train_titles.csv")) and os.path.exists(
            join(candidate_dir, "test_titles.csv")
        ):
            return candidate_dir
    raise FileNotFoundError(
        "Could not find title csv files. Expected train_titles.csv and "
        "test_titles.csv under data/food101/text or data/food101/texts"
    )


def parse_data(source_dir):
    splits = ["train", "test"]
    data = {split: [] for split in splits}
    titles_dir = get_titles_dir(source_dir)

    for split in splits:
        titles_csv = join(titles_dir, f"{split}_titles.csv")
        with open(titles_csv, "r", encoding="utf-8", errors="ignore") as f:
            reader = csv.reader(f)
            for row in reader:
                if len(row) < 3:
                    continue

                img_name = row[0].strip()
                label = row[-1].strip()
                title = ",".join(row[1:-1]).strip()
                if not img_name or not label:
                    continue

                img_rel_path = join("images", split, label, img_name)
                img_abs_path = join(source_dir, img_rel_path)
                if not os.path.exists(img_abs_path):
                    continue

                dobj = {
                    "id": label + "_" + img_name,
                    "label": label,
                    "text": format_txt_file(title),
                    "img": img_rel_path,
                }
                data[split].append(dobj)

    return data


def save_in_format(data, target_path):
    """
    Stores the data to @target_dir. It does not store metadata.
    """

    for split_name in data:
        jsonl_loc = join(target_path, split_name + ".jsonl")
        with open(jsonl_loc, "w") as jsonl:
            for sample in tqdm(data[split_name]):
                jsonl.write("%s\n" % json.dumps(sample))

def construct_labels_file(dataset_root_path):
    """
    get all class lables
    """
    labels = []
    titles_file = os.path.join(get_titles_dir(dataset_root_path), "test_titles.csv")
    with open(titles_file, "r") as f:
        # for each line get the 3rd comma separated value
        for line in f:
            labels.append(line.split(",")[2])
    labels = list(set(labels))
    labels.sort(key=lambda x: x.lower())
    with open(os.path.join(dataset_root_path, "labels.txt"), "w") as f:
        for label in labels:
            f.write(label.strip() + "\n")
            
if __name__ == "__main__":
    # Path to the directory for Food101
    path = "/root/MoPE/data/food101"
    format_food101_dataset(path)
    construct_labels_file(path)