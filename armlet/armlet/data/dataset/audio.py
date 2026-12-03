"""
This module contains the functions for loading raw audio datasets.
"""

import pandas as pd
import glob
import os
import numpy as np

from armlet.data.utils import dataframe_stratified_train_test_split


def load_Speech_commands_dataset(
    path: str,
    train_size: float | None = None,
    val_size: float | None = None,
    test_size: float | None = None,
    max_samples_per_class: int | None = None,
    max_total_samples: int | None = None,
    **kwargs,
):

    ### data source:http://download.tensorflow.org/data/speech_commands_v0.02.tar.gz
    ### extract the tar.gz file into "speech_commands" in the datasets dir, e.g. armlet/datasets/Speech_commands/raw_data

    assert os.path.isdir(path), "Speech Commands dataset directory does not exist."

    validation_file = os.path.join(path, "validation_list.txt")
    testing_file = os.path.join(path, "testing_list.txt")

    with open(validation_file, "r") as f:
        validation_paths = set(line.strip() for line in f if line.strip())

    with open(testing_file, "r") as f:
        testing_paths = set(line.strip() for line in f if line.strip()) 

    classes = [
        "backward","bed", "bird", "cat", "dog", "down", "eight", "five", "follow",
        "forward", "four", "go", "happy", "house", "learn", "left", "marvin", "nine",
        "no", "off", "on", "one", "right", "seven", "sheila", "six", "stop", "three", "tree", 
        "two", "up", "visual", "wow", "yes", "zero",
    ]
    label_mapping = {
        class_name: class_id
        for class_id, class_name in enumerate(classes)
    }

    data_list = []
    for class_name in classes:
        class_path = os.path.join(path, class_name)
        files_path = sorted(glob.glob(os.path.join(class_path, "*.wav")))
        for audio_path in files_path:

            relative_path = os.path.relpath(
                audio_path,
                path,
            ).replace(os.path.sep, "/")

            if relative_path in testing_paths:
                set_name = "test"
            elif relative_path in validation_paths:
                set_name = "val"
            else:
                set_name = "train"

            speaker_id = audio_path.replace(class_path+"/", "").split("_nohash")[0]

            data_list.append(
                {
                    "audio_path": audio_path,
                    "relative_path": relative_path,
                    "class_name": class_name,
                    "label": label_mapping[class_name],
                    "set": set_name,
                    "speaker_id": speaker_id,
                }
            )

    df = pd.DataFrame(data_list)

    df = df.replace({"set": {"val": "train"}})
    df = _audio_train_val_test_splitting(
        df, train_size, val_size, test_size,
    )
    df = _filter_audio_data(df, max_samples_per_class, max_total_samples)

    X_columns = ["audio_path"]
    y_columns = ["label"]
    data_dict = _attribute_data_to_train_val_test_sets(
        df, X_columns, y_columns,
    )
    return data_dict

def load_AudioMNIST_dataset(
    path: str,
    test_speakers: list[str | int],
    train_size: float | None = None,
    val_size: float | None = None,
    test_size: float | None = None,
    max_samples_per_class: int | None = None,
    max_total_samples: int | None = None,
    **kwargs,
):
    ### data source: https://github.com/soerenab/AudioMNIST/tree/master/data
    ### curl the data dir from the repo above into AudioMNIST in the datasets dir, e.g. armlet/datasets/AudioMNIST/raw_data, run the command below in raw_data
    ### curl -sL https://github.com/soerenab/AudioMNIST/archive/refs/heads/master.tar.gz | tar -xz -C . --strip-components=2 AudioMNIST-master/data
    assert os.path.isdir(path), "AudioMNIST dataset directory does not exist."

    test_speakers = [str(speaker_id).zfill(2) for speaker_id in test_speakers]
    if test_speakers == [] and (train_size is None or val_size is None or test_size is None):
        raise AssertionError("if test_speakers is empty, train_size, val_size, and test_size must be provided.")
    if test_speakers != [] and (train_size is not None or val_size is not None or test_size is not None):
        raise AssertionError("if test_speakers is not empty, train_size, val_size, and test_size must be None.")

    files_path = sorted(glob.glob(os.path.join(path, "*", "*.wav")))
    assert files_path, f"No AudioMNIST WAV files found under {path}."

    data_list = []
    for audio_path in files_path:
        filename = os.path.splitext(os.path.basename(audio_path))[0]
        digit, speaker_id, recording_id = filename.split("_")
        speaker_id = speaker_id.zfill(2)

        data_list.append(
            {
                "audio_path": audio_path,
                "speaker_id": speaker_id,
                "recording_id": int(recording_id),
                "label": int(digit),
                "set": "test" if speaker_id in test_speakers else "train",
            }
        )

    df = pd.DataFrame(data_list)

    df = _audio_train_val_test_splitting(
        df, train_size, val_size, test_size,
    )
    df = _filter_audio_data(df, max_samples_per_class, max_total_samples)

    assert df["label"].min() >= 0
    assert df["label"].max() < 10

    X_columns = ["audio_path", "speaker_id", "recording_id"]
    y_columns = ["label"]
    data_dict = _attribute_data_to_train_val_test_sets(
        df, X_columns, y_columns,
    )
    return data_dict

def load_VoxCeleb_dataset(
    path: str,
    num_classes: int,
    train_size: float,
    val_size: float,
    test_size: float,
    max_samples_per_class: int | None = None,
    max_total_samples: int | None = None,
    **kwargs,
):

    ### data source: https://www.robots.ox.ac.uk/~vgg/data/voxceleb/vox1.html / https://huggingface.co/datasets/ProgramComputer/voxceleb/tree/main/vox1
    ### download the VoxCeleb1 dataset and extract it into VoxCeleb in the datasets dir, e.g. armlet/datasets/VoxCeleb/raw_data

    assert 0 <= train_size <= 1, "train_size must be between 0 and 1."
    assert 0 <= val_size <= 1, "val_size must be between 0 and 1."
    assert 0 <= test_size <= 1, "test_size must be between 0 and 1."
    assert train_size + val_size + test_size == 1.0, "train_size + val_size + test_size must be = 1.0."

    wav_paths = {}
    wav_paths["train"] = os.path.join(path, "vox1_dev_wav")
    assert os.path.isdir(wav_paths["train"] ), "VoxCeleb train dataset directory does not exist."
    wav_paths["test"]  = os.path.join(path, "vox1_test_wav")
    assert os.path.isdir(wav_paths["test"]), "VoxCeleb test dataset directory does not exist."

    speaker_ids = {"train": [], "test": []}
    for split in ["train", "test"]:
        for entry in os.scandir(wav_paths[split]):
            if entry.is_dir() and entry.name.startswith("id"):
                speaker_ids[split].append(entry.name)
        speaker_ids[split].sort()
    speaker_ids["all"] = speaker_ids["train"] + speaker_ids["test"]
    assert len(speaker_ids["all"]) == num_classes, (
        f"Expected {num_classes} VoxCeleb speaker directories, "
        f"found {len(speaker_ids["all"])}."
    )

    label_mapping = {speaker_id: label for label, speaker_id in enumerate(speaker_ids["all"])}

    data_list = []
    for split in ["train", "test"]:
        for speaker_id in speaker_ids[split]:
            speaker_path = os.path.join(wav_paths[split], speaker_id)
            video_ids = sorted(
                entry.name for entry in os.scandir(speaker_path) if entry.is_dir()
            )
            for video_id in video_ids:
                video_path = os.path.join(speaker_path, video_id)
                audio_paths = sorted(glob.glob(os.path.join(video_path, "*.wav")))
                for audio_path in audio_paths:
                    data_list.append(
                        {
                            "audio_path": audio_path,
                            "speaker_id": speaker_id,
                            "video_id": video_id,
                            "recording_id": os.path.splitext(
                                os.path.basename(audio_path)
                            )[0],
                            "label": label_mapping[speaker_id],
                            "set": split,
                        }
                    )

    df = pd.DataFrame(data_list)
    df = _filter_audio_data(df, max_samples_per_class, max_total_samples)

    ### Override the original train/test splitting with a stratified random splitting
    ### as the ML task is speaker recognition.

    X_columns = ["audio_path", "speaker_id", "video_id", "recording_id"]
    X = df[X_columns]

    y_columns = ["label"]
    y = df[y_columns]

    data_dict = {}
    X_train, X_val_test, y_train, y_val_test = dataframe_stratified_train_test_split(
        X, y, test_size=test_size+val_size,
    )
    data_dict["train"] = (X_train, y_train)

    if val_size == 0.0:
        data_dict["test"] = (X_val_test, y_val_test)
        data_dict["val"] = None
    else:
        X_test, X_val, y_test, y_val = dataframe_stratified_train_test_split(
            X_val_test, y_val_test, test_size=val_size/(test_size+val_size),
        )
        data_dict["test"] = (X_test, y_test)
        data_dict["val"] = (X_val, y_val)

    return data_dict

def _audio_train_val_test_splitting(
    df,
    train_size,
    val_size,
    test_size,
):

    # Override the pre-defined train/val/test splitting if train_size, val_size, and test_size
    # are provided. The splitting is performed without speaker_id overlapping among sets.
    if train_size is None and val_size is None and test_size is None:
        pass
    elif train_size is not None and val_size is not None and test_size is not None:
        assert 0 <= train_size <= 1, "train_size must be between 0 and 1."
        assert 0 <= val_size <= 1, "val_size must be between 0 and 1."
        assert 0 <= test_size <= 1, "test_size must be between 0 and 1."
        assert train_size + val_size + test_size == 1.0, "train_size + val_size + test_size must be = 1.0."

        speakers = df["speaker_id"].unique()
        n_train_speakers = int(len(speakers) * train_size)
        train_speakers = np.random.choice(speakers, n_train_speakers, replace=False)
        val_test_speakers = [speaker for speaker in speakers if speaker not in train_speakers]
        n_test_speakers = int(len(val_test_speakers) * test_size/(test_size+val_size))
        test_speakers = np.random.choice(val_test_speakers, n_test_speakers, replace=False)
        val_speakers = [speaker for speaker in val_test_speakers if speaker not in test_speakers]

        df.loc[df["speaker_id"].isin(train_speakers), "set"] = "train"
        df.loc[df["speaker_id"].isin(test_speakers), "set"] = "test"
        df.loc[df["speaker_id"].isin(val_speakers), "set"] = "val"

    else:
        raise AssertionError("train_size, val_size, and test_size all must be either None or between 0 and 1.")

    return df

def _attribute_data_to_train_val_test_sets(df, X_columns, y_columns,):

    data_dict = {}

    for split in ["train", "test", "val"]:
        mask_split = df["set"] == split
        if split in ["train", "test"]:
            assert mask_split.any(), "The {} split is empty.".format(split)

        if mask_split.any():
            X_split = df.loc[mask_split, X_columns].reset_index(drop=True)
            y_split = df.loc[mask_split, y_columns].astype("int64").reset_index(drop=True)
            data_dict[split] = (X_split, y_split)
        else:
            data_dict[split] = None

    return data_dict

def _filter_audio_data(df, max_samples_per_class, max_total_samples):

    if max_samples_per_class is not None:
        df = (
            df.groupby(["set", "label"], group_keys=False)
            .head(max_samples_per_class)
            .reset_index(drop=True)
        )

    if max_total_samples is not None:
        df = df.head(max_total_samples).reset_index(drop=True)

    return df
