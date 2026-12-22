# python /local_data/lizhijian/ChangeMamba/changedetection/script/infer_MambaBDA_disasterm3.py \
#     --cfg /local_data/lizhijian/ChangeMamba/changedetection/configs/vssm1/vssm_small_224.yaml \
#     --dataset DisasterM3 \
#     --test_dataset_path /local_data/lizhijian/ChangeMamba/disasterM3/building_seg_test.json \
#     --crop_size 1024 \
#     --model_type ChangeMamba-BDA-DisasterM3 \
#     --result_saved_path ./building_results \
#     --resume /local_data/lizhijian/ChangeMamba/weight/DisasterM3/ChangeMamba-BDA-DisasterM3_1776137950.076712/best_model_48000.pth



import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))

import argparse

from changedetection.tasks import get_inferer


def main():
    parser = argparse.ArgumentParser(description="Inference on DisasterM3 dataset")
    parser.add_argument("--cfg", type=str, default=None)
    parser.add_argument("--opts", help="Modify config options by adding 'KEY VALUE' pairs.", default=None, nargs="+")
    parser.add_argument("--pretrained_weight_path", type=str)
    parser.add_argument("--dataset", type=str, default="DisasterM3")
    parser.add_argument("--test_dataset_path", type=str, help="Path to test JSON file")
    parser.add_argument("--crop_size", type=int, default=1024)
    parser.add_argument("--cuda", type=bool, default=True)
    parser.add_argument("--model_type", type=str, default="ChangeMamba-BDA-DisasterM3")
    parser.add_argument("--result_saved_path", type=str, default="../results")
    parser.add_argument("--resume", type=str, help="Path to trained model checkpoint")

    args = parser.parse_args()
    get_inferer("disasterm3")(args).infer()


if __name__ == "__main__":
    main()
