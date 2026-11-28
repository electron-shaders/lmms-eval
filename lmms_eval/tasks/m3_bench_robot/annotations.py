"""Resolve the official annotation file when the Robot task YAML is loaded."""

from lmms_eval.tasks.m3_bench_robot.utils import dataset_file

ANNOTATION_PATH = str(dataset_file("annotations/robot.json"))
