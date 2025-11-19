import torch
import numpy as np
import argparse
from datetime import datetime
import logging
from inspect import currentframe, getframeinfo
import os
import sys
import json
from tests import tests
from utils import utils
from datasets.import_dataset import import_dataset
import scipy.sparse as sp


ds_name = "citeseer"
ds = import_dataset(ds_name)
print(ds)
