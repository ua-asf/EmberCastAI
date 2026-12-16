"""run by the dockerfile so the image build fails on a broken import or a missing package.
this only proves everything loads not that results are right.
"""
import glob
import importlib
import os

import torch
from osgeo import gdal

here = os.path.dirname(os.path.abspath(__file__))
for path in sorted(glob.glob(os.path.join(here, "*.py"))):
    name = os.path.basename(path)[:-3]
    if name != "build_check":
        importlib.import_module(name)

print("build check ok: torch", torch.__version__, "| gdal", gdal.__version__)
