"""Entry point for Colab CLI after both model files are uploaded to /content."""

import runpy
import sys

sys.path.insert(0, '/content')
_ = runpy.run_path('/content/train_ego_exo_mocap.py', run_name='__main__')
