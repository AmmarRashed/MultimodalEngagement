import json
from collections import defaultdict
from pathlib import Path

import numpy as np





class Paths:
    """Utility class for accessing paths"""

    def __init__(self, config_path: str):
        self.config_path = Path(config_path)
        with open(self.config_path) as f:
            self.paths = json.load(f)

    def __getitem__(self, key):
        """Allow dictionary-style access to paths"""
        return Path(self.paths[key])

    def __getattr__(self, name):
        """Allow attribute-style access to paths"""
        try:
            return Path(self.paths[name])
        except KeyError:
            raise AttributeError(f"No path found for '{name}'")
