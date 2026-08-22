import os
import sys

# Tests import project modules the same way the app files import each other
# (as siblings), so app/ needs to be on the path rather than treated as a package.
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "app"))
