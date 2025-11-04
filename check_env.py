import sys
import os

print("Python Version:", sys.version)
print("\nPython Path:")
for path in sys.path:
    print(path)

try:
    import librosa
    print("\nLibrosa version:", librosa.__version__)
    print("Librosa location:", librosa.__file__)
except ImportError as e:
    print("\nError importing librosa:", e)

try:
    import numpy
    print("\nNumPy version:", numpy.__version__)
    print("NumPy location:", numpy.__file__)
except ImportError as e:
    print("\nError importing numpy:", e)

try:
    import tensorflow
    print("\nTensorFlow version:", tensorflow.__version__)
    print("TensorFlow location:", tensorflow.__file__)
except ImportError as e:
    print("\nError importing tensorflow:", e)