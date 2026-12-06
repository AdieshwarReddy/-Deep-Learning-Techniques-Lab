Local execution

pip install tensorflow numpy pandas matplotlib seaborn scikit-learn
cd 02_Feedforward_Neural_Network
python FeedforwardNeuralNetwork.py

Download generated outputs from Colab

import shutil
from google.colab import files

shutil.make_archive(
    "experiment_02_outputs",
    "zip",
    "outputs"
)

files.download("experiment_02_outputs.zip")
