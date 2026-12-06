Google Colab — Recommended
1. Open Google Colab.
2. Create a new notebook.
3. Select Runtime → Change runtime type.
4. Select an available GPU accelerator.
5. Paste the Python program.
6. Execute the complete program.
7. Download the generated results.


To download all output files:

import shutil
from google.colab import files

shutil.make_archive(
    "experiment_01_outputs",
    "zip",
    "outputs"
)

files.download("experiment_01_outputs.zip")

Local execution

pip install tensorflow numpy pandas matplotlib

cd 01_Google_Colab_GPU

python GPU_CPU_Comparison.py
