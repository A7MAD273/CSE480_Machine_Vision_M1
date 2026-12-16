"""Creates the four Milestone 2 notebooks (one per team member) in notebooks/milestone2/
and executes them, so the saved notebooks contain real outputs.

    python tools/milestone2/make_notebooks.py

Each notebook runs three numbered scripts of src/milestone2/. By default the scripts READ the
saved results (training on a CPU takes hours); set RETRAIN = True in a notebook to train again.
"""
import sys
from pathlib import Path

import nbformat as nbf
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "notebooks" / "milestone2"

SETUP = """import sys, os
from pathlib import Path
ROOT = Path.cwd()
while not (ROOT / 'src').exists():      # walk up from notebooks/milestone2 to the project folder
    ROOT = ROOT.parent
sys.path.insert(0, str(ROOT)); os.chdir(ROOT)
import json
import numpy as np, pandas as pd
from IPython.display import Image, display
pd.set_option('display.width', 200); pd.set_option('display.max_columns', 30)
RETRAIN = False   # True = train again (hours on a CPU). False = read the saved results."""

NOTEBOOKS = {
 "member1_data_training_loop_cnn": [
  ("md", "# Milestone 2 - Member 1: data, training loop, CNN\n"
         "| Script | What it does |\n|---|---|\n"
         "| `step01_prepare_data.py` | resize images and trimaps to 256 x 256 once, PyTorch datasets |\n"
         "| `step02_training_loop.py` | our training / evaluation loop shared by all classifiers |\n"
         "| `step03_cnn_efficientnet.py` | fine-tune EfficientNet-B0 (convolutional network) |"),
  ("code", SETUP),
  ("md", "## Step 01 - prepare the data\nNeeds the dataset in `data/raw/oxford-iiit-pet` "
         "(run `src.milestone1.data.download_data` once). The same split files as Milestone 1 are used."),
  ("code", "from src.milestone2 import step01_prepare_data as step01\n"
           "if step01.IMAGES_FILE.exists() or step01.config.dataset_path().exists():\n"
           "    step01.main()\n"
           "else:\n"
           "    print('dataset not downloaded; split sizes:', {s: len(step01.split_ids(s)) for s in ['train', 'val', 'test']})"),
  ("md", "## Step 02 - the shared training rules\nThe same augmentation, loss, optimiser, epoch budget and "
         "early stopping rule are used for the three networks."),
  ("code", "from src.milestone2 import step02_training_loop as step02\npd.Series(step02.BASE_SETTINGS)"),
  ("code", "for name in ['efficientnet_b0', 'swin_t', 'convnext_tiny']:\n"
           "    r = step02.load_result(name)\n"
           "    print(f\"{name:16s} total params {r['params_total']/1e6:5.1f} M   trainable {r['params_trainable']/1e6:5.1f} M   size {r['size_mb']:5.1f} MB\")"),
  ("md", "## Step 03 - EfficientNet-B0"),
  ("code", "from src.milestone2 import step03_cnn_efficientnet as step03\n"
           "r = step03.main(retrain=RETRAIN)\n"
           "pd.DataFrame([{'lr': t['settings']['lr'], 'epochs': len(t['val_acc']), 'best VAL acc': t['best_val_acc'],\n"
           "               'train min': t['train_seconds'] / 60} for t in r['trials']])"),
  ("code", "print(f\"chosen lr {r['chosen_settings']['lr']}  VAL acc {r['val_acc']:.3f}  TEST acc {r['test_acc']:.3f}  TEST macro-F1 {r['test_f1']:.3f}\")"),
 ],
 "member2_transformer_convnext_comparison": [
  ("md", "# Milestone 2 - Member 2: transformer, ConvNeXt, comparison (Table 2.1)\n"
         "| Script | What it does |\n|---|---|\n"
         "| `step04_transformer_swin.py` | fine-tune Swin-Tiny (transformer) |\n"
         "| `step05_convnext.py` | fine-tune ConvNeXt-Tiny (our choice) |\n"
         "| `step06_compare_classifiers.py` | Table 2.1, training curves, confusion matrices |"),
  ("code", SETUP),
  ("md", "## Step 04 - Swin-Tiny"),
  ("code", "from src.milestone2 import step04_transformer_swin as step04\n"
           "r = step04.main(retrain=RETRAIN)\n"
           "print(f\"chosen lr {r['chosen_settings']['lr']}  VAL acc {r['val_acc']:.3f}  TEST acc {r['test_acc']:.3f}\")"),
  ("md", "## Step 05 - ConvNeXt-Tiny"),
  ("code", "from src.milestone2 import step05_convnext as step05\n"
           "r = step05.main(retrain=RETRAIN)\n"
           "print(f\"chosen lr {r['chosen_settings']['lr']}  VAL acc {r['val_acc']:.3f}  TEST acc {r['test_acc']:.3f}\")"),
  ("md", "## Step 06 - Table 2.1"),
  ("code", "from src.milestone2 import step06_compare_classifiers as step06\ntable = step06.main()"),
  ("code", "display(Image('results/milestone2/figures/fig8_classifier_curves.png'))\n"
           "display(Image('results/milestone2/figures/fig9_classifier_confusions.png'))"),
 ],
 "member3_tuning_semantic_segmentation": [
  ("md", "# Milestone 2 - Member 3: hyper-parameter search (Table 2.4), semantic segmentation (Table 2.2)\n"
         "| Script | What it does |\n|---|---|\n"
         "| `step07_random_search.py` | random search of 7 hyper-parameters on VAL |\n"
         "| `step08_final_tuned_model.py` | retrain the best setting, test once, Table 2.4 |\n"
         "| `step09_semantic_segmentation.py` | DeepLabV3: pet / background / border per pixel |"),
  ("code", SETUP),
  ("md", "## Step 07 - random search\nFinished trials are saved, so this cell only prints them unless the CSV is deleted."),
  ("code", "from src.milestone2 import step07_random_search as step07\nprint(step07.SEARCH_SPACE)\ntrials = step07.main()"),
  ("md", "## Step 08 - final tuned network and Table 2.4"),
  ("code", "from src.milestone2 import step08_final_tuned_model as step08\ntable = step08.main(retrain=RETRAIN)\ntable"),
  ("code", "display(Image('results/milestone2/figures/fig10_val_accuracy_vs_hyperparameters.png'))\n"
           "display(Image('results/milestone2/figures/fig11_tuned_predictions.png'))"),
  ("md", "## Step 09 - semantic segmentation (Table 2.2)"),
  ("code", "from src.milestone2 import step09_semantic_segmentation as step09\n"
           "r = step09.main(retrain=RETRAIN)\npd.read_csv('results/milestone2/tables/table_2_2_semantic_segmentation.csv')"),
 ],
 "member4_instance_segmentation_cost": [
  ("md", "# Milestone 2 - Member 4: Mask R-CNN (Table 2.3), segmentation comparison, accuracy vs cost\n"
         "| Script | What it does |\n|---|---|\n"
         "| `step10_instance_segmentation.py` | Mask R-CNN: box and mask of each pet |\n"
         "| `step11_compare_segmentation.py` | pet IoU of both segmentation models on TEST, examples |\n"
         "| `step12_accuracy_vs_cost.py` | accuracy vs cost of both milestones, network diagrams |"),
  ("code", SETUP),
  ("md", "## Step 10 - Mask R-CNN (Table 2.3)"),
  ("code", "from src.milestone2 import step10_instance_segmentation as step10\n"
           "r = step10.main(retrain=RETRAIN)\npd.read_csv('results/milestone2/tables/table_2_3_instance_segmentation.csv')"),
  ("md", "## Step 11 - semantic vs instance on the same TEST images"),
  ("code", "from src.milestone2 import step11_compare_segmentation as step11\ntable = step11.main()"),
  ("code", "display(Image('results/milestone2/figures/fig12_segmentation_examples.png'))\n"
           "display(Image('results/milestone2/figures/fig13_segmentation_curves.png'))"),
  ("md", "## Step 12 - accuracy against cost (both milestones)"),
  ("code", "from src.milestone2 import step12_accuracy_vs_cost as step12\ntable = step12.main()"),
  ("code", "display(Image('results/milestone2/figures/fig14_accuracy_vs_cost.png'))\n"
           "display(Image('results/milestone2/figures/fig15_network_diagrams.png'))"),
 ],
}


def build(name, cells, execute=True):
    nb = nbf.v4.new_notebook()
    nb.cells = [nbf.v4.new_markdown_cell(src) if kind == "md" else nbf.v4.new_code_cell(src)
                for kind, src in cells]
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    OUT.mkdir(parents=True, exist_ok=True)
    if execute:
        NotebookClient(nb, timeout=1800, kernel_name="python3",
                       resources={"metadata": {"path": str(OUT)}}).execute()
    nbf.write(nb, OUT / f"{name}.ipynb")
    print("wrote", name)


if __name__ == "__main__":
    for name, cells in NOTEBOOKS.items():
        if len(sys.argv) == 1 or name in sys.argv[1:]:
            build(name, cells)
