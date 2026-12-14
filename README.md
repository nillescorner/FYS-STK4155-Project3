# FYS-STK4155-Project3

Hello and welcome to our knitting repository for Project 3 in FYS-STK4155. 
This knitting obsessed group consists of Pernille Xu Amundsen and Maria Andersen


The project is structured as:

---
```
FYS-STK4155-Project3/
├── Code/
│   ├── data_collection/                
│   │   ├── patterns.csv                    # PetiteKnit patten ids  
│   │   └── ravelry_download.py             # Script for downloading photos
│   ├── results/
│   │   ├── figures/                        # All figures
│   │   ├── models/                         # Trained CNN weights
│   │   ├── predictions/                    # Predictions from test set per model
│   │   └── tables/                         # Relevant tables saved for plotting
│   ├── 01_data_overview.ipynb              # Data set overview
│   ├── 02_logistic_regression.ipynb        # Logisitc regression baseline
│   ├── 03_tree_ensembles.ipynb             # Random forest and gradeint boosting
│   ├── 04_1cnn_basic.ipynb                 # Testing CNN to compare w other models
│   ├── 04_2cnn_hyperparam_search.ipynb     # Channel sweep and lr x lambda grid search
│   ├── 04_3cnn_final.ipynb                 # Final CNN model
│   ├── 05_comparison.ipynb                 # Compare all models
│   ├── classical_models.py                 # Logisitc regression, trees ensembles
│   ├── cnn.py                              # CNN model 
│   ├── data_utils.py                       # Loading photos, features etc
│   ├── evaluate.py                         # Quality measures, saving predicitons
│   ├── make_split.py                       # Reproducible train/val/test split
│   └── plotting.py                         # Plotting functions and stylistic choices
├── data/
│   ├── cache/                              # Cached 
│   ├── raw/                                # Kept photos, a folder per pattern.
│   ├── rejected/                           # Rejected photos when cleaning. One folder per pattern
│   ├── metadata.csv                        # Path label project id per photo
│   └── split.csv                           # train/val/test from make_split.py
├── Report/ 
│   ├── Project_3_FYS_STK4155.pdf           # final report
├── .gitignore                              
├── README.md
└── requirements.txt                

```
---

#### Installation
Python 3.10 or newer is recommended. Our group used a mixture of 3.11.9 and 3.12.7. Install the dependencies via:

pip install -r requirements.txt 

---

#### Running the code
All scripts import functions, variables etc from the same folder, thus use

```bash
cd Code 
```
in order to import relevant functions and variables from files within the same Code folder.

Each model has its own notebook. The numbered notebooks follow the same order as the models in the report.
.ipynb have been already run and have output already available.

## Use of LLMs

See the declaration at the end of the report. Code sections written with LLM assistance of level 2 or above are marked with comments (`# LLM Assisted`) in the source files.
