# Enhancing Irregular Time Series Forecasting with Continuous-Time Modeling Framework

 [![Python](https://img.shields.io/badge/Python-3.8%2B-blue)](https://www.python.org/)  [![PyTorch](https://img.shields.io/badge/PyTorch-2.6.0-blue)](https://pytorch.org/)  

This code is the official PyTorch implementation of our paper: Enhancing Irregular Time Series Forecasting with Continuous-Time Modeling Framework.



<div align="center">
<img alt="Overview" src="figs/overview.png" width="100%"/>
</div>


## Quickstart

> [!IMPORTANT]
> This project is fully tested under Python 3.11.13. It is recommended that you set the Python version to 3.11.13.

### 1. Requirements

Given a python environment (**note**: this project is fully tested under python 3.11.13 and PyTorch 2.6.0+cu124), install the dependencies with the following command:

```shell
pip install -r requirements.txt
```

### 2. Data Preparation

Our model is evaluated on four widely used irregular time series datasets: **PhysioNet**, **MIMIC**, **HumanActivity**, and **USHCN**. The data preparation process differs slightly depending on the dataset's access restrictions.

#### 2.1 Public Datasets (Auto-Download)
For **HumanActivity**, **PhysioNet ('12)**, and **USHCN**, you generally do not need to prepare the data manually. Our code allows for automatic downloading and preprocessing upon the first run.

- **HumanActivity**: The script will automatically download and process the data. The processed files will be stored in:
  ```
  ./storage/datasets/HumanActivity
  ```
- **PhysioNet & USHCN**: These datasets are managed via the `tsdm` library. They will be automatically downloaded and cached in your home directory:
  ```
  ~/.tsdm/datasets/  # Processed data
  ~/.tsdm/rawdata/   # Raw data
  ```

#### 2.2 MIMIC Dataset
Due to privacy regulations, the **MIMIC** dataset requires credentialed access. Please follow the steps below to prepare it manually:

1.  **Request Access**: Obtain the raw data from [MIMIC](https://physionet.org/content/mimiciii/1.4/). You do not need to extract the `.csv.gz` files.
2.  **Preprocessing**: We adopt the standard preprocessing pipeline from **gru_ode_bayes**.
    - Clone the [gru_ode_bayes](https://github.com/edebrouwer/gru_ode_bayes/tree/master/data_preproc/MIMIC) repository.
    - Follow their instructions to generate the `complete_tensor.csv` file.
3.  **File Placement**: Move the generated `complete_tensor.csv` to the specific path expected by our dataloader (create folders if they don't exist):

```bash
mkdir -p ~/.tsdm/rawdata/MIMIC_III_DeBrouwer2019/
mv /path/to/your/complete_tensor.csv ~/.tsdm/rawdata/MIMIC_III_DeBrouwer2019/
```

Once the file is in place, our code will handle the final formatting (generating `.parquet` files) automatically during the first training session.

### 3. Train and evaluate model

- To see the model structure of CTFlow, [click here](./models/CTFlow.py).
- We provide all the experiment scripts for CTFlow and other baselines under the folder `./scripts`. For example you can reproduce the experiment results on the USHCN dataset as the following script:

```shell
sh ./scripts/CTFlow/USHCN.sh
```

## Results

Extensive experiments on 4 real-world datasets (PhysioNet, MIMIC, HumanActivity, USHCN) demonstrate that CTFlow outperforms existing state-of-the-art (SOTA) methods in both MSE and MAE metrics.

<div align="center">
<img alt="Performance" src="figs/performance.png" width="90%"/>
</div>
