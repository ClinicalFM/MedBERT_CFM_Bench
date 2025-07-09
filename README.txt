Steps to run the program in the correct order:

1. Install and activate the environment by opening the terminal and writing the following commands
    a) conda env create -f environment.yml
    b) conda activate EHRSHOT_ENV

2. Run the Data/Data Preparation.ipynb to create the datasets that can be used by Med-BERT and CLMBR. Before running this jupyter notebook, you must have all_conversions.csv, the 2 py files (ConvertComb_toBertFT.py and data_preprocessing_v1.py), and ehrshot/ehrshot.csv.
    - NOTE: When you reach this comment "Determine which patients can be shared and changing labeled patients to per patient", stop running on that jupyter notebook and first complete step 4 before coming back

3.For the CLMBR run, run the first two scripts by going into ehrshot-clmbr/ehrshot/bash_scripts into the terminal and running bash 1_[tab] and 2_[tab]. After running these scripts, go back and run the remaining of the Data/Data Preparation jupyter notebook.

4. Run the Creating EHRSHOT Split Based on Med-BERT jupyter notebook to create a split.csv for the CLMBR trial to match the split used in the Med-BERT trial.

5. Run the remaining of the bash scripts in the ehrshot-clmbr folder to get results. For the eval script, run the 7_eval.sh.

6. Once you got the results from the CLMBR model, you can run the Med-BERT model by going into ehrshot-medbert and clicking on the Med-BERT juptyer notebook and running the script and get results.


NOTE: You will need to go to Redivis to get access to the EHRSHOT Data and place the data in Data/ehrshot folder. You will need to follow EHRSHOT's Github (https://github.com/som-shahlab/ehrshot-benchmark) on how to obtain the assets, but don't use their split (use our Jupyter Notebook instead).