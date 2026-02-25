# Thread Detection using FLProx and SMOTE
Use conda with the requirements.txt and if you add something new update requirements

### Datasets
1. Download the CERT 5.2v [1] in the folder  here:https://kilthub.cmu.edu/articles/dataset/Insider_Threat_Test_Dataset/12841247
2. Then put the adapted files of https://github.com/lcd-dal/feature-extraction-for-CERT-insider-threat-test-datasets in the unzip CERT 5.2v that you can find in r5.2.
3. Run feature_extraction.py code made by [2]
4. Now, you have the dayr5.2.csv to train and test.

## src
We have implemented a Federated learning setting for the task thread detection using FLProx [5], SMOTE and two different model architecture. To avoid noice, we decided to use the top 20 features based on the paper [3]
### FNN
The architecture of the model can be found in "src/detection/fnn_model.py" and trained in the file ffn.py

### Transformer
The architecuture of the model can be found in "src/detection/transformer_model.py" and trained in using the file transformer.py as follow:
``` python -m detection.transformer --num_clients 5 --num_rounds 15 --epochs 3 --mu 0.1 --balanced 1 ```
- mu == 0 means the use of normal FLAVG for aggregation
- balanced==1 means the use of SMOTE [4] for locally creation of syntactic data

Sources:
- [1] indauer, B.: Insider Threat Test Dataset (9 2020). https://doi.org/10.1184/R1/12841247.v1, https://kilthub.cmu.edu/articles/dataset/Insider_Threat_Test_Dataset/12841247
- [2] Le, D.C., Zincir-Heywood, N., Heywood, M.I.: Analyzing data granularity levels for insider threat detection using machine learning. IEEE Trans. on Netw. and Serv. Manag. 17(1), 30–44 (Mar 2020). https://doi.org/10.1109/TNSM.2020.2967721, https://doi.org/10.1109/TNSM.2020.2967721
- [3] Ye, X., Luo, F., Cui, H., Wang, J., Xiong, X., Zhang, W., Yu, J., Zhao, W.: Research on insider threat detection based on personalized federated learning and behavior log analysis. Scientific Reports 15(1), 19214 (Jun 2025). https://doi.org/10.1038/s41598-025-04029-w
- [4] Chawla, N.V., Bowyer, K.W., Hall, L.O., Kegelmeyer, W.P.: Smote: synthetic minority over-sampling technique. J. Artif. Int. Res. 16(1), 321–357 (Jun 2002)
- [5] Li, T., Sahu, A.K., Zaheer, M., Sanjabi, M., Talwalkar, A., Smith, V.: Federated optimization in heterogeneous networks (2020), https://arxiv.org/abs/1812.06127