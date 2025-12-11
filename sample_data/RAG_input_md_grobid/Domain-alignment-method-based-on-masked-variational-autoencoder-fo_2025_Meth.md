# Domain alignment method based on masked variational autoencoder for predicting patient anticancer drug response
Wei Dai
Gong Chen
Wei Peng
Chuyue Chen
Xiaodong Fu
Li Liu
Lijun Liu
Ning Yu

Faculty of Information Engineering and Automation
Kunming University of Science and Technology

650050
Kunming
China, Computer Technology Application Key Lab of Yunnan Province
Kunming University of Science and Technology

650050
Kunming
China, Faculty of Information Engineering and Automation
Kunming University of Science and Technology

650050
Kunming
China, Faculty of Information Engineering and Automation
Kunming University of Science and Technology

650050
Kunming
China, Computer Technology Application Key Lab of Yunnan Province
Kunming University of Science and Technology

650050
Kunming
China, Faculty of Information Engineering and Automation
Kunming University of Science and Technology

650050
Kunming
China, Computer Technology Application Key Lab of Yunnan Province
Kunming University of Science and Technology

650050
Kunming
China, Faculty of Information Engineering and Automation
Kunming University of Science and Technology

650050
Kunming
China, Computer Technology Application Key Lab of Yunnan Province
Kunming University of Science and Technology

650050
Kunming
China, Faculty of Information Engineering and Automation
Kunming University of Science and Technology

650050
Kunming
China, Faculty of Information Engineering and Automation
Kunming University of Science and Technology

650050
Kunming
China, Computer Technology Application Key Lab of Yunnan Province
Kunming University of Science and Technology

650050
Kunming
China, Department of Computing Sciences
State University of New York
The College at Brockport

350 New Campus Drive
14422
Brockport
NY
United States, Faculty of Information Engineering and Automation
Kunming University of Science and Technology

650050
Kunming
China

Publishd on March 14, 2025

Predicting the patient's response to anticancer drugs is essential in personalized treatment plans.However, due to significant distribution differences between cell line data and patient data, models trained well on cell line data may perform poorly on patient anticancer drug response predictions.Some existing methods use transfer learning strategies to implement domain feature alignment between cell lines and patient data and leverage knowledge from cell lines to predict patient anticancer drug responses.This study proposes a domain alignment method based on masked variational autoencoders, MVAEDA, to predict patient anticancer drug responses.The model constructs multiple variational autoencoders (VAEs) and mask predictors to extract specific and domaininvariant features of cell lines and patients.Then, it masks and reconstructs the gene expression matrix, using generative adversarial training to learn domain-invariant features from the cell line and patient domains.These domain-invariant features are then used to train a classifier.Finally, the final trained model predicts the anticancer drug response in the target domain.Our model is experimentally evaluated on the clinical dataset and the preclinical dataset.The results show that our method performs better than other state-of-the-art methods.

☆ This article is part of a special issue entitled: 'Natural language processing -YMETH' published in Methods.

### Introduction
Cancer remains a leading cause of death worldwide despite advancements in diagnosis and treatment.Individual patient responses to anticancer drugs vary significantly due to cancer heterogeneity, highlighting the need for personalized therapy.Hence, accurate drug response prediction can optimize treatment outcomes, minimize side effects, and reduce unnecessary costs.Recently, large-scale drug screening projects like the Cancer Cell Line Encyclopedia (CCLE) [1] and the Genomics of Drug Sensitivity in Cancer (GDSC) [2] have generated valuable cell line-drug response datasets for developing computational models to predict anticancer drug response.Although patient gene expression data are richly recorded.The distribution gap between cell line and patient data hinders the effectiveness of models trained solely on cell lines.Previous works like DeepDSC [3], DeepCDR [4], DIPK [5], VAE-XGBoost [6], MOFGCN [7] and NIHGCN [8] have made significant strides in predicting drug response in cell lines using various approaches.DeepDSC employs autoencoders and Morgan fingerprints, DeepCDR and DIPK combine multi-omics features, VAE-XGBoost uses variational autoencoders and XGBoost, and MOFGCN and NIHGCN utilize heterogeneous graph convolution.Despite their success on cell lines, these models often struggle to generalize to patient data, such as The Cancer Genome Atlas (TCGA).

Transfer learning [9] can effectively solve the above problems.Its core idea is to apply the knowledge learned in the source domain to the target domain for downstream tasks, so that the model can adapt to the environment of the target domain and improve the model performance.When predicting the response of patients to anticancer drugs, transfer learning regards cancer cell line data as the source domain and clinical cancer patient data as the target domain.A variety of transfer learningbased methods for predicting drug response have been proposed, which can be roughly divided into two categories.One is the model-based approach, which consists of two stages: the first stage is to pre-train the model using source domain data, and the second stage is to fine-tune the pre-trained model using labeled target domain data.For example, Ma et al. proposed TCPR [10], which is a small sample learning model that is first trained on a large-scale cell line dataset and then finetuned using a labeled patient dataset to make it suitable for predicting patients' anticancer drug responses.However, this type of method still requires labeled target domain data.Another class of methods is domain-alignment based methods, which do not require labeled target domain data.It maps the source domain data and the target domain data into the same latent space and trains the model using some constraints, including MMD (maximum mean distribution difference) [11,12], covariance difference [13], and generative adversarial methods [14].This type of method can not only effectively reduce the difference between the source domain and the target domain, but also achieve feature adaptation between the two domains.For example, Chen and Ma et al. [11] mapped cell line data and clinical sample data into a latent space and used MMD loss to keep the feature distribution of the source domain and the target domain consistent, obtaining effective feature representation to improve model performance.ADAE [15] introduces an adversarial model to remove the confusing information learned from the autoencoder, thereby obtaining more effective information and features in the source and target domains for downstream tasks.He and Wu et al. proposed CODE-AE [12], which constructs three autoencoders and an adversarial module to extract shared and private features of the target and source domains, and then uses the shared features for downstream tasks.Here, the 'private feature' refers to the domain-specific features.

Traditional autoencoders (AEs) compress input data into a lowdimensional latent representation through an encoder, and then reconstruct it back to the original input data through a decoder.However, Traditional autoencoders (AEs) often overlook the feature distribution of the data during encoding.The variational autoencoders (VAE) [16] can solve this problem well.VAE is a generative model that combines autoencoders' encoding ability and the variational inference principle.During the encoding process, the input data is mapped to a probability distribution, and the decoder samples from this distribution to generate data to reconstruct the original input data.Its goal is to minimize the reconstruction error and maximize the similarity between the latent distribution and the prior distribution (achieved through KL divergence).By encoding it into a probability distribution and introducing a regularization term (KL divergence), the model considers the feature distribution of the data, effectively encoding the source domain data into features that approximate the target domain.This approach alleviates distribution differences between the source domain and the target domain during transfer learning.

Masked Language Modeling (MLM) Pretraining is a popular pretraining method in large language models (LLMs).It trains the model by randomly masking some words in the input sequence and using the context to predict the masked content.The low-dimensional embedding obtained in this way can effectively capture the contextual relationship and semantic features, thereby improving the model's understanding and prediction ability of language structure, for example, BERT proposed by Devlin Jacob et al. [17].Similar strategies are also applied to single-cell clustering.For example, scMAE [18] designs a masked autoencoder model to predict the masked gene expression data.Finally, it effectively learns cell low-dimensional representations and improves the performance of downstream task models.

Based on the above factors and inspirations, we propose a new domain-alignment method based on masked variational autoencoders, MVAEDA, to predict patients' anticancer drug response.It is shown in Fig. 1.First, we construct three variational autoencoders (VAE) and mask predictor modules to extract shared features (domain-invariant features) and private features of the source and target domains, maximize the difference between their shared and private features through the orthogonality constraints between them, and utilize a generative adversarial approach to align the feature distributions between the source and target domains.Finally, we will train a classifier using the domain-invariant features of the source domain and predict patients' anticancer drug response with the trained model.We apply this model for samples from the clinical dataset of The Cancer Genome Atlas (TCGA) and the preclinical data of breast cancer patient-derived xenograft (PDX)-derived tumor cell (PDTC) to predict anticancer drug response.The results show that our method performs excellently compared with other state-of-the-art methods.In summary, compared with previous methods, our contributions are as the follows:

MVAEDA leverages variational autoencoders (VAEs) combined with a novel mask strategy to learn domain-invariant feature representations.A dedicated mask predictor guides the model to learn domain-invariant features by effectively encoding source and target domain data.

MVAEDA constructs three distinct variational autoencoders (VAEs) to capture shared (domain-invariant) features, as well as private features specific to the source and target domains.This multi-VAE architecture facilitates a more robust handling of data uncertainty and promotes a smoother, more structured latent space.

Extensive experiments were conducted to evaluate the effectiveness of the MVAEDA model on a clinical dataset from The Cancer Genome Atlas (TCGA) and a preclinical dataset from Patient-Derived Tumor Cell (PDTC).The results demonstrate that MVAEDA outperforms state-ofthe-art algorithms for the majority of tested drugs.Furthermore, integrating features extracted by MVAEDA with DeepDCR and DeepDSC models significantly improves their performance, validating the effectiveness of our feature extraction method.

### Material
We utilized gene expression profiles from cell lines and tumor tissue samples in a previous research [12], including 1,305 cancer cell line samples from the Cancer Cell Line Encyclopedia (CCLE) database [1] and 9,808 tumor tissue samples from The Cancer Genome Atlas (TCGA) [19].We focused on the top 1000 genes with the highest unique expressions from cancer cell lines and tumor tissue samples respectively according to [20], and combined the two gene sets to obtain a total of 1426 genes.Therefore, both patients and cell lines only focus on the gene expression values of these 1426 genes.The test datasets were the clinical dataset of The Cancer Genome Atlas (TCGA) and the preclinical data of breast cancer patient-derived xenograft (PDX)-derived tumor cell (PDTC) [21].To label patient samples in TCGA from [12], we defined sensitivity based on "new tumor event days after treatment.".The TCGA data set includes five drugs: cisplatin (Cis), 5-fluorouracil (Fu), gemcitabine (Gem), sorafenib (Sor) and temozolomide (Tem).For PDTC, we selected 50 drugs with known protein targets and for which cell line response data were available in GDSC.The median AUC value across all drugs in PDTC was used as the classification threshold to construct a binary label for the drug response of the PDTC samples.The number of labeled samples for the five drugs in TCGA and some drugs in PDTC are shown in Table 1 and Table 2, respectively.

### Method
Our MVAEDA model involves two key steps to predict patients' anticancer drug responses (see Fig. 1):Step 1: Domain-invariant feature extraction; Step 2: Patient drug sensitivity classifier training and prediction.At the first step, three Variational Autoencoders (VAEs) are employed to encode shared and specific features for samples in the source and target domains.Masking and reconstructing techniques are utilized to facilitate this feature learning process.A WGAN-GP architecture is employed to align shared features between the source and target domains.This step involves minimizing three loss functions: reconstruction loss, orthogonality loss, and the generative-adversarial loss of the WGAN-GP.At the second step, the domain-invariant features learned in the first step are utilized as input for a classifier to predict patients' anticancer drug responses.

### Domain-invariant feature extraction
We regard cell line gene expression data X s = { x

}N t i=1 ∈ R Nt×1426 as source and target domain data, respectively, where N s = 1305 and N t = 9808 represent the number of cell line and patient data samples used in pretraining.We use these data to pre-train VAE to extract domaininvariant features.

We mask the gene expression matrices to introduce variability and perturbations, thereby obtaining the cell-line-masked gene expression matrix X M s and the patient-masked gene expression matrix X M t .The progress involves three steps: (1) Gene expression values within each gene are randomly shuffled in both the source and target domains.(2) Use Bernoulli distribution to generate the mask matrix M = {M s , M t } in the source and target domains, respectively.The mask matrix is the same size as the gene expression matrix, determining which gene expression values are modified.A value of 1 indicates modification, while 0 leaves the value unchanged.(3) Obtain the masked gene expression matrix

by applying element-wise operations.The calculation can be expressed as:

where X ij represents the element in the i-th row and j-th column of the original gene expression matrix X = {X s ,X t }, X ʹ ij denotes the element in the i-th row and j-th column of the randomly permuted gene expression matrix, X M ij represents the element in the i-th row and j-th column of the masked gene expression matrix.

Next, we built three variational autoencoders: VAE source , VAE target , and VAE shared , which respectively input the cell line and patient masked gene expression matrix to extract private cell line features Z sp , the private patient feature Z tp , the domain-invariant features shared by cell  lines Z ss and the patients Z ts .The formula for the variational autoencoders is as follows:

t , μ represents the mean, σ 2 denotes the variance, ∊ represents Gaussian noise, and 32-dimensional features Z represents Z sp or Z tp or Z ss or Z ts .

We utilize the learned latent features to reconstruct the gene expression matrix.The reconstruction process involves four components: source domain private reconstruction, source domain shared reconstruction, target domain private reconstruction and target domain shared reconstruction.Source domain private reconstruction uses the source domain private features from the source domain mask gene matrix to reconstruct the original gene expression matrix of the source domain.Source domain shared reconstruction uses the shared features from the source domain mask gene matrix to reconstruct the original gene expression matrix of the source domain.Target domain private reconstruction utilizes the target domain private features from the target domain mask gene matrix to reconstruct the original gene expression matrix of the target domain.Target domain shared reconstruction employs the shared features from the target domain mask gene matrix to reconstruct the original gene expression matrix of the target domain.

Take source domain private reconstruction for example, this process involves two steps: (1) The mask predictor uses the latent embedding information Z sp obtained from VAE source to predict whether the input X M s is masked and obtains the predicted mask matrix Msp The mask predictor is implemented using the following formula:

where

is the mask predictor, implemented using the linear layer, and the weights are

. Therefore, different mask predictors are constructed according to the different inputs Z to generate four mask matrices M = { Msp , Mtp , Mss , Mts } of cell line private features, patient private features, cell line domain-invariant features, and patient domain-invariant features.There are two mask predictors for cell line and patient private features respectively, and one mask predictor shared by cell line and patient domain-invariant features.The model uses the cross entropy loss between the predicted mask matrix M and the true mask matrix M to calculate the mask estimation loss.

where d = { s p , s s , t p , t s } represents the private features and shared features from the source domain and the target domain, M

d and

represents the element at the i-th row and j-th column of the input mask matrix M and predicted mask matrix M of the corresponding domain.Specially, we use the following cross entropy loss to train mask predictor of the source domain private features:

The predicted mask matrix M and the potential embedding feature Z are concatenated and input into the decoder to reconstruct the original gene expression.The formula is as follows:

where ⊕ represents concatenation.Decoder is a two-layer fully connected decoder.Because there are invariant features and shared features in the source domain and the target domain as well as the corresponding mask prediction matrix, four reconstructed gene expression matrices are output.Then the model calculates the reconstruction loss of these four gene expression matrices respectively to optimize the model.

In the reconstruction loss, we also assign different weights to masked and unmasked genes.Taking the source domain private features as an example, the weighted mean square error (MSE) loss function used for reconstruction is as follows:

where X(ij) sp represents the element of the i-th row and j-th column of the predicted matrix of the source domain private reconstruction, which is calculated by the source domain private feature information Z sp and the corresponding prediction mask matrix M(ij) sp (see Formula ( 8)).The

s is given by Formula 9, which is calculated based on the mask matrix M (ij) s and the hyperparameter λ (λ = 0.75).The parameter λ determines the importance of the masked samples.

Hence, the total loss of the source domain private reconstruction is expressed as:

where L sp -MSE and L sp-mask represent the mask-weighted mean square error (MSE) loss and mask estimation loss of source domain private reconstruction, respectively.KL(μ, σ 2 ) = 1 2 ( -logσ 2 +μ 2 +σ 2 -1), represents the KL divergence of the source domain private autoencoder.

α and β are balancing hyperparameters, set to 0.7 and 0.1, respectively.

We use a similar approach to calculate private and shared reconstruction losses in both the source and target domains.Notably, the shared reconstructions in the source and target domains utilize the same encoder, mask predictor and decoder.The total loss for gene expression matrix reconstruction is then determined:

Additionally, an orthogonality loss is adopted to maximize the difference between the extracted private and shared features:

Finally, we adopt the WGAN-GP generative adversarial network architecture [22] to train our model and align the shared features between the source and target domains.This architecture involves a discriminator network (D) that introduces an additional objective constraint equation to encourage domain-invariant features of cell lines and patients generated by the shared autoencoders.

where Z

) sp , ‖⋅‖ denotes the L2 norm, γ is set to 10, and Z = ηZ s + (1 -η)Z t , where η is sampled from the standard normal distribution U(0,1).Summary, Algorithm lists the W. Dai et al.Methods 238 (2025) 61-73

### Patient drug sensitivity classifier training
In this stage, we use the domain-invariant features of the source domain to train a classifier C to predict the patient's anticancer drug response.The classifier C consists of two linear layers, a batch normalization layer, a RELU activation function layer and a sigmoid layer.

The training loss is as follows:

Where Z (i) ss represents the i-th sample in Z ss (domain-invariant features of the source domain), N s-train is the number of training samples of the source domain data, σ(⋅) is the sigmoid function, and y i represents the true label corresponding to the source domain data.Finally, we input the domain-invariant features of the patients into classifier C and use the trained classifier C to predict the patients' anticancer drug response.

### Experiment
### Baseline and Experimental Setup
To access the performance of our model in predicting patients' anticancer drug responses, we conduct a comprehensive comparison with state-of-the-art transfer learning-based methods.These methods include Codeae-adv [12], Codeae-mmd [12], ADAE [15], DAE [23], DSN-MMD [24], DSN-DANN [24], SCAD [25] and scDEAL [11].In addition, we compare our method with recent anticancer drug response prediction methods on cell line datasets, such as DeepCDR [4] and DeepDSC [3].Since the two methods lack a cross-domain feature fitting training process, we used the cell line and patient domain-invariant features learned by the model as input of the model to comprehensively evaluate the effectiveness of the learned domain-invariant features.The two modified input feature models are denoted as DeepCDR + F and DeepDSC + F, respectively.

We employed a rigorous evaluation process to train MVAEDA and assess its performance.Our MVAEDA model involves two key steps to predict patients' anticancer drug responses (see Fig. 1): Step 1: Domaininvariant feature extraction; Step 2: Patient drug sensitivity classifier training and prediction.In the first step, we train a model to encode domain-invarient features from source and target domain data.We utilized 1305 cancer cell line samples from the CCLE as the source domain training set and 9808 tumor tissue samples from TCGA as the target domain training set.To generate validation sets, we first filtered the CCLE data, removing disease categories with fewer than two samples.Stratified sampling by disease category was then performed on both the filtered CCLE data and the TCGA data.10 % of the CCLE samples (134 cell lines) were allocated to the source domain validation set, and an equal number of TCGA samples, stratified by disease category, formed the target domain validation set.Model training employed an early stopping strategy, terminating training if the validation loss did not decrease for 50 epochs.In the second step, we train classifier for each drug under five fold cross-validation.The recorrsponding cell-line response data and the domain-invarient features learned in the first step serve as input.Patient data from the target domain is test set.For each drug, the cell-line response data was divided into five subsets, with four subsets for training the classifier and one subset for validation.The classifier with the highest performance in the validation set was selected to test patient response prediction.The entire process was repeated ten times and the final results were obtained by averaging the evaluation metrics across these ten independent runs of five-fold cross-validation.Seven common evalation metrics, AUC, AUPRC F1, MCC, ACC, Precision, and Recall, were used to evaluation the performance of each method.

For hyperparameter tuning, during domain-invariant feature  Early stopping with a patience of 20 epochs was implemented to prevent overfitting.We utilized grid search and cosine annealing to determine optimal learning rates from {0.01 and 0.001}.Parameters for other transfer learning-based methods were set according to recommendations from Codeae [10], SCAD [25] and scDEAL [11], ensuring consistency with previous research.For the anticancer drug prediction method on the cell line dataset, the parameters were set according to those mentioned in the original article.

### Experimental results
### Drug response prediction based on clinical TCGA dataset
We evaluated MVAEDA's performance on the TCGA dataset for five selected drugs.Table 3 presents the AUC, AUPRC, F1, MCC, ACC, Precision, and Recall values for each method.MVAEDA achieved the highest AUC and AUPRC on Sor (Sorafenib), Gem (Gemcitabine), and Fu (Fluorouracil).Although its performance on Cis (Cisplatin) was slightly lower, MVAEDA still demonstrated robust results.The highest ACC was achieved on Sor and Tem (Temozolomide), while the highest MCC and Precision were obtained on Sor, Tem, and Gem.Notably, MVAEDA outperformed other methods in the average AUC, AUPRC, MCC, ACC, and Precision across all five drugs.Compared to the next best approach for each average metric, MVAEDA achieved improvements of 4.915 %, 6.407 %, 10.165 %, 4.842 %, and 6.715 %, respectively, demonstrating the model's superior ability to distinguish samples and predict positive classes accurately.However, due to the choice of the classification threshold (set to 0.5 in this study), the model's predictions for the positive class were relatively conservative, leading to slightly lower Recall and F1 scores.Nevertheless, MVAEDA's higher MCC further validates its excellent overall performance in predicting both positive and negative classes.Additionally, the domain-invariant features extracted by MVAEDA enhanced the performance of DeepCDR and DeepDSC, demonstrating the effectiveness of our method in capturing domaininvariant features.

### Prediction of drug response from preclinical PDTC data
We assessed MVAEDA's performance on the PDTC dataset, predicting responses to 50 drugs.Each drug was treated as a separate task, following the approach in Codeae [10].Fig. 2 illustrates the individual drug performance, while Table 4 shows the average AUC, AUPRC, F1, MCC, ACC, Precision, and Recall values for all drugs in the PDTC dataset.Compared with other methods, MVAEDA achieved the highest average AUC, AUPRC, MCC, ACC, and Precision.Similar to the TCGA dataset results, the classification threshold (set to 0.5) led to relatively conservative predictions for the positive class, resulting in lower Recall and F1 scores.Despite this, MVAEDA's higher MCC further validates its robust overall prediction performance across positive and negative samples.Furthermore, replacing the raw gene expression profiles with the

### Parameter analysis
We conducted a parameter analysis on the model's masking rate,  parameters α and λ in the loss function calculation, as well as the learning rate, to investigate the impact of different parameters on the model's performance.These analyses were all performed on the TCGA dataset.Table 6 shows that a low masking rate may fail to effectively learn complex features and contextual relationships, while a high masking rate may result in insufficient information in the input, making it difficult for the model to capture contextual information or reconstruct the complete content, thereby reducing the model's performance.

Based on this analysis, we set the masking rate to 40 %.

Table 7 indicates that overly emphasizing either predicting masked positions or reconstruction may decrease the model's performance.When α = 0.7, the highest values across all average metrics are achieved.Therefore, we set α = 0.7.Table 8 indicates that lower or higher weights lead to a decline in model performance.Lower weights may result in insufficient learning signals for masked samples, preventing the model from fully utilizing the information of the masked samples.Higher weights, on the other hand, may cause the model to overly focus on the masked samples, leading to a deviation from the overall data distribution.Therefore, we set λ = 0.75.In Table 9, the "Lr" column contains two numbers: the first represents the learning rate during non-adversarial training, and the second represents the learning rate during adversarial training.The results show that when the learning rates are set to (0.001, 0.001), the average AUC, AUPRC, F1, MCC, ACC, and Precision achieve their highest values, while Recall achieves the second-highest value.Therefore, we set the learning rates to (0.001, 0.001).

### UMAP visualization
We employed UMAP tool to visualize and cluster drugs and cell-lines based on embeddings generated by MVAEDA.For each drug in TCGA dataset, we map both cell lines and patients based on their initial and domain-invariant feature learned by MVAEDA.For each drug, Fig. 3 (1) illustrates the distribution of the original data, with green dots representing CCLE samples and orange dots representing TCGA samples.The clear separation between these points highlights the distribution differences between the two domains in their original feature space.Fig. 3 (2) displays the domain-invariant features of cell lines and patient samples generated by our model, demonstrating significant overlap between the two domains.This indicates that the generated embeddings effectively reduced the distribution differences between the two domains.Furthermore, we used k-means clustering to group the cell lines or patients based on their original or domain-invariant features.Fig. 3 (3-6) shows how cell lines or patients can be divided into two groups, representing sensitivity and resistance to drugs, based on their original or domain-invariant features.We also calculated clustering evaluation metrics, including the Silhouette Coefficient (SC), Davies-Bouldin Index (DBI), and Normalized Mutual Information (NMI).Table 10 demonstrates that the embedded features effectively grouped the cell line data and patient data into two clusters, achieving both compactness within clusters and separability between them.This suggests the domaininvariant features' ability to distinguish between sensitive and resistant group to a certain extent.Overall, the results indicate that the model possesses discrimination capability.However, the performance may be limited by the lack of joint training between the classifier and feature extractor.

### Conclusion
This work introduces MVAEDA, a novel method for predicting anticancer drug response in patients based on masked variational autoencoders.Unlike traditional transfer learning methods, MVAEDA employs variational autoencoders (VAEs) and a mask strategy with a mask predictor to learn domain-invariant latent representations.We evaluate it on a selected dataset from the clinical TCGA dataset and the preclinical PDTC dataset.For most drugs, its AUC, AUPRC, MCC, ACC and Precision values are higher than other existing methods.In addition, we input the features extracted by our method into DeepDCR and DeepDSC, which can effectively improve the performance of the model, indicating the effectiveness of our feature extraction.Finally, we show through ablation experiments that our mask strategy and the use of variational autoencoder (VAE) help improve model performance.However, our model still needs to be improved.The features of drugs can effectively distinguish different drugs.The fusion of drug features may better represent the patient's response to different drugs, and a good downstream task design can effectively improve the performance of the model.Therefore, in the future, we will consider improving the model by reasonably adding drug features and designing good downstream tasks.

### Table 10
Clustering results of drug cell line data and patient data: original and learned features.

Drug Cell Patient Sihouette DBI NMI Sihouette DBI NMI Cis Initial features 0.20081 1.78684 0.07254 0.14360 2.15607 0.15205 Learned embeddings 0.77217 0.58945 0.05119 0.75154 0.56652 0.17871 Sor Initial features 0.19925 1.79596 0.12494 0.28761 1.38829 0.15961 Learned embeddings 0.62739 1.96519 0.07518 0.53468 0.82861 0.11724 Tem Initial features 0.20008 1.79592 0.13782 0.24457 1.59293 0.06863 Learned embeddings 0.56075 1.82806 0.03579 0.27834 1.77332 0.03028 Gem Initial features 0.20083 1.78696 0.06374 0.29373 1.87504 0.00777 Learned embeddings 0.45870 1.14313 0.00782 0.24769 1.29075 0.01283 Fu Initial features 0.20101 1.78787 0.09966 0.09211 2.36416 0.01535 Learned embeddings 0.17191 2.09089 0.04991 0.18268 1.33097 0.13141

Fig. 1. workflow of MVAEDA.(a) MVAEDA input data.MVAEDA input includes cell line gene expression matrix and patient gene expression matrix.(b) Domaininvariant feature extraction.Mask the data and extract it using a shared encoder.(c) Classifier training and prediction.Use the trained model to predict patient anticancer drug response.

extraction, we used a cosine annealing learning rate of 0.001 and early stopping with a patience of 50 and 20 epochs for models with and without generative adversarial training, respectively.And grid search was performed on the training epochs to store models at different pretraining epochs.The training epochs without adversarial training were set as (0, 100, 300), while the training epochs with adversarial training were set as (100, 200, 300, 500, 750, 1000, 1500, 2000, 2500, 3000).For the classifier training phase, we set the same training epochs as those used during the adversarial training in the domain-invariant feature extraction step.

Fig. 2. Comparison of the prediction performance of each method on the PDTC dataset.Comparison of the predicted AUC (a) and AUPRC (b) values for the response prediction of each method for each drug in the PDTC 50 drug dataset.

Fig. 3. UMAP visualization results.(1) represents the distribution of the original data; (2) represents the distribution of domain-invariant features learned by MVAEDA.(3-6) represent the initial features and learned embedding features of the drug's cell line data, the initial features and learned embedding features of the drug's patient data.

TCGA drug sensitivity and resistance sample size.

PDTC partial drug sensitivity and resistance sample size.

Comparison evaluation metric values of TCGA drug.Source Domain Xs, Target Domain Xt, batch size b, pretrain epoch ep, GAN epoch eg, number of steps per encoders update ng 2: Output: Source domain Shared Feature Zs s and Target domain shared Feature Zt s 3: for epoch = 1 to ep do Calculate the loss L recon , L ortho 8: Update VAEsource, VAEtarget, VAE shared , Decoder mask with L recon + L ortho

(continued )

Average evaluation metric of each method in PDTC dataset.

Results of ablation experiments.

Experimental Results for Different α Parameters.

Experimental Results for Different λ Parameters.

Experimental Results for Different Learning Rates.


### Acknowledgment

This work is supported in part by the National Natural Science Foundation of China under grant No.62472202, No.61972185 and Yunnan Ten Thousand Talents Plan young.

62472202


61972185
Yunnan Ten Thousand Talents Plan young

### Availability and implementation.

The data and source code are available at: https://github.com/weiba/MVAEDA

### Data availability

Data will be made available on request.

### Ablation Experiment results

domain-invariant features extracted by MVAEDA significantly improved the performance of DeepCDR and DeepDSC.The use of our masking strategy also enhanced the performance, with average AUC, AUPRC, and Precision improving by 0.545 %, 0.527 %, and 3.184 %, respectively, compared to MVAEDA without masking.These results demonstrate the exceptional capability of MVAEDA in predicting patient responses to anticancer drugs in the PDTC dataset.

To assess the impact of our masking strategy, VAE, adversarial training and orthogonal loss, we conducted ablation experiments on the TCGA dataset.The results in Table 5 indicate that all these components positively contribute to the performance.Removing the masking strategy (MVAEDA w/o mask) resulted in a decrease in all average metrics compared to the complete model.Specifically, the average AUC decreased by 1.355 %, the average AUPRC by 2.707 %, the average F1 by 1.496 %, the average ACC by 0.823 %, the average MCC by 2.135 %,

### Declaration of competing interest

The authors declare that they have no known competing financial interests or personal relationships that could have appeared to influence the work reported in this paper.


## References
**[1]** The Cancer Cell Line Encyclopedia enables predictive modelling of anticancer drug sensitivity *J Barretina et al.* *Nature* (7391) https://doi.org/10.1038/nature11003 [doi.org](https://doi.org/10.1038/nature11003) [doi.org](https://doi.org/10.1038/nature11003).
**[2]** Genomics of Drug Sensitivity in Cancer (GDSC): a resource for therapeutic biomarker discovery in cancer cells *W Yang et al.* *Nucleic Acids Res* (1) https://doi.org/10.1093/nar/gks1111 [doi.org](https://doi.org/10.1093/nar/gks1111) [doi.org](https://doi.org/10.1093/nar/gks1111).
**[3]** DeepDSC: A Deep Learning Method to Predict Drug Sensitivity of Cancer Cell Lines *M Li et al.* *IEEE/ACM Trans. Comput. Biol. Bioinf* (2) https://doi.org/10.1109/TCBB.2019.2919581 [doi.org](https://doi.org/10.1109/TCBB) [doi.org](https://doi.org/10.1109/TCBB).
**[4]** DeepCDR: a hybrid graph convolutional network for predicting cancer drug response *Q Liu et al.* *Bioinformatics* (Supplement_2) https://doi.org/10.1093/bioinformatics/btaa822 [doi.org](https://doi.org/10.1093/bioinformatics/btaa822) [doi.org](https://doi.org/10.1093/bioinformatics/btaa822).
**[5]** Improving drug response prediction via integrating gene relationships with deep learning *P Li et al.* *Brief. Bioinform* (3) https://doi.org/10.1093/bib/bbae153 [doi.org](https://doi.org/10.1093/bib/bbae153) [doi.org](https://doi.org/10.1093/bib/bbae153).
**[6]** Predicting chemotherapy response using a variational autoencoder approach *Q Wei and S Ramsey* *BMC Bioinf* https://doi.org/10.1186/s12859-021-04339-6 [doi.org](https://doi.org/10.1186/s) [doi.org](https://doi.org/10.1186/s).
**[7]** Predicting drug response based on multi-omics fusion and graph convolution *W Peng et al.* *IEEE J. Biomed. Health Inform* (3) https://doi.org/10.1109/JBHI.2021.3102186 [doi.org](https://doi.org/10.1109/JBHI.2021.3102186) [doi.org](https://doi.org/10.1109/JBHI.2021.3102186).
**[8]** Predicting cancer drug response using parallel heterogeneous graph convolutional networks with neighborhood interactions *W Peng et al.* *Bioinformatics* (19) https://doi.org/10.1093/bioinformatics/btac574 [doi.org](https://doi.org/10.1093/bioinformatics/btac574) [doi.org](https://doi.org/10.1093/bioinformatics/btac574).
**[9]** A comprehensive survey on transfer learning *F Zhuang et al.* *Proc. IEEE* (1) https://doi.org/10.1109/JPROC.2020.3004555 [doi.org](https://doi.org/10.1109/JPROC.2020.3004555) [doi.org](https://doi.org/10.1109/JPROC.2020.3004555).
**[10]** Fewshot learning creates predictive models of drug response that translate from highthroughput screens to individual patients *J Ma et al.* *Nature Cancer* (2) https://doi.org/10.1038/s43018-020-00169-2 [doi.org](https://doi.org/10.1038/s43018-020-00169-2) [doi.org](https://doi.org/10.1038/s43018-020-00169-2).
**[11]** Deep transfer learning of cancer drug responses by integrating bulk and single-cell RNA-seq data *J Chen et al.* *Nat. Commun* (1) pp. 6494 https://doi.org/10.1038/s41467-022-34277-7 [doi.org](https://doi.org/10.1038/s41467-022-34277-7) [doi.org](https://doi.org/10.1038/s41467-022-34277-7).
**[12]** A context-aware deconfounding autoencoder for robust prediction of personalized clinical drug response from cell-line compound screening *D He et al.* *Nat. Mach. Intell* (10) https://doi.org/10.1038/s42256-022-00541-0 [doi.org](https://doi.org/10.1038/s) [doi.org](https://doi.org/10.1038/s).
**[13]** Out-ofdistribution generalization from labelled and unlabelled gene expression data for drug response prediction *H Sharifi-Noghabi et al.* *Nat. Mach. Intell* (11) https://doi.org/10.1038/s42256-021-00408-w [doi.org](https://doi.org/10.1038/s42256-021-00408-w) [doi.org](https://doi.org/10.1038/s42256-021-00408-w).
**[14]** TUGDA: task uncertainty guided domain adaptation for robust generalization of cancer drug response prediction from in vitro to in vivo settings *R Peres Da Silva et al.* *Bioinformatics* (Supplement_1) https://doi.org/10.1093/bioinformatics/btab299 [doi.org](https://doi.org/10.1093/bioinformatics/btab299) [doi.org](https://doi.org/10.1093/bioinformatics/btab299).
**[15]** Adversarial deconfounding autoencoder for learning robust gene expression embeddings *A Dincer et al.* *Bioinformatics* (Supplement_2) https://doi.org/10.1093/bioinformatics/btaa796 [doi.org](https://doi.org/10.1093/bioinformatics/btaa796) [doi.org](https://doi.org/10.1093/bioinformatics/btaa796).
**[16]** Auto-encoding variational bayes *D Kingma and M Welling* https://doi.org/10.48550/arXiv.1312.6114 [doi.org](https://doi.org/10.48550/arXiv.1312.6114) [doi.org](https://doi.org/10.48550/arXiv.1312.6114).
**[17]** Bert: Pre-training of deep bidirectional transformers for language understanding *J Devlin et al.* https://doi.org/10.48550/arXiv.1810.04805 [doi.org](https://doi.org/10.48550/arXiv.1810.04805) [doi.org](https://doi.org/10.48550/arXiv.1810.04805).
**[18]** scMAE: a masked autoencoder for single-cell RNA-seq clustering *Z Fang et al.* *Bioinformatics* (1) https://doi.org/10.1093/bioinformatics/btae020 [doi.org](https://doi.org/10.1093/bioinformatics/btae020) [doi.org](https://doi.org/10.1093/bioinformatics/btae020).
**[19]** Evaluating the molecule-based prediction of clinical drug responses in cancer *Z Ding et al.* *Bioinformatics* (19) https://doi.org/10.1093/bioinformatics/btw344 [doi.org](https://doi.org/10.1093/bioinformatics/btw344) [doi.org](https://doi.org/10.1093/bioinformatics/btw344).
**[20]** Leveraging TCGA gene expression data to build predictive models for cancer drug response *E Clayton et al.* *BMC Bioinf* https://doi.org/10.1186/s12859-020-03690-4 [doi.org](https://doi.org/10.1186/s12859-020-03690-4) [doi.org](https://doi.org/10.1186/s12859-020-03690-4).
**[21]** A biobank of breast cancer explants with preserved intra-tumor heterogeneity to screen anticancer compounds *A Bruna et al.* *Cell* (1) https://doi.org/10.1016/j.cell.2016.08.041 [doi.org](https://doi.org/10.1016/j.cell.2016.08.041) [doi.org](https://doi.org/10.1016/j.cell.2016.08.041).
**[22]** Wasserstein generative adversarial networks *M Arjovsky et al.*.
**[23]** Extracting and composing robust features with denoising autoencoders *P Vincent et al.* https://doi.org/10.1145/1390156.1390294 [doi.org](https://doi.org/10.1145/1390156.1390294) [doi.org](https://doi.org/10.1145/1390156.1390294).
**[24]** Domain separation networks *K Bousmalis et al.* pp. 29.
**[25]** Enabling Single-Cell Drug Response Annotations from Bulk RNA-Seq Using SCAD *Z Zheng et al.* *Adv. Sci* (11) pp. 2204113 https://doi.org/10.1002/advs.202204113 [doi.org](https://doi.org/10.1002/advs.202204113) [doi.org](https://doi.org/10.1002/advs.202204113).
