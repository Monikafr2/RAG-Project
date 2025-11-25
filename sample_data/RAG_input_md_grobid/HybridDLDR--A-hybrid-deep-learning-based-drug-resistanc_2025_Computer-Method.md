# HybridDLDR: A hybrid deep learning-based drug resistance prediction system of Glioblastoma (GBM) using molecular descriptors and gene expression data
Sajid Naveed
Mujtaba Husnain
Najah Alsubaie

Department of Computer Science
Faculty of Computing
The Islamia University of Bahawalpur

63100
Pakistan, Department of Information Technology
Faculty of Computing
The Islamia University of Bahawalpur

63100
Pakistan, Department of Computer Sciences
College of Computer and Information Sciences
Princess Nourah bint Abdulrahman University (PNU)

11671
Riyadh
Saudi Arabia

Publishd on June 27, 2025

Background and Objective: Glioblastoma (GBM), a very aggressive type of brain tumor, sometimes creates a chemoresistant state that compromises the effectiveness of chemotherapy and leads to serious clinical complications in treatment.Predicting drug resistance is crucial for the improvement of medication effect during cancer treatment.Assessing drug resistance is difficult due to the pricey chemotherapeutic trails and prolonged laboratory investigations.Deep learning plays a significant role in drug resistance prediction nowadays.Methods: This paper presents a novel deep learning model that combines Convolutional Neural Networks (CNN), Long Short Term Memory Networks (LSTM), and transformer architectures to predict drug resistance.The proposed application acts as a system that estimate the resistance of drugs based on gene expression details and chemical properties.

As compared with existing model for drug resistance prediction, proposed model achieved lower Mean Squared Error (MSE) of 0.4109 and Mean Absolute Error (MAE) of 0.5040, along with higher  2 of 0.9635 and pearson correlation of 0.9999.Conclusions: This work significantly advances the fields of pharmacogenomics and personalized medicine through an in-depth evaluation that includes complex performance metrics and visualizations.

### Introduction
According to Gottesman et al. (2023) GBM is very aggressive type of brain tumor, Sometimes it creates a chemoresistant state that negatively affects the results of chemotherapy.The interaction of epigenetic and genetic features has been investigated as an important factor in drug resistance in GBM, demonstrating the complexity of this type of cancer [1].Some GBM-related genes develop chemoresistance during treatment [2].

In order to address the issue of drug resistance, personalized treatments are necessitated and require an understanding of drug resistance pathways [3].Although resistance to personalized medication in GBM remains an obstacle that requires further exploration of the underlying molecular pathways, these drugs have shown promise in treating the disease [4].The optimal treatment for GBM could be selected by evaluating the drug resistance in cancer genes.Advanced cancer treatments with Half Maximal Inhibitory Concentrations (IC50) have also been practiced nowadays [5].Expression promoter methylation and circadian regulation of MGMT may be a factor that increases chemosensitivity in GBM treatment [6].Sensitivity to chemotherapy is promoted by GBM stem cells, which have the unique ability to self-renew and show lower resistance to chemotherapy [7].

Since Trim25 inhibited further cleavage of ITPKB, the glioma was also resistant to chemotherapy [2].Personalized medicine has marked the emergence of a new approach to medicine where treatment, management strategies, and diagnostic methods are the cure for an individual's cancer type and stage [2].By using biological markers, oncologists can ensure that their approaches are more targeted by personalized medicine based on the unique genetic changes found in malignancies [8].Precision oncology is a promising application of personalized medicine that personalizes cancer treatment by applying genetic and molecular data.[9].A model that precisely responds to certain characteristics in a personalized way (a method known as personalized medicine) is an admirable strategy for managing malignancy [10].Personalized medicine has introduced an innovative way to treat cancer based on the genetics and circumstances of patients [11].

The main difference between personalized medicine and traditional treatments is that personalized treatments are designed specifically based on genetic mutations and the degree of drug sensitivity [12].Sometimes, due to drug resistance similar medicines and treatments do not work for similar symptoms and conditions.Personalized medicine then plays an significant role in predicting the amount of drug resistance to a particular chemotherapy [13].Because this type of therapy is based on genetic mutation, it is also effective in reducing the side effects and reactions with other drugs.The method, which represents a paradigm shift in healthcare towards personalized care, involves evaluating massive volumes of data about medical history, lifestyle, genetic, and environmental factors to decide the best course of action for cancer patients [14].

Precision medicine has great potential, but as complex diseases involve many genetic and non-genetic risk factors and heterogeneous patients, there are obstacles along the way.Drug resistance is a major obstacle in the development of anticancer drugs and in the treatment of cancer [15].Estimation of drug resistance plays an leading role in optimizing the effect of drug treatment [16].Deep learning models utilizing gene expression are not only useful for cancer treatments but are also widely used in drug design, drug resistance, and biomarker identification [17].The majority of GBM patients show resistance to almost all traditional therapies [18].Predicting drug resistance is crucial to the improvement of personalized medicine [19].

AI-based drug sensitivity prediction models face several obstacles, including overfitting, interpretation issues, integration challenges with heterogeneous data, and the need for improved predictive accuracy [16].In addition, some prediction models are complicated to understand and apply in clinical settings [20], making it difficult to understand the prediction process.Moreover, the complexity of diseases such as cancer, which involve complex genetic networks, is challenging because previous researches has focused on individual genes rather than their interactions [21].When it comes to drug sensitivity (efficacy) prediction using multiple omics data, the task of coming up with complex criteria that can be used to develop and evaluate the most suitable machine learning models is not an easy task.This is another aspect that makes it even more complicated [22].We need to address these questions to develop reliable predictive models relevant to personalized medicine and innovations in precision oncology.By predicting the resistance of cancer genes, the combination of computer algorithms can accelerate the search for drugs to treat GBM [23].Deep learning holds a significant role in drug resistance prediction using multi-omic data to improve model interpretation and accuracy [24][25][26].These models accurately predict resistance to cancer therapies using various data sources, including gene expressions, copy number variations, gene mutations, and metabolic expressions [27].Researchers can extract highly interpretable biological information through the use of deep learning approaches such as deep neural networks and decision tree-based algorithms.This allows scientists to accurately predict the resistance of nonspecific and targeted anticancer drugs.Also, by incorporating drug-target interaction data through fused neural networks, the performance of existing deep learning-based drug resistance prediction models is further improved, especially for situations involving unknown drugs, showing remarkable improvements in correlation coefficient performance.

This research paper presents a new hybrid deep learning model that makes use of three deep learning architectures in order to predict drug resistance.We bring together CNN, LSTM, and transformer architectures as additive ingredients that enable analysis and interpretation of gene expression profiles besides molecular fingerprints.

### Related work
Drug resistance prediction is one of the important areas in drug discovery, as it assistances for finding the most suitable treatments according to individual's gene expression.Thus, existing techniques and models are being established to address the concern of estimating the drug resistance.The Boundary Privileged Knowledge Distillation (BPKD) technique is the one that has been proposed [25].This method solves the issue of poor learner edge predictions in dense prediction tasks through spatial boundary impedance information.BPKD concentrates on border sites to enhance the precision in the prediction of drug resistance patterns [28].

Experts have identified a straightforward but productive method to improve the overall efficacy of drug resistance prediction approaches and enhance their accuracy.By using graph-based non-autoregressive reaction prediction models like ReactionSink have effectively predicted suitable drug compositions during medical treatment [29].The integration of ReactionSink doubly stochastic self-attention maps enables high-accuracy simultaneous sampling, which is valuable in calculating drug resistance.In the field of molecular property prediction (MPP), approaches using graph structure learning (GSL) have been developed to exploit relationships between genes and molecules for more accurate predictions [29].In addition, Graph Multi-Similarity Learning (GraphMSL), a molecular property prediction framework, was developed and proven effective in drug development screening [30].In 2023, Calmet et al. worked with a variety of different spray input parameters to improve drug delivery to the nose through targeting spray deposition using resistance analysis and machine learning [31].This study exhibited that predictive models can improve the treatment efficiency of traditional medical practices by optimizing drug-targeting strategies.Shi et al. (2023) made a vast bioinformatics exploration to reveal the oncogenic role of FoxM1 in osteosarcoma [32].Their findings highlight the importance of genetic and molecular markers in predicting treatment outcomes and have important implications for drug resistance, regulation of the immune microenvironment, and prognosis.

In the same way, Zhang et al. (2023) built an in-depth gene signature model focused on HGLRGs to predict drug resistance, immune resistance, metabolic characteristics, and survival in gastric cancer.This approach intends to fuse multidimensional data to improve forecast accuracy [33].Wang et al. (2024) demonstrated the potential of fusing genetic and metabolomic data to improve drug resistance predictions by cross-referencing gene expression patterns with sphingolipid metabolism genes to predict prognosis and therapeutic resistance in patients with GBM [34].In lung cancer, Chen et al. (2024) discovered genomic clusters with an acetylation-related ncRNA fingerprint that can more accurately estimate the cancer stage by using epigenome mutations on cancer drug [35].Lu et al. (2024) predict alteration of psychological state of a cancer patient due to side effect of a cancer drugs using gene expression [36].Pan et al. (2024) utilize biomarkers of immune system for estimate the effects of medication [37].The research conducted by Wang et al. utilize spectrometer for forecast the medication effects for hypertension [38].Naveed et al. [39] utilized Kmer fragmentation of drug SMILES with the Light Gradient Boosting Machine (LightGBM) to build a system for recommending the most effective drug.

In addition, Zhou et al. (2024) observed variations in gene expression of GBM patients due to chemo-drug [40].The researchers used ML based model for prognostic the effect of medical treatment [18].Predicting drug resistance for various diseases is one of the trending topic of scientific researches nowadays.They include using perceptual similarity that reduces proprietary data with bounds, graph-based non-autoregressive resistance prediction, and graph structure learning.AI-based systems and models are smart enough to diagnose drug resistance.A crucial aspect of personalized medicinal care is the prediction of drug resistance, a critical factor in determining how efficient therapies are in treating different types of cancer.Personalized medicine gets the best possible therapy outcomes because it tailors treatments for patients based on their unique genetic and molecular characteristics.Although improving the accuracy and reliability of prediction models is still in progress, most studies highlight its importance in cancer treatment.

### Materials and methods
The use of molecular descriptors and gene expression data will help develop an AI and deep learning-based recommendation system used to predict resistance to drug reactions, after which a series of steps will be followed, as outlined below (see Fig. 1).

### Data source
The primary dataset for our research is The Genomics of Drug Sensitivity in Cancer (GDSC) [41].The main goal of the GDSC project is a comprehensive database linking the molecular properties of cancer genes to their resistances to a wide range of therapeutic drugs.GDSC facilitates the identification of drug resistance biomarkers and the design of precision medicine strategies by integrating gene expression, inhibitory concentration (IC50) values, and molecular descriptors.Furthermore, we utilize the data from the Cancer Genome Atlas Program (TCGA) [42].This dataset contains classified information on all 30 cancer types.We only selected data on GBM cancer.

### Data preprocessing
Incorporating gene molecular descriptors with expression data deals a noteworthy advantage by providing a more general consideration of drug resistance methods.Gene expression data discloses the cell response to drug experience, emphasizing alterations in gene activity that cause drug resistance.On the other hand, molecular descriptors detention the physicochemical properties of drug combinations, which effect their interactions with target molecules and cellular components.By combining these data types, we capture both the biological context of resistance (gene expression) and the chemical context of drug action (molecular descriptors), allowing the model to identify difficult, multifaceted resistance mechanisms that are often neglected when relying on either data type alone.This incorporated approach allows for a more precise and broad prediction of drug resistance, leading to improved insights for drug development and precision medication strategies.

### Molecular descriptors
Molecular descriptors or drug SMILES strings are transformed to 1024-bit morgan vector fingerprints using RDKit.This technique produces a binary vector indicating the presence or absence of molecular substructures

### Morgan fingerprint
Morgan fingerprints, also called circular fingerprints, are commonly used for demonstrating the chemical compositions of a drug (see Fig. 2).

These fingerprints utilize the connections of atoms in a chemical compound.

Steps for Morgan Fingerprint Construction

Where:

• atom  : The th atom in the molecule.

• Identifier  : Initial identifier assigned to atom .

•  (⋅) : Function that computes the initial identifier from atomic features.• Identifier ()   : Identifier of atom  at iteration (or radius) .• (⋅) : Update function that aggregates the identifier of atom  with those of its neighboring atoms.•  () : Set of neighboring atoms of atom .

• bitvector[ℎ(⋅)] : Binary vector where the index determined by the hash function is set to 1. • ℎ(⋅) : Hashing function that maps a compound identifier to a unique bit position.• bitvector  : Bit vector representation for atom  after hashing.

• Morgan Fingerprint : Final fingerprint vector  representing the molecule, obtained by aggregating all hashed identifiers.

### Gene expression data
Gene expression data: StandardScaler is used to standardize all gene expression (see Fig. 3) features to mean 0 and 1 standard deviation.Model convergence and performance are improved with this scaling.

### Data fusion
Data fusion involves merging synthetic gene expression data with molecular descriptors to create a single input matrix.

### Model construction
The hybrid model combines three distinct deep learning architectures to capture different features of the input data: CNN for molecular descriptors, LSTM for gene expression data, and Transform for complex interactions (see Fig. 4).

### CNN (molecular descriptors)
CNN are utilized to analyze chemical descriptors (see Fig. 4).First, 1024-bit morgan fingerprints are provided to the network, indicating that a molecule can have more than one substructure.These fingerprints represent the structure of each molecule as a binary vector of fixed size.The multiple convolutional layers of the CNN architecture are applied to extract hierarchical features from the input fingerprints.We introduce a maximum level of aggregation between these layers to reduce the spatial dimensions of the data, thereby minimize the risk of overfitting and reducing the computational complexity.The product of the process of clusters and convolutions is a feature map that is transformed into a one-dimensional vector.The final output layer passes this flattened vector through several dense (fully connected) layers.This model increases the predictive capabilities of CNN, particularly for tasks such as drug resistance testing, enabling it to recognize complex patterns or associations present among chemical descriptors.

Steps for CNN Construction for Molecular Descriptors

)

)

Flatten() =  vector ( 11)

)

)

with probability 1 -0.025 0, with probability 0.025 (16) Where:

•  : Scalar input value.

•  : Vector or matrix input.

•  1 : Intermediate feature representation.

•  : Weight matrix used in convolution or dense layer.

•  : Bias vector added after linear transformation.

• ,  : Indices representing spatial positions in input or feature maps.

•  : Filter index used in convolutional operations.

• Convolution : Operation to extract local features using filters.

• MaxPooling1D : Reduces spatial dimensions by selecting maximum values in 1D segments.• max(⋅) : Function that returns the maximum of a set of inputs.

• Flatten : Transforms multidimensional input into a 1D vector.

• Dense(32) : Fully connected neural network layer with 32 output units.

•  : Output before applying the activation function.

•  () : Activation function, here using LeakyReLU.

• Dropout(0.025): Regularization technique that randomly sets 2.5

### LSTM (gene expression data)
LSTM networks process gene expression values depending on standardized gene expression profiles.These profiles are processed to ensure that the expression level of each gene is consistent between samples (see Fig. 5).

The first two LSTM layers capture long-range interactions and temporal dependencies within the ordered gene expression samples.This arrangement makes it possible for AI models to recognize genetic indicators for GBM tumors; it also allows it to quickly predict drug reactions through detecting regularities and associations among genetic facts.The ability of LSTM layers to maintain memories over long ranges makes them capable of encompassing intricate interconnectedness in gene expressions.For that reason, this desired outcome becomes true in that following LSTM layer outputs, dense or fully connected layers receive it as features at once .

Steps for LSTM Construction for Gene Expression Data

)

Where:

•  Train .Shape [1] : Number of training sequences.

•   : Input at current time step .

• ℎ -1 : Hidden state from previous time step.

•   : Output of the forget gate.

•   : Output of the input gate.

• C : Candidate memory cell.

•   : Final cell state at time .

• ℎ  : Hidden state at time  (also LSTM output).

•  : Sigmoid activation function.

• tanh : Hyperbolic tangent activation function.

•   ,   ,   ,   : Weight matrices for forget, input, candidate, and output gates respectively.•   ,   ,   ,   : Bias terms for each respective gate.

• ⊙ : Element-wise (Hadamard) product.

• LSTM( 16) : LSTM layer with 16 hidden units.

• Dense(32) : Fully connected layer with 32 neurons.

• Dropout(0.025): Regularization layer that randomly drops 2.5

•  2 : Intermediate feature representation.

### Transformer (gene expression data)
We standardized the gene expression profiles for transformer model input using the GDSC dataset.We preprocessed these profiles to standardize gene expression levels across samples.The transformer architecture processes this data through several encoder layers.A multi-head attention mechanism incorporated in each encoder layer allows the model to simultaneously focus on different areas of the gene expression profile, thus capturing complex genetic connections and interactions.Layers of feedback neural networks are applied to refine and modify the representations produced.Feedback layers improve the model's ability to recognize non-linear patterns, and multi-head focus allows the model to dynamically determine the relative importance of different genes and their interactions.The transformer's complex construction makes it a valuable tool for examining drug reactions, diseases and identifying critical genes.The program can be used to conduct a thorough analysis of genetic and expression data.

Steps for Transformer Construction for Gene Expression Data

)

Attention(, ,  ) = softmax

)

)

Where:

•  Train .Shape [1] : Number of training sequences.

•  : Input feature at a given position (scalar or vectorized).

•  3 : Output of the Transformer encoder block after processing.

•  : Mean of input vector .

•  2 : Variance of input vector .

•  : Small constant to prevent division by zero during normalization.

•  =   : Query matrix (projection of input).

•  =   : Key matrix (projection of input).

•  =   : Value matrix (projection of input).

•   : Dimension of the key vectors.

• Attention(, ,  ) : Scaled dot-product attention result.

• LN() : Layer normalization output.

• FFN() : Position-wise feed-forward network applied after attention.

•  1 ,  2 : Weight matrices of the dense layers in FFN.

•  1 ,  2 : Bias vectors of the dense layers in FFN.

• GlobalAveragePooling1D : Reduces dimensionality by averaging across all positions.• Dense(32) : Fully connected layer with 32 output neurons.

• Dropout(0.025): Regularization technique that randomly zeroes out 2.5

### Concatenate layers
These layers combine outputs from transformers, LSTMs, and CNNs to create a unified model representation.CNN models can relate mRNA quantities to temporal correlations by extracting information from descriptors, while transform models interpret complex relationships.Combining the capabilities of CNN, LSTM and transformer in a multifaceted way.Following it through some connected layers further processes and fuses the data.After that, these deep layers use dropout regularization, which randomly removes some neurons during training to increase model generalization and reduce overfitting .

Steps for Concatenate Construction

)

Where:

• Concatenate : Combines the outputs of multiple models into a single tensor.• [ 1 ,  2 ,  3 ] : Outputs from CNN, LSTM, and Transformer models.

• Dense(32) : Fully connected layer with 32 neurons.

•  : Value after dropout regularization.

• LeakyReLU : Activation function applied to the output of the dense layer.

### Model training 3.4.1. Training setup
The MSE loss function, which quantifies the RMSE difference between predicted and real values, is a convenient tool for regression tasks such as estimating IC50 values and is used in model training.Model weights are optimized by Adam optimizer, with a learning rate of 0.05, to strike a balance between stability and efficient convergence.Two important enhancement mechanisms are append to improve training efficiency and avoid overfitting: Plateau learning rate reduction (which reduces the learning rate when validation loss stagnates and allows finer adjustments) and early termination (which stops training when the performance on the validation set stops improving).

### Training procedure
80% of the split was used in training, and 20% was retained for the testing phase, the model performance evaluation in the while-trainingvalidation set.The proposed model rationalizes the weights during training and manages the inputs through callbacks, which constantly assess its progress on the validation data.This hybrid model aims to construct a noteworthy prediction model for estimate the resistance in IC50 values by utilizing the concatenating molecular and genomic data.

### Model evaluation and validation
The proposed model improved the training loss by 0.8372, and MAE by 0.7122.The model reduced the valid loss by 1.2608 and valid MAE loss by 0.8076 (see Fig. 6).

### Robustness of the methodology
To improve the generalizability s and robustness our model, we incorporated multiple regularization techniques, including learning rate reduction, dropout, and early stopping.Dropout was integrated at many layers of the CNN, LSTM, and Transformer components to avoid overfitting by randomly deactivating neurons during training, thereby imposing the model to learn more generalizable features.We applied a dropout rate of 0.05 across different layers to balance effective learning and regularization.Early stopping was employed to monitor validation loss, confirming that the model training halts once performance begins to degrade on unseen data.This avoids overfitting while maintaining computational effectiveness.Moreover, learning rate reduction on plateau was utilized to adaptively drop the learning rate if no enhancement in validation loss was detected.This gradual reduction allows the model to converge more efficiently by fine-tuning the weight updates in later training phases.Together, these methods contribute to the model's robustness, confirming that it not only learns complex patterns effectively but also generalizes well to unseen data.This organized approach reduces the risk of overfitting and improves the model's reliability for real-world applications.

### Computational resources and training parameters
For this study, we trained our model using an NVIDIA A100 GPU with 40 GB VRAM, running on a high-performance computing (HPC) cluster with 256 GB RAM and 64-core AMD EPYC processors.The training process took approximately 14 h for 100 epochs with a batch size of 2, leveraging TensorFlow and Keras as the primary deep learning frameworks.Despite optimizations, real-world deployment in clinical settings or drug discovery pipelines may require further model compression techniques, such as quantization or pruning, to improve inference speed and reduce computational overhead.Moreover, hyperparameters such as the number of LSTM units ( 16), Transformer heads (4), feed-forward dimension (32), and CNN filters (16) were optimized through grid search experiments.

### Results
The proposed research intended to estimate chemo-drug resistance on GBM samples with gene expression, drug molecular descriptors via SMILES using CNN, LSTM, and transformer deep learning models.We combines three state-of-the-art neural network architectures in a suitable composition for increase efficacy of the system.We used transformer models for identifying complex genetic interactions, LSTM networks for capturing temporal dependencies in gene expression data, and CNN for processing molecular descriptors.This fusion strategy exploits the advantages of each model in order to come up with a   thorough analysis framework for prediction.The outcomes demonstrate the clinically acceptable accuracy across different chemo-drugs.Hy-bridDLDR performance was evaluated by coefficient of determination ( 2 ), MAE, MSE and Pearson Correlation.The proposed model performed well with MSE 0.4109, MAE 0.5040, and  2 value 0.9635 and Pearson Correlation value 0.9999 (see Fig. 24).The outcomes show that this model performed with acceptable accuracy.Fig. 7 shows overall difference between real and predicted IC50 values.Fig. 8 shows Linear Regression analysis graph of real and predicted IC50 values.Fig. 9 shows distribution of residual in real and prediction.For the chemo-drug namely 5-Fluorouracil, the proposed hybrid model was precisely forecasting the resistance, with a minor difference with real values of IC50 in GBM samples.The mode of real values is from 4.5502 to 9.5503, whereas the predicted values are fall in 5.2502 to 7.7103.This proposes that though the model predict the tendency in IC50 values, there is spots of advancement (see Fig. 16).

Another drug named ABT737, the model succeeds for predicting the resistance, mostly real IC50 values around 2.213-4.324,but the proposed model obtained prediction difference such as 2.3820, where the predicted value was 3.3101.This shows the model's trend are acceptable for resistance prediction (see Fig. 17).

The chemo-drug AGI-6780, the model estimation were reasonably precise to the real IC50 values, demonstrate that the proposed model perform well for predicting the drug's resistance.The real IC50 values are in the bracket of 3.502 to 6.142, and the estimated values are very close to the real values of IC50 (see Fig. 18).Some Drugs like AZD1332 and AZD8186 showed notable differences among real and predicted values.For the drug AZD1332, the trends of      IC50 values are different from real values, as real IC50 values are 6.160 and 1.751 and forecasted values are 4.272 and 3.513 respectively.Likewise, for AZD8186, the model usually miscalculated the IC50 values (see Figs. 19-20).

On the contrary, chemo-drugs such as Bortezomib and Dactinomycin, the proposed model achieved to retain a reliable estimation of drug resistance effectively.Such as, Bortezomib's real IC50 values vary between -5.771 to -4.342, and the estimated values sustained this tendency with values from -5.452 to -4.241, presenting the model's validity in managing negative IC50 values (see Figs. 2122).

In the case of Cisplatin exhibited mixed effects, where the proposed model predicted the negative IC50 values accurately as well as positive values (see Fig. 23).

The proposed approach is competitive, often outperforming existing state-of-the-art models (see Table 1) regarding MSE, MAE,  2 , and   Pearson Correlation, demonstrating its significant ability to predict drug resistance with smaller error margins.

The proposed hybrid model works well because of the efficient preprocessing procedures we followed, such as normalizing the gene expression data and converting the SMILES strings to morgan fingerprints.

Our proposed model efficiently captures and combines comprehensive biological inputs using CNNs, LSTMs, and transforms.By employing tactics like lowering the plateau learning rate and stopping on  the maximum learning point, we managed to prevent overfitting and ensured that our classifier was still reliable.

### Discussion
The results show that the HybridDLDR model efficiently estimates drug resistance in GBM samples, emphasizing its novel fusion of CNN, LSTM, and Transformer architectures.This combination enables the proposed model to process multidimensional gene expression data and molecular descriptors, thereby influencing the model's ability for better forecasting accuracy.The model successfully estimating the inhibitory concentration for chemo-drugs such as 5-fluorouracil, ABT737, and AGI-6780, demonstrates its accuracy in analyzing drug-specific resistance.However, differences between actual and predicted IC50 values are detected in drugs such as AZD1332 and AZD8186.These miscalculations could be due to distinct data characteristics or drug properties that the model could not fully capture.The low MSE and MAE values, together with the high correlation values, highlight the strength of the model.Its ability to handle negative IC50 values for drugs such as bortezomib and dactinomycin further underlines its adaptability.The model's performance with cisplatin requires further exploration of how it manage drugs with varying IC50 distributions.One of the important aspects that contributed to the success of the model is the preprocessing approach, particularly the normalization of gene expression data and the transformation of SMILES strings into Morgan fingerprints.These preprocessing steps allowed the model to successfully manage multidimensional genetic data.In addition, training techniques such as reducing the learning rate on plateaus and using early stopping helped to avoid overfitting and confirm reliable estimates across multiple datasets.Our model establishes strong analytical performance, it has some limitations that warrant further exploration.Foremost, discrepancies in estimation for specific drugs suggest that certain gene expression or molecular structures designs may not be well caught by the proposed model.Additionally, the model does not specifically handle noise or null values in the input data, which could affect robustness.Moreover, the computational complexity of training a hybrid CNN-LSTM-Transformer model poses challenges for huge amount of date processing.To address these problems in future work, we plan to incorporate more refined imputation techniques for managing null or missing data, explore domain adaptation strategies to decrease biases from heterogeneous data sources, and utilize model compression techniques such as pruning and quantization to enhance computational effectiveness.Generally, the HybridDLDR model provides a reasonable method for guessing chemo-resistance in GBM.Future work could concentrate on improving the estimation accuracy for chem-drugs such as AZD1332 and AZD8186 by integrating more nuanced data preprocessing.

### Performance comparison with existing models
We compared our results with existing models to provide context.For example, (Branson et al. 2024) used a neural network-based model in their recent study.The researchers used a combination of gene expression data with molecular descriptors from GDSC dataset.The results showed an MSE of 1.61 [43] which is higher than proposed model.

Another model (Bang et al. 2024) merges molecular descriptors and gene expression using transfer learning.The results from this model show a cell line-blind test MSE value 1.801, and Pearson correlation value 0.883.The proposed model more efficient in MSE and pearson correlation as compare to Bang et al. [44].

To predict drug activity, another model (Abbasi et al. 2024) also integrates multiple data sources, including chemical structures and genomic data by using GDSC and PubChem.They achieved MSE value 1.075, which is higher than to proposed model and  2 value 0.809 which is lower than proposed model [45].

In addition, a model (Yu-Chiao Chiu et al. 2019) incorporating several deep neural networks prediction methods there results shown as RMSE of 1.400 and MSE of 1.960 [46].The researchers (Y.Chang et al. 2018) utilize deep neural networks and their results demonstrate as  2 of 0.720, RMSE of 1.067, and MSE of 1.139 [47].The researchers of (Zuo et al. 2021) achieved  2 of 0.728, RMSE of 1.077, and MSE of 1.160 [48].

We confirmed the effectiveness of proposed model by accurately calculating drug resistance and comparing it with other existing models.Proposed model achieved lower MAE and MSE values, along with higher  2 , and Pearson correlation values (see Table 1) (see Figs. [25][26].This enhanced predictive power of the model arises from a hybrid method in which we integrate CNNs for molecular descriptors, while using LSTM applied to gene expression with transformer to understand complex interactions.(see Fig. 4).

We handle the training phase of the model using early stopping techniques and the Adam optimizer.These methods ensure the reliability and generalizability of proposed model.

### Ablation study
To evaluate the individual contributions of deep learning components in our model, we conducted an ablation study by isolating and testing CNN, LSTM, and Transformer models.As shown in Table 2, the CNN achieved an MSE of 0.5123 and an  2 of 0.9421.While CNNs are effective at capturing localized spatial features, they inherently lack mechanisms to account for long-range or sequential dependencies within gene expression profiles.This architectural limitation likely contributes to the CNN's comparatively higher MSE, as biological datasets often exhibit complex temporal and contextual interactions that require broader receptive fields.

The LSTM model improved upon this result, yielding an MSE of 0.4786 and an  2 of 0.9507, due to its capacity to capture sequential dependencies through recurrent connections.The Transformer model further enhanced performance with an MSE of 0.4352 and an  2 of 0.9592, leveraging its self-attention mechanism to model global relationships across gene features more effectively.

We further evaluated combinations of these architectures to investigate synergistic effects.The LSTM + Transformer model achieved an MSE of 0.4195, closely approaching the performance of our proposed HybridDLDR model.This is attributable to the complementary nature of LSTM and Transformer components, where LSTMs model sequential dynamics and Transformers contribute a broader contextual understanding.However, the HybridDLDR architecture goes a step further by incorporating CNN modules to capture localized patterns in addition to temporal and global features.This integrated tri-modular design results in the lowest MSE of 0.4109 and the highest  2 of 0.9635, highlighting the benefit of unifying spatial, sequential, and contextual representations for robust prediction.

These findings underscore the significance of architectural diversity in modeling the multifaceted nature of drug response data and explain both the relatively weaker performance of CNN alone and the strong results obtained from LSTM+Transformer integration.

### Evaluating the effect of artificial gene ordering
To address concerns regarding the use of CNN and LSTM models on gene expression data, specifically the lack of inherent biological ordering in gene features, we conducted a perturbation study to evaluate the impact of gene order on model performance.While gene expression profiles do not possess a natural sequence, models like CNNs and LSTMs require structured inputs.Therefore, we initially applied a consistent ordering based on gene IDs for reproducibility.However, to ensure that our results are not biased by any artificial ordering, we performed a robustness analysis through random gene order permutation.

We randomly permuted the order of gene expression features across all samples for 50 independent runs.For each permutation, the model   was retrained from scratch using the same architecture, hyperparameters, and data splits as in the main experiments.We evaluated the performance using MSE, PCC, and  2 on the test set for each run (Table 3).Across the 50 permutations, the model maintained stable performance.The standard deviation in MSE was found to be low (e.g., ±0.0063), and no notable differences were observed between the performance metrics of the original gene order and randomly ordered genes.This demonstrates that the model does not rely on any specific gene ordering for its predictive

### Potential real-world applications
The proposed deep learning model holds significant promise for real-world applications, particularly in clinical decision-support systems (CDSS) and drug development pipelines.

### CDSS
• The model can support medical practitioners and oncologists by predicting drug effectiveness based on gene expression.• Precision medicine recommendations can be produced by assessing the molecular characteristics of a cancer and proposing the most effective drug.• Incorporation with electronic health record (EHR) systems can allow real-time decision-making, refining treatment accuracy for cancer.

### Drug development and precision medicine
• Pharmacological firms can take advantage of the model for in silico screening of drug candidates, accelerating the prediction of the most effective drug without lab tests.• The capability to calculate IC 50 values based on genomic data and chemical structures allows for effective ordering of drug candidates, enhancing lead compound selection.

### Conclusion and future work
A noteworthy development has been made in drug resistance prediction with proposed hybrid deep learning-based resistance prediction system.By integrating gene expression data and molecular descriptors with CNNs, LSTMs, and transformers, we created a powerful tool that could enhance personalized medicine strategies.The proposed hybrid model demonstrates an acceptable estimation of drug resistance, learn tendency in IC50 values for several chemo-drugs.Although, the results accuracy varied drug to drug differently due to lack of data and noise in samples.The results showed a capable way for fit in composite deep learning models for resistance prediction, and play a role in precision medicine for efficacious malignance medical treatment.

We are committed to further improving our model, exploring various data types, and testing its performance with different datasets in the future.

### Limitations
Certain limitations of the model, containing discrepancies in predictions for particular drugs such as AZD1332 and AZD8186, as well as possible issues rising from noise in the drug response and gene expression data.While regularization and dropout techniques aid mitigate overfitting, the model's generalizability to unseen drug composites remains undefined.Furthermore, inconsistency in genes, such as batch effects in gene expression profiling or dissimilarities in experimental conditions, may effect model performance.

### CRediT authorship contribution statement
Sajid Naveed: Validation, Software, Methodology, Data curation.Mujtaba Husnain: Visualization, Supervision.Najah Alsubaie: Funding acquisition, Formal analysis.

### Ethics statement
This study adheres to the highest ethical standards in research and data handling.The data used in this research were obtained from publicly available sources, ensuring compliance with ethical guidelines and regulatory requirements.No human or animal subjects were involved, and no personally identifiable information was utilized.All methodologies were implemented with transparency, reproducibility, and integrity to contribute meaningfully to scientific advancements in drug resistance prediction for glioblastoma.

### Declaration of competing interest
I am writing to formally declare that I have no known competing financial interests or personal relationships that could have appeared to influence the work reported in the manuscript.

Fig. 1.Workflow of proposed methodology.

Fig. 2. Process of drugs SMILES to morgan fingerprints.

Fig. 3. Gene Expression representation of sample ID 687586 from the GDSC dataset.

Fig. 4. Overview of the Hybrid Deep Learning-Based Drug Resistance Prediction System.The framework integrates molecular descriptors and gene expression data through three parallel deep learning branches.(1) In the preprocessing step, SMILES are converted into molecular descriptors, gene expression data are standardized, and all features are merged into a unified matrix for model input.(2) A Transformer encoder for capturing complex dependencies in gene expression, (3) a CNN for SMILES-derived molecular fingerprints, (4) an LSTM for sequential gene expression features.(5) The outputs are concatenated and processed through fully connected layers to predict drug resistance.

Fig. 5. Gene expression values of different samples from GDSC dataset.

Fig. 6.Model training and validation loss.

Fig. 7. Overall difference between real and predicted IC50 values.

Fig. 8. Linear regression analysis between real and predicted IC50 values of the proposed system, showing MSE, R 2 , and Pearson correlation.

Fig. 9. Distribution of residual values of IC50.

Fig. 10.Pair plot of different cancer drugs.

Fig. 11.Real and predicted IC50 values of cancer drugs.

Fig. 12. Difference between real and predicted IC50 values of cancer drugs.

Fig. 10 shows pair plot of different drugs for deep analysis of the efficacy of the system.Figs.11, 12 & 13 demonstrate the real and predicted values of IC50 for different chemo-drugs.Fig. 14 shows the real values of IC50 with their related drugs and Fig. 15 shows predicted values of IC50 with their related drugs.

Fig. 13.Linear regression analysis of real versus predicted IC50 values of various drugs on GBM cancer.

Fig. 14.Real IC50 values of different drugs.

Fig. 15.Predicted IC50 values of different drugs.

Fig. 16.Real and Predicted IC50 values of drug named 5-Fluorouracil.

Fig. 17.Real and Predicted IC50 values of drug named ABT737.

Fig. 18.Real and Predicted IC50 values of drug named AGI-6780.

Fig. 19.Real and Predicted IC50 values of drug named AGI-6780.

Fig. 20.Real and Predicted IC50 values of drug named AGI-6780.

Fig. 21.Real and Predicted IC50 values of drug named Bortezomib.

Fig. 22.Real and Predicted IC50 values of drug named Dactinomycin.

Fig. 23.Real and Predicted IC50 values of drug named Cisplatin.

Fig. 24.Proposed model evaluation metrics on test data.

Fig. 25.Comparison of MSE on Test Data with existing models.

Fig. 26.Comparison of  2 on Test Data with existing models.

Comparison of performances with existing models.

Ablation study: Performance comparison of individual and combined deep learning components.HybridDLDR achieves the best results by integrating CNN, LSTM, and Transformer models.

Impact of gene order perturbation on model performance.


### Acknowledgments

This research was funded by Princess Nourah bint Abdulrahman University Researchers Supporting Project number (PNURSP2025R321), Princess Nourah bint Abdulrahman University, Riyadh, Saudi Arabia).

PNURSP2025R321

### Data availability

The source code and dataset for this study are publicly available to ensure reproducibility and further research.Researchers can access the implementation and related resources via the following GitHub repository:

GitHub Repository: https://github.com/xajidnaveedofficial/HybridDLDR.git.

The dataset is also accessible at: https://www.cancerrxgene.org/.


## References
**[1]** New mechanisms of multidrug resistance: An introduction to the cancer drug resistance special collection *M Michael et al.* *Cancer Drug Resist* (3) pp. 590.
**[2]** P53/E2f7 axis promotes temozolomide chemoresistance in glioblastoma multiforme *Jiao Meng et al.* *BMC Cancer* (1) pp. 317.
**[3]** An overview of EGFR mechanisms and their implications in targeted therapies for glioblastoma *Mara Silvia et al.* *Int. J. Mol. Sci* (13) pp. 11110.
**[4]** Molecular targeted therapies in glioblastoma multiforme: a systematic overview of global trends and findings *Emir Begagić et al.* *Brain Sci* (11) pp. 1602.
**[5]** Proteasome inhibitors against glioblastoma-Overview of molecular mechanisms of cytotoxicity, progress in clinical trials, and perspective for use in personalized medicine *Agata Gozdz* *Curr. Oncol* (11).
**[6]** Circadian regulation of MGMT expression and promoter methylation underlies daily rhythms in TMZ sensitivity in glioblastoma *F Maria et al.* *J. Neurooncol* (3).
**[7]** Drug resistance mechanisms and treatment strategies mediated by ubiquitin-specific proteases (USPs) in cancers: new directions and therapeutic options *Hongli Gao et al.* *Mol. Cancer* (1) pp. 88.
**[8]** Cancer biomarkers: Emerging trends and clinical implications for personalized treatment *Antonio Passaro et al.* *Cell* (7).
**[9]** Clinical translation of patient-derived tumour organoids-bottlenecks and strategies *Alexandra Malia et al.* *Biomark. Res* (1) pp. 10.
**[10]** Unlocking the power of precision medicine: exploring the role of biomarkers in cancer management *D Dipak et al.* *Futur. J. Pharm. Sci* (1) pp. 5.
**[11]** A review on integration of precision medicine in oncology practice *Harini Karimanal and Dinesh Bandaru* *J. Pharma Insights Res* (3).
**[12]** Implementation of precision medicine in healthcare-A European perspective *Albrecht Stenzinger et al.* *J. Intern. Med* (4).
**[13]** Precision medicine in complex diseases-Molecular subgrouping for improved prediction and treatment stratification *Åsa Johansson et al.* *J. Intern. Med* (4).
**[14]** Precision medicine and implications in medical education *Pratik Lamichhane and Anushka Agrawal* *Ann. Med. Surg* (4).
**[15]** ncRNADrug: a database for validated and predicted ncRNAs associated with drug resistance and targeted by drugs *Xinyu Cao et al.* *Nucleic Acids Res* (1).
**[16]** Yufang Qin, Prediction of anticancer drug sensitivity using an interpretable model guided by deep learning *Weixiong Pang and Ming Chen* *BMC Bioinformatics* (1) pp. 182.
**[17]** Fayyaz ul Amir Afsar Minhas, Cancer drug sensitivity prediction from routine histology images *Muhammad Dawood et al.* *NPJ Precis. Oncol* (1) pp. 5.
**[18]** Identification of telomere-associated gene signatures to predict prognosis and drug sensitivity in glioma *Qingqing Zhou et al.* *Comput. Biol. Med* pp. 107750.
**[19]** Artificial intelligence approaches for molecular representation in drug response prediction *Cui-Xiang Lin et al.* *Curr. Opin. Struct. Biol* pp. 102747.
**[20]** Abstract LB519: Bimodality of gene expression in cancer patients as interpretable biomarkers for drug sensitivity *Benjamin Haibe-Kains and Wail Ba-Alawi* *Cancer Res* (12_Supplement).
**[21]** Drug sensitivity prediction from cell line-based pharmacogenomics data: guidelines for developing machine learning models *Hossein Sharifi-Noghabi et al.* *Brief. Bioinform* (6).
**[22]** Xprediction: Explainable EGFR-TKIs response prediction based on drug sensitivity specific gene networks *Heewon Park et al.* *Plos One* (5) pp. 261630.
**[23]** Integration of computational pipeline to streamline efficacious drug nomination and biomarker discovery in glioblastoma *Danielle Maeser et al.* *Cancers* (9) pp. 1723.
**[24]** Comprehensive evaluation of deep and graph learning on drug-drug interactions prediction *Xuan Lin et al.* *Brief. Bioinform* (4) pp. 235.
**[25]** Prediction of drug sensitivity based on multiomics data using deep learning and similarity network fusion approaches *Xiao-Ying Liu and Xin-Yue Mei* *Front. Bioeng. Biotechnol* pp. 1156372.
**[26]** Abstract LB069: Predictive modeling of drug sensitivity based on the genetic dependency *Bicna Song et al.* *Cancer Res* (8_Supplement).
**[27]** Improved drug response prediction by drug target data integration via network-based profiling *Minwoo Pak et al.* *Brief. Bioinform* (2).
**[28]** Baining Guo, Peco: Perceptual codebook for bert pre-training of vision transformers *Xiaoyi Dong et al.*.
**[29]** Doubly stochastic graph-based non-autoregressive reaction prediction *Ziqiao Meng et al.*.
**[30]** Graph multi-similarity learning for molecular property prediction *Hao Xu et al.*.
**[31]** Brenda Vara Almirall, Kiao Inthavong, Machine learning and sensitivity analysis for predicting nasal drug delivery for targeted deposition *Hadrien Calmet et al.* *Int. J. Pharm* pp. 123098.
**[32]** Comprehensive bioinformatics analysis reveals the oncogenic role of FoxM1 and its impact on prognosis, immune microenvironment, and drug sensitivity in osteosarcoma *Shaoyan Shi et al.* *J. Appl. Genet* (4).
**[33]** Development of a comprehensive gene signature linking hypoxia, glycolysis, lactylation, and metabolomic insights in gastric cancer through the integration of bulk and single-cell RNA-seq data *Xiangqian Zhang et al.* *Biomedicines* (11) pp. 2948.
**[34]** Interplay of sphingolipid metabolism in predicting prognosis of gbm patients: Towards precision immunotherapy *Qi Wang et al.* *J. Cancer* (1) pp. 275.
**[35]** Molecular subgroup establishment and signature creation of lncrnas associated with acetylation in lung adenocarcinoma *Yuanyong Hao Chen et al.* *Aging (Albany NY)* (2) pp. 1276.
**[36]** Prognostic significance and immunological role of HPRT1 in human cancers *Yiwen Lu et al.* *Biomol. Biomed* (2) pp. 262.
**[37]** T cell-mediated tumor killing sensitivity gene signature-based prognostic score for acute myeloid leukemia *Yiyun Pan et al.* *Discov. Oncol* (1) pp. 121.
**[38]** Evaluation of a miniature mass spectrometer based point-of-care-test method for direct analysis of amlodipine and benazepril in whole blood *Shiqi Wang et al.* *J. Pharm. Biomed. Anal* pp. 116194.
**[39]** A drug recommendation system based on response prediction: Integrating gene expression and K-mer fragmentation of drug SMILES using LightGBM *Sajid Naveed and Mujtaba Husnain* *Intell. Based Med* pp. 100206 ISSN: 2666-5212.
**[40]** MCM5 is a novel therapeutic target for glioblastoma *Jian Zhou et al.*.
**[41]** Computer Methods and Programs in Biomedicine *Computer Methods and Programs in Biomedicine* pp. 108913.
**[42]** Genomics of drug sensitivity in cancer (GDSC): a resource for therapeutic biomarker discovery in cancer cells *Wanjuan Yang et al.* *Nucleic Acids Res* (1).
**[43]** The cancer genome atlas program TCGA [www.cancer.gov](https://www.cancer.gov/ccg/research/genome-sequencing/tcga) [www.cancer.gov](https://www.cancer.gov/ccg/research/genome-sequencing/tcga).
**[44]** Comparison of multiple modalities for drug response prediction with learning curves using neural networks and XGBoost *Nikhil Branson et al.* *Bioinform. Adv* (1) pp. 190.
**[45]** Transfer learning of condition-specific perturbation in gene interactions improves drug response prediction *Dongmin Bang et al.* *Bioinformatics* (Supplement_1).
**[46]** Predicting drug activity against cancer through genomic profiles and SMILES *Maryam Abbasi et al.* *Artif. Intell. Med* pp. 102820.
**[47]** Predicting drug response of tumors from integrated genomic profiles by deep neural networks *Yu-Chiao Chiu et al.* *BMC Med. Genom*.
**[48]** Cancer drug response profile scan (CDRscan): a deep learning model that predicts drug effectiveness from cancer genomic signature *Yoosup Chang et al.* *Sci. Rep* (1) pp. 8857.
**[49]** SWnet: a deep learning model for drug response prediction from cancer genomic signatures and compound chemical structures *Zhaorui Zuo et al.* *BMC Bioinformatics*.
**[50]** Amna Ikram, Hina Afreen, Ghulam Gilanie, Najah Alsubaie, Drug efficacy recommendation system of glioblastoma (GBM) using deep learning *Sajid Naveed et al.* *Computer Methods and Programs in Biomedicine* pp. 108913.
