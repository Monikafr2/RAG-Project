Here is the structured Markdown conversion of the PDF content.

***

# Drug-target interaction/affinity prediction: Deep learning models and advances review

**Journal:** Computers in Biology and Medicine 196 (2025) 110438
**Available online:** 2 July 2025
**Authors:** Ali Vefghi, Zahed Rahmati\*, Mohammad Akbari\*
*Department of Mathematics and Computer Science, Amirkabir University of Technology, Tehran, Iran*

\* Corresponding authors: zrahmati@aut.ac.ir (Z. Rahmati), akbari.mo@aut.ac.ir (M. Akbari).

---

## A B S T R A C T

Drug discovery remains a slow and expensive process that involves many steps, from detecting the target structure to obtaining approval from the Food and Drug Administration (FDA), and is often riddled with safety concerns. Accurate prediction of how drugs interact with their targets and the development of new drugs by using better methods and technologies have immense potential to speed up this process, ultimately leading to faster delivery of life-saving medications. Traditional methods used for drug-target interaction and affinity prediction show limitations, particularly in capturing complex relationships between drugs and their targets. As an outcome, deep learning models have been presented to overcome the challenges of interaction prediction through their precise and efficient end results. By outlining promising research avenues and models, each with a different solution but similar to the problem, this paper aims to give researchers a better idea of methods for even more accurate and efficient prediction of drug-target interaction/affinity, ultimately accelerating the development of more effective drugs. A total of 180 methods for drug-target interaction/affinity prediction were analyzed throughout the period spanning 2016 to 2025 using different frameworks based on machine learning, mainly deep learning and graph neural networks. Additionally, this paper discusses the novelty, architecture, and input representation of these models.

**Keywords:**
*   Drug-target interaction prediction
*   Drug-target affinity prediction
*   Drug discovery

---

## 1. Introduction

Developing drugs is a slow and complex process which involves multiple stages of research, development, and testing. These stages of development aims to ensure the safety, efficacy, and quality of pharmaceutical products before public access and patient use [1]. The initial step of drug development is usually drug discovery, where potential drug candidates are identified through different stages like identifying a specific target that binds to a chemical compound, determining the lead compound of the binding chemical and lead optimization to enhance the efficiency as well as the specificity [2,3]. A discovery leading to approved medicine takes about 12 to 15 years and requires total investment of 1.8 billion US dollars, and many potential drugs never make it to market due to safety concerns, lack of efficacy, or other factors [4–6].

On average, a million molecules undergo screening but the final product ends up being just one drug that reaches late phase clinical trials and becomes available for patients. Once promising candidates are identified, pre-clinical testing assesses safety, efficacy, and pharmacokinetics in animal models. Clinical trials become the next step once the drug demonstrates potential for approval by testing it on human volunteers. These trials are typically divided into three phases: Phase I evaluates safety and tolerability, Phase II assesses efficacy and determines the optimal dosage, and Phase III confirms effectiveness and safety in a larger patient population. The drug manufacturer sends the New Drug Application (NDA) to the FDA for review after concluding successful clinical trials. The FDA evaluates the NDA, including data from pre-clinical and clinical studies, to determine whether the drug meets safety and efficacy standards. If approved, the drug can be marketed and prescribed to patients [7].

Drug-target specificity is a crucial factor in drug design which refers to the ability of a drug to be selectively bind to its intended target, while minimizing interactions with other targets. Multiple research suggests that certain drugs interact with more than one target sites, known as poly-pharmacology [8] and also some diseases have shown that they need multiple factors to be manipulated simultaneously in order to be treated effectively, which has led to the development of drug repositioning.

Drug re-purposing or repositioning [9–12] is a promising technique that helps significantly speed up the drug development process, reduce time-to-market, and lower financial costs by finding novel uses outside the scope of the original medical indication for existing drugs after FDA approval or abandoned drugs before FDA approval. The main point is that the already known drugs or approved drugs mostly have identified side effects and safety of their usage is known, therefore it can accelerates the study of these drugs. Understanding how marketed drugs interact with novel targets and predicting these interactions with high precision can guide researchers in selecting the best potential candidates and optimizing their use for specific applications [13].

This paper offers a clear perspective and categorization of nearly over 180 methods presented from 2016 to 2025 on the DTA/DTI problem. Models are categorized into three main categories based on their input representations including sequence-based, structure-based, sequence-structure-based, and two secondary groups including complex-based, and utility-based models.

The structure of paper is as follows:
*   **Section 1** provides an introduction to the drug discovery process and the importance of DTI/DTA prediction.
*   **Section 2** provides an overview of input representations and the definition of drugs, proteins, and the problem used in the literature.
*   **Section 3** presents the models used in the literature in different categories.
*   **Section 4** discusses the datasets and evaluation metrics which are most used in the literature.
*   **Section 5** discusses the challenges and future directions in the field and concludes the paper.

---

## 2. Input Representations

This section provides an overview of various input representations used in the literature from two aspects of the problem which are proteins and drugs.

### 2.1. Drugs as ligands/compounds

Drugs are often micro-molecules that interact with cellular constituents. The most common input representations for drugs are **SMILES**, **fingerprints**, and **molecular graphs**, while for proteins, the most common representations are primary sequences, fingerprints, and protein graphs.

#### 2.1.1. Drug sequences
**Simplified Molecular Input Line Entry System (SMILES)** [38] is a commonly used representation for drugs. It consists of a series of characters representing atoms and bonds.
*   **SELFIES** [41] (SELF-referencIng Embedded Strings) is another notation system where all tokens correspond to chemically valid molecules.
*   **SMARTS** [42] allows for the specification of sub-structural motifs.
*   **Embedding methods:** Word2Vec [43], Mol2Vec [44], or One-hot encoding.

#### 2.1.2. Structural keys: Fingerprints
Molecular fingerprints represent molecules as unique identifiers based on the presence or absence of specific molecular features.
*   **Common types:** Extended-Connectivity Fingerprints (ECFPs)/Morgan fingerprint [45], ErG fingerprint [46], Daylight fingerprint [47], MACCS Keys [48], PubChem fingerprint [49].
*   **Algebraic graph-based fingerprints (AG-FPs)** [50].
*   **PaDEL-Descriptor** [51].

#### 2.1.3. Two-dimensional molecular topology graphs
In this representation, a 2D molecular graph is used which captures both the chemical and topological information. Atoms act as nodes and bonds as edges.
*   **Graph Networks:** Graph Convolutional Networks (GCN), Graph Attention Networks (GAT), Graph Isomorphism Networks (GIN).

#### 2.1.4. Three-dimensional spatial structures
In 3D structural formats, atoms serve as vertices and bonds act as edges in a 3D graph. Representations include:
*   **Mesh representation.**
*   **Point cloud representation.**
*   **Voxel representation.**

### 2.2. Proteins as targets
Proteins are macro-molecules made of amino acids arranged in chains.

#### 2.2.1. Protein sequences
Proteins are represented using the ordered text string of unique characters for each amino acid.
*   **Processing:** N-gram segments, labels, One-hot encoding.
*   **Extraction algorithms:** Smith-Waterman, Lempel Ziv Markov chain algorithm (LZMA).
*   **Feature extraction:** Position-specific score matrix (PSSM) [75], Hidden Markov Matrix (HMM) [76].
*   **Language Models:** Word2Vec, ProtBERT [86,87], ESM-2 [89].

#### 2.2.2. Protein fingerprints
Unique patterns characterizing a specific protein. Databases include PROSITE [95] and Pfam [96].

#### 2.2.3. Protein feature graphs
Graphical forms where nodes represent amino acids/atoms/residues.
*   **Contact Maps:** Adjacency matrix reflecting the high-dimensional structure.
*   **Pocket Graphs:** Constructed based on distances of amino acids in pocket regions.

#### 2.2.4. Protein 3D structure
Representing proteins via their actual 3D coordinates.
*   **Prediction:** AlphaFold [58] uses deep learning to predict 3D structures with high accuracy.

### 2.3. Drug-target complexes
Approaches based on this representation treat drugs and targets as complexes using crystallized forms or docking simulations.
*   **Interaction network graph representation.**
*   **3D structural spatial grid representation.**

---

## 3. Overview of DTI/DTA prediction methods

This section categorizes deep learning methods into three main categories (sequence-based, structure-based, sequence-structure-based) and two secondary groups (complex-based, utility-based).

### 3.4. Formulating the drug–target problem

1.  **Binary drug–target interaction (DTI) prediction:** Predicts a binary outcome (1 for interaction, 0 for no interaction) based on a threshold (e.g., $K_d$, $IC_{50}$, $K_i$).
2.  **Continuous binding affinity (DTA) prediction:** Regression task to predict the continuous-valued binding affinity $A(d_i, t_j)$.

### 3.5. Deep learning methods categorization based on input representation

#### 3.5.1. Sequence-based methods
These methods use sequences of drugs (SMILES) and proteins (FASTA/Primary) as inputs. They generally ignore topology but are computationally faster.

**Table 1: Summary of sequence-based models**

| Model | Task | Architecture | Drug/Ligand models | Protein/Target models | Extra models |
| :--- | :--- | :--- | :--- | :--- | :--- |
| FastDTI | DTA | Comb-FC | Dense | Dense | Dense |
| DeepDTA | DTA | Comb-FC | CNN | CNN | N/A |
| WideDTA | DTA | Comb-FC | CNN | CNN | CNN |
| MATT-DTI | DTA | MHA-FNN | SA, FNN and CNN | CNN | MHA |
| TC-DTA | DTA | Comb-FC | CNN | Encoder blocks | N/A |
| BiComp-DTA | DTA/DTI | Comb-FC | CNN | 3 FCs | N/A |
| DeepDTAF | PLA | Comb-FC | Dilated conv | Dilated conv | 3 Convs |
| CAPLA | PLA | Comb-FC | 1D-Dilated Conv | 1D-Dilated Conv | CA |
| DeepAffinity | CPA | Comb-FC | RNN-Attention-CNN | RNN-Attention-CNN | N/A |
| ImageDTA | DTA | Comb-FC | Multiscale 2D-CNNs | 1D-CNN | BiLSTM, Skip |
| FingerDTA | DTA | Comb-FC | Dense Conv Block CNN, FC | Dense Conv Block CNN, FC | N/A |
| DCGAN-DTA | DTA | Comb-FC | DCGAN+CNN | DCGAN+CNN | BLOSUM encoding |
| SimCNN-DTA | DTA/DTI | 1pipe-FC | 2D-CNN | 2D-CNN | N/A |
| MT-DTI | DTA/DTI | Comb-Multilayered FFN-FC | Transformer | CNN | Dense network |
| ML-DTI | DTA | Comb-FC | 3Convs+maxpool | 3Convs+maxpool | Mutual learning blocks |
| MT-DTA | DTA | Comb-FC | CNN + Transformer | CNN + Transformer | Mutual learning with SA |
| MDF-DTA | DTA | Comb-FC | Mol2Vec, GIN, E2NN | ProVec, BERT, ESM-Fold | N/A |
| MultiscaleDTA | DTA/DTI | Comb-FC | Multi-scale CNNs+SA | Multi-scale CNNs+SA | N/A |
| AttentionDTA | DTA | Comb-BAH-FC | Encoder-CNN | Encoder-CNN | N/A |
| ArkDTA | DTA | Comb-FC | MHA+Pooling | MHA+Pooling | N/A |
| CSatDTA | DTA | Comb-FC | SA augmented Conv | SA augmented Conv | N/A |
| MRBDTA | DTA | Comb-Attention-FC | Modified Transformer | Modified Transformer | N/A |
| DTITR | DTA | Comb-FC | (CA) Transformer-encoder | (CA) Transformer-encoder | N/A |
| DGDTA | DTA | Comb-FC | GATv2, GATv2+GCN | BiLSTM+CNN | Dense layers |
| TransVAE-DTA | DTA | Comb-FC | Drug encoder | Target encoder | Adaptive attention pooling |
| DEAttentionDTA| DTA | Comb-FC | Dynamic word embed+MHA | Dynamic word embed+MHA | SA |
| GANsDTA | DTA/DTI | Comb-Conv Regressor | GAN | GAN | conv regressor |
| TEFDTA | DTA | Comb-FC | Transformer encoder | CNN | N/A |
| PLAPT | PLA | Comb-Linear, FC | ChemBERTa | ProtBert | N/A |
| MREDTA | DTA | Comb-Linear | BERT, Transformer | Transformer encoders | N/A |
| DeepCDA | CPA/CPI | Comb-BAH | CNN-LSTM | CNN-LSTM | N/A |
| FusionDTA | DTA | Comb-Attention-MLP | BiLSTM | BiLSTM | DNN |
| Co-VAE | DTA | Comb-FC | VAE | VAE | Co-regularization |
| AffinityVAE | PLA | Mutual learning, Comb-Resnet | GRUMultiEncode | Pretrained Model, GRU | VAE |
| ELECTRA-DTA | DTA | Comb-FC | Pretrained ELECTRA + SE | Pretrained ELECTRA + SE | N/A |
| PCNN-DTA | DTA | Comb-FC | Feature pyramid network | Feature pyramid network | 2 MHA, RegressionNet |
| BridgeDPI | DPI | Comb-FFN | Conv+POOL, FFN | Conv+POOL, FFN | 3Graph-Conv |
| PHCDTI | DTI | Comb-FC | 1D-CNN | 1D-CNN | MHA, Pair-interact |
| DeepConv-DTI | DTI | Comb-FC | FC | CNN | N/A |
| EnsembleDLM | DTI | Comb-FC | Linear and Conv1D | Linear and Conv1D | N/A |
| Hu et al. | DTI | Rep Comb-1 pipe | 2D-CNN | 2D-CNN | N/A |
| MCL-DTI | DTI | Comb-FC | CNN backbone+MSA | MSA+MCA | N/A |
| CWI-DTI | DTI | Comb-FC | SDSAE | SDSAE | CNN |
| HypAttentionDTI| DPI | Comb-FC | CNN | CNN | Attention+Pooling |
| MPS2IT-DTI | DTI/DTA | Comb-FC | Conv 2D layers | Conv 2D layers | Dense layers |
| MFDR | DTI | 1pipe-FC | Stacked auto-encoder | Stacked auto-encoder | N/A |
| DeepDTI | DTI | 1pipe-FC | Deep Belief Network | Deep Belief Network | N/A |
| MolTrans | DTI | Interaction module | Transformer | Transformer | FCS mining module |
| AMMVF-DTI | DTI | Comb-MLP | BERT-Attention | GAT-Attention | NTN, ITM |
| DeFuseDTI | DTI | Comb-MLP | GCN | CNN residual | Multiview attention |
| DrugVQA | DPI | Comb-FC | BiLSTM, MHA | DynCNN, Sequential att. | N/A |
| FOTF-CPI | CPI | Comb-FC | Transformer encoder | Transformer encoder | Local affinity att. |
| CA-DTI | DTI/DTA | Comb-FC | Transformer encoder | Transformer encoder | CA |

#### 3.5.2. Structural-based methods
These methods use 2D or 3D structural features (graphs) of drugs and proteins.

**Table 2: Summary of structural-based models**

| Model | Task | Architecture | Drug/Ligand models | Protein/Target models | Extra models |
| :--- | :--- | :--- | :--- | :--- | :--- |
| DGraphDTA | DTA | Comb-FC | GNN(GCN, GAT) | GNN(GCN, GAT) | N/A |
| WGNN-DTA | DTA/DTI| Comb-FC | GNN(GCN, GAT) | WGNN(GCN, GAT) | N/A |
| HGRL-DTA | DTA | Comb-MLP | GCN | GCN | GCN |
| Ma et al. | DTA | Comb-FC | GNNs | GNNs | N/A |
| GSAML-DTA | DTA | Comb-FC | GAT-GCN | GAT-GCN | N/A |
| MSGNN-DTA | DTA | Comb-Attn-FC | GCN-GAT | GCN-GAT | GCN-GAT |
| GEFA | DTA | Comb-Linear | GCN resid | GCN resid | N/A |
| S2DTA | DTA | Comb-FC | GNN (GCN) | GNN (GCN) | 1D-CNN |
| HGTDP-DTA | DTA | Comb-FC | GCN | GCN | Transformer |
| NG-DTA | DTA | Comb-FC | GNN | GNN+Conformer | N/A |
| GraphScoreDTA| PLA | Comb-Dense | Bi-transport+GNN | Bi-transport+GNN | Dist. dependent |
| CGraphDTA | DTA | Comb-FC | NN, CNN | NN, CNN | Mol2vec, PSSM |
| GNPDTA | DTA | Comb-FC | Pre-trained GIN | Pre-trained GIN | N/A |
| GTAMP-DTA | DTA | Comb-Attn-FC | Graph Transformer | Graph Transformer | ESM-2, Mol2Vec |
| PLANET | PLA | Comb-FC | Graph encoder | EGCL | CA, Modules |
| EMPDTA | DTA | Comb-DNN | RGCN, MolFormer | Cloud Points+MLP | ESM-2, GearNet |
| CASTER-DTA | DTA | Comb-FC | GVP | GVP | CA |
| Graph-CNN | DTI | Comb-FC | GCN | GCN | N/A |
| AttentionSiteDTI| D/DTA | Comb-MLP | Graph CNN | Graph CNN | SA |
| STAMP-DPI | DPA/DPI| Comb-FC | GCN, Mol2Vec | GCN, TAPE | Transformer |

#### 3.5.3. Sequence-structural-based methods
Deep learning methods that use structural features (e.g., graphs) for one component and sequence features for the other.

**Table 3: Summary of structural-sequence-based models**

| Model | Task | Drug/Ligand models | Protein/Target models | Extra models |
| :--- | :--- | :--- | :--- | :--- |
| ViDTA | DTA | Graph transformer | 1D-CNN | Attention |
| PADME | DTA | GCN+MLP/MLP | MLP | N/A |
| Wang et al. | DTA | GNN(GCN, GAT, GIN) | CNN with TF-IDF | N/A |
| GraphDTA | DTA | GCN, GAT, GIN | CNN | N/A |
| LSTM-SAGDTA| DTA | GCN+GAT+SAG-pool | LSTM+1D-CNN | N/A |
| T-GraphDTA | DTA | GAT-GCN | Pretraining module | N/A |
| SAG-DTA | DTA/DTI| GCN+SAGpool | 1D-CNN | N/A |
| DeepGLSTM | DTA | multiblock GCN | BiLSTM | GCN, Global pool |
| DeepNC | DTA | GEN, HGC-GCN | 1D Convs | N/A |
| Xia et al. | DTA | GCN | 2D-CNN with word2Vec| N/A |
| GPCNDTA | DTA | Residual CensNET | Residual EW-GCN | SA, CA |
| GanDTI | DTA/DTI| Residual GNN | Attention on other | N/A |
| Tian et al. | DTA | GNN | LSTM | BiGRU |
| SSR-DTA | DTA | MLP, GNN | GNN with BIGNN | SSA-Fusion |
| PocketDTA | DTA | FCN, GraphMVP | FCN, GVP-GNN | MHBAN |
| ColdDTA | DTA | GNN | CNN | N/A |
| AGraphDTA | DTA | GNN | GNN, CNN | N/A |
| EmbedDTI | DTA/DTI| Graph attention layer | 1D-TextCNN | GloVe for proteins|
| GEFormerDTA| DTA | Attention, Maxpool | GCN, res blocks | Linear |
| GraphCL-DTA| DTA | GCN | 1D-CNN | Graph Contrastive|
| BACPI | CPI/CPA| GAT | CNN | Bi-Attention |
| DEELIG | PLA | FC | 3D-CNN | N/A |
| DLSSAffinity | DTA | CNNs | CNNs | FCNNs |
| GDGRU-DTA | DTA | Gated graph | GRU/BiGRU | N/A |
| DeepGS | DTA | GAT, BiGRU | CNN with Prot2Vec | N/A |
| DeepH-DTA | DTA/DTI| Bi-Dir ConvLSTM | Dense+SE block | HeteroGAT |
| PLA-MoRe | PLA | GIN | Transformer enc | Auto encoder |
| DeepTGIN | PLA | GIN | Transformer | Transformer |
| HBDTA | DTA | MHGAT+GCNs | BiLSTM | Attention |
| GK BertDTA | DTA | GIN, KB-BERT | DenseSENet | yes |
| MFR-DTA | DTA/DTI| BioMLP Block | BioCNN Block | Fusion block |
| 3DProtDTA | DTA | GNNs+Dense | GNNs+Dense | Dense layers |
| SubMDTA | DTA | GIN encoder | BiLSTMs | N/A |
| UCMPNN-DTA | DTA | Undirected-CMPNN | MLM and CPCprot | Attention |
| DrugBAN | DTI | GCN | CNN | Bilinear att |
| GraphCPI | CPI | GNN | Prot2Vec + CNN | N/A |
| TransformerCPI| CPI | GCN | (Conv1D) | N/A |
| FDTIIT | DTI | GCN | multilayer CNN | Mutual attention |
| Kim et al. | DPI | GraphNet | Transformer+CNN | N/A |
| DeepMGT-DTI| DTI | MCGCN+Transformer | CNN+FC | N/A |
| IIFDTI | DTI | GAT | CNN | Bi-encoder dec |
| MINDG | DTI | MPNN+CNN | MPNN+CNN | HOAGCN |
| DeepCPI | CPI | GNN | CNN | Attention |
| CPGL | CPI | GAT | BiLSTM | 2-sided att |
| MHSADTI | DTI | GAT | GAT | MHSA |
| CPInformer | CPI | SA | Prob SA | N/A |
| CaoDTI | DTI | GraphSAGE | Transformer | Co-attention |

#### 3.5.4. Complex-based models
Models that use the 3D protein-compound complexes as direct input.

**Table 4: Summary of complex-based models**

| Model | Task | Description/Representation | Model Type |
| :--- | :--- | :--- | :--- |
| Kdeep | PLA | Complex | 3D-CNN+Subsampling |
| DeepBindRG | PLA | Complex (interface spatial 2D) | 2D-CNN and ResNet |
| Onionnet | PLA | 3D-Complex | CNN |
| DeepAtom | PLA | Voxelized complex | 3D PWConvs and 3D DWConvs |
| AK-Score | PLA | Complex | Ensemble residual network 3D |
| OctSurf | PLA | Protein pocket ligand complex | 3D-CNN/ResNet/VGG |
| Jones et al. | PLA | Complex | 3D-CNN, SG-CNN |
| APMNet | PLA | Complex | Linear, ARMA graph conv |
| SIGN | PLA | Complex interaction graph | PGAL, PiPool |
| GAT-Score | PLA | Graph of complex | GAT |
| BAPA | PLA | Complex intermolecular desc | 1D Conv, attention |
| IMCP-SF | PLA | Profiles of intermolecular contacts | RF |
| Sfcnn | PLA | 3D | 3DCNN |
| KIDA | DTA | Drug 2D, protein pocket 2D | MPNN, EGNN |
| SS-GNN | DTA | Complex | MLP, GNN(GIN) |
| InterGraph | PLA | Graph using atomic distances | GCN |
| GNN-DTI | DTI | Complex | Embedding + distance-aware attention|

#### 3.5.5. Utility networks and heterogeneous graph-based models
Models using broader biological networks (DDI, PPI, etc.).

**Table 5: Summary of utility-based models**

| Model | Task | Representation | Model |
| :--- | :--- | :--- | :--- |
| Affinity2Vec | DTA/DTI | SMILES, Protein seq, weighted graph | ML regressor, Min-Max |
| MSF-DTA | DTA/DTI | Molecular graphs, PPI, PSeqS | GCNs+Maxpool, VGAE |
| DTINet | DTI/DRep | Heterogenous graphs | RWR+Diffusion component |
| NeoDTI | DTI | DSS, DDI, PSS, PPI, DDA, DiDA | Neighborhood agg. |
| GCN-DTI | DTI | DPP graph | GCN+DNN |
| SBGDTI | DTI | BiPartite Graph+G17 | WL algorithm, MLP |
| DTI-CNN | DTI | DSide, DDI, PPI, PDi | RWR, denoising, CNN |
| EEG-DTI | DTI | Heterogenous graph | GCN |
| KGE-NFM | DTI | DDi, DDI, PPI, PDi, DPI | DistMult, NFM |
| SGCL-DTI | DTI | Metapaths in heterographs | GCN |
| MHGNN | DTI | Metapath-based graphs | GAT, GCN |
| MHTAN-DTI | DTI | Heterogeneous graphs | Transformer, Attention |
| EDC-DTI | DTI | Tanimoto, Smith-Waterman, PPI | GAT + Memory |
| TripletMulti-DTI| DTI | SMILES, Protein seq, DDI, PPI | CNN, Node2Vec |
| DeepTraSynergy | DTI/Toxic | SMILES, PPI, DTI | Transformer, Node2Vec |
| TTGCN | DPI | Neighbor graph metapaths | ResGCN, GAT |
| CCL-DTI | DTI | SMILES, sequences, PPI, DDI | CNN, Node2Vec |
| DrugMAN | DTI | DDi, DSide, Gene-disease, etc. | GAT, MHSA |

---

## 4. Datasets and evaluation metrics

### 4.1. Datasets and databases
Common resources include **Davis**, **KIBA**, **PDBbind**, **BindingDB**, **Metz**, **Human**, and **C.elegans**.
Databases used for supplementary info: UniProt, PDB, STITCH, ZINC, ChEMBL, DrugBank, PubChem.

*   **Binding Affinity Measures:**
    *   $K_d$ (Dissociation Constant)
    *   $K_i$ (Inhibition Constant)
    *   $IC_{50}$ (Half maximal inhibitory concentration)
    *   $pK_d = -\log_{10}(\frac{K_d}{1e9})$

### 4.2. Common evaluation metrics

**Regression (DTA) Metrics:**
*   **MSE:** $MSE = \frac{1}{n}\sum_{i=1}^{n}(\hat{y}_i - y_i)^2$
*   **RMSE:** $RMSE = \sqrt{\frac{1}{n}\sum_{i=1}^{n}(\hat{y}_i - y_i)^2}$
*   **MAE:** Mean Absolute Error.
*   **CI:** Concordance Index.
*   **$R^2$:** Squared correlation coefficient.
*   **Pearson Correlation (PCC):** $\rho_{XY} = \frac{cov(X,Y)}{\sigma_X \sigma_Y}$
*   **Spearman Correlation:** $\rho = 1 - \frac{6\sum d_i^2}{n(n^2 - 1)}$

**Classification (DTI) Metrics:**
*   **accuracy:** $(TP+TN)/(TP+TN+FP+FN)$
*   **Precision:** $TP/(TP+FP)$
*   **Recall:** $TP/(TP+FN)$
*   **Specificity:** $TN/(TN+FP)$
*   **F1-Score:** Harmonic mean of precision and recall.
*   **MCC:** Matthews correlation coefficient.
*   **AUPR:** Area Under Precision-Recall Curve.
*   **AUROC:** Area Under Receiver Operating Characteristic Curve.

---

## 5. Discussion

Key challenges include the lack of interpretability, absence of standardized evaluation protocols, and difficulties in constructing reliable negative samples.

*   **Unified Evaluation Protocols:** Proposed adoption of stratified cold-start splits and testing on specific input modalities.
*   **Interpretability:** Leveraging explainable AI (Attention mechanisms, Grad-CAM) to understand model reasoning.
*   **Negative Samples:** Strategies include Random Negative Sampling, Decoy-Based Sampling, and Semi-Supervised Learning (PU learning).

### 5.5. Conclusion
The review categorized over 180 models. Future work should focus on capturing conformational flexibility (dynamic graphs), better handling of negative samples, and improving interpretability.

---

## Appendix C. Input Representations

**Table C.7: Sequence-based models input representations**

| Model | Drug/Ligand | Protein/Target |
| :--- | :--- | :--- |
| DeepAffinity | SMILES | Structural property strings |
| DeepCDA | SMILES | Protein sequences |
| BridgeDPI | SMILES, Morgan FP | Protein sequences, onehot |
| DeepDTA | SMILES | Protein sequences |
| WideDTA | SMILES (8 words) | Protein sequences (3 words) |
| MATT-DTI | SMILES | FASTA |
| FusionDTA | SMILES | Protein sequences |
| ELECTRA-DTA | SMILES | FASTA |
| DTITR | SMILES | Protein seqs, FCS+BPE |
| FingerDTA | SMILES onehot | AminoAcid onehot |
| ArkDTA | SMILES + Morgan FP | FASTA with ESM |
| TEFDTA | SMILES to MACCS FP | FASTA |
| TransVAE-DTA | SMILES | Protein sequences |
| DFAttentionDTA| SMILES | Protein Sequences |
| DeepDTI | ECFP | PSC |
| MolTrans | SMILES | Protein Sequences |
| EnsembleDLM | Daylight, ErG, Morgan | AAC, Character-based FASTA |
| DeepDTAF | SMILES | Protein Sequences |
| DrugVQA | SMILES | 2D pairwise distance map |
| CA-DTI | Compound feature | Protein Sequences |
| FastDTI | Chemical properties | Protein properties, ProtBert |

**Table C.8: Structural-based models input representations**

| Model | Drug/Ligand | Protein/Target |
| :--- | :--- | :--- |
| Graph-CNN | Molecular graph SMILES | Protein pocket graph |
| STAMP-DPI | Mol graph+Mol2vec | Contact map+TAPE |
| DGraphDTA | Molecular graph SMILES | Protein Graph (contact maps) |
| GEFA | Molecular graph SMILES | TAPE + Protein Graph |
| WGNN-DTA | Molecular graph SMILES | Weighted Protein Graph |
| HGRL-DTA | Molecular graph SMILES | Graph from contact maps |
| PLANET | Graph in 2D space | Protein pocket graph |
| CGraphDTA | Molecular graph | PSSM and HMM graphs |
| S2DTA | Graphs | Protein graphs (PSSM/HMM)|
| NG-DTA | Mol graphs from SMILES | N-gram graphs |
| EMPDTA | Molecular graphs | Protein structures (AlphaFold)|

**Table C.9: Hybrid models input representations**

| Model | Drug/Ligand | Protein/Target |
| :--- | :--- | :--- |
| DTIAM | Substructures graphs | Protein sequences |
| DeepCPI | R-radius subgraphs | Protein sequences |
| GraphCPI | Mol graph SMILES | 3-gram + Word2Vec |
| TransformerCPI| Mol graph SMILES | Amino Acid sequence |
| CPInformer | Mol graphs, FCFPs | Protein sequences |
| PADME | SMILES, ECFP/graphs | Protein sequences (PSC) |
| DeepGS | SMILES (Smi2Vec) | Amino Acid (Prot2vec) |
| DeepH-DTA | SMILES | Protein sequences |
| GraphDTA | Mol graph SMILES | Protein seqs One-hot |
| DeepFusionDTA | SMILES | Protein sequences |
| EmbedDTI | Atom graph/substructure | Protein sequences |
| DeepGLSTM | Molecular graphs | Amino Acid sequences |
| PLA-MoRe | Molecular graph | Protein sequences |
| DrugBAN | Molecular graph | Protein sequences |
| 3DProtDTA | Graph, Morgan FP | Graphs from AlphaFold |
| DataDTA | AG-FP(3D/SMILES) | Pockets, Protein sequences|