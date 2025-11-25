# HCLGT-DRP: Hypergraph contrastive learning and graph transformer for drug response prediction
Wen Zhang
Hang Qiu

School of Computer Science and Engineering
University of Electronic Science and Technology of China

611731
Chengdu
China, School of Computer Science and Engineering
University of Electronic Science and Technology of China

611731
Chengdu
China, Big Data Research Center
University of Electronic Science and Technology of China

611731
Chengdu
China, School of Computer Science and Engineering
University of Electronic Science and Technology of China

No. 2006 Xiyuan Ave, West Hi- Tech Zone
611731
Chengdu
Sichuan
China

Publishd on August 09, 2025

Accurate drug response prediction (DRP) is crucial for personalized therapy.Recently, graph representation learning has demonstrated promising potential in DRP due to its robust expressive capability.However, existing graph-based methods still face three major issues: 1) failing to capture the high-order complex relations among cell lines, 2) not fully utilizing drug structure information, and 3) insufficiently leveraging cell line-drug association.To address these issues, a novel computational framework, termed HCLGT-DRP, is proposed based on hypergraph contrastive learning and graph transformer for predicting drug response.Specifically, we construct a hypergraph for each type of omics and introduce a hypergraph aggregation mechanism to optimize the hypergraph structure, enabling the capture of high-order relations within omics-specific hypergraphs.To explore interactions across multiple omics data, a hypergraph fusion approach based on a graph-level attention mechanism is proposed to integrate omics-specific hypergraphs into a unified one, enhancing the representation of complex multi-relational data.Moreover, a contrastive learning approach is employed to enhance the ability of representation learning across hypergraphs for multi-omics and heterogeneous graphs for cell line-drug association, obtaining the effective representations of cell lines.Furthermore, a graph transformer with molecular-specific attention is designed to learn drug representations, using the structural information within drug molecules.Extensive experiments conducted on two publicly available datasets show that HCLGT-DRP surpasses state-ofthe-art methods across various DRP tasks.External validation on in vivo dataset further confirms its effectiveness.This study reveals the value of hypergraph structures in capturing high-order relations among cell lines while emphasizing the potential of sufficiently utilizing drug structure information and cell line-drug association to enhance the predictive performance.

### Introduction
Cancer persists as a foremost contributor of death worldwide (Cancer, n.d.) representing a serious threat to human health.Due to differences in genome profiles among cancer patients, individuals with the same type of cancer often exhibit varied responses to identical drug treatments (Garnett et al., 2012), presenting significant challenges for therapy.Therefore, accurately predicting individual patient response to specific drug is essential for achieving personalized medicine, potentially improving therapeutic outcomes and reducing expenses (Baptista et al., 2021).

Breakthroughs in high-throughput sequencing technologies, coupled with the establishment of preclinical anti-cancer drug datasets, such as the Genomics of Drug Sensitivity in Cancer (GDSC) (Yang et al., 2012) and the Cancer Cell Line Encyclopedia (CCLE) (Barretina et al., 2012), have generated drug response data and comprehensive multi-omics profiles for cell lines, such as genomic, transcriptomic, epigenetic.The large public repository, PubChem (Kim et al., 2019), provides various chemical and structure information of drug molecules, such as molecular graphs, SMILES strings, and fingerprints.These data have substantially facilitated the adoption of deep learning (DL) methods in DRP (Lin et al., 2024).For example, Hossein et al. (Sharifi-Noghabi et al., 2019) introduced a deep neural network approach termed MOLI, which employs distinct encoding sub-networks for single-omics data and leverages a classification sub-network to predict drug response.Min et al. (M. Li et al., 2021) integrated genomic features of cancer cell lines using a stacked deep autoencoder and combined them with chemical information of compounds to model drug sensitivity.However, traditional DL methods rely on handcrafted features or predefined descriptors, making them poorly suited for structured data, such as molecular data (Sun et al., 2020).

Over recent years, graph-based DL has garnered considerable attention in computational drug development owing to its robust capability to capture complex and interrelated relationships between various biological entities in a structured format (Partin et al., 2023).An increasing number of studies have adopted graph-based methods for DRP.For instance, Nguyen et al. (G. T. T. Nguyen et al., 2022) extracted drug features from their graph representation using graph convolutional networks (GCN) and incorporated multi-omics data with convolutional neural networks (CNN) for predicting response values.Peng et al. (Peng, Chen, et al., 2022) designed a heterogeneous network that integrates cell line-drug similarities and associations, performed graph convolution to learn latent embeddings.Liu et al. (X. Liu et al., 2022) predicted cancer drug response by constructing a graph neural network (GNN) using multi-omics data, drug chemical structures and known responses while incorporating contrastive learning for enhancing generalization.

Despite the significant progress made by graph-based approaches in DRP, there are still three major issues that need to be addressed.(1) Existing graph-based methods primarily focus on pairwise correlations among nodes, leading to the aggregation of information only from neighboring nodes, while failing to capture high-order relations that necessitate considering intricate interactions among cell lines (Jin et al., 2023b).( 2) Most current approaches for extracting drug features involve converting drugs' SMILES strings into graph structures and simply utilizing GNN to learn drug representation.However, the structure of a drug molecule contains diverse types of structural information, such as functional groups and chemical bonds.The significance and interactions of these different types of information have not been sufficiently considered during the modeling process (Chu et al., 2023;Hu et al., 2024).(3) Previous research has not fully utilized cell line-drug association, which can potentially provide valuable auxiliary support for DRP.Although several recent studies have attempted to address this limitation, they typically focus on modeling the interrelations between drugs and cell lines based on sensitive or resistant responses, neglecting the complementary information offered by both types of responses (X.Liu et al., 2022;Xu et al., 2024).

To tackle the above issues, we propose HCLGT-DRP, a novel computational framework based on hypergraph contrastive learning and graph transformer for DRP.Specifically, we first construct a hypergraph for each type of omics data and introduce a hypergraph aggregation mechanism to optimize structural information.To integrate multi-omics data, a hypergraph fusion method is proposed for capturing high-order relations across multiple omics.Then, we incorporate a cell line-drug association graph to provide supplementary information, while applying contrastive learning to obtain representations of cell lines.In addition, a graph transformer with molecular-specific attention is designed, which simultaneously considers both drug structure and feature information to learn drugs representations.Lastly, the cell linedrug response matrix is reconstructed by integrating cell lines and drugs representations using the linear correlation coefficient.

The main contributions can be summarized as follows:

• We introduce a hypergraph aggregation mechanism to more accurately represent the high-order relations within the hypergraph structure of various types of omics data.• We propose a hypergraph fusion method to integrate omics-specific hypergraphs into a unified one, enhancing the representation of complex multi-relational data across multiple omics.• We design a graph transformer with molecular-specific attention to facilitate the extraction of more effective drug representations, improving graph representation learning ability.

• Extensive experiments on two public datasets show that HCLGT-DRP outperforms ten representative baselines across various DRP tasks.

### Related work
### Graph-based drug response prediction
Existing graph-based methods for DRP are broadly divided into two primary categories based on differing graph construction strategies.

The first category involves abstracting cell lines or drugs into graph representations (G.T. T. Nguyen et al., 2022;Xu et al., 2024).Nguyen et al. (T. Nguyen et al., 2022) represented drugs as molecular graphs, where atoms are treated as nodes and chemical bonds as edges, with their features representing the physicochemical properties of the atoms and the molecular structure.Additionally, cell lines were encoded as binary vectors representing genomic aberrations, learning their representations through convolutional layers and combining them for DRP.Liu et al. (Q. Liu et al., 2020) proposed a hybrid GCN that combines a uniform GCN with multiple subnetworks to automatically learn the latent representation of drug structures and assess their responses.However, these methods primarily focus on the representations of individual drugs or cell lines while neglecting their crucial interactions.

The second category concentrates on modeling the interactions between cell lines and drugs, with nodes representing drugs and cell lines, and edges denoting known responses (Peng, Chen, et al., 2022;Tao et al., 2023).Peng et al. (Peng, Liu, et al., 2022) used two GCNs to simultaneously learn features of cell lines and drugs, incorporating interactions between nodes and their neighbors to enhance feature learning and improve DRP.A recently proposed model, named TSGCNN (Peng et al., 2023), introduced drug and cell line similarities in homogeneous nodes and employed a dual-space GCN to learn features from both homogeneous and heterogeneous neighbors, eventually predicting drug responses through the reconstruction of drug-cell line association.

Graph transformer provides a novel neural network for graphstructured data (Shehzad et al., 2024).Unlike GCNs and graph attention networks (GAT) (Veličković et al., 2018), which employ fixed convolution and attention heads, graph transformer adapts attention to prioritize relevant node connections (J.Liu et al., 2024), and has increasingly been applied in the biomedical field.Chu et al. (Chu et al., 2023) combined graph transformer and GAT-GCN to enhance drug representation, integrated multi-omics data using CNN, and reduced noise in transcriptomics data with KernelPCA before predicting IC50 values.Despite these advancements, existing graph-based models face challenges in entirely using the structural information of drug data and adequately addressing higher-order relationships between drugs and cell lines.

### Hypergraph learning
Hypergraphs facilitate modeling relationships encompassing more than two entities simultaneously, unlike traditional graph structures that primarily focus on pairwise relations (Jiang et al., 2019).In a hypergraph, an edge (a hyperedge) can connect multiple nodes, making it an ideal framework for representing multi-way interactions (Zhou et al., 2023).Hypergraph learning has demonstrated tremendous potential across various biomedical applications (Saifuddin et al., 2023;Xie et al., 2024).For instance, Wang et al. (H. Wang et al., 2024) introduced HyperTMO, a multi-omics integration approach using hypergraph convolutional networks (HGCN), which employs hypergraph structures and evidence theory for patient classification.Peng et al. (Peng et al., 2024) proposed HRLCDR, a computational method leveraging hypergraph representation learning to predict cancer drug response, which captures higher-order interactions through heterogeneous graph convolutions and hypergraph convolutions.However, the application of hypergraphs in DRP remains limited and their potential has yet to be fully explored and validated.

### Methodology
### Problem definition
In this study, drug response prediction is formulated as a supervised classification task.Given m cell lines and n drugs, the prediction task is to forecast the binary drug response outcome R ∈ {0, 1} m×n .Cell lines are characterized by multi-omics profiles, including gene expression (gne), somatic mutation (mu), and copy number variation (cnv).Drugs are represented as canonical SMILES format.In the 2D response matrix R ∈ {0, 1} m×n , every entry r ij ∈ R m×n represents the response of the i-th cell line to the j-th drug, where r ij = 1 denotes the i-th cell line is sensitive to the j-th drug and r ij = 0 denotes the i-th cell line is resistant or unknown to the j-th drug.

### Overview of HCLGT-DRP
The overall framework of HCLGT-DRP is depicted in Fig. 1, addressing DRP in three steps.

(1) Cell line representation learning incorporates hypergraph representation learning for multi-omics profiles of cell lines along with graph representation learning for cell line-drug association to capture high-order relationships among various omics data, obtaining highquality representations of cell lines.

(2) Drug representation learning employs a graph transformer with molecular-specific attention that explores both the drug molecular graph structures and atomic distances to learn more effective drug representations.

(3) Drug response prediction calculates the linear correlation coefficients between the ultimate representations of cell lines and drugs to reconstruct the cell line-drug response matrix, predicting whether cell lines exhibit sensitivity or resistance to drugs.

### Cell line representation learning
### Hypergraph construction for omics data
Based on the idea that similar cell lines tend to exhibit similar drug sensitivity (N.Zhang et al., 2015), we construct a hypergraph for singleomics data by utilizing cell line similarity and known drug response to explore high-order relationships of cell lines.The following formula calculates the single-omics similarity firstly:

where X i is the Gaussian-regularized omics expression values of i-th cell line.T i is the set of top T cell lines that are most similar to i-th cell line,

with T fixed at 10 determined through grid search.The scale parameter ε is set to 3 followed by (Peng, Chen, et al., 2022;Peng et al., 2024).

Inspired by (Jin et al., 2023a), we obtain high-order similarity matrix A within single omics:

where R is the drug response matrix.⊙ is the element-wise product.A 1 captures the similarity between cell lines, A 2 reflects the similarity in drug responses among similar cell lines, and A 3 represents an indirect correlation of similar cell lines.Thus, A captures the higher-order similarities between cell lines.Then, we construct a k-uniform hypergraph using the K-Nearest Neighbors (KNN) algorithm.Specifically, each cell line is represented as a vertex.For each vertex, its top-K nearest neighbors are grouped into a hyperedge based on high-order similarity.K is set to 10.The structure of a hypergraph can be defined by its incidence matrix H, which can be denoted as follows:

The vertex degree matrix D v is a diagonal matrix, which defined as follows:

Similarly, the hyperedge degree matrix D e is defined as follow:

The raw omics data is processed through 1D convolution to serve as the initial node features X.

As the contribution of different nodes and hyperedges to the final representations varies, we introduce the Hypergraph Aggregation (HGA) mechanism to optimize the hypergraph structure within each omics.As shown in Fig. 2, given H = (E = {e 1 ,e 2 ,...},V = {v 1 ,v 2 ,...}), the representation of the hyperedge e i can be formulated as follows:

where avg is the averaging operator avg(x) = 1 M ∑ M i=1 x i and M refers to the number of neighboring hyperedges of node v i .N(e i ) is the neighboring nodes connected by e i .We employ a hyperedge attention for hyperedge representations E = {e 1 , e 2 , e 3 , ....}.Three separate linear projections are performed to the hyperedge representations to get queries(Q), key(K), Value(V) by the hyperedge representations:

where D k is the dimension of Q and K vectors.Y is the updated hyperedge representations.

The interaction between each node v i ∈ V and the relevant hyperedges is captured, which can be expressed as follows:

where

is the concatenation of the representation vector of v i and its associated hyperedges e j .N(v i ) is the neighboring hyperedges connected to v i .MLP(⋅) refers to the multi-layer perceptron.LeakyReLU (⋅) is the activation function.H ʹ ij denotes the attention weight between node v i and hyperedge e j .Leveraging the normalized Laplacian operator, we apply hypergraph convolution operation as follows:

where X (k) is the updated node representations at the k-th layer and X (0) = X.k controls propagation steps.D e and D v are diagonal matrices representing the degrees of hyperedges and nodes, respectively.H ʹ is the weighted incidence matrix and θ is the learnable weight matrix.

### Multi-omics hypergraph fusion
To explore the relationships across different omics data, we fuse multiple omics-specific hypergraphs into a unified one.Inspired by multi-view learning (Y.Liu et al., 2023), we recognize that the quality of cell line representations varies across omics.A graph-level attention mechanism is introduced to integrate the significance of single-omics hypergraphs.

Our method incorporates three omics types: gene expressions, somatic mutations and copy number variations.First, let

be the concatenation of nodes' representations after applying the HGA within three omics.Then, we use a set of parameter vectors z = { z gne , z mu , z cnv } to generate the omics weights.

where i ∈ {gne, mu, cnv} and b is the bias.The graph-level attention coefficient is normalized as follows:

The graph-level attention weight can be denoted as α

. Hence, the fused node representation across three omics is calculated through a weighted combination as follows:

where READOUT is specified as concatenation by row vectors.

During the hyperedges fusion, we focus on the potential similarities between hyperedges from different omics.Specifically, some sub- relations can appear in multiple omics and result in the same hyperedge connections, referring to shared hyperedges.

where E shared denotes the set of hyperedges that are commonly shared across the three single-omics hypergraphs.We apply the graph-level attention mechanism for these shared hyperedges to fuse cross-omics hyperedges representations.

where READOUT is specified as concatenation by row vectors.

Beyond the shared hyperedges, non-shared hyperedges represent unique connection patterns specific to individual hypergraphs.These unique hyperedges can reveal distinct interactions within particular omics.

where E unique denotes the set of hyperedges that are exclusive to a single omics-specific hypergraph and are not shared across the three omics.

The representations of the unique hyperedges Y * unique are preserved as computed in their respective original omics-specific hypergraphs.Thereby, we obtain all hyperedges E fused = E shared ∪ E unique and their

in the fused hypergraph.

The fused hypergraph is first processed through HGA to obtain the final hypergraph weighted incidence matrix H*.Then a hypergraph convolutional layer is employed to learn the final representations of cell lines as follows:

where Θ * is the parameter matrix.X final represents the final cell lines representations through hypergraph learning.

### Cell line-drug association graph learning
Previous studies have overlooked the valuable information embedded in known drug responses, which can be utilized to construct a response matrix based on their sensitivity and resistance as follows:

where R ij ∈ R m×n , with m denoting the number of cell lines and n denoting the number of drugs.Specifically, the known cell line-drug association is represented as a heterogeneous graph, where nodes represent drugs and cell lines, and edges indicate known associations.

The node representations, symbolized as X =

, are trainable vectors initialized randomly, where X c corresponds to the representations of cell lines and X D represents the representations of drugs.We integrate both sensitive and resistant response information to a graph structure, adjusting edge weights to consider both types of responses.Sensitive edges connect drugs and cell lines with high sensitivity, having a higher initial weight, while resistant edges have a lower initial weight.The weight matrix A can be described as follows:

where α and β are the weight for sensitive and resistant edges, respectively, and satisfy α > β.The representation of each cell line node is updated iteratively through graph convolution layers.The (l + 1)-th layer output of the association graph can be represented as follows:

where D is a diagonal degree matrix of the graph, and H (0) = X.The representations of all cell line learned from the association graph can be defined as

] is the concatenation of the outputs from all layers, and L is the number of layers of GCN.

### Contrastive learning
To preserve both the cell line features derived from hypergraph learning and association graph learning, we adopt a hypergraph contrastive learning approach.It effectively integrates intrinsic cellspecific feature with extrinsic drug response behavior.This method is designed to capture intra-node consistency as well as inter-node dissimilarities across the different learning frameworks.Specifically, for the i-th cell line, two representations are generated: one from hypergraph learning process denoted as u i and another from association graph learning process denoted as v i .These two representations form a positive pair and representations corresponding to different cell lines are treated as negative pairs.Negative samples are constructed in two ways: (i) intra-negative pairs (u k with k ∕ = i) are formed when the representation of other nodes learned by the same learning process as the anchor u i and (ii) inter-negative pairs (v k with k ∕ = i) are formed when inter-negative pairs is not learned by the same learning process as the anchor u i .We apply InfoNCE (Oord et al., 2019) to enhance positive pair similarities while suppressing negative pair similarities.For m cell lines, the contrastive loss of the hypergraph learning is expressed as follows:

where sim(⋅) is the similarity function, with cosine similarity used in this study.τ is temperature parameter, and it is set to 0.5.

Since the two views learned by hypergraph learning and association graph learning for m cell lines are symmetric, the loss of the association graph learning can be defined as follows:

The overall contrastive loss function is as follows:

where λ is a hyper-parameter that balances the contributions of different loss functions.

### Drug molecular representation learning
The original drug SMILES string is converted into a molecular graph.Rather than employing a transformer to represent chemical molecules as sentences, an enhanced graph transformer is proposed, which incorporates the structural information of the molecules.This approach eliminates the requirement for linear representations of molecules as inputs.The self-attention mechanism is improved by integrating the molecular graph structure and atomic distance, as depicted in Fig. 3.

Let A denote the adjacency matrix of the drug molecular graph, where A ij indicates the presence or absence of an edge (bond) between nodes i and j.Let Dist represent the inter-atomic distance matrix, where Dist ij is the relative distance between atoms i and i, and Dist is obtained using the RDKit package (Bento et al., 2020).The detailed process for updating representations in the l-th layer is as follows:

where

### Drug response prediction
The linear correlation coefficient is utilized as a decoder to reconstruct the drug response matrix after obtaining the representations of cell lines and drugs.

Corr

where h c i and h d j are the final representations of the i-th cell line and the jth drug, respectively.μ c i is the means of h c i and μ d j is the means of h d j .The correlation coefficient ranges from [-1,1].Then, the following function is employed to activate the output:

The reconstruction of the association matrix R * is performed by

The loss function for the classification task is formulated as follows:

where R and R * are the response matrix before and after reconstruction, respectively.M is a binary indicator matrix, where M ij = 1 if the response between the i-th cell line and the j-th drug exists, otherwise M ij = 0.

### Experimental settings
### Datasets
To assess the performance of HCLGT-DRP, comprehensive experiments are conducted on two public datasets, namely GDSC and CCLE.We use the preprocessed data provided by MOFGCN (Peng, Chen, et al., 2022), which follows the preprocessing strategy described in MOLI (Sharifi-Noghabi et al., 2019).The cell line-drug response matrix is converted into a binary matrix using the thresholds provided by the GDSC dataset.For the CCLE dataset, responses are classified based on activity area values, with sensitivity for Z-score normalized values above 0.8, and resistance otherwise (Dong et al., 2015).To further assess the model's ability to generalize from in vitro to in vivo data, an additional external validation is conducted using the Cancer Genome Atlas (TCGA) dataset.As in previous studies (Ding et al., 2016), clinical annotations of patient drug treatments were obtained.Annotations with "Complete Response" and "Partial Response" are categorized as sensitive samples (Peng, Liu, et al., 2022).Omics data were processed as (Sharifi-Noghabi et al., 2019).Table 1 summarizes the statistical information for these datasets.

In addition, we download SMILES strings for drugs from the Pub-Chem (Kim et al., 2019).Using the complexation methods in the DeepChem library (Duvenaud et al., 2015), each SMILES string is converted into a molecular graph.The attributes of each atomic node are encoded as a 75-dimensional vector.

### Baseline methods
We compare HCLGT-DRP with ten state-of-the-art baselines to verify its effectiveness.

• SRMF (L.Wang et al., 2017): A similarity-regularized matrix factorization approach for predicting drug responses by drug chemical structures and gene expressions.• MOLI (Sharifi-Noghabi et al., 2019): A deep learning network-based multi-omics late integration approach for DRP.• DeepForest (Su et al., 2019): A deep cascaded forest method for classifying drug responses.• DeepCDR (Q.Liu et al., 2020): A hybrid GCN model that predicts cancer drug response by integrating multi-omics data and drug chemical structures.• GraOmicDRP (G.T. T. Nguyen et al., 2022): A DL-based method to integrate molecular graphs of drugs and multi-omics data for DRP.• MOFGCN (Peng, Chen, et al., 2022): A multi-omics fusion method for DRP that utilizes GCN to learn a heterogeneous network.

• GraphDRP (T.Nguyen et al., 2022): A GCN-based method that predicts drug-cell line response by learning representative features from molecular graphs of drugs and binary genomic aberration vectors of cell lines.• GraphCDR (X.Liu et al., 2022): A GNN-based method that integrates multi-omics with contrastive learning to predict cancer drug responses.

• DGCL (Tao et al., 2023): A dynamic hypergraph contrastive learning method that leverages local and global interrelations between genes and drugs to predict drug-gene interaction.• RedCDR (Xu et al., 2024): A dual relation distillation model that enables independent learning and interactive fusion of cell line-drug attributes and cell line-drug association.

### Experimental design
To comprehensively assess the proposed HCLGT-DRP from various aspects, we design the following experiments:

### Evaluation metrics
The area under the receiver operating characteristic curve (AUC), accuracy (ACC), precision, and F1 Score (F1) are applied to assess the compared methods.The results are reported as the mean and standard deviation (mean ± std) of these metrics across experiments using different random seeds.To ensure a fair comparison, all compared models employ identical multi-omics and drug data as inputs while adhering to hyperparameter configurations defined in their original literature.All experiments are conducted on a machine equipped with a GeForce RTX 4070 GPU (16 GB memory) and an Intel(R) Core(TM) i7-13700 K CPU @ 5.40 GHz.All algorithms are implemented in PyTorch and executed using Python 3.8.16.

### Results and discussions
### Randomly zeroing cross-validation (Test 1)
To investigate the effectiveness of HCLGT-DRP to predict missing drug responses, we randomly remove a specified proportion of known responses and compare its performance with all baselines.We apply a five-fold cross-validation, repeated five times.Specifically, the known cell line-drug responses are randomly divided into five equal subsets.In each iteration, one subset is designated as the testing set, while the other four are used as training set.8703 ± 1 £ 10 -5 0.8046 ± 3 £ 10 -5 0.7854 ± 3 £ 10 -5 0.8103 ± 2 £ 10 -5

Table 2 indicates that HCLGT-DRP consistently outperforms all ten baseline methods across both datasets, achieving superior results on all metrics and demonstrating its strong potential in predicting missing drug responses.Specifically, on the GDSC dataset, HCLGT-DRP surpasses the best-performing baseline, RedCDR, with improvements of 1.04 %, 2.30 %, 3.01 %, and 3.23 % in AUC, ACC, precision, and F1, respectively.Similarly, on the CCLE dataset, HCLGT-DRP achieves higher performance compared to the suboptimal methods, with a 1.00 % increase in AUC, a 2.85 % elevation in ACC, a 1.07 % boost in precision, and a 1.45 % improvement in F1.

Notably, the graph-based approaches (DeepCDR, GraOmicDRP, MOFGCN, GraphDRP, GraphCDR, DGCL, RedCDR and HCLGT-DRP) tend to outperform DL methods without graph structures (SRMF, MOLI and DeepForest).This performance is mainly driven by the highquality representations of cell lines and drugs learned through graph learning, which can be ascribed to three key aspects: (1) the construction of hypergraphs with a hypergraph aggregation mechanism introduces high-order relationships, while the hypergraph fusion method enhances representations of complex multi-relational data across multiple omics;

(2) the incorporation of drug-cell association provides supplementary information; and (3) the graph transformer with molecular-specific attention learns more effective representations for drugs.

To demonstrate the potential of integrating multi omics data types for improving drug response prediction, we conduct experiments on different combinations of the three available omics, including single omics (gne, cnv, and mu) and different combinations (gne + cnv, gne + mu, cnv + mu, and gne + cnv + mu).Fig. 4 shows that all multi omics combinations outperform any single omics.Notably, integrating all three omics (gne + cnv + mu) consistently enables HCLGT-DRP to achieve the best performance across two datasets, confirming that multi omics integration enhances prediction performance.

To evaluate the training stability and convergence behavior, we conduct a convergence analysis of HCLGT-DRP.Fig. 5 illustrates the training loss and AUC over epochs on two datasets.The training loss curve exhibits a rapid decline, while the AUC curve shows a swift increase, both converging within a limited number of epochs.Moreover, the absence of significant oscillations or divergence in these curves suggests that the training process is stable.

In addition, Table 3 presents a comparison of model complexity between our model and the second-best performing model, RedCDR.The analysis shows that the increased complexity for HCLGT-DRP is primarily due to its more complex model architecture, which incorporates attention interaction mechanisms and graph transformer.These components enhance the model's representation capacity and generalization performance.Considering the improvements in predictive performance, the computational overhead of our model remains within an acceptable and practical range.

### Predicting response for a new drug or a new cell line (Test 2)
To showcase the efficacy of HCLGT-DRP in predicting the responses of an unseen cell line or drug, a row or a column in the response matrix is randomly removed as the testing set, while the remaining serve as the training set.Each row in the response matrix denotes a cell line, and each column denotes a drug.The analysis is restricted to cell lines and   drugs with at least 10 sensitive samples to avoid selecting overly general or particular drugs (Staunton et al., 2001).After processing, the GDSC dataset comprises 658 cell lines and 227 drugs, and the CCLE dataset includes 26 cell lines and 20 drugs.Five-fold cross-validation is conducted and repeated five times.

The results illustrated in Table 4 show that HCLGT-DRP outperforms baselines in most cases across all evaluation metrics on both datasets, except for ranking second in terms of AUC value when predicting

W. Zhang and H. Qiu Expert Systems With Applications 297 (2026)

responses for new drugs and in precision value when predicting responses for new cell lines, both on the CCLE dataset.However, HCLGT-DRP consistently performs best on the overall performance, demonstrating that our model remains competitive.

### Predicting a single drug response (Test 3)
To evaluate the ability of HCLGT-DRP to predict the response of a single drug across multiple cell lines, a five-fold cross-validation is performed and repeated five times for each drug.Similar to Test 2, the focus is on drugs that have over 10 sensitive samples.

As depicted in Table 5, HCLGT-DRP still controls the best performance among all methods, demonstrating a remarkable ability to predict single drug sensitivity.Specifically, on the GDSC dataset, HCLGT-DRP achieves an AUC of 0.8677, ACC of 0.8263, precision of 0.7942, and F1 of 0.8483, surpassing the second-best method by 3.34 %, 2.21 %, 1.18 %, and 1.32 %, respectively.On the CCLE dataset, HCLGT-DRP shows improvements of 3.00 %, 0.73 %, 0.20 %, and 2.86 % in AUC, ACC, precision and F1, respectively, achieving values of 0.8603, 0.8147, 0.7833, and 0.8560, compared to the second-best method.

### Ablation studies (Test 4)
To assess the contribution of different components to the model's performance, ablation studies are conducted using randomly zeroing cross-validation on two datasets by comparing the following six variants of HCLGT-DRP: To further validate the effectiveness of the proposed contrastive learning strategy, we replaced it with other basic fusion methods:

• -concat: directly concatenates the representation from the hypergraph learning and association graph learning.• -add: directly sums representations from hypergraph learning and association graph learning.• -atten: uses a learnable mapping layer to obtain the attention scores of the representations from hypergraph learning and association graph learning, followed by a weighted fusion.8603 ± 3 £ 10 ¡3 0.8147 ± 5 £ 10 ¡3 0.7833 ± 3 £ 10 ¡3 0.8560 ± 6 £ 10 ¡3  Table 6 shows that HCLGT-DRP significantly (p-value < 0.05, paired t-test) surpasses the variants across the most metrics, demonstrating that each component positively enhances the final performance.The results of the variant (w/o HRL) emphasize the importance of introducing the hypergraph structure for omics-specific representation learning.The variant (w/o HGA) indicates that the hypergraph aggregation mechanism optimizes the overall structure of the hypergraph while retaining key information, enhancing predictive performance.The variant (w/o HF) indicates that the hypergraph fusion mechanism effectively integrates node and hyperedge information from various omics hypergraphs, capturing complex multi-relational data structures.The variant's performance (w/o ARL) highlights the critical contribution of the cell line-drug association graph in extracting cell line features.The results of the variant (w/o MSA) emphasize the critical role of molecular-specific attention in extracting drug features, which considers not only the drug attributes but also their structural information, enhancing drug representation.By comparing several fusion methods, the proposed contrastive learning approach outperforms other fusion methods in most cases across all evaluation metrics on both datasets, demonstrating its superior ability in feature fusion.

### Visualization of feature representation (Test 5)
To intuitively evaluate the overall classification performance of  HCLGT-DRP, we employ t-SNE (Maaten & Hinton, 2008) to perform dimensionality reduction visualization analysis for comparing the learned representations used for the final classification task.We select three representative baselines, MOFGCN, GraphCDR, and RedCDR, for comparison with the HCLGT-DRP.The data is generated by concatenating the learned cell lines representations with the learned drug representations.As shown in Fig. 6, HCLGT-DRP achieves better intra-class compactness and inter-class separability across two datasets, indicating that the hypergraph contrastive learning and graph transformer architectures can be effectively utilized for DRP.

To further investigate the capability of HCLGT-DRP to extract and integrate features from multi omics data, we compare the raw cell line data with the representations learned by HCLGT-DRP, and visualize the results using t-SNE.Fig. 7 (a)-(b) illustrate the distributions of the raw cell line representations and the learned representations.In addition, to analyze the ability of HCLGT-DRP to identify cell line features associated with susceptibility to targeted therapies, PD-0332991 (Peng, Liu, et al., 2022), a CDK4-targeted drug (Staunton et al., 2001), is selected from two datasets and the changes in cell line embeddings before and after training are visualized in Fig. 7 (c)-(d).

Fig. 7 shows that the raw cell line data are tightly grouped, presenting difficulties for accurately predicting drug responses.In contrast, the fused representations obtained after applying HCLGT-DRP demonstrate enhanced discriminatory ability.This observation suggests that the representations learned by HCLGT-DRP may implicitly encode resistance or sensitivity labels, which could be leveraged for drug response prediction task.

### Influence of key hyper-parameters (Test 6)
This section conducts experiments to investigate the impacts of four key hyper-parameters on the performance of HCLGT-DRP, using   randomly zeroing cross-validation on two datasets.

The first hyper-parameter is learning rate (lr).The optimal value of lr is searched from the set {1e-4, 1e-3, 5e-3, 1e-2, 5e-2, 1e-1}.Fig. 8 indicates that the optimal lr for both datasets is 1e-3.When lr is excessively high, it causes unstable training and prevents the model from converging properly, resulting in suboptimal performance.A moderate learning rate strikes a balance between stable optimization and fast convergence.

The second hyper-parameter is K, determines the number of top-K nearest neighbors used to construct each hyperedge in the hypergraph.It plays a critical role in shaping the structure of the hypergraph.We empirically evaluate the optimal value from the set {5, 10, 15, 20}.As shown in Fig. 9, the best performance on both datasets is achieved when K = 10.A smaller K leads to a sparser hypergraph that overly emphasizes local neighborhood information, resulting in insufficient information propagation.In contrast, a larger K may introduce additional noise from less relevant neighbors, making the model prone to overfitting.

The third hyper-parameter is k, indicating the walk step size under hypergraph aggregation in Equation ( 12), which affects the complex interactions between nodes and hyperedges across the hypergraph.Fig. 10 shows that the model performs optimally when the step size k is set to 5. As k decreases, the model shifts its attention toward individual similar cell lines, where each step of information propagation is limited to nearby neighbors.Conversely, when k is too large, irrelevant noise is introduced, and over-smoothing of the information can occur, which degrades the model's performance.

The fourth hyper-parameter is λ , which refers to the trade-off parameter between L HGF and L AGF in Equation ( 25).Adjusting λ facilitates a balance of the importance between the hypergraph representation learning and the association graph representation learning, ensuring that both learned representations contribute appropriately to the overall model training.Fig. 11 shows that the model performs best at λ = 0.8 across both datasets.The model performance can degrade when λ is too small or too large.Both datasets exhibit a comparable sensitivity to variations in this parameter.

### External validation on in vivo dataset (Test 7)
External validation serves as a critical step to evaluate the generalization ability and real-world applicability of a DRP model.To evaluate the transferability of the model from in vitro to in vivo dataset, HCLGT-DRP and several baseline models were trained on in vitro dataset GDSC in randomly zeroing cross-validation and subsequently applied to predict drug responses on in vivo dataset TCGA.

× 10 -3 GraphDRP 0.5609 ± 3 × 10 -3 0.5316 ± 5 × 10 -4 0.5195 ± 1 × 10 -3 0.6204 ± 2 × 10 -4 GraphCDR 0.6635 ± 1 × 10 -3 0.6431 ± 5 £ 10 ¡2 0.6139 ± 4 × 10 -3 0.7079 ± 5 × 10 -3 DGCL 0.6517 ± 4 × 10 -3 0.6014 ± 1 × 10 -3 0.5634 ± 3 × 10 -3 0.6750 ± 2 × 10 -3 RedCDR 0.6638 ± 5 × 10 -3 0.6236 ± 2 × 10 -3 0.5871 ± 2 × 10 -3 0.6940 ± 4 × 10 -3 HCLGT-DRP 0.7029 ± 3 £ 10 ¡3 0.6342 ± 1 × 10 -3 0.6266 ± 2 £ 10 ¡3 0.7283 ± 7 £ 10 ¡3 Table 7 shows that HCLGT-DRP consistently achieved the best overall performance, obtaining the highest of 0.7029.Although its ACC was slightly lower than the second-best baseline, HCLGT-DRP demonstrates superior performance across most evaluation metrics.These results confirm the generalization ability of HCLGT-DRP from in vitro cell line data to in vivo clinical data.

### Case study of predicting unknown responses (Test 8)
Similar to previous studies (X.Liu et al., 2022;Peng, Chen, et al., 2022;Peng, Liu, et al., 2022;Song et al., 2025), we conduct a case study to further validate the predictive capability of HCLGT-DRP for novel cell line-drug responses.HCLGT-DRP is trained using all known drug responses from the GDSC dataset and applied to predict unknown responses.For the analysis, the focus is placed on two clinically approved drugs: Dasatinib and GSK690693.

Table 8 lists the top 10 cell lines predicted by HCLGT-DRP to exhibit sensitivity to Dasatinib and GSK690693.Since the true values for these unknown responses are unavailable, we validate the predictions by referencing relevant literature.For both Dasatinib and GSK690693, three cell lines are confirmed to exhibit sensitivity.Park et al. (Park et al., 2012) reported that the MCF-7 cell line, derived from invasive breast ductal carcinoma, is moderately sensitive to Dasatinib.Le et al. (Le et al., n.d.) demonstrated that Dasatinib inhibited tumor growth and induced both autophagy and apoptosis in HEY ovarian cancer cells.Sen et al. (Sen et al., 2012) identified two NSCLC cell lines, H1666 and Cal12T, as sensitive to Dasatinib.Levy et al. (Levy et al., 2009) explored the effectiveness of GSK690693 in inhibiting cell proliferation in T-cell and B-/pre-B-cell origin cells within the ALL cell panel, finding that RCH-ACV, REH, and Molt-16 exhibited sensitivity to GSK690693.This case study demonstrates the capability of HCLGT-DRP to identify novel drug-cell line responses, emphasizing its potential for predicting unknown drug sensitivities.

### Limitations and future work
Despite the promising results achieved by HCLGT-DRP, several limitations persist.First, only three types of omics data are considered in our work.The potential impact of integrating additional omics profiles of cell lines or data from other modalities on performance remains uncertain.Future researches can investigate the feasibility of incorporating other omics data or modalities to evaluate the generalization capabilities of HCLGT-DRP (Y.Li et al., 2023).Second, this study utilizes only cell line-drug association to provide auxiliary information for cell line representation learning.Exploring diverse biological association information, such as drug-gene interactions (Tao et al., 2023) and target protein identification (Ha et al., 2021), as supplementary support to enhance representations of drugs and cell lines represents a promising direction for future researches.Third, the current approach for drug feature extraction solely relies on the molecular graph.Future efforts can explore combining other drug representations, such as 3D structure information of drugs (Y.Zhang et al., 2024), and consider employing molecular pre-training strategies to achieve more accurate drug representations (Zhu et al., 2021).Lastly, its biological interpretability remains limited.Future studies can focus on enhancing interpretability by incorporating biologically meaningful priors into the model architecture, such as known signaling pathways (Y.Wang et al., 2024) and gene ontologies (Gao et al., 2025).

### Conclusions
In this study, we propose a novel model named HCLGT-DRP for predicting drug response.By leveraging hypergraph structures to model high-order relationships within single-omics data of cell lines, incorporating cell line-drug association and utilizing an enhanced graph transformer, HCLGT-DRP effectively addresses the limitations of existing approaches.Extensive experiments on two publicly available datasets and external validation on in vivo dataset showcase that HCLGT-DRP outperforms ten outstanding baselines across various DRP tasks, highlighting its great potential for drug response prediction.

Fig. 1.The workflow of HCLGT-DRP for drug response prediction.

Fig. 2. Illustration of the HGA mechanism with k = 2.

Fig. 3.The network structure of a graph transformer with molecular-specific attention.

O l e are the parameters of the linear layers.The quantity of attention heads is indicated by H. D k is the dimension of the query and key vectors.The operations of batch normalization and concatenation are represented by Norm and Concat, respectively.hl+1 i and ẽl+1 ij are passed to feed forward networks that incorporate residue connections and normalization layers to learn the final output nodes representations of the (l + 1)-th layer.

Test 1: Random zeroing test.Randomly removing several known cell line-drug associations for predicting the missing drug responses.• Test 2: A new cell line or drug prediction.Blinding a row or column in the response matrix randomly to predict responses for an unseen cell line or drug.• Test 3: A single drug prediction.Randomly selecting a drug to predict responses across various cell lines.• Test 4: Ablation studies.Ablating different components of HCLGT-DRP to evaluate their performance contributions.• Test 5: Visualization analysis.Performing visualization of representations to assess the learning ability of HCLGT-DRP.• Test 6: Hyper-parameters sensitivity analysis.Investigating the impact of important hyper-parameters of HCLGT-DRP on its performance.• Test 7: External validation on in vivo data.Training our model on in vitro data and evaluating its performance on in vivo drug response data.• Test 8: Case study on unknown responses.Conducting a case study to validate the predictive capability of HCLGT-DRP for novel cell linedrug responses.

Fig. 4. Performance comparisons under different combinations of omics data types on the GDSC and CCLE datasets.

Fig. 5. Convergence analysis of HCLGT-DRP on the GDSC and CCLE datasets.

w/o HRL: removes the hypergraph representation learning for cell lines and instead employs GNN for learning on a basic graph structure of cell lines.• w/o HGA: removes the hypergraph aggregation mechanism used in hypergraph construction.• w/o HF: removes the hypergraph fusion mechanism and utilizes an averaging operation to fuse representations.• w/o ARL: removes the cell line-drug association graph representation learning in cell line feature extraction.• w/o MSA: removes the molecular-specific attention layer within the graph transformer.

denotes p-value < 0.05.

Fig. 6.T-SNE visualization of representations for four methods on the two datasets.(a) Visualization results of GDSC dataset.(b) Visualization results of CCLE dataset.

Fig. 7. T-SNE visualization of the classification space learned by HCLGT-DRP on the GDSC and CCLE datasets.(a)-(b) Visualization results of raw cell line representations and learned representations.(c)-(d) Visualization results of the distribution of cell line representations affected by the targeted drug PD-0332991.

Fig. 8. Performance comparisons under different values of lr on the GDSC and CCLE datasets.

Fig. 9. Performance comparisons under different values of K on the GDSC and CCLE datasets.Red stars indicate the optimal hyper-parameter values determined by the AUC, ACC, Precision and F1.

Fig. 10.Performance comparisons under different values of k on the GDSC and CCLE datasets.Red stars indicate the optimal hyper-parameter values determined by the AUC, ACC, Precision and F1.

Fig. 11.Performance comparisons under different values of on the GDSC and CCLE datasets.Red stars indicate the optimal hyper-parameter values according to AUC, ACC, Precision and F1.

A summary of the statistics for three datasets.

Performance of different methods under randomly zeroing cross-validation on two datasets.The best and second-best results are highlighted in bold and underlined, respectively.

Comparison of model complexity between HCLGT-DRP and RedCDR on two datasets.

Performance of different methods in predicting response for a new cell line or a new drug on two datasets.The best and second-best results are highlighted in bold and underlined, respectively.

Performance of different methods for predicting a single drug response on two datasets.The best and second-best results are highlighted in bold and underlined, respectively.

Results of ablation studies on two datasets.The best results are highlighted in bold.

Performance of different methods for predicting drug response on TCGA datasets.The best and second-best results are highlighted in bold and underlined, respectively.

Top 10 predicted sensitive cell lines for Dasatinib and GSK690693.


### Acknowledgments

We would like to thank the anonymous reviewers for their constructive comments.This work was supported in part by the National Science and Technology Major Project of China (2024ZD0523903), the National Natural Science Foundation of China ( 72342014), the Key Research and Development Program of Sichuan Province (2024YFHZ0060), and the Key Research Project of Health Information Association of Sichuan Province (2024028).

2024ZD0523903


72342014


2024YFHZ0060
Key Research Project of Health Information Association of Sichuan Province


2024028

### Data availability

Datasets used in this study are available at https://github.  com/weiba/MOFGCN.The source code of HCLGT-DRP will be released at https://github.com/wenz-uestc/HCLGT-DRPupon publication.

### Declaration of competing interest

The authors declare that they have no known competing financial interests or personal relationships that could have appeared to influence the work reported in this paper.


## References
**[1]** Deep learning for drug response prediction in cancer *D Baptista et al.* *Briefings in Bioinformatics* (1) https://doi.org/10.1093/bib/bbz171 [doi.org](https://doi.org/10.1093/bib/bbz171) [doi.org](https://doi.org/10.1093/bib/bbz171).
**[2]** CCLE:The Cancer Cell Line Encyclopedia enables predictive modelling of anticancer drug sensitivity *J Barretina et al.* *Nature* (7391) https://doi.org/10.1038/nature11003 [doi.org](https://doi.org/10.1038/nature11003) [doi.org](https://doi.org/10.1038/nature11003).
**[3]** RDKit: An open source chemical structure curation pipeline using RDKit *A Bento et al.* *Journal of Cheminformatics* (1) pp. 51 https://doi.org/10.1186/s13321-020-00456-1 [doi.org](https://doi.org/10.1186/s) [doi.org](https://doi.org/10.1186/s).
**[4]** Cancer *Cancer* [www.who.int](https://www.who.int/news-room/fact-sheets/detail/cancer) [www.who.int](https://www.who.int/news-room/fact-sheets/detail/cancer).
**[5]** GraTransDRP: Graph Transformer for Drug Response Prediction *T Chu et al.* *IEEE/ACM Transactions on Computational Biology and Bioinformatics* (2) https://doi.org/10.1109/TCBB.2022.3206888 [doi.org](https://doi.org/10.1109/TCBB.2022.3206888) [doi.org](https://doi.org/10.1109/TCBB.2022.3206888).
**[6]** Evaluating the molecule-based prediction of clinical drug responses in cancer *Z Ding et al.* *Bioinformatics* (19) https://doi.org/10.1093/bioinformatics/btw344 [doi.org](https://doi.org/10.1093/bioinformatics/btw344) [doi.org](https://doi.org/10.1093/bioinformatics/btw344).
**[7]** Anticancer drug sensitivity prediction in cell lines from baseline gene expression through recursive feature selection *Z Dong et al.* *BMC Cancer* (1) https://doi.org/10.1186/s12885-015-1492-6 [doi.org](https://doi.org/10.1186/s) [doi.org](https://doi.org/10.1186/s).
**[8]** Convolutional Networks on Graphs for Learning Molecular Fingerprints *D Duvenaud et al.* pp. 28 [proceedings.neurips.cc](https://proceedings.neurips.cc/paper_files/paper/2015/hash/f) [proceedings.neurips.cc](https://proceedings.neurips.cc/paper_files/paper/2015/hash/f).
**[9]** Interpretable Dynamic Directed Graph Convolutional Network for Multi-Relational Prediction of Missense Mutation and Drug Response *Q Gao et al.* *IEEE Journal of Biomedical and Health Informatics* (2) https://doi.org/10.1109/JBHI.2024.3483316 [doi.org](https://doi.org/10.1109/JBHI.2024.3483316) [doi.org](https://doi.org/10.1109/JBHI.2024.3483316).
**[10]** Systematic identification of genomic markers of drug sensitivity in cancer cells *M Garnett et al.* *Nature* (7391) https://doi.org/10.1038/nature11005 [doi.org](https://doi.org/10.1038/nature11005) [doi.org](https://doi.org/10.1038/nature11005).
**[11]** Recent advances in identifying protein targets in drug discovery *J Ha et al.* *Cell Chemical Biology* (3) https://doi.org/10.1016/j.chembiol.2020.12.001 [doi.org](https://doi.org/10.1016/j.chembiol.2020.12.001) [doi.org](https://doi.org/10.1016/j.chembiol.2020.12.001).
**[12]** DeepFusionCDR: Employing Multi-Omics Integration and Molecule-Specific Transformers for Enhanced Prediction of Cancer Drug Responses *X Hu et al.* *IEEE Journal of Biomedical and Health Informatics* (10) https://doi.org/10.1109/JBHI.2024.3417014 [doi.org](https://doi.org/10.1109/JBHI.2024.3417014) [doi.org](https://doi.org/10.1109/JBHI.2024.3417014).
**[13]** Dynamic Hypergraph Neural Networks *J Jiang et al.*.
**[14]** A general hypergraph learning algorithm for drug multi-task predictions in micro-tomacro biomedical networks *S Jin et al.* *PLOS Computational Biology* (11) pp. e1011597 https://doi.org/10.1371/journal.pcbi.1011597 [doi.org](https://doi.org/10.1371/journal.pcbi.1011597) [doi.org](https://doi.org/10.1371/journal.pcbi.1011597).
**[15]** HGDrug: A general hypergraph learning algorithm for drug multi-task predictions in micro-to-macro biomedical networks *S Jin et al.* *PLOS Computational Biology* (11) pp. e1011597 https://doi.org/10.1371/journal.pcbi.1011597 [doi.org](https://doi.org/10.1371/journal.pcbi.1011597) [doi.org](https://doi.org/10.1371/journal.pcbi.1011597).
**[16]** PubChem 2019 update: Improved access to chemical data *S Kim et al.* *Nucleic Acids Research* (D1) https://doi.org/10.1093/nar/gky1033 [doi.org](https://doi.org/10.1093/nar/gky1033) [doi.org](https://doi.org/10.1093/nar/gky1033).
**[17]** Dasatinib induces autophagic cell death in human ovarian cancer *X.-F Le et al.* https://doi.org/10.1002/cncr.25426.
**[18]** AKT inhibitor, GSK690693, induces growth inhibition and apoptosis in acute lymphoblastic leukemia cell lines *D Levy et al.* *Blood* (8) https://doi.org/10.1182/blood-2008-02-137737 [doi.org](https://doi.org/10.1182/blood-2008-02-137737) [doi.org](https://doi.org/10.1182/blood-2008-02-137737).
**[19]** DeepDSC: A Deep Learning Method to Predict Drug Sensitivity of Cancer Cell Lines *M Li et al.* *IEEE/ACM Transactions on Computational Biology and Bioinformatics* (2) https://doi.org/10.1109/TCBB.2019.2919581 [doi.org](https://doi.org/10.1109/TCBB.2019.2919581) [doi.org](https://doi.org/10.1109/TCBB.2019.2919581).
**[20]** MMCL-CDR: Enhancing cancer drug response prediction with multi-omics and morphology images contrastive representation learning *Y Li et al.* https://doi.org/10.1093/bioinformatics/btad734 [doi.org](https://doi.org/10.1093/bioinformatics/btad734) [doi.org](https://doi.org/10.1093/bioinformatics/btad734).
**[21]** Artificial intelligence approaches for molecular representation in drug response prediction *C.-X Lin et al.* *Current Opinion in Structural Biology* https://doi.org/10.1016/j.sbi.2023.102747 [doi.org](https://doi.org/10.1016/j.sbi.2023.102747) [doi.org](https://doi.org/10.1016/j.sbi.2023.102747).
**[22]** AMDGT: Attention aware multi-modal fusion using a dual graph transformer for drug-disease associations prediction. Knowledge-Based Systems *J Liu et al.* https://doi.org/10.1016/j.knosys.2023.111329 [doi.org](https://doi.org/10.1016/j.knosys.2023.111329) [doi.org](https://doi.org/10.1016/j.knosys.2023.111329).
**[23]** DeepCDR: A hybrid graph convolutional network for predicting cancer drug response *Q Liu et al.* *Bioinformatics* (Supplement_2) https://doi.org/10.1093/bioinformatics/btaa822.
**[24]** GraphCDR: A graph neural network method with contrastive learning for cancer drug response prediction *X Liu et al.* *Briefings in Bioinformatics* (1) pp. 457 https://doi.org/10.1093/bib/bbab457 [doi.org](https://doi.org/10.1093/bib/bbab457) [doi.org](https://doi.org/10.1093/bib/bbab457).
**[25]** HMM-GDAN: Hybrid multi-view and multi-scale graph duplex-attention networks for drug response prediction in cancer *Y Liu et al.* *Neural Networks* https://doi.org/10.1016/j.neunet.2023.08.036 [doi.org](https://doi.org/10.1016/j.neunet.2023.08.036) [doi.org](https://doi.org/10.1016/j.neunet.2023.08.036).
**[26]** Visualizing Data using t-SNE *L Van Der Maaten and G Hinton* *Journal of Machine Learning Research* (86).
**[27]** GraOmicDRP: Integrating Molecular Graph Data of Drugs and Multiple -Omic Data of Cell Lines for Drug Response Prediction *G Nguyen et al.* *IEEE/ACM Transactions on Computational Biology and Bioinformatics* (2) https://doi.org/10.1109/TCBB.2021.3096960 [doi.org](https://doi.org/10.1109/TCBB.2021.3096960) [doi.org](https://doi.org/10.1109/TCBB.2021.3096960).
**[28]** GraphDRP:Graph Convolutional Networks for Drug Response Prediction *T Nguyen et al.* *IEEE/ACM Transactions on Computational Biology and Bioinformatics* (1) https://doi.org/10.1109/TCBB.2021.3060430 [doi.org](https://doi.org/10.1109/TCBB.2021.3060430) [doi.org](https://doi.org/10.1109/TCBB.2021.3060430).
**[29]** Representation Learning with Contrastive Predictive Coding *A Van Den Oord et al.* https://doi.org/10.48550/arXiv.1807.03748 [doi.org](https://doi.org/10.48550/arXiv.1807.03748) [doi.org](https://doi.org/10.48550/arXiv.1807.03748).
**[30]** Dasatinib synergizes with both cytotoxic and signal transduction inhibitors in heterogeneous breast cancer cell lines-Lessons for design of combination targeted therapy *B Park et al.* *Cancer Letters* (1) https://doi.org/10.1016/j.canlet.2012.01.039 [doi.org](https://doi.org/10.1016/j.canlet.2012.01.039) [doi.org](https://doi.org/10.1016/j.canlet.2012.01.039).
**[31]** Deep learning methods for drug response prediction in cancer: Predominant and emerging trends *A Partin et al.* *Frontiers in Medicine* https://doi.org/10.3389/fmed.2023.1086097 [doi.org](https://doi.org/10.3389/fmed.2023.1086097) [doi.org](https://doi.org/10.3389/fmed.2023.1086097).
**[32]** MOFGCN: Predicting Drug Response Based on Multi-Omics Fusion and Graph Convolution *W Peng et al.* *IEEE Journal of Biomedical and Health Informatics* (3) https://doi.org/10.1109/JBHI.2021.3102186 [doi.org](https://doi.org/10.1109/JBHI.2021.3102186) [doi.org](https://doi.org/10.1109/JBHI.2021.3102186).
**[33]** TSGCNN :Improving drug response prediction based on two-space graph convolution *W Peng et al.* *Computers in Biology and Medicine* https://doi.org/10.1016/j.compbiomed.2023.106859 [doi.org](https://doi.org/10.1016/j.compbiomed.2023.106859) [doi.org](https://doi.org/10.1016/j.compbiomed.2023.106859).
**[34]** HRLCDR: Hypergraph Representation Learning for Cancer Drug Response Prediction *W Peng et al.* *Bioinformatics Research and Applications* https://doi.org/10.1007/978-981-97-5131-0_29.
**[35]** NIHGCN:Predicting cancer drug response using parallel heterogeneous graph convolutional networks with neighborhood interactions *W Peng et al.* *Bioinformatics* (19) https://doi.org/10.1093/bioinformatics/btac574 [doi.org](https://doi.org/10.1093/bioinformatics/btac574) [doi.org](https://doi.org/10.1093/bioinformatics/btac574).
**[36]** HyGNN: Drug-Drug Interaction Prediction via Hypergraph Neural *K Saifuddin et al.* *Network* https://doi.org/10.48550/arXiv.2206.12747 [doi.org](https://doi.org/10.48550/arXiv.2206.12747) [doi.org](https://doi.org/10.48550/arXiv.2206.12747).
**[37]** Kinase-Impaired BRAF Mutations in Lung Cancer Confer Sensitivity to Dasatinib *B Sen et al.* https://doi.org/10.1126/scitranslmed.3003513 [doi.org](https://doi.org/10.1126/scitranslmed.3003513) [doi.org](https://doi.org/10.1126/scitranslmed.3003513).
**[38]** MOLI: Multi-omics late integration with deep neural networks for drug response prediction *H Sharifi-Noghabi et al.* *Bioinformatics* (14) https://doi.org/10.1093/bioinformatics/btz318.
**[39]** Graph Transformers: A Survey *A Shehzad et al.* https://doi.org/10.48550/arXiv.2407.09777 [doi.org](https://doi.org/10.48550/arXiv.2407.09777) [doi.org](https://doi.org/10.48550/arXiv.2407.09777).
**[40]** GNNDRP: Graph Neural Network With Multi-Task Learning for Drug Response Prediction *C Song et al.* *IEEE Transactions on Computational Biology and Bioinformatics* https://doi.org/10.1109/TCBBIO.2025.3548692 [doi.org](https://doi.org/10.1109/TCBBIO.2025.3548692) [doi.org](https://doi.org/10.1109/TCBBIO.2025.3548692).
**[41]** Chemosensitivity prediction by transcriptional profiling *J Staunton et al.* *Proceedings of the National Academy of Sciences* (19) https://doi.org/10.1073/pnas.191368598 [doi.org](https://doi.org/10.1073/pnas.191368598) [doi.org](https://doi.org/10.1073/pnas.191368598).
**[42]** DeepForest: A deep forest model to predict anticancer drug response *R Su et al.* *Methods* https://doi.org/10.1016/j.ymeth.2019.02.009 [doi.org](https://doi.org/10.1016/j.ymeth) [doi.org](https://doi.org/10.1016/j.ymeth).
**[43]** Graph convolutional networks for computational drug development and discovery *M Sun et al.* *Briefings in Bioinformatics* (3) https://doi.org/10.1093/bib/bbz042 [doi.org](https://doi.org/10.1093/bib/bbz042) [doi.org](https://doi.org/10.1093/bib/bbz042).
**[44]** DGCL: Prediction of multi-relational drug-gene interaction via Dynamic hyperGraph Contrastive Learning *W Tao et al.* https://doi.org/10.1093/bib/bbad371 [doi.org](https://doi.org/10.1093/bib/bbad371) [doi.org](https://doi.org/10.1093/bib/bbad371).
**[45]** Graph Attention Networks *P Veličković et al.* https://doi.org/10.48550/arXiv.1710.10903.
**[46]** HyperTMO: A trusted multi-omics integration framework based on hypergraph convolutional network for patient classification *H Wang et al.* *Bioinformatics* (4) pp. 159 https://doi.org/10.1093/bioinformatics/btae159 [doi.org](https://doi.org/10.1093/bioinformatics/btae159) [doi.org](https://doi.org/10.1093/bioinformatics/btae159).
**[47]** SRMF: Improved anticancer drug response prediction in cell lines using matrix factorization with similarity regularization *L Wang et al.* *BMC Cancer* (1) pp. 513 https://doi.org/10.1186/s12885-017-3500-5 [doi.org](https://doi.org/10.1186/s12885-017-3500-5) [doi.org](https://doi.org/10.1186/s12885-017-3500-5).
**[48]** XGraphCDS: An explainable deep learning model for predicting drug sensitivity from gene pathways and chemical structures *Y Wang et al.* *Computers in Biology and Medicine* https://doi.org/10.1016/j.compbiomed.2023.107746 [doi.org](https://doi.org/10.1016/j.compbiomed.2023.107746) [doi.org](https://doi.org/10.1016/j.compbiomed.2023.107746).
**[49]** SHGAE: Prediction of miRNA-disease associations based on strengthened hypergraph convolutional autoencoder *G.-B Xie et al.* *Computational Biology and Chemistry* https://doi.org/10.1016/j.compbiolchem.2023.107992 [doi.org](https://doi.org/10.1016/j.compbiolchem.2023.107992) [doi.org](https://doi.org/10.1016/j.compbiolchem.2023.107992).
**[50]** RedCDR: Dual Relation Distillation for Cancer Drug Response Prediction *M Xu et al.* *IEEE/ACM Transactions on Computational Biology and Bioinformatics* (5) https://doi.org/10.1109/TCBB.2024.3404262 [doi.org](https://doi.org/10.1109/TCBB.2024.3404262) [doi.org](https://doi.org/10.1109/TCBB.2024.3404262).
**[51]** GDSC: a resource for therapeutic biomarker discovery in cancer cells *W Yang et al.* *Nucleic Acids Research* (D1) https://doi.org/10.1093/nar/gks1111.
**[52]** Predicting Anticancer Drug Responses Using a Dual-Layer Integrated Cell Line-Drug Network Model *N Zhang et al.* *PLOS Computational Biology* (9) pp. 1004498 https://doi.org/10.1371/journal.pcbi.1004498 [doi.org](https://doi.org/10.1371/journal.pcbi.1004498) [doi.org](https://doi.org/10.1371/journal.pcbi.1004498).
**[53]** EquiPocket: An E(3)-Equivariant Geometric Graph Neural Network for Ligand Binding Site Prediction. Forty-first International Conference on Machine Learning *Y Zhang et al.*.
**[54]** Totally Dynamic Hypergraph *P Zhou et al.* https://doi.org/10.24963/ijcai.2023/275 [doi.org](https://doi.org/10.24963/ijcai.2023/275) [doi.org](https://doi.org/10.24963/ijcai.2023/275).
**[55]** Dual-view Molecule Pretraining *J Zhu et al.* https://doi.org/10.48550/arXiv.2106.10234.
