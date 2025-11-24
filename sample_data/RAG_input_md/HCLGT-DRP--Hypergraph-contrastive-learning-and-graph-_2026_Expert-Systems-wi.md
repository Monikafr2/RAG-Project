**==> picture [61 x 67] intentionally omitted <==**

Contents lists available at ScienceDirect Expert Systems With Applications journal homepage: www.elsevier.com/locate/eswa 

**==> picture [57 x 72] intentionally omitted <==**

## HCLGT-DRP: Hypergraph contrastive learning and graph transformer for drug response prediction 

## Wen Zhang[a] , Hang Qiu[a][,][b][,][*] 

**==> picture [9 x 9] intentionally omitted <==**

a _School of Computer Science and Engineering, University of Electronic Science and Technology of China, Chengdu 611731, China_ 

b _Big Data Research Center, University of Electronic Science and Technology of China, Chengdu 611731, China_ 

|A R T I C L E  I N F O<br>_Keywords:_<br>Drug response prediction<br>Hypergraph learning<br>Graph transformer<br>Multi-omics<br>Contrastive learning|A B S T R A C T|
|---|---|
||Accurate drug response prediction (DRP) is crucial for personalized therapy. Recently, graph representation<br>learning has demonstrated promising potential in DRP due to its robust expressive capability. However, existing<br>graph-based methods still face three major issues: 1) failing to capture the high-order complex relations among<br>cell lines, 2) not fully utilizing drug structure information, and 3) insuffciently leveraging cell line-drug asso­<br>ciation. To address these issues, a novel computational framework, termed HCLGT-DRP, is proposed based on<br>hypergraph contrastive learning and graph transformer for predicting drug response. Specifcally, we construct a<br>hypergraph for each type of omics and introduce a hypergraph aggregation mechanism to optimize the hyper­<br>graph structure, enabling the capture of high-order relations within omics-specifc hypergraphs. To explore in­<br>teractions across multiple omics data, a hypergraph fusion approach based on a graph-level attention mechanism<br>is proposed to integrate omics-specifc hypergraphs into a unifed one, enhancing the representation of complex<br>multi-relational data. Moreover, a contrastive learning approach is employed to enhance the ability of repre­<br>sentation learning across hypergraphs for multi-omics and heterogeneous graphs for cell line-drug association,<br>obtaining the effective representations of cell lines. Furthermore, a graph transformer with molecular-specifc<br>attention is designed to learn drug representations, using the structural information within drug molecules.<br>Extensive experiments conducted on two publicly available datasets show that HCLGT-DRP surpasses state-of-<br>the-art methods across various DRP tasks. External validation on_in vivo_dataset further confrms its effective­<br>ness. This study reveals the value of hypergraph structures in capturing high-order relations among cell lines<br>while emphasizing the potential of suffciently utilizing drug structure information and cell line-drug association<br>to enhance the predictive performance.|



## **1. Introduction** 

Cancer persists as a foremost contributor of death worldwide (Cancer, n.d.) representing a serious threat to human health. Due to differences in genome profiles among cancer patients, individuals with the same type of cancer often exhibit varied responses to identical drug treatments (Garnett et al., 2012), presenting significant challenges for therapy. Therefore, accurately predicting individual patient response to specific drug is essential for achieving personalized medicine, poten­ tially improving therapeutic outcomes and reducing expenses (Baptista 

et al., 2021). 

Breakthroughs in high-throughput sequencing technologies, coupled with the establishment of preclinical anti-cancer drug datasets, such as 

the Genomics of Drug Sensitivity in Cancer (GDSC) (Yang et al., 2012) and the Cancer Cell Line Encyclopedia (CCLE) (Barretina et al., 2012), have generated drug response data and comprehensive multi-omics profiles for cell lines, such as genomic, transcriptomic, epigenetic. The large public repository, PubChem(Kim et al., 2019), provides various chemical and structure information of drug molecules, such as molec­ ular graphs, SMILES strings, and fingerprints. These data have sub­ stantially facilitated the adoption of deep learning (DL) methods in DRP (Lin et al., 2024). For example, Hossein et al. (Sharifi-Noghabi et al., 2019) introduced a deep neural network approach termed MOLI, which employs distinct encoding sub-networks for single-omics data and le­ verages a classification sub-network to predict drug response. Min et al. (M. Li et al., 2021) integrated genomic features of cancer cell lines using 

* Corresponding author at: School of Computer Science and Engineering, University of Electronic Science and Technology of China, No. 2006, Xiyuan Ave, West HiTech Zone, Chengdu, Sichuan 611731, China. _E-mail addresses:_ wenz@std.uestc.edu.cn (W. Zhang), qiuhang@uestc.edu.cn (H. Qiu). 

https://doi.org/10.1016/j.eswa.2025.129320 Received 21 January 2025; Received in revised form 3 July 2025; Accepted 8 August 2025 Available online 9 August 2025 

0957-4174/© 2025 Elsevier Ltd. All rights are reserved, including those for text and data mining, AI training, and similar technologies. 

> _W. Zhang and H. Qiu                                                                                                                                                                                                                          Expert Systems With Applications_ 

a stacked deep autoencoder and combined them with chemical infor­ mation of compounds to model drug sensitivity. However, traditional DL methods rely on handcrafted features or predefined descriptors, making them poorly suited for structured data, such as molecular data(Sun et al., 2020). 

- • Extensive experiments on two public datasets show that HCLGT-DRP outperforms ten representative baselines across various DRP tasks. 

## **2. Related work** 

Over recent years, graph-based DL has garnered considerable attention in computational drug development owing to its robust capability to capture complex and interrelated relationships between various biological entities in a structured format (Partin et al., 2023). An increasing number of studies have adopted graph-based methods for DRP. For instance, Nguyen et al. (G. T. T. Nguyen et al., 2022) extracted drug features from their graph representation using graph convolutional networks (GCN) and incorporated multi-omics data with convolutional neural networks (CNN) for predicting response values. Peng et al. (Peng, Chen, et al., 2022) designed a heterogeneous network that integrates cell line-drug similarities and associations, performed graph convolution to learn latent embeddings. Liu et al. (X. Liu et al., 2022) predicted cancer drug response by constructing a graph neural network (GNN) using multi-omics data, drug chemical structures and known responses while incorporating contrastive learning for enhancing generalization. 

## _2.1. Graph-based drug response prediction_ 

Existing graph-based methods for DRP are broadly divided into two primary categories based on differing graph construction strategies. The first category involves abstracting cell lines or drugs into graph representations (G. T. T. Nguyen et al., 2022; Xu et al., 2024). Nguyen et al. (T. Nguyen et al., 2022) represented drugs as molecular graphs, where atoms are treated as nodes and chemical bonds as edges, with their features representing the physicochemical properties of the atoms and the molecular structure. Additionally, cell lines were encoded as binary vectors representing genomic aberrations, learning their repre­ sentations through convolutional layers and combining them for DRP. Liu et al. (Q. Liu et al., 2020) proposed a hybrid GCN that combines a uniform GCN with multiple subnetworks to automatically learn the latent representation of drug structures and assess their responses. However, these methods primarily focus on the representations of in­ dividual drugs or cell lines while neglecting their crucial interactions. 

Despite the significant progress made by graph-based approaches in DRP, there are still three major issues that need to be addressed. (1) Existing graph-based methods primarily focus on pairwise correlations among nodes, leading to the aggregation of information only from neighboring nodes, while failing to capture high-order relations that necessitate considering intricate interactions among cell lines (Jin et al., 2023b). (2) Most current approaches for extracting drug features involve converting drugs’ SMILES strings into graph structures and simply uti­ lizing GNN to learn drug representation. However, the structure of a drug molecule contains diverse types of structural information, such as functional groups and chemical bonds. The significance and interactions of these different types of information have not been sufficiently considered during the modeling process (Chu et al., 2023; Hu et al., 2024). (3) Previous research has not fully utilized cell line-drug asso­ ciation, which can potentially provide valuable auxiliary support for DRP. Although several recent studies have attempted to address this limitation, they typically focus on modeling the interrelations between drugs and cell lines based on sensitive or resistant responses, neglecting the complementary information offered by both types of responses (X. Liu et al., 2022; Xu et al., 2024). 

The second category concentrates on modeling the interactions be­ tween cell lines and drugs, with nodes representing drugs and cell lines, and edges denoting known responses (Peng, Chen, et al., 2022; Tao et al., 2023). Peng et al. (Peng, Liu, et al., 2022) used two GCNs to simultaneously learn features of cell lines and drugs, incorporating in­ teractions between nodes and their neighbors to enhance feature learning and improve DRP. A recently proposed model, named TSGCNN (Peng et al., 2023), introduced drug and cell line similarities in homo­ geneous nodes and employed a dual-space GCN to learn features from both homogeneous and heterogeneous neighbors, eventually predicting drug responses through the reconstruction of drug-cell line association. Graph transformer provides a novel neural network for graphstructured data (Shehzad et al., 2024). Unlike GCNs and graph atten­ tion networks (GAT) (Veliˇckovi´c et al., 2018), which employ fixed convolution and attention heads, graph transformer adapts attention to prioritize relevant node connections (J. Liu et al., 2024), and has increasingly been applied in the biomedical field. Chu et al. (Chu et al., 2023) combined graph transformer and GAT-GCN to enhance drug representation, integrated multi-omics data using CNN, and reduced noise in transcriptomics data with KernelPCA before predicting IC50 values. Despite these advancements, existing graph-based models face challenges in entirely using the structural information of drug data and adequately addressing higher-order relationships between drugs and cell lines. 

To tackle the above issues, we propose HCLGT-DRP, a novel computational framework based on hypergraph contrastive learning and graph transformer for DRP. Specifically, we first construct a hypergraph for each type of omics data and introduce a hypergraph aggregation mechanism to optimize structural information. To integrate multi-omics data, a hypergraph fusion method is proposed for capturing high-order relations across multiple omics. Then, we incorporate a cell line-drug association graph to provide supplementary information, while applying contrastive learning to obtain representations of cell lines. In addition, a graph transformer with molecular-specific attention is designed, which simultaneously considers both drug structure and feature information to learn drugs representations. Lastly, the cell linedrug response matrix is reconstructed by integrating cell lines and drugs representations using the linear correlation coefficient. 

## _2.2. Hypergraph learning_ 

Hypergraphs facilitate modeling relationships encompassing more than two entities simultaneously, unlike traditional graph structures that primarily focus on pairwise relations (Jiang et al., 2019). In a hypergraph, an edge (a hyperedge) can connect multiple nodes, making it an ideal framework for representing multi-way interactions (Zhou et al., 2023). Hypergraph learning has demonstrated tremendous po­ tential across various biomedical applications (Saifuddin et al., 2023; Xie et al., 2024). For instance, Wang et al. (H. Wang et al., 2024) introduced HyperTMO, a multi-omics integration approach using hypergraph convolutional networks (HGCN), which employs hyper­ graph structures and evidence theory for patient classification. Peng et al. (Peng et al., 2024) proposed HRLCDR, a computational method leveraging hypergraph representation learning to predict cancer drug response, which captures higher-order interactions through heteroge­ neous graph convolutions and hypergraph convolutions. However, the application of hypergraphs in DRP remains limited and their potential has yet to be fully explored and validated. 

The main contributions can be summarized as follows: 

- • We introduce a hypergraph aggregation mechanism to more accu­ rately represent the high-order relations within the hypergraph structure of various types of omics data. 

- • We propose a hypergraph fusion method to integrate omics-specific hypergraphs into a unified one, enhancing the representation of complex multi-relational data across multiple omics. 

- • We design a graph transformer with molecular-specific attention to facilitate the extraction of more effective drug representations, improving graph representation learning ability. 

> _W. Zhang and H. Qiu                                                                                                                                                                                                                          Expert Systems With Applications_ 

**==> picture [511 x 318] intentionally omitted <==**

**Fig. 1.** The workflow of HCLGT-DRP for drug response prediction. 

## **3. Methodology** 

## _3.3. Cell line representation learning_ 

## _3.1. Problem definition_ 

## _3.3.1. Hypergraph construction for omics data_ 

Based on the idea that similar cell lines tend to exhibit similar drug sensitivity (N. Zhang et al., 2015), we construct a hypergraph for singleomics data by utilizing cell line similarity and known drug response to explore high-order relationships of cell lines. The following formula calculates the single-omics similarity firstly: 

In this study, drug response prediction is formulated as a supervised classification task. Given _m_ cell lines and _n_ drugs, the prediction task is to forecast the binary drug response outcome _R_ ∈{0 _,_ 1} _[m]_[×] _[n]_ . Cell lines are characterized by multi-omics profiles, including gene expression (gne), somatic mutation (mu), and copy number variation (cnv). Drugs are represented as canonical SMILES format. In the 2D response matrix _R_ ∈{0 _,_ 1} _[m]_[×] _[n]_ , every entry _rij_ ∈ _R[m]_[×] _[n ]_ represents the response of the _i-th_ cell line to the _j-th_ drug, where _rij_ = 1 denotes the _i-th_ cell line is sensitive to the _j-th_ drug and _rij_ = 0 denotes the _i-th_ cell line is resistant or un­ known to the _j-th_ drug. 

**==> picture [255 x 40] intentionally omitted <==**

where _Xi_ is the Gaussian-regularized omics expression values of _i_ -th cell line. _Ti_ is the set of top _T_ cell lines that are most similar to _i_ -th cell line, with _T ε_ fixed at 10 determined through grid search. The scale parameter is set to 3 followed by (Peng, Chen, et al., 2022; Peng et al., 2024). Inspired by (Jin et al., 2023a), we obtain high-order similarity matrix _A_ within single omics: 

## _3.2. Overview of HCLGT-DRP_ 

The overall framework of HCLGT-DRP is depicted in Fig. 1, addressing DRP in three steps. 

**==> picture [255 x 14] intentionally omitted <==**

**(1) Cell line representation learning** incorporates hypergraph representation learning for multi-omics profiles of cell lines along with graph representation learning for cell line-drug association to capture high-order relationships among various omics data, obtaining highquality representations of cell lines. 

**==> picture [58 x 17] intentionally omitted <==**

**==> picture [14 x 14] intentionally omitted <==**

**==> picture [71 x 17] intentionally omitted <==**

**==> picture [14 x 14] intentionally omitted <==**

**(2) Drug representation learning** employs a graph transformer with molecular-specific attention that explores both the drug molecular graph structures and atomic distances to learn more effective drug representations. 

**==> picture [255 x 14] intentionally omitted <==**

where _R_ is the drug response matrix. ⊙ is the element-wise product. _A1_ captures the similarity between cell lines, _A2_ reflects the similarity in drug responses among similar cell lines, and _A3_ represents an indirect correlation of similar cell lines. Thus, _A_ captures the higher-order sim­ ilarities between cell lines. Then, we construct a _k-uniform_ hypergraph 

**(3) Drug response prediction** calculates the linear correlation co­ efficients between the ultimate representations of cell lines and drugs to reconstruct the cell line-drug response matrix, predicting whether cell lines exhibit sensitivity or resistance to drugs. 

> _W. Zhang and H. Qiu                                                                                                                                                                                                                          Expert Systems With Applications_ 

_Expert Systems With Applications 297 (2026) 129320_ 

**==> picture [457 x 180] intentionally omitted <==**

**Fig. 2.** Illustration of the HGA mechanism with _k_ = _2_ . 

using the K-Nearest Neighbors (KNN) algorithm. Specifically, each cell line is represented as a vertex. For each vertex, its top- _K_ nearest neighbors are grouped into a hyperedge based on high-order similarity. _K_ is set to 10. The structure of a hypergraph can be defined by its inci­ dence matrix _H_ , which can be denoted as follows: 

where _Concat_ [ _vi, ej_ ] is the concatenation of the representation vector of _vi_ and its associated hyperedges _ej_ . _N_ ( _vi_ ) is the neighboring hyperedges connected to _vi_ . _MLP(_ ⋅ _)_ refers to the multi-layer perceptron. _LeakyReLU (_ ⋅ _)_ is the activation function. _H_[ʹ] _ij_[denotes the attention weight between ] node _vi_ and hyperedge _ej_ . Leveraging the normalized Laplacian operator, we apply hypergraph convolution operation as follows: 

**==> picture [255 x 26] intentionally omitted <==**

**==> picture [255 x 17] intentionally omitted <==**

The vertex degree matrix _Dv_ is a diagonal matrix, which defined as follows: 

where _X_[(] _[k]_[)] is the updated node representations at the _k_ -th layer and _X_[(][0][)] = _X_ . _k_ controls propagation steps. _De_ and _Dv_ are diagonal matrices representing the degrees of hyperedges and nodes, respectively. _H_[ʹ ] is the weighted incidence matrix and _θ_ is the learnable weight matrix. 

**==> picture [255 x 25] intentionally omitted <==**

Similarly, the hyperedge degree matrix _De_ is defined as follow: 

_3.3.2. Multi-omics hypergraph fusion_ 

**==> picture [255 x 24] intentionally omitted <==**

To explore the relationships across different omics data, we fuse multiple omics-specific hypergraphs into a unified one. Inspired by multi-view learning (Y. Liu et al., 2023), we recognize that the quality of cell line representations varies across omics. A graph-level attention mechanism is introduced to integrate the significance of single-omics hypergraphs. 

The raw omics data is processed through 1D convolution to serve as the initial node features _X_ . 

As the contribution of different nodes and hyperedges to the final representations varies, we introduce the Hypergraph Aggregation (HGA) mechanism to optimize the hypergraph structure within each omics. As shown in Fig. 2, given _H_ = ( _E_ = { _e_ 1 _,e_ 2 _,..._ } _,_ **V** = { _v_ 1 _,v_ 2 _,..._ }), the representation of the hyperedge _ei_ can be formulated as follows: 

Our method incorporates three omics types: gene expressions, so­ matic mutations and copy number variations. First, let _X_[ʹ] = _Concat_ [ _H_[ʹ] _gne[,] H_[ʹ] _mu[,][ H]_[ʹ] _cnv_ ] be the concatenation of nodes’ representations after applying the HGA within three omics. Then, we use a set of parameter vectors _z_ = { _z_ gne _, zmu, zcnv_ } to generate the omics weights. 

**==> picture [255 x 34] intentionally omitted <==**

**==> picture [255 x 15] intentionally omitted <==**

where _avg_ is the averaging operator _avg_ ( _x_ ) = _M_ 1 ∑ _Mi_ =1 _[x][i ]_[and ] _[M ]_[refers to ] the number of neighboring hyperedges of node _vi_ . _N_ ( _ei_ ) is the neigh­ boring nodes connected by _ei_ . We employ a hyperedge attention for hyperedge representations _E_ = { _e_ 1 _, e_ 2 _, e_ 3 _, ...._ }. Three separate linear projections are performed to the hyperedge representations to get queries( _Q_ ), key( _K_ ), Value( _V_ ) by the hyperedge representations: 

where _i_ ∈{ _gne, mu, cnv_ } and _b_ is the bias. The graph-level attention co­ efficient is normalized as follows: 

**==> picture [255 x 32] intentionally omitted <==**

**==> picture [255 x 27] intentionally omitted <==**

The graph-level attention weight can be denoted as _α_ = [ _αgne, αmu,αcnv_ ]. Hence, the fused node representation across three omics is calculated through a weighted combination as follows: 

where _Dk_ is the dimension of _Q_ and _K_ vectors. _Y_ is the updated hyper­ edge representations. 

**==> picture [255 x 21] intentionally omitted <==**

The interaction between each node _vi_ ∈ **V** and the relevant hyper­ edges is captured, which can be expressed as follows: 

where READOUT is specified as concatenation by row vectors. 

**==> picture [255 x 30] intentionally omitted <==**

During the hyperedges fusion, we focus on the potential similarities between hyperedges from different omics. Specifically, some sub- 

> _W. Zhang and H. Qiu                                                                                                                                                                                                                          Expert Systems With Applications_ 

**==> picture [481 x 187] intentionally omitted <==**

**Fig. 3.** The network structure of a graph transformer with molecular-specific attention. 

relations can appear in multiple omics and result in the same hyperedge connections, referring to shared hyperedges. 

association is represented as a heterogeneous graph, where nodes represent drugs and cell lines, and edges indicate known associations. _X[C]_ The node representations, symbolized as _X_ = , are trainable vec­ [ _X[D]_ ] 

**==> picture [255 x 14] intentionally omitted <==**

tors initialized randomly, where _X[c ]_ corresponds to the representations of cell lines and _X[D ]_ represents the representations of drugs. We integrate both sensitive and resistant response information to a graph structure, adjusting edge weights to consider both types of responses. Sensitive edges connect drugs and cell lines with high sensitivity, having a higher initial weight, while resistant edges have a lower initial weight. The weight matrix _A_ can be described as follows: 

where _Eshared_ denotes the set of hyperedges that are commonly shared across the three single-omics hypergraphs. We apply the graph-level attention mechanism for these shared hyperedges to fuse cross-omics hyperedges representations. 

**==> picture [255 x 21] intentionally omitted <==**

**==> picture [255 x 37] intentionally omitted <==**

where READOUT is specified as concatenation by row vectors. 

Beyond the shared hyperedges, non-shared hyperedges represent unique connection patterns specific to individual hypergraphs. These unique hyperedges can reveal distinct interactions within particular omics. 

> where _α_ and _β_ are the weight for sensitive and resistant edges, respec­ 

> tively, and satisfy _α > β_ . The representation of each cell line node is updated iteratively through graph convolution layers. The _(l_ + _1)_ -th layer output of the association graph can be represented as follows: 

**==> picture [255 x 16] intentionally omitted <==**

where _Eunique_ denotes the set of hyperedges that are exclusive to a single omics-specific hypergraph and are not shared across the three omics. The representations of the unique hyperedges _Yunique_[*][are preserved as ] computed in their respective original omics-specific hypergraphs. Thereby, we obtain all hyperedges _Efused_ = _Eshared_ ∪ _Eunique_ and their representations _Yfused_ = _Concat_ [ _Yshared_[*] _[,][ Y] unique_[*] ] in the fused hypergraph. The fused hypergraph is first processed through HGA to obtain the final hypergraph weighted incidence matrix _H*_ . Then a hypergraph con­ volutional layer is employed to learn the final representations of cell lines as follows: 

**==> picture [143 x 17] intentionally omitted <==**

**==> picture [19 x 14] intentionally omitted <==**

where _D_ is a diagonal degree matrix of the graph, and _H_[(][0][)] = _X_ . The representations of all cell line learned from the association graph can be defined as _H_ = _Concat_ [ _h_ 0 _,..., hm_ ], where _hi_ = _Concat_ [ _h_[(] _i_[0][)] _, h_[(] _i_[1][)] _,_ ⋯ _, h_[(] _i[L]_[)] ] is the concatenation of the outputs from all layers, and _L_ is the number of layers of GCN. 

## _3.3.4. Contrastive learning_ 

To preserve both the cell line features derived from hypergraph learning and association graph learning, we adopt a hypergraph contrastive learning approach. It effectively integrates intrinsic cellspecific feature with extrinsic drug response behavior. This method is designed to capture intra-node consistency as well as inter-node dis­ similarities across the different learning frameworks. Specifically, for the _i-th_ cell line, two representations are generated: one from hyper­ graph learning process denoted as _ui_ and another from association graph learning process denoted as _vi_ . These two representations form a positive pair and representations corresponding to different cell lines are treated as negative pairs. Negative samples are constructed in two ways: (i) intra-negative pairs ( _uk_ with _k_ ∕= _i_ ) are formed when the representation of other nodes learned by the same learning process as the anchor _ui_ and (ii) inter-negative pairs ( _vk_ with _k_ ∕= _i_ ) are formed when inter-negative pairs is not learned by the same learning process as the anchor _ui._ We 

**==> picture [255 x 18] intentionally omitted <==**

where Θ[* ] is the parameter matrix. _Xfinal_ represents the final cell lines representations through hypergraph learning. 

## _3.3.3. Cell line-drug association graph learning_ 

Previous studies have overlooked the valuable information embedded in known drug responses, which can be utilized to construct a response matrix based on their sensitivity and resistance as follows: 

**==> picture [255 x 26] intentionally omitted <==**

where _Rij_ ∈ _R[m]_[×] _[n]_ , with _m_ denoting the number of cell lines and _n_ denoting the number of drugs. Specifically, the known cell line-drug 

> _W. Zhang and H. Qiu                                                                                                                                                                                                                          Expert Systems With Applications_ 

apply InfoNCE (Oord et al., 2019) to enhance positive pair similarities while suppressing negative pair similarities. For _m_ cell lines, the contrastive loss of the hypergraph learning is expressed as follows: 

**Table 1** 

A summary of the statistics for three datasets. 

||Dataset|Drug|Cell|Line|Sensitive|Sample|Resistant|Sample|
|---|---|---|---|---|---|---|---|---|
||GDSC<br>CCLE|228<br>24|962<br>436||20,851<br>1,696||156,512<br>8,768||
||TCGA|22|403||201||229||



**==> picture [254 x 62] intentionally omitted <==**

representations of the ( _l_ + 1)-th layer. 

where _sim_ (⋅) is the similarity function, with cosine similarity used in this study. _τ_ is temperature parameter, and it is set to 0.5. 

## _3.5. Drug response prediction_ 

Since the two views learned by hypergraph learning and association graph learning for _m_ cell lines are symmetric, the loss of the association graph learning can be defined as follows: 

The linear correlation coefficient is utilized as a decoder to recon­ struct the drug response matrix after obtaining the representations of cell lines and drugs. 

**==> picture [254 x 63] intentionally omitted <==**

**==> picture [255 x 42] intentionally omitted <==**

where _h[c] i_[and ] _[h][d] j_[are the final representations of the ] _[i]_[-th cell line and the ] _[j]_[- ] th drug _,_ respectively. _μ[c] i_[is the means of ] _[h][c] i_[and ] _[μ][d] j_[is the means of ] _[h][d] j_[. The ] − correlation coefficient ranges from [ 1,1]. Then, the following function is employed to activate the output: 

**==> picture [255 x 60] intentionally omitted <==**

**==> picture [255 x 25] intentionally omitted <==**

**==> picture [255 x 35] intentionally omitted <==**

## _3.4. Drug molecular representation learning_ 

The original drug SMILES string is converted into a molecular graph. Rather than employing a transformer to represent chemical molecules as sentences, an enhanced graph transformer is proposed, which in­ corporates the structural information of the molecules. This approach eliminates the requirement for linear representations of molecules as inputs. The self-attention mechanism is improved by integrating the molecular graph structure and atomic distance, as depicted in Fig. 3. 

**==> picture [243 x 14] intentionally omitted <==**

**==> picture [255 x 27] intentionally omitted <==**

where _R_ and _R_[* ] are the response matrix before and after reconstruction, respectively. _M_ is a binary indicator matrix, where _Mij_ = 1 if the response between the _i-_ th cell line and the _j_ -th drug exists, otherwise _Mij_ = 0. 

Let _A_ denote the adjacency matrix of the drug molecular graph, where _Aij_ indicates the presence or absence of an edge (bond) between nodes _i_ and _j_ . Let _Dist_ represent the inter-atomic distance matrix, where _Distij_ is the relative distance between atoms _i_ and _i_ , and _Dist_ is obtained using the RDKit package (Bento et al., 2020). The detailed process for updating representations in the _l-th_ layer is as follows: 

## **4. Experimental settings** 

## _4.1. Datasets_ 

**==> picture [255 x 21] intentionally omitted <==**

To assess the performance of HCLGT-DRP, comprehensive experi­ ments are conducted on two public datasets, namely GDSC and CCLE. We use the preprocessed data provided by MOFGCN(Peng, Chen, et al., 2022), which follows the preprocessing strategy described in MOLI (Sharifi-Noghabi et al., 2019). The cell line-drug response matrix is converted into a binary matrix using the thresholds provided by the GDSC dataset. For the CCLE dataset, responses are classified based on activity area values, with sensitivity for Z-score normalized values above 0.8, and resistance otherwise (Dong et al., 2015). To further assess the model’s ability to generalize from _in vitro_ to _in vivo_ data, an additional external validation is conducted using the Cancer Genome Atlas (TCGA) dataset. As in previous studies (Ding et al., 2016), clinical annotations of patient drug treatments were obtained. Annotations with “Complete Response” and “Partial Response” are categorized as sensitive samples (Peng, Liu, et al., 2022). Omics data were processed as (Sharifi-Noghabi et al., 2019). Table 1 summarizes the statistical information for these datasets. 

**==> picture [255 x 57] intentionally omitted <==**

**==> picture [255 x 56] intentionally omitted <==**

where _Q[k][,][l] , K[k][,][l] , V[k][,][l] , E[k][,][l] , O[l] h[,][ O] e[l]_[are the parameters of the linear layers. ] The quantity of attention heads is indicated by _H_ . _Dk_ is the dimension of the query and key vectors. The operations of batch normalization and _l_ +1 concatenation are represented by _Norm_ and _Concat_ , respectively _._[̃] _hi_ and ̃ _e[l] ij_[+][1] are passed to feed forward networks that incorporate residue connections and normalization layers to learn the final output nodes 

In addition, we download SMILES strings for drugs from the Pub­ Chem (Kim et al., 2019). Using the complexation methods in the DeepChem library (Duvenaud et al., 2015), each SMILES string is 

> _W. Zhang and H. Qiu                                                                                                                                                                                                                          Expert Systems With Applications_ 

converted into a molecular graph. The attributes of each atomic node are encoded as a 75-dimensional vector. 

**Table 2** 

Performance of different methods under randomly zeroing cross-validation on two datasets. The best and second-best results are highlighted in bold and underlined, respectively. 

## _4.2. Baseline methods_ 

|<br>underlined, respectively.|||||
|---|---|---|---|---|
|Dataset<br>Model|AUC|ACC|Precision|F1 Score|
|GDSC<br>SRMF<br>MOLI<br>DeepForest<br>DeepCDR<br>GraOmicDRP<br>MOFGCN<br>GraphDRP<br>GraphCDR<br>DGCL<br>RedCDR<br>HCLGT-DRP<br>CCLE<br>SRMF<br>MOLI<br>DeepForest<br>DeepCDR<br>GraOmicDRP<br>MOFGCN<br>GraphDRP<br>GraphCDR<br>DGCL<br>RedCDR<br>HCLGT-DRP|0.6572±<br>4 × 10−4<br>0.7244±<br>1 × 10−4<br>0.7292±<br>3 × 10−4<br>0.7649±<br>4 × 10−5<br>0.7531±<br>1 × 10−5<br>0.8665±<br>3 × 10−6<br>0.7764±<br>2 × 10−5<br>0.8143±<br>6 × 10−4<br>0.7935±<br>3 × 10−6<br>0.8692±<br>1 × 10−5<br>**0.8796± **<br>**4 £ 10**−**5**<br>0.7661±<br>5 × 10−5<br>0.7863±<br>1 × 10−4<br>0.7106±<br>2 × 10−4<br>0.8029±<br>2 × 10−4<br>0.7280±<br>5 × 10−5<br>0.8603±<br>2 × 10−4<br>0.7821±<br>6 × 10−4<br>0.8442±<br>3 × 10−5<br>0.7897±<br>2 × 10−6<br>0.8453±<br>2 × 10−5<br>**0.8703± **<br>**1 £ 10**−**5**|0.5691±<br>2 × 10−4<br>0.6547±<br>4 × 10−4<br>0.6503±<br>1 × 10−4<br>0.7061±<br>5 × 10−4<br>0.6609±<br>2 × 10−5<br>0.7768±<br>1 × 10−5<br>0.6829±<br>4 × 10−5<br>0.7088±<br>2 × 10−3<br>0.7413±<br>4 × 10−6<br>0.7804±<br>6 × 10−5<br>**0.8034± **<br>**2 £ 10**−**5**<br>0.6797±<br>3 × 10−5<br>0.7059±<br>5 × 10−4<br>0.6581±<br>3 × 10−4<br>0.7667±<br>1 × 10−4<br>0.6741±<br>5 × 10−5<br>0.7614±<br>2 × 10−4<br>0.7048±<br>1 × 10−5<br>0.7762±<br>2 × 10−5<br>0.7517±<br>4 × 10−6<br>0.7761±<br>4 × 10−5<br>**0.8046± **<br>**3 £ 10**−**5**|0.5309± 4<br>× 10−4<br>0.6219± 3<br>× 10−4<br>0.6217± 2<br>× 10−4<br>0.6896± 6<br>× 10−4<br>0.6394± 4<br>× 10−5<br>0.7473± 4<br>× 10−5<br>0.6513± 2<br>× 10−5<br>0.6813± 1<br>× 10−3<br>0.7393± 1<br>× 10−5<br>0.7660± 4<br>× 10−5<br>**0.7961± **<br>**3 £ 10**−**5**<br>0.6213± 5<br>× 10−5<br>0.6953± 3<br>× 10−4<br>0.6414± 1<br>× 10−4<br>0.7590± 3<br>× 10−4<br>0.6248± 4<br>× 10−5<br>0.7695± 5<br>× 10−4<br>0.6817± 2<br>× 10−5<br>0.7705± 2<br>× 10−5<br>0.7501± 5<br>× 10−5<br>0.7747± 3<br>× 10−5<br>**0.7854± **<br>**3 £ 10**−**5**|0.6718±<br>2 × 10−4<br>0.6981±<br>7 × 10−5<br>0.6894±<br>4 × 10−5<br>0.7307±<br>2 × 10−5<br>0.7104±<br>4 × 10−5<br>0.7902±<br>2 × 10−5<br>0.7609±<br>3 × 10−5<br>0.7686±<br>5 × 10−3<br>0.7716±<br>3 × 10−6<br>0.7994±<br>6 × 10−5<br>**0.8317± **<br>**4 £ 10**−**5**<br>0.7432±<br>1 × 10−5<br>0.7459±<br>3 × 10−4<br>0.6900±<br>2 × 10−4<br>0.7712±<br>3 × 10−4<br>0.6740±<br>3 × 10−5<br>0.7936±<br>1 × 10−4<br>0.7506±<br>2 × 10−5<br>0.7894±<br>1 × 10−5<br>0.7769±<br>1 × 10−6<br>0.7958±<br>3 × 10−5<br>**0.8103± **<br>**2 £ 10**−**5**|



We compare HCLGT-DRP with ten state-of-the-art baselines to verify its effectiveness. 

- • **SRMF** (L. Wang et al., 2017): A similarity-regularized matrix factorization approach for predicting drug responses by drug chem­ ical structures and gene expressions. 

- • **MOLI** (Sharifi-Noghabi et al., 2019): A deep learning network-based multi-omics late integration approach for DRP. 

- • **DeepForest** (Su et al., 2019): A deep cascaded forest method for classifying drug responses. 

- • **DeepCDR** (Q. Liu et al., 2020): A hybrid GCN model that predicts cancer drug response by integrating multi-omics data and drug chemical structures. 

- • **GraOmicDRP** (G. T. T. Nguyen et al., 2022): A DL-based method to integrate molecular graphs of drugs and multi-omics data for DRP. 

- • **MOFGCN** (Peng, Chen, et al., 2022): A multi-omics fusion method for DRP that utilizes GCN to learn a heterogeneous network. 

- • **GraphDRP** (T. Nguyen et al., 2022): A GCN-based method that predicts drug-cell line response by learning representative features from molecular graphs of drugs and binary genomic aberration vectors of cell lines. 

- • **GraphCDR** (X. Liu et al., 2022): A GNN-based method that integrates multi-omics with contrastive learning to predict cancer drug responses. 

- • **DGCL** (Tao et al., 2023): A dynamic hypergraph contrastive learning method that leverages local and global interrelations between genes and drugs to predict drug-gene interaction. 

- • **RedCDR** (Xu et al., 2024): A dual relation distillation model that enables independent learning and interactive fusion of cell line-drug attributes and cell line-drug association. 

## _4.3. Experimental design_ 

To comprehensively assess the proposed HCLGT-DRP from various aspects, we design the following experiments: 

- • Test 1: Random zeroing test. Randomly removing several known cell line-drug associations for predicting the missing drug responses. 

- • Test 2: A new cell line or drug prediction. Blinding a row or column in the response matrix randomly to predict responses for an unseen cell line or drug. 

compared methods. The results are reported as the mean and standard deviation (mean ± std) of these metrics across experiments using different random seeds. To ensure a fair comparison, all compared models employ identical multi-omics and drug data as inputs while adhering to hyperparameter configurations defined in their original literature **.** All experiments are conducted on a machine equipped with a GeForce RTX 4070 GPU (16 GB memory) and an Intel(R) Core(TM) i713700 K CPU @ 5.40 GHz. All algorithms are implemented in PyTorch and executed using Python 3.8.16. 

- • Test 3: A single drug prediction. Randomly selecting a drug to predict responses across various cell lines. 

- • Test 4: Ablation studies. Ablating different components of HCLGTDRP to evaluate their performance contributions. 

- • Test 5: Visualization analysis. Performing visualization of represen­ tations to assess the learning ability of HCLGT-DRP. 

- • Test 6: Hyper-parameters sensitivity analysis. Investigating the impact of important hyper-parameters of HCLGT-DRP on its performance. 

## **5. Results and discussions** 

- • Test 7: External validation on _in vivo_ data. Training our model on _in vitro_ data and evaluating its performance on _in vivo_ drug response data. 

## _5.1. Randomly zeroing cross-validation (Test 1)_ 

- • Test 8: Case study on unknown responses. Conducting a case study to validate the predictive capability of HCLGT-DRP for novel cell linedrug responses. 

To investigate the effectiveness of HCLGT-DRP to predict missing drug responses, we randomly remove a specified proportion of known responses and compare its performance with all baselines. We apply a five-fold cross-validation, repeated five times. Specifically, the known cell line-drug responses are randomly divided into five equal subsets. In each iteration, one subset is designated as the testing set, while the other four are used as training set. 

## _4.4. Evaluation metrics_ 

The area under the receiver operating characteristic curve (AUC), accuracy (ACC), precision, and F1 Score (F1) are applied to assess the 

> _W. Zhang and H. Qiu                                                                                                                                                                                                                          Expert Systems With Applications_ 

**==> picture [342 x 135] intentionally omitted <==**

**Fig. 4.** Performance comparisons under different combinations of omics data types on the GDSC and CCLE datasets. 

**==> picture [342 x 127] intentionally omitted <==**

**Fig. 5.** Convergence analysis of HCLGT-DRP on the GDSC and CCLE datasets. 

Table 2 indicates that HCLGT-DRP consistently outperforms all ten baseline methods across both datasets, achieving superior results on all metrics and demonstrating its strong potential in predicting missing drug responses. Specifically, on the GDSC dataset, HCLGT-DRP sur­ passes the best-performing baseline, RedCDR, with improvements of 1.04 %, 2.30 %, 3.01 %, and 3.23 % in AUC, ACC, precision, and F1, respectively. Similarly, on the CCLE dataset, HCLGT-DRP achieves higher performance compared to the suboptimal methods, with a 1.00 % increase in AUC, a 2.85 % elevation in ACC, a 1.07 % boost in precision, and a 1.45 % improvement in F1. 

**Table 3** 

Comparison of model complexity between HCLGT-DRP and RedCDR on two datasets. 

||Dataset|Model|Average training|Average inference|Memory|
|---|---|---|---|---|---|
||||time|time|usage|
||||per epoch (ms)|(ms)|(GB)|
||GDSC|RedCDR|364.57|2.70|2.01|
|||HCLGT-|558.17|3.83|2.89|
|||DRP||||
||CCLE|RedCDR|197.32|2.01|1.70|
|||HCLGT-|278.15|2.79|1.97|
|||DRP||||



Notably, the graph-based approaches (DeepCDR, GraOmicDRP, MOFGCN, GraphDRP, GraphCDR, DGCL, RedCDR and HCLGT-DRP) tend to outperform DL methods without graph structures (SRMF, MOLI and DeepForest). This performance is mainly driven by the highquality representations of cell lines and drugs learned through graph learning, which can be ascribed to three key aspects: (1) the construction of hypergraphs with a hypergraph aggregation mechanism introduces high-order relationships, while the hypergraph fusion method enhances representations of complex multi-relational data across multiple omics; (2) the incorporation of drug-cell association provides supplementary information; and (3) the graph transformer with molecular-specific attention learns more effective representations for drugs. 

curve exhibits a rapid decline, while the AUC curve shows a swift in­ crease, both converging within a limited number of epochs. Moreover, the absence of significant oscillations or divergence in these curves suggests that the training process is stable. 

In addition, Table 3 presents a comparison of model complexity between our model and the second-best performing model, RedCDR. The analysis shows that the increased complexity for HCLGT-DRP is primarily due to its more complex model architecture, which in­ corporates attention interaction mechanisms and graph transformer. These components enhance the model’s representation capacity and generalization performance. Considering the improvements in predic­ tive performance, the computational overhead of our model remains within an acceptable and practical range. 

To demonstrate the potential of integrating multi omics data types for improving drug response prediction, we conduct experiments on different combinations of the three available omics, including single omics (gne, cnv, and mu) and different combinations (gne + cnv, gne + mu, cnv + mu, and gne + cnv + mu). Fig. 4 shows that all multi omics combinations outperform any single omics. Notably, integrating all three omics (gne + cnv + mu) consistently enables HCLGT-DRP to achieve the best performance across two datasets, confirming that multi omics integration enhances prediction performance. 

## _5.2. Predicting response for a new drug or a new cell line (Test 2)_ 

To showcase the efficacy of HCLGT-DRP in predicting the responses of an unseen cell line or drug, a row or a column in the response matrix is randomly removed as the testing set, while the remaining serve as the training set. Each row in the response matrix denotes a cell line, and each column denotes a drug. The analysis is restricted to cell lines and 

To evaluate the training stability and convergence behavior, we conduct a convergence analysis of HCLGT-DRP. Fig. 5 illustrates the training loss and AUC over epochs on two datasets. The training loss 

> _W. Zhang and H. Qiu                                                                                                                                                                                                                          Expert Systems With Applications_ 

**Table 4** 

**Table 4** ( _continued_ ) 

Performance of different methods in predicting response for a new cell line or a new drug on two datasets. The best and second-best results are highlighted in bold and underlined, respectively. 

|Dataset||Model|AUC|ACC|Precision|F1|
|---|---|---|---|---|---|---|
|||||||Score|
|||MOLI|0.8540|0.8372|0.7348|0.8327|
||||± 2×|± 4×|± 2×|± 5×|
||||10−3|10−3|10−3|10−3|
|||DeepForest|0.8607|0.8340|**0.8074**|0.8706|
||||± 2×|± 6×|**± 2 £**|± 2×|
||||10−3|10−3|**10¡2**|10−3|
|||DeepCDR|0.8790|0.8605|0.8040|0.8602|
||||± 6×|± 3×|± 2×|± 2×|
||||10−3|10−3|10−3|10−3|
|||GraOmicDRP|0.7794|0.7565|0.7169|0.7864|
||||± 8×|± 5×|± 6×|± 5×|
||||10−3|10−3|10−3|10−3|
|||MOFGCN|0.8190|0.8017|0.7673|0.8376|
||||± 3×|± 6×|± 3×|± 2×|
||||10−3|10−3|10−3|10−3|
|||GraphDRP|0.7204|0.6813|0.6073|0.7004|
||||± 3×|± 5×|± 4×|± 3×|
||||10−3|10−2|10−2|10−3|
|||GraphCDR|0.7660|0.7403|0.7052|0.7900|
||||± 2×|± 2×|± 1×|± 2×|
||||10−2|10−3|10−2|10−2|
|||DGCL|0.8432|0.8149|0.7512|0.8306|
||||± 3×|± 2×|± 3×|± 6×|
||||10−3|10−3|10−3|10−3|
|||RedCDR|0.8519|0.8319|0.7583|0.8371|
||||± 2×|± 3×|± 2×|± 4×|
||||10−3|10−3|10−3|10−2|
|||HCLGT-DRP|**0.8850**|**0.8709**|0.8067|**0.8796**|
||||**± 3 £**|**± 5 £**|± 1×|**± 5 £**|
||||**10¡3**|**10¡3**|10−3|**10¡3**|
||New|SRMF|0.4861|0.5178|0.5107|0.6759|
||drug||± 6×|± 3×|± 2×|± 6×|
||||10−3|10−3|10−3|10−3|
|||MOLI|0.7086|0.6419|0.5910|0.7016|
||||± 4×|± 4×|± 6×|± 3×|
||||10−3|10−3|10−3|10−3|
|||DeepForest|0.6375|0.6017|0.5702|0.6233|
||||± 3×|± 3×|± 6×|± 7×|
||||10−3|10−3|10−3|10−3|
|||DeepCDR|0.7317|0.6658|0.6512|0.7298|
||||± 2×|± 5×|± 4×|± 4×|
||||10−3|10−3|10−3|10−3|
|||GraOmicDRP|0.6517|0.6017|0.5413|0.6340|
||||± 6×|± 3×|± 2×|± 4×|
||||10−3|10−3|10−3|10−3|
|||MOFGCN|0.7119|0.6577|0.6124|0.7274|
||||± 1×|± 2×|± 2×|± 5×|
||||10−3|10−3|10−3|10−3|
|||GraphDRP|0.6762|0.6513|0.6372|0.6905|
||||± 1×|± 2×|± 2×|± 5×|
||||10−3|10−4|10−3|10−3|
|||GraphCDR|**0.7514**|0.6801|0.6517|0.7310|
||||**± 2 £**|± 4×|± 3×|± 5×|
||||**10¡3**|10−2|10−2|10−3|
|||DGCL|0.7319|0.6518|0.6007|0.7011|
||||± 3×|± 4×|± 2×|± 2×|
||||10−3|10−2|10−2|10−3|
|||RedCDR|0.7008|0.6919|0.6513|0.6987|
||||± 4×|± 7×|± 4×|± 5×|
||||10−3|10−2|10−2|10−3|
|||HCLGT-DRP|0.7363|**0.7029**|**0.6712**|**0.7312**|
||||± 2×|**± 6 £**|**± 3 £**|**± 5 £**|
||||10−3|**10¡3**|**10¡2**|**10¡3**|



|Dataset|Model<br>AUC<br>ACC<br>Precision|F1<br>Score|
|---|---|---|
|GDSC|New<br>cell<br>line<br>SRMF<br>0.5893<br>± 4×<br>10−2<br>0.5814<br>± 1×<br>10−3<br>0.5637<br>± 6×<br>10−3<br>MOLI<br>0.7751<br>± 2×<br>10−3<br>0.7246<br>± 2×<br>10−3<br>0.7013<br>± 4×<br>10−3<br>DeepForest<br>0.7842<br>± 3×<br>10−3<br>0.7408<br>± 3×<br>10−3<br>0.7219<br>± 6×<br>10−3<br>DeepCDR<br>0.7867<br>± 6×<br>10−3<br>0.7532<br>± 4×<br>10−3<br>0.7382<br>± 8×<br>10−3<br>GraOmicDRP<br>0.7319<br>± 6×<br>10−3<br>0.7015<br>± 2×<br>10−3<br>0.6813<br>± 4×<br>10−3<br>MOFGCN<br>0.7209<br>± 6×<br>10−3<br>0.6927<br>± 1×<br>10−3<br>0.6590<br>± 1×<br>10−3<br>GraphDRP<br>0.7019<br>± 5×<br>10−3<br>0.6623<br>± 2×<br>10−3<br>0.6420<br>± 4×<br>10−3<br>GraphCDR<br>0.7210<br>± 7×<br>10−3<br>0.6819<br>± 5×<br>10−3<br>0.6517<br>± 6×<br>10−3<br>DGCL<br>0.7893<br>± 4×<br>10−3<br>0.7543<br>± 5×<br>10−3<br>0.7339<br>± 1×<br>10−3<br>RedCDR<br>0.7963<br>± 2×<br>10−3<br>0.7647<br>± 6×<br>10−3<br>0.7516<br>± 5×<br>10−3<br>HCLGT-DRP<br>**0.8017**<br>**± 4 £**<br>**10¡3**<br>**0.7883**<br>**± 1 £**<br>**10¡3**<br>**0.7693**<br>**± 3 £**<br>**10¡3**|0.6893<br>± 1×<br>10−3<br>0.7703<br>± 5×<br>10−3<br>0.7967<br>± 8×<br>10−3<br>0.7935<br>± 2×<br>10−3<br>0.7519<br>± 5×<br>10−3<br>0.7572<br>± 2×<br>10−3<br>0.6915<br>± 6×<br>10−3<br>0.7430<br>± 4×<br>10−3<br>0.7998<br>± 4×<br>10−3<br>0.7906<br>± 2×<br>10−3<br>**0.8167**<br>**± 5 £**<br>**10¡3**|
||New<br>drug<br>SRMF<br>0.6542<br>± 2×<br>10−3<br>0.6019<br>± 3×<br>10−3<br>0.5864<br>± 5×<br>10−3<br>MOLI<br>0.7216<br>± 5×<br>10−3<br>0.6619<br>± 3×<br>10−3<br>0.6315<br>± 3×<br>10−3<br>DeepForest<br>0.7354<br>± 6×<br>10−3<br>0.6840<br>± 5×<br>10−3<br>0.6519<br>± 5×<br>10−3<br>DeepCDR<br>0.7543<br>± 1×<br>10−3<br>0.7028<br>± 6×<br>10−3<br>0.6895<br>± 6×<br>10−3<br>GraOmicDRP<br>0.6746<br>± 2×<br>10−3<br>0.6513<br>± 6×<br>10−3<br>0.6017<br>± 1×<br>10−2<br>MOFGCN<br>0.7501<br>± 3×<br>10−3<br>0.6877<br>± 7×<br>10−3<br>0.6637<br>± 2×<br>10−3<br>GraphDRP<br>0.6423<br>± 3×<br>10−3<br>0.6082<br>± 2×<br>10−3<br>0.5517<br>± 2×<br>10−3<br>GraphCDR<br>0.7703<br>± 2×<br>10−3<br>0.7315<br>± 1×<br>10−3<br>0.7006<br>± 2×<br>10−3<br>DGCL<br>0.7609<br>± 4×<br>10−3<br>0.7317<br>± 3×<br>10−3<br>0.7119<br>± 4×<br>10−3<br>RedCDR<br>0.7892<br>± 3×<br>10−3<br>0.7416<br>± 3×<br>10−3<br>0.7164<br>± 2×<br>10−3<br>HCLGT-DRP<br>**0.7996**<br>**± 8 £**<br>**10¡3**<br>**0.7503**<br>**± 5 £**<br>**10¡3**<br>**0.7313**<br>**± 6 £**<br>**10¡3**|0.6942<br>± 1×<br>10−3<br>0.7140<br>± 6×<br>10−3<br>0.7016<br>± 2×<br>10−3<br>0.7391<br>± 3×<br>10−3<br>0.6578<br>± 6×<br>10−3<br>0.7413<br>± 5×<br>10−3<br>0.6374<br>± 6×<br>10−3<br>0.7654<br>± 5×<br>10−3<br>0.7519<br>± 5×<br>10−3<br>0.7593<br>± 1×<br>10−3<br>**0.7840**<br>**± 2 £**<br>**10¡3**|
|CCLE|New<br>cell<br>line<br>SRMF<br>0.6073<br>± 1×<br>10−3<br>0.7094<br>± 3×<br>10−3<br>0.6473<br>± 2×<br>10−3|0.7750<br>± 6×<br>10−3|



drugs with at least 10 sensitive samples to avoid selecting overly general or particular drugs (Staunton et al., 2001). After processing, the GDSC dataset comprises 658 cell lines and 227 drugs, and the CCLE dataset includes 26 cell lines and 20 drugs. Five-fold cross-validation is con­ ducted and repeated five times. 

The results illustrated in Table 4 show that HCLGT-DRP outperforms baselines in most cases across all evaluation metrics on both datasets, except for ranking second in terms of AUC value when predicting 

> _W. Zhang and H. Qiu                                                                                                                                                                                                                          Expert Systems With Applications_ 

**Table 5** 

**Table 6** 

Performance of different methods for predicting a single drug response on two datasets. The best and second-best results are highlighted in bold and under­ lined, respectively. 

Results of ablation studies on two datasets. The best results are highlighted in bold. 

|<br>bold.||||||
|---|---|---|---|---|---|
|Dataset|Method|AUC|ACC|Precision|F1 Score|
|GDSC|w/o HRL|*0.8521±|*0.7857±|*0.7841±|*0.8240±|
|||5 × 10−5|5 × 10−5|2 × 10−5|6 × 10−5|
||w/o HGA|*0.8642±|*0.8006±|*0.7641±|*0.8216±|
|||3 × 10−5|2 × 10−5|4 × 10−5|4 × 10−5|
||w/o HF|*0.8613±|*0.7941±|*0.7917±|*0.8208±|
|||2 × 10−5|3 × 10−5|4 × 10−5|3 × 10−5|
||w/o ARL|*0.8602±|*0.7937±|*0.7906±|*0.8298±|
|||6 × 10−5|5 × 10−5|3 × 10−5|4 × 10−5|
||w/o MSA|*0.8740±|*0.8023±|0.7942± 2|*0.8215±|
|||5 × 10−5|3 × 10−5|× 10−5|6 × 10−5|
||−concat|*0.8732±|*0.8019±|*0.7913±|*0.8297±|
|||2 × 10−5|5 × 10−5|3 × 10−5|1 × 10−5|
||−add|*0.8740±|0.8021± 1|*0.7919±|0.8302± 3|
|||2 × 10−4|× 10−4|2 × 10−4|× 10−5|
||−atten|*0.8743±|*0.8020±|0.7930± 6|*0.8295±|
|||3 × 10−4|3 × 10−4|× 10−4|2 × 10−5|
||HCLGT-|**0.8796± **|**0.8034± **|**0.7961± 3 **|**0.8317± **|
||DRP|**4 £ 10¡5**|**2 £ 10¡5**|**£ 10¡5**|**4 £ 10¡5**|
|CCLE|w/o HRL|*0.8642±|*0.8012±|*0.7819±|*0.8059±|
|||3 × 10−5|2 × 10−5|3 × 10−5|2 × 10−5|
||w/o HGA|*0.8651±|*0.8031±|*0.7805±|*0.8062±|
|||1 × 10−5|2 × 10−5|4 × 10−5|2 × 10−5|
||w/o HF|*0.8653±|*0.8005±|*0.7813±|*0.8091±|
|||3 × 10−5|2 × 10−5|2 × 10−5|3 × 10−5|
||w/o ARL|*0.8617±|*0.7946±|*0.7794±|*0.8067±|
|||4 × 10−5|4 × 10−5|5 × 10−5|1 × 10−5|
||w/o MSA|*0.8662±|*0.8022±|*0.7814±|0.8019± 2|
|||2 × 10−5|5 × 10−5|5 × 10−5|× 10−5|
||−concat|0.8641± 5|*0.7961±|*0.7822±|*0.8081±|
|||× 10−5|3 × 10−5|4 × 10−5|3 × 10−5|
||−add|0.8684± 4|*0.8029±|0.7851± 2|*0.8033±|
|||× 10−5|1 × 10−4|× 10−4|3 × 10−4|
||−atten|*0.8672±|**0.8052± **|*0.7827±|0.8096± 1|
|||1 × 10−4|**4 £ 10¡5**|1 × 10−5|× 10−5|
||HCLGT-|**0.8703± **|0.8046± 3|**0.7854± 3 **|**0.8103± **|
||DRP|**1 £ 10¡5**|× 10−5|**£ 10¡5**|**2 £ 10¡5**|



|<br>lined, respectively.|||||
|---|---|---|---|---|
|Dataset<br>Model|AUC|ACC|Precision|F1 Score|
|GDSC<br>SRMF<br>MOLI<br>DeepForest<br>DeepCDR<br>GraOmicDRP<br>MOFGCN<br>GraphDRP<br>GraphCDR<br>DGCL<br>RedCDR<br>HCLGT-DRP|0.6554±<br>2 × 10−3<br>0.6842±<br>5 × 10−3<br>0.6149±<br>2 × 10−3<br>0.7340±<br>4 × 10−2<br>0.7043±<br>2 × 10−2<br>0.8331±<br>2 × 10−2<br>0.7043±<br>2 × 10−2<br>0.7235±<br>1 × 10−2<br>0.7458±<br>3 × 10−3<br>0.8343±<br>6 × 10−3<br>**0.8677± **<br>**5 £ 10¡3**|0.5890±<br>3 × 10−3<br>0.6833±<br>5 × 10−3<br>0.6517±<br>5 × 10−3<br>0.7258±<br>3 × 10−3<br>0.7269±<br>4 × 10−2<br>0.8042±<br>2 × 10−3<br>0.7269±<br>4 × 10−2<br>0.6987±<br>5 × 10−2<br>0.7032±<br>2 × 10−3<br>0.8007±<br>3 × 10−3<br>**0.8263± **<br>**5 £ 10¡3**|0.5748± 1<br>× 10−3<br>0.6521± 3<br>× 10−3<br>0.6190± 5<br>× 10−3<br>0.6829± 2<br>× 10−3<br>0.6879± 2<br>× 10−2<br>0.7793± 3<br>× 10−2<br>0.6879± 2<br>× 10−2<br>0.6842± 4<br>× 10−3<br>0.7143± 3<br>× 10−3<br>0.7824± 8<br>× 10−3<br>**0.7942± **<br>**2 £ 10¡3**|0.6308±<br>2 × 10−3<br>0.7410±<br>4 × 10−2<br>0.6993±<br>4 × 10−3<br>0.7580±<br>3 × 10−3<br>0.7790±<br>2 × 10−3<br>0.8351±<br>2 × 10−3<br>0.7790±<br>2 × 10−3<br>0.7208±<br>5 × 10−3<br>0.7422±<br>5 × 10−3<br>0.8349±<br>5 × 10−3<br>**0.8483± **<br>**7 £ 10¡3**|
|CCLE<br>SRMF<br>MOLI<br>DeepForest<br>DeepCDR<br>GraOmicDRP<br>MOFGCN<br>GraphDRP<br>GraphCDR<br>DGCL<br>RedCDR<br>HCLGT-DRP|0.7404±<br>1 × 10−3<br>0.6690±<br>2 × 10−3<br>0.6044±<br>3 × 10−3<br>0.6953±<br>1 × 10−2<br>0.6623±<br>4 × 10−2<br>0.8423±<br>3 × 10−2<br>0.7267±<br>2 × 10−2<br>0.7756±<br>2 × 10−2<br>0.7541±<br>2 × 10−3<br>0.8573±<br>5 × 10−3<br>**0.8603± **<br>**3 £ 10¡3**|0.6697±<br>3 × 10−3<br>0.6689±<br>2 × 10−3<br>0.6017±<br>1 × 10−3<br>0.6710±<br>1 × 10−3<br>0.6858±<br>3 × 10−2<br>0.8042±<br>4 × 10−2<br>0.7013±<br>2 × 10−2<br>0.7089±<br>2 × 10−3<br>0.7059±<br>3 × 10−3<br>0.8074±<br>7 × 10−3<br>**0.8147± **<br>**5 £ 10¡3**|0.5933± 5<br>× 10−3<br>0.6570± 1<br>× 10−3<br>0.6190± 5<br>× 10−3<br>0.6533± 4<br>× 10−3<br>0.6544± 1<br>× 10−3<br>0.7813± 3<br>× 10−3<br>0.6528± 3<br>× 10−2<br>0.6957± 1<br>× 10−2<br>0.6547± 5<br>× 10−3<br>0.7533± 2<br>× 10−3<br>**0.7833± **<br>**3 £ 10¡3**|0.6543±<br>4 × 10−3<br>0.7247±<br>3 × 10−3<br>0.7244±<br>3 × 10−3<br>0.7459±<br>3 × 10−3<br>0.7074±<br>3 × 10−2<br>0.8252±<br>2 × 10−3<br>0.7763±<br>3 × 10−2<br>0.7860±<br>2 × 10−2<br>0.7133±<br>2 × 10−3<br>0.8274±<br>5 × 10−3<br>**0.8560± **<br>**6 £ 10¡3**|



* denotes _p_ -value _<_ 0.05. 

## _5.4. Ablation studies (Test 4)_ 

To assess the contribution of different components to the model’s performance, ablation studies are conducted using randomly zeroing cross-validation on two datasets by comparing the following six variants of HCLGT-DRP: 

responses for new drugs and in precision value when predicting re­ sponses for new cell lines, both on the CCLE dataset. However, HCLGTDRP consistently performs best on the overall performance, demon­ strating that our model remains competitive. 

- • **w/o HRL** : removes the hypergraph representation learning for cell lines and instead employs GNN for learning on a basic graph struc­ ture of cell lines. 

- • **w/o HGA** : removes the hypergraph aggregation mechanism used in hypergraph construction. 

## _5.3. Predicting a single drug response (Test 3)_ 

- • **w/o HF** : removes the hypergraph fusion mechanism and utilizes an averaging operation to fuse representations. 

To evaluate the ability of HCLGT-DRP to predict the response of a single drug across multiple cell lines, a five-fold cross-validation is performed and repeated five times for each drug. Similar to Test 2, the focus is on drugs that have over 10 sensitive samples. 

- • **w/o ARL** : removes the cell line-drug association graph representa­ tion learning in cell line feature extraction. 

- • **w/o MSA** : removes the molecular-specific attention layer within the graph transformer. 

As depicted in Table 5, HCLGT-DRP still controls the best perfor­ mance among all methods, demonstrating a remarkable ability to pre­ dict single drug sensitivity. Specifically, on the GDSC dataset, HCLGTDRP achieves an AUC of 0.8677, ACC of 0.8263, precision of 0.7942, and F1 of 0.8483, surpassing the second-best method by 3.34 %, 2.21 %, 1.18 %, and 1.32 %, respectively. On the CCLE dataset, HCLGT-DRP shows improvements of 3.00 %, 0.73 %, 0.20 %, and 2.86 % in AUC, ACC, precision and F1, respectively, achieving values of 0.8603, 0.8147, 0.7833, and 0.8560, compared to the second-best method. 

To further validate the effectiveness of the proposed contrastive learning strategy, we replaced it with other basic fusion methods: 

- • **-concat** : directly concatenates the representation from the hyper­ graph learning and association graph learning. 

- • **-add** : directly sums representations from hypergraph learning and association graph learning. 

- • **-atten:** uses a learnable mapping layer to obtain the attention scores of the representations from hypergraph learning and association graph learning, followed by a weighted fusion. 

> _W. Zhang and H. Qiu                                                                                                                                                                                                                          Expert Systems With Applications_ 

**==> picture [513 x 241] intentionally omitted <==**

**Fig. 6.** T-SNE visualization of representations for four methods on the two datasets. (a) Visualization results of GDSC dataset. (b) Visualization results of CCLE dataset. 

**==> picture [513 x 227] intentionally omitted <==**

– **Fig. 7.** T-SNE visualization of the classification space learned by HCLGT-DRP on the GDSC and CCLE datasets. (a) (b) Visualization results of raw cell line repre­ – sentations and learned representations. (c) (d) Visualization results of the distribution of cell line representations affected by the targeted drug PD-0332991. 

Table 6 shows that HCLGT-DRP significantly ( _p_ -value _<_ 0.05, paired _t_ -test) surpasses the variants across the most metrics, demonstrating that each component positively enhances the final performance. The results of the variant (w/o HRL) emphasize the importance of introducing the hypergraph structure for omics-specific representation learning. The variant (w/o HGA) indicates that the hypergraph aggregation mecha­ nism optimizes the overall structure of the hypergraph while retaining key information, enhancing predictive performance. The variant (w/o HF) indicates that the hypergraph fusion mechanism effectively in­ tegrates node and hyperedge information from various omics hyper­ graphs, capturing complex multi-relational data structures. The variant’s performance (w/o ARL) highlights the critical contribution of 

the cell line-drug association graph in extracting cell line features. The results of the variant (w/o MSA) emphasize the critical role of molecular-specific attention in extracting drug features, which considers not only the drug attributes but also their structural information, enhancing drug representation. By comparing several fusion methods, the proposed contrastive learning approach outperforms other fusion methods in most cases across all evaluation metrics on both datasets, demonstrating its superior ability in feature fusion. 

## _5.5. Visualization of feature representation (Test 5)_ 

To intuitively evaluate the overall classification performance of 

> _W. Zhang and H. Qiu                                                                                                                                                                                                                          Expert Systems With Applications_ 

**==> picture [342 x 135] intentionally omitted <==**

**==> picture [304 x 13] intentionally omitted <==**

**----- Start of picture text -----**<br>
Fig. 8.  Performance comparisons under different values of  lr  on the GDSC and CCLE datasets.<br>**----- End of picture text -----**<br>


**==> picture [342 x 135] intentionally omitted <==**

**Fig. 9.** Performance comparisons under different values of _K_ on the GDSC and CCLE datasets. Red stars indicate the optimal hyper-parameter values determined by the AUC, ACC, Precision and F1. 

HCLGT-DRP, we employ t-SNE (Maaten & Hinton, 2008) to perform dimensionality reduction visualization analysis for comparing the learned representations used for the final classification task. We select three representative baselines, MOFGCN, GraphCDR, and RedCDR, for comparison with the HCLGT-DRP. The data is generated by concate­ nating the learned cell lines representations with the learned drug rep­ resentations. As shown in Fig. 6, HCLGT-DRP achieves better intra-class compactness and inter-class separability across two datasets, indicating that the hypergraph contrastive learning and graph transformer archi­ tectures can be effectively utilized for DRP. 

with susceptibility to targeted therapies, PD-0332991 (Peng, Liu, et al., 2022), a CDK4-targeted drug (Staunton et al., 2001), is selected from two datasets and the changes in cell line embeddings before and after training are visualized in Fig. 7 (c)–(d). 

Fig. 7 shows that the raw cell line data are tightly grouped, pre­ senting difficulties for accurately predicting drug responses. In contrast, the fused representations obtained after applying HCLGT-DRP demon­ strate enhanced discriminatory ability. This observation suggests that the representations learned by HCLGT-DRP may implicitly encode resistance or sensitivity labels, which could be leveraged for drug response prediction task. 

To further investigate the capability of HCLGT-DRP to extract and integrate features from multi omics data, we compare the raw cell line data with the representations learned by HCLGT-DRP, and visualize the results using t-SNE. Fig. 7 (a)–(b) illustrate the distributions of the raw cell line representations and the learned representations. In addition, to analyze the ability of HCLGT-DRP to identify cell line features associated 

## _5.6. Influence of key hyper-parameters (Test 6)_ 

This section conducts experiments to investigate the impacts of four key hyper-parameters on the performance of HCLGT-DRP, using 

**==> picture [342 x 134] intentionally omitted <==**

**Fig. 10.** Performance comparisons under different values of _k_ on the GDSC and CCLE datasets. Red stars indicate the optimal hyper-parameter values determined by the AUC, ACC, Precision and F1. 

> _W. Zhang and H. Qiu                                                                                                                                                                                                                          Expert Systems With Applications_ 

**==> picture [342 x 135] intentionally omitted <==**

**Fig. 11.** Performance comparisons under different values of on the GDSC and CCLE datasets. Red stars indicate the optimal hyper-parameter values according to AUC, ACC, Precision and F1. 

hypergraph. It plays a critical role in shaping the structure of the hypergraph. We empirically evaluate the optimal value from the set {5, 10, 15, 20}. As shown in Fig. 9, the best performance on both datasets is achieved when K = 10. A smaller _K_ leads to a sparser hypergraph that overly emphasizes local neighborhood information, resulting in insuf­ ficient information propagation. In contrast, a larger _K_ may introduce additional noise from less relevant neighbors, making the model prone to overfitting. 

**Table 7** 

Performance of different methods for predicting drug response on TCGA data­ sets. The best and second-best results are highlighted in bold and underlined, respectively. 

|<br>respectively.|||||
|---|---|---|---|---|
|Dataset<br>Model|AUC|ACC|Precision|F1 Score|
|TCGA<br>SRMF<br>MOLI<br>DeepForest<br>DeepCDR<br>GraOmicDRP<br>MOFGCN<br>GraphDRP<br>GraphCDR<br>DGCL<br>RedCDR<br>HCLGT-DRP|0.4146±<br>4 × 10−5<br>0.5018±<br>2 × 10−3<br>0.4602±<br>4 × 10−3<br>0.6421±<br>2 × 10−3<br>0.6347±<br>3 × 10−3<br>0.5391±<br>4 × 10−3<br>0.5609±<br>3 × 10−3<br>0.6635±<br>1 × 10−3<br>0.6517±<br>4 × 10−3<br>0.6638±<br>5 × 10−3<br>**0.7029± **<br>**3 £ 10¡3**|0.3610±<br>3 × 10−5<br>0.4791±<br>4 × 10−3<br>0.4041±<br>3 × 10−4<br>0.5863±<br>5 × 10−3<br>0.5321±<br>3 × 10−3<br>0.4211±<br>2 × 10−3<br>0.5316±<br>5 × 10−4<br>**0.6431± **<br>**5 £ 10¡2**<br>0.6014±<br>1 × 10−3<br>0.6236±<br>2 × 10−3<br>0.6342±<br>1 × 10−3|0.3571± 5<br>× 10−5<br>0.4503± 5<br>× 10−3<br>0.3874± 3<br>× 10−3<br>0.5730± 4<br>× 10−3<br>0.5514± 5<br>× 10−3<br>0.4071± 3<br>× 10−3<br>0.5195± 1<br>× 10−3<br>0.6139± 4<br>× 10−3<br>0.5634± 3<br>× 10−3<br>0.5871± 2<br>× 10−3<br>**0.6266± **<br>**2 £ 10¡3**|0.4313±<br>2 × 10−4<br>0.5080±<br>4 × 10−3<br>0.4802±<br>2 × 10−3<br>0.6617±<br>3 × 10−3<br>0.6015±<br>4 × 10−3<br>0.5514±<br>5 × 10−3<br>0.6204±<br>2 × 10−4<br>0.7079±<br>5 × 10−3<br>0.6750±<br>2 × 10−3<br>0.6940±<br>4 × 10−3<br>**0.7283± **<br>**7 £ 10¡3**|



The third hyper-parameter is _k_ , indicating the walk step size under hypergraph aggregation in Equation (12), which affects the complex interactions between nodes and hyperedges across the hypergraph. Fig. 10 shows that the model performs optimally when the step size _k_ is set to 5. As _k_ decreases, the model shifts its attention toward individual similar cell lines, where each step of information propagation is limited to nearby neighbors. Conversely, when _k_ is too large, irrelevant noise is introduced, and over-smoothing of the information can occur, which degrades the model’s performance. 

The fourth hyper-parameter is _λ_ , which refers to the trade-off parameter between _LHGF_ and _LAGF_ in Equation (25). Adjusting _λ_ facili­ tates a balance of the importance between the hypergraph representa­ tion learning and the association graph representation learning, ensuring that both learned representations contribute appropriately to the overall model training. Fig. 11 shows that the model performs best at λ = 0.8 across both datasets. The model performance can degrade when λ is too small or too large. Both datasets exhibit a comparable sensitivity to variations in this parameter. 

randomly zeroing cross-validation on two datasets. 

The first hyper-parameter is learning rate ( _lr_ ). The optimal value of _lr_ is searched from the set {1e-4, 1e-3, 5e-3, 1e-2, 5e-2, 1e-1}. Fig. 8 in­ dicates that the optimal _lr_ for both datasets is 1e-3. When _lr_ is excessively high, it causes unstable training and prevents the model from converging properly, resulting in suboptimal performance. A moderate learning rate strikes a balance between stable optimization and fast convergence. 

## _5.7. External validation on in vivo dataset (Test 7)_ 

External validation serves as a critical step to evaluate the general­ ization ability and real-world applicability of a DRP model. To evaluate the transferability of the model from _in vitro_ to _in vivo_ dataset, HCLGTDRP and several baseline models were trained on _in vitro_ dataset GDSC in randomly zeroing cross-validation and subsequently applied to predict drug responses on _in vivo_ dataset TCGA. 

The second hyper-parameter is _K_ , determines the number of top-K nearest neighbors used to construct each hyperedge in the 

**Table 8** 

Top 10 predicted sensitive cell lines for Dasatinib and GSK690693. 

|Drug|Rank|Cell line|PMID|Drug|Rank|Cell line|PMID|
|---|---|---|---|---|---|---|---|
|Dasatinib|1|SW982|N/A|GSK690693|1|GA-10|N/A|
||2|SW-1710|N/A||2|**RCH-ACV**|19064730|
||3|**MCF-7**|22306341||3|KYAE-1|N/A|
||4|OS-RC-2|N/A||4|GESS|N/A|
||5|SNG-M|N/A||5|**REH**|19064730|
||6|**HEY**|20629079||6|IGROV1|N/A|
||7|NCI-H196|N/A||7|HC-1|N/A|
||8|**Cal12T**|22649091||8|**Molt-16**|19064730|
||9|NCI-H1105|N/A||9|MM1-S|N/A|
||10|ACHN|N/A||10|RH-18|N/A|



> _W. Zhang and H. Qiu                                                                                                                                                                                                                          Expert Systems With Applications_ 

Table 7 shows that HCLGT-DRP consistently achieved the best overall performance, obtaining the highest AUC of 0.7029. Although its ACC was slightly lower than the second-best baseline, HCLGT-DRP demonstrates superior performance across most evaluation metrics. _in_ These results confirm the generalization ability of HCLGT-DRP from _vitro_ cell line data to _in vivo_ clinical data. 

approaches. Extensive experiments on two publicly available datasets and external validation on _in vivo_ dataset showcase that HCLGT-DRP outperforms ten outstanding baselines across various DRP tasks, high­ lighting its great potential for drug response prediction. 

## **Declaration of competing interest** 

## _5.8. Case study of predicting unknown responses (Test 8)_ 

The authors declare that they have no known competing financial interests or personal relationships that could have appeared to influence the work reported in this paper. 

Similar to previous studies (X. Liu et al., 2022; Peng, Chen, et al., 2022; Peng, Liu, et al., 2022; Song et al., 2025), we conduct a case study to further validate the predictive capability of HCLGT-DRP for novel cell line-drug responses. HCLGT-DRP is trained using all known drug re­ sponses from the GDSC dataset and applied to predict unknown re­ sponses. For the analysis, the focus is placed on two clinically approved drugs: Dasatinib and GSK690693. 

## **Acknowledgments** 

We would like to thank the anonymous reviewers for their constructive comments. This work was supported in part by the National Science and Technology Major Project of China (2024ZD0523903), the National Natural Science Foundation of China (72342014), the Key Research and Development Program of Sichuan Province (2024YFHZ0060), and the Key Research Project of Health Information Association of Sichuan Province (2024028). 

Table 8 lists the top 10 cell lines predicted by HCLGT-DRP to exhibit sensitivity to Dasatinib and GSK690693. Since the true values for these unknown responses are unavailable, we validate the predictions by referencing relevant literature. For both Dasatinib and GSK690693, Park three cell lines are confirmed to exhibit sensitivity. Park et al. ( et al., 2012) reported that the MCF-7 cell line, derived from invasive breast ductal carcinoma, is moderately sensitive to Dasatinib. Le et al. (Le et al., n.d.) demonstrated that Dasatinib inhibited tumor growth and induced both autophagy and apoptosis in HEY ovarian cancer cells. Sen et al. (Sen et al., 2012) identified two NSCLC cell lines, H1666 and Cal12T, as sensitive to Dasatinib. Levy et al. (Levy et al., 2009) explored the effectiveness of GSK690693 in inhibiting cell proliferation in T-cell and B-/pre-B-cell origin cells within the ALL cell panel, finding that RCH-ACV, REH, and Molt-16 exhibited sensitivity to GSK690693. This case study demonstrates the capability of HCLGT-DRP to identify novel drug-cell line responses, emphasizing its potential for predicting un­ known drug sensitivities. 

## **Data availability** 

Datasets used in this study are available at https://github. com/weiba/MOFGCN. The source code of HCLGT-DRP will be released at https://github.com/wenz-uestc/HCLGT-DRP upon publication. 

## **References** 

Baptista, D., Ferreira, P. G., & Rocha, M. (2021). Deep learning for drug response prediction in cancer. _Briefings in Bioinformatics, 22_ (1), 360–379. https://doi.org/ 10.1093/bib/bbz171 

- Barretina, J., Caponigro, G., Stransky, N., Venkatesan, K., Margolin, A. A., Kim, S., Wilson, C. J., LehBerger, M. F., Monahan, J. E., Morais, P., Meltzer, J., Korejwa, A., Jan´ar, J., Kryukov, G. V., Sonkin, D., Reddy, A., Liu, M., Murray, L., ´e-Valbuena, J., & Garraway, L. A. (2012). CCLE:The Cancer Cell Line Encyclopedia enables predictive modelling of anticancer drug sensitivity. _Nature, 483_ (7391), 603–607. https://doi.org/10.1038/nature11003 

## _5.9. Limitations and future work_ 

Despite the promising results achieved by HCLGT-DRP, several limitations persist. First, only three types of omics data are considered in our work. The potential impact of integrating additional omics profiles of cell lines or data from other modalities on performance remains un­ certain. Future researches can investigate the feasibility of incorporating other omics data or modalities to evaluate the generalization capabil­ ities of HCLGT-DRP (Y. Li et al., 2023). Second, this study utilizes only cell line-drug association to provide auxiliary information for cell line representation learning. Exploring diverse biological association infor­ mation, such as drug-gene interactions (Tao et al., 2023) and target protein identification (Ha et al., 2021), as supplementary support to enhance representations of drugs and cell lines represents a promising direction for future researches. Third, the current approach for drug feature extraction solely relies on the molecular graph. Future efforts can explore combining other drug representations, such as 3D structure information of drugs (Y. Zhang et al., 2024), and consider employing molecular pre-training strategies to achieve more accurate drug repre­ sentations (Zhu et al., 2021). Lastly, its biological interpretability re­ mains limited. Future studies can focus on enhancing interpretability by incorporating biologically meaningful priors into the model architec­ ture, such as known signaling pathways (Y. Wang et al., 2024) and gene ontologies(Gao et al., 2025). 

- Bento, A. P., Hersey, A., F´elix, E., Landrum, G., Gaulton, A., Atkinson, F., Bellis, L. J., De Veij, M., & Leach, A. R. (2020). RDKit: An open source chemical structure curation pipeline using RDKit. _Journal of Cheminformatics, 12_ (1), 51. https://doi.org/ 10.1186/s13321-020-00456-1 

- Cancer. (n.d.). Retrieved January 20, 2025, from https://www.who.int/news-room/factsheets/detail/cancer. 

- Chu, T., Nguyen, T. T., Hai, B. D., Nguyen, Q. H., & Nguyen, T. (2023). GraTransDRP: Graph Transformer for Drug Response Prediction. _IEEE/ACM Transactions on Computational Biology and Bioinformatics, 20_ (2), 1065–1072. https://doi.org/ 10.1109/TCBB.2022.3206888 

- Ding, Z., Zu, S., & Gu, J. (2016). Evaluating the molecule-based prediction of clinical drug responses in cancer. _Bioinformatics, 32_ (19), 2891–2895. https://doi.org/ 10.1093/bioinformatics/btw344 

- Dong, Z., Zhang, N., Li, C., Wang, H., Fang, Y., Wang, J., & Zheng, X. (2015). Anticancer drug sensitivity prediction in cell lines from baseline gene expression through recursive feature selection. _BMC Cancer, 15_ (1), 489. https://doi.org/10.1186/ s12885-015-1492-6 

- Duvenaud D. K., Maclaurin D., Iparraguirre J., Bombarell R., Hirzel T., Aspuru-Guzik A., & Adams R. P. (2015). Convolutional Networks on Graphs for Learning Molecular Fingerprints. Advances in Neural Information Processing Systems, 28. https:// proceedings.neurips.cc/paper_files/paper/2015/hash/ f9be311e65d81a9ad8150a60844bb94c-Abstract.html. 

- Gao, Q., Xu, T., Li, X., Gao, W., Shi, H., Zhang, Y., Chen, J., & Yue, Z. (2025). Interpretable Dynamic Directed Graph Convolutional Network for Multi-Relational Prediction of Missense Mutation and Drug Response. _IEEE Journal of Biomedical and Health Informatics, 29_ (2), 1514–1524. https://doi.org/10.1109/JBHI.2024.3483316 

- Garnett, M. J., Edelman, E. J., Heidorn, S. J., Greenman, C. D., Dastur, A., Lau, K. W., Greninger, P., Thompson, I. R., Luo, X., Soares, J., Liu, Q., Iorio, F., Surdez, D., Chen, L., Milano, R. J., Bignell, G. R., Tam, A. T., Davies, H., Stevenson, J. A., & Benes, C. H. (2012). Systematic identification of genomic markers of drug sensitivity in cancer cells. _Nature, 483_ (7391), 570–575. https://doi.org/10.1038/nature11005 

## **6. Conclusions** 

- Ha, J., Park, H., Park, J., & Park, S. B. (2021). Recent advances in identifying protein targets in drug discovery. _Cell Chemical Biology, 28_ (3), 394–423. https://doi.org/ 10.1016/j.chembiol.2020.12.001 

In this study, we propose a novel model named HCLGT-DRP for predicting drug response. By leveraging hypergraph structures to model high-order relationships within single-omics data of cell lines, incorpo­ rating cell line-drug association and utilizing an enhanced graph trans­ former, HCLGT-DRP effectively addresses the limitations of existing 

- Hu, X., Zhang, P., Zhang, J., & Deng, L. (2024). DeepFusionCDR: Employing Multi-Omics Integration and Molecule-Specific Transformers for Enhanced Prediction of Cancer Drug Responses. _IEEE Journal of Biomedical and Health Informatics, 28_ (10), 6248–6258. https://doi.org/10.1109/JBHI.2024.3417014 

> _W. Zhang and H. Qiu                                                                                                                                                                                                                          Expert Systems With Applications_ 

Jiang J., Wei Y., Feng Y., Cao J., & Gao Y. (2019). Dynamic Hypergraph Neural Networks. 2635–2641. 

   - Peng, W., Liu, H., Dai, W., Yu, N., & Wang, J. (2022). NIHGCN:Predicting cancer drug response using parallel heterogeneous graph convolutional networks with neighborhood interactions. _Bioinformatics, 38_ (19), 4546–4553. https://doi.org/ 10.1093/bioinformatics/btac574 

- Jin, S., Hong, Y., Zeng, L., Jiang, Y., Lin, Y., Wei, L., Yu, Z., Zeng, X., & Liu, X. (2023a). A general hypergraph learning algorithm for drug multi-task predictions in micro-tomacro biomedical networks. _PLOS Computational Biology, 19_ (11), Article e1011597. https://doi.org/10.1371/journal.pcbi.1011597 

   - Saifuddin, K. M., Bumgardner, B., Tanvir, F., & Akbas, E. (2023). HyGNN: Drug-Drug Interaction Prediction via Hypergraph Neural. _Network, No. arXiv:2206.12747_ , arXiv. https://doi.org/10.48550/arXiv.2206.12747 

- Jin, S., Hong, Y., Zeng, L., Jiang, Y., Lin, Y., Wei, L., Yu, Z., Zeng, X., & Liu, X. (2023b). HGDrug: A general hypergraph learning algorithm for drug multi-task predictions in micro-to-macro biomedical networks. _PLOS Computational Biology, 19_ (11), Article e1011597. https://doi.org/10.1371/journal.pcbi.1011597 

   - Sen, B., Peng, S., Tang, X., Erickson, H. S., Galindo, H., Mazumdar, T., Stewart, D. J., Wistuba, I., & Johnson, F. M. (2012). Kinase-Impaired BRAF Mutations in Lung Cancer Confer Sensitivity to Dasatinib. _Science Translational Medicine, 4_ (136), Article 136ra70-136ra70. https://doi.org/10.1126/scitranslmed.3003513 

   - Sharifi-Noghabi, H., Zolotareva, O., Collins, C. C., & Ester, M. (2019). MOLI: Multi-omics late integration with deep neural networks for drug response prediction. Bioinformatics, 35(14), i501–i509. doi: 10.1093/bioinformatics/btz318. 

- Kim, S., Chen, J., Cheng, T., Gindulyte, A., He, J., He, S., Li, Q., Shoemaker, B. A., Thiessen, P. A., Yu, B., Zaslavsky, L., Zhang, J., & Bolton, E. E. (2019). PubChem 2019 update: Improved access to chemical data. _Nucleic Acids Research, 47_ (D1), D1102–D1109. https://doi.org/10.1093/nar/gky1033 

- Le, X.-F., Mao, W., Lu, Z., Carter, B. Z., & Bast, R. C. (n.d.). Dasatinib induces autophagic cell death in human ovarian cancer. doi: 10.1002/cncr.25426. 

   - Shehzad, A., Xia, F., Abid, S., Peng, C., Yu, S., Zhang, D., & Verspoor, K. (2024). _Graph Transformers: A Survey, No. arXiv:2407.09777_ , arXiv. https://doi.org/10.48550/ arXiv.2407.09777 

- Levy, D. S., Kahana, J. A., & Kumar, R. (2009). AKT inhibitor, GSK690693, induces growth inhibition and apoptosis in acute lymphoblastic leukemia cell lines. _Blood, 113_ (8), 1723–1729. https://doi.org/10.1182/blood-2008-02-137737 

   - Song, C., Liu, X., Xiong, Z., Liu, L., & Zhang, W. (2025). GNNDRP: Graph Neural Network With Multi-Task Learning for Drug Response Prediction. _IEEE Transactions on Computational Biology and Bioinformatics, 1_ – _9_ . https://doi.org/10.1109/ TCBBIO.2025.3548692 

- Li, M., Wang, Y., Zheng, R., Shi, X., Li, Y., Wu, F.-X., & Wang, J. (2021). DeepDSC: A Deep Learning Method to Predict Drug Sensitivity of Cancer Cell Lines. _IEEE/ACM Transactions on Computational Biology and Bioinformatics, 18_ (2), 575–582. https:// doi.org/10.1109/TCBB.2019.2919581 

   - Staunton, J. E., Slonim, D. K., Coller, H. A., Tamayo, P., Angelo, M. J., Park, J., Scherf, U., Lee, J. K., Reinhold, W. O., Weinstein, J. N., Mesirov, J. P., Lander, E. S., & Golub, T. R. (2001). Chemosensitivity prediction by transcriptional profiling. _Proceedings of the National Academy of Sciences, 98_ (19), 10787–10792. https://doi. org/10.1073/pnas.191368598 

- Li, Y., Guo, Z., Gao, X., & Wang, G. (2023). MMCL-CDR: Enhancing cancer drug response prediction with multi-omics and morphology images contrastive representation learning. _Bioinformatics, 39_ (12), Article btad734. https://doi.org/10.1093/ bioinformatics/btad734 

   - Su, R., Liu, X., Wei, L., & Zou, Q. (2019). DeepForest: A deep forest model to predict anticancer drug response. _Methods, 166_ , 91–102. https://doi.org/10.1016/j. ymeth.2019.02.009 

- Lin, C.-X., Guan, Y., & Li, H.-D. (2024). Artificial intelligence approaches for molecular representation in drug response prediction. _Current Opinion in Structural Biology, 84_ , Article 102747. https://doi.org/10.1016/j.sbi.2023.102747 

      - Sun, M., Zhao, S., Gilvary, C., Elemento, O., Zhou, J., & Wang, F. (2020). Graph convolutional networks for computational drug development and discovery. _Briefings in Bioinformatics, 21_ (3), 919–935. https://doi.org/10.1093/bib/bbz042 

      - Tao, W., Liu, Y., Lin, X., Song, B., & Zeng, X. (2023). DGCL: Prediction of multi-relational drug–gene interaction via Dynamic hyperGraph Contrastive Learning. _Briefings in_ 

      - Veliˇckovi _Bioinformatics, 24_ ´c, P., Cucurull, G., Casanova, A., Romero, A., Li(6), Article bbad371. https://doi.org/10.1093/bib/bbad371o, P., ` & Bengio, Y. (2018). Graph Attention Networks (No. arXiv:1710.10903). arXiv. doi: 10.48550/ arXiv.1710.10903. 

      - Wang, H., Lin, K., Zhang, Q., Shi, J., Song, X., Wu, J., Zhao, C., & He, K. (2024). HyperTMO: A trusted multi-omics integration framework based on hypergraph convolutional network for patient classification. _Bioinformatics, 40_ (4), Article btae159. https://doi.org/10.1093/bioinformatics/btae159 

      - Wang, L., Li, X., Zhang, L., & Gao, Q. (2017). SRMF: Improved anticancer drug response prediction in cell lines using matrix factorization with similarity regularization. _BMC Cancer, 17_ (1), 513. https://doi.org/10.1186/s12885-017-3500-5 

      - Wang, Y., Yu, X., Gu, Y., Li, W., Zhu, K., Chen, L., Tang, Y., & Liu, G. (2024). XGraphCDS: An explainable deep learning model for predicting drug sensitivity from gene pathways and chemical structures. _Computers in Biology and Medicine, 168_ , Article 107746. https://doi.org/10.1016/j.compbiomed.2023.107746 

- Liu, J., Guan, S., Zou, Q., Wu, H., Tiwari, P., & Ding, Y. (2024). AMDGT: Attention aware multi-modal fusion using a dual graph transformer for drug–disease associations prediction. _Knowledge-Based Systems, 284_ , Article 111329. https://doi.org/10.1016/ j.knosys.2023.111329 

- Liu, Q., Hu, Z., Jiang, R., & Zhou, M. (2020). DeepCDR: A hybrid graph convolutional network for predicting cancer drug response. Bioinformatics, 36(Supplement_2), i911–i918. doi: 10.1093/bioinformatics/btaa822. 

- Liu, X., Song, C., Huang, F., Fu, H., Xiao, W., & Zhang, W. (2022). GraphCDR: A graph neural network method with contrastive learning for cancer drug response prediction. _Briefings in Bioinformatics, 23_ (1), Article bbab457. https://doi.org/ 

   - 10.1093/bib/bbab457 

- Liu, Y., Tong, S., & Chen, Y. (2023). HMM-GDAN: Hybrid multi-view and multi-scale graph duplex-attention networks for drug response prediction in cancer. _Neural Networks, 167_ , 213–222. https://doi.org/10.1016/j.neunet.2023.08.036 

- van der Maaten, L., & Hinton, G. (2008). Visualizing Data using t-SNE. _Journal of Machine Learning Research, 9_ (86), 2579–2605. 

- Nguyen, G. T. T., Vu, H. D., & Le, D.-H. (2022). GraOmicDRP: Integrating Molecular Graph Data of Drugs and Multiple -Omic Data of Cell Lines for Drug Response Prediction. _IEEE/ACM Transactions on Computational Biology and Bioinformatics, 19_ (2), 710–717. https://doi.org/10.1109/TCBB.2021.3096960 

   - Xie, G.-B., Yu, J.-R., Lin, Z.-Y., Gu, G.-S., Chen, R.-B., Xu, H.-J., & Liu, Z.-G. (2024). SHGAE: Prediction of miRNA–disease associations based on strengthened hypergraph convolutional autoencoder. _Computational Biology and Chemistry, 108_ , Article 107992. https://doi.org/10.1016/j.compbiolchem.2023.107992 

   - Xu, M., Zhu, Z., Zhao, Y., He, K., Huang, Q., & Zhao, Y. (2024). RedCDR: Dual Relation Distillation for Cancer Drug Response Prediction. _IEEE/ACM Transactions on Computational Biology and Bioinformatics, 21_ (5), 1468–1479. https://doi.org/ 10.1109/TCBB.2024.3404262 

   - Yang, W., Soares, J., Greninger, P., Edelman, E. J., Lightfoot, H., Forbes, S., Bindal, N., Beare, D., Smith, J. A., Thompson, I. R., Ramaswamy, S., Futreal, P. A., Haber, D. A., Stratton, M. R., Benes, C., McDermott, U., & Garnett, M. J. (2012). GDSC: a resource for therapeutic biomarker discovery in cancer cells. Nucleic Acids Research, 41(D1), D955–D961. doi: 10.1093/nar/gks1111. 

   - Zhang, N., Wang, H., Fang, Y., Wang, J., Zheng, X., & Liu, X. S. (2015). Predicting Anticancer Drug Responses Using a Dual-Layer Integrated Cell Line-Drug Network Model. _PLOS Computational Biology, 11_ (9), Article e1004498. https://doi.org/ 10.1371/journal.pcbi.1004498 

- Nguyen, T., Nguyen, G. T. T., Nguyen, T., & Le, D.-H. (2022). GraphDRP:Graph Convolutional Networks for Drug Response Prediction. _IEEE/ACM Transactions on Computational Biology and Bioinformatics, 19_ (1), 146–154. https://doi.org/10.1109/ TCBB.2021.3060430 

- van den Oord, A., Li, Y., & Vinyals, O. (2019). _Representation Learning with Contrastive Predictive Coding, No. arXiv:1807.03748_ , arXiv. https://doi.org/10.48550/ arXiv.1807.03748 

- Park, B. J., Whichard, Z. L., & Corey, S. J. (2012). Dasatinib synergizes with both cytotoxic and signal transduction inhibitors in heterogeneous breast cancer cell lines—Lessons for design of combination targeted therapy. _Cancer Letters, 320_ (1), 104–110. https://doi.org/10.1016/j.canlet.2012.01.039 

- Partin, A., Brettin, T. S., Zhu, Y., Narykov, O., Clyde, A., Overbeek, J., & Stevens, R. L. (2023). Deep learning methods for drug response prediction in cancer: Predominant and emerging trends. _Frontiers in Medicine, 10_ , Article 1086097. https://doi.org/ 10.3389/fmed.2023.1086097 

- Peng, W., Chen, T., & Dai, W. (2022). MOFGCN: Predicting Drug Response Based on Multi-Omics Fusion and Graph Convolution. _IEEE Journal of Biomedical and Health Informatics, 26_ (3), 1384–1393. https://doi.org/10.1109/JBHI.2021.3102186 

   - Zhang, Y., Wei, Z., Yuan, Y., Li, C., & Huang, W. (2024). EquiPocket: An E(3)-Equivariant Geometric Graph Neural Network for Ligand Binding Site Prediction. _Forty-first International Conference on Machine Learning_ . 

   - Zhou, P., Wu, Z., Zeng, X., Wen, G., Ma, J., & Zhu, X. (2023). Totally Dynamic Hypergraph. _Neural Networks., 3_ , 2476–2483. https://doi.org/10.24963/ijcai.2023/ 275 

   - Zhu, J., Xia, Y., Qin, T., Zhou, W., Li, H., & Liu, T.-Y. (2021). Dual-view Molecule Pretraining (No. arXiv:2106.10234). arXiv. doi: 10.48550/arXiv.2106.10234. 

- Peng, W., Chen, T., Liu, H., Dai, W., Yu, N., & Lan, W. (2023). TSGCNN :Improving drug response prediction based on two-space graph convolution. _Computers in Biology and Medicine, 158_ , Article 106859. https://doi.org/10.1016/j. compbiomed.2023.106859 

- Peng, W., Lin, J., Dai, W., Chen, G., Fu, X., Liu, L., & Liu, L. (2024). HRLCDR: Hypergraph Representation Learning for Cancer Drug Response Prediction. In W. Peng, Z. Cai, & P. Skums (Eds.), Bioinformatics Research and Applications (Vol. 14955, pp. 339–349). Springer Nature Singapore. doi: 10.1007/978-981-97-5131-0_29. 

