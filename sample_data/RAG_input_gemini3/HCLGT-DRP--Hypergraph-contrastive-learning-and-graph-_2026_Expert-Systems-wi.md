Here is the contents of the PDF converted into a well-structured Markdown format.

# HCLGT-DRP: Hypergraph contrastive learning and graph transformer for drug response prediction

**Wen Zhang**, **Hang Qiu**\*
*School of Computer Science and Engineering, University of Electronic Science and Technology of China, Chengdu 611731, China*
*Big Data Research Center, University of Electronic Science and Technology of China, Chengdu 611731, China*

\* **Corresponding author:** qiuhang@uestc.edu.cn (H. Qiu)

---

**ARTICLE INFO**
*   **Journal:** Expert Systems With Applications
*   **Keywords:** Drug response prediction, Hypergraph learning, Graph transformer, Multi-omics, Contrastive learning

---

### ABSTRACT

Accurate drug response prediction (DRP) is crucial for personalized therapy. Recently, graph representation learning has demonstrated promising potential in DRP due to its robust expressive capability. However, existing graph-based methods still face three major issues: 1) failing to capture the high-order complex relations among cell lines, 2) not fully utilizing drug structure information, and 3) insufficiently leveraging cell line-drug association. To address these issues, a novel computational framework, termed HCLGT-DRP, is proposed based on hypergraph contrastive learning and graph transformer for predicting drug response. Specifically, we construct a hypergraph for each type of omics and introduce a hypergraph aggregation mechanism to optimize the hypergraph structure, enabling the capture of high-order relations within omics-specific hypergraphs. To explore interactions across multiple omics data, a hypergraph fusion approach based on a graph-level attention mechanism is proposed to integrate omics-specific hypergraphs into a unified one, enhancing the representation of complex multi-relational data. Moreover, a contrastive learning approach is employed to enhance the ability of representation learning across hypergraphs for multi-omics and heterogeneous graphs for cell line-drug association, obtaining the effective representations of cell lines. Furthermore, a graph transformer with molecular-specific attention is designed to learn drug representations, using the structural information within drug molecules. Extensive experiments conducted on two publicly available datasets show that HCLGT-DRP surpasses state-of-the-art methods across various DRP tasks. External validation on *in vivo* dataset further confirms its effectiveness. This study reveals the value of hypergraph structures in capturing high-order relations among cell lines while emphasizing the potential of sufficiently utilizing drug structure information and cell line-drug association to enhance the predictive performance.

---

## 1. Introduction

Cancer persists as a foremost contributor of death worldwide representing a serious threat to human health. Due to differences in genome profiles among cancer patients, individuals with the same type of cancer often exhibit varied responses to identical drug treatments, presenting significant challenges for therapy. Therefore, accurately predicting individual patient response to specific drug is essential for achieving personalized medicine, potentially improving therapeutic outcomes and reducing expenses.

Breakthroughs in high-throughput sequencing technologies, coupled with the establishment of preclinical anti-cancer drug datasets, such as the Genomics of Drug Sensitivity in Cancer (GDSC) and the Cancer Cell Line Encyclopedia (CCLE), have generated drug response data and comprehensive multi-omics profiles for cell lines, such as genomic, transcriptomic, epigenetic. The large public repository, PubChem, provides various chemical and structure information of drug molecules, such as molecular graphs, SMILES strings, and fingerprints. These data have substantially facilitated the adoption of deep learning (DL) methods in DRP. For example, MOLI employs distinct encoding sub-networks for single-omics data and leverages a classification sub-network to predict drug response. Min et al. integrated genomic features of cancer cell lines using a stacked deep autoencoder and combined them with chemical information of compounds to model drug sensitivity. However, traditional DL methods rely on handcrafted features or predefined descriptors, making them poorly suited for structured data, such as molecular data.

Over recent years, graph-based DL has garnered considerable attention in computational drug development owing to its robust capability to capture complex and interrelated relationships between various biological entities in a structured format. An increasing number of studies have adopted graph-based methods for DRP. For instance, Nguyen et al. extracted drug features from their graph representation using graph convolutional networks (GCN) and incorporated multi-omics data with convolutional neural networks (CNN) for predicting response values. Peng et al. designed a heterogeneous network that integrates cell line-drug similarities and associations, performed graph convolution to learn latent embeddings. Liu et al. predicted cancer drug response by constructing a graph neural network (GNN) using multi-omics data, drug chemical structures and known responses while incorporating contrastive learning for enhancing generalization.

Despite the significant progress made by graph-based approaches in DRP, there are still three major issues that need to be addressed.
1.  Existing graph-based methods primarily focus on pairwise correlations among nodes, leading to the aggregation of information only from neighboring nodes, while failing to capture high-order relations that necessitate considering intricate interactions among cell lines.
2.  Most current approaches for extracting drug features involve converting drugs’ SMILES strings into graph structures and simply utilizing GNN to learn drug representation. However, the structure of a drug molecule contains diverse types of structural information, such as functional groups and chemical bonds. The significance and interactions of these different types of information have not been sufficiently considered during the modeling process.
3.  Previous research has not fully utilized cell line-drug association, which can potentially provide valuable auxiliary support for DRP. Although several recent studies have attempted to address this limitation, they typically focus on modeling the interrelations between drugs and cell lines based on sensitive or resistant responses, neglecting the complementary information offered by both types of responses.

To tackle the above issues, we propose HCLGT-DRP, a novel computational framework based on hypergraph contrastive learning and graph transformer for DRP. Specifically, we first construct a hypergraph for each type of omics data and introduce a hypergraph aggregation mechanism to optimize structural information. To integrate multi-omics data, a hypergraph fusion method is proposed for capturing high-order relations across multiple omics. Then, we incorporate a cell line-drug association graph to provide supplementary information, while applying contrastive learning to obtain representations of cell lines. In addition, a graph transformer with molecular-specific attention is designed, which simultaneously considers both drug structure and feature information to learn drugs representations. Lastly, the cell line-drug response matrix is reconstructed by integrating cell lines and drugs representations using the linear correlation coefficient.

The main contributions can be summarized as follows:
*   We introduce a hypergraph aggregation mechanism to more accurately represent the high-order relations within the hypergraph structure of various types of omics data.
*   We propose a hypergraph fusion method to integrate omics-specific hypergraphs into a unified one, enhancing the representation of complex multi-relational data across multiple omics.
*   We design a graph transformer with molecular-specific attention to facilitate the extraction of more effective drug representations, improving graph representation learning ability.
*   Extensive experiments on two public datasets show that HCLGT-DRP outperforms ten representative baselines across various DRP tasks.

## 2. Related work

### 2.1. Graph-based drug response prediction

Existing graph-based methods for DRP are broadly divided into two primary categories based on differing graph construction strategies.

The first category involves abstracting cell lines or drugs into graph representations. Nguyen et al. represented drugs as molecular graphs, where atoms are treated as nodes and chemical bonds as edges, with their features representing the physicochemical properties of the atoms and the molecular structure. Additionally, cell lines were encoded as binary vectors representing genomic aberrations, learning their representations through convolutional layers and combining them for DRP. Liu et al. proposed a hybrid GCN that combines a uniform GCN with multiple subnetworks to automatically learn the latent representation of drug structures and assess their responses. However, these methods primarily focus on the representations of individual drugs or cell lines while neglecting their crucial interactions.

The second category concentrates on modeling the interactions between cell lines and drugs, with nodes representing drugs and cell lines, and edges denoting known responses. Peng et al. used two GCNs to simultaneously learn features of cell lines and drugs, incorporating interactions between nodes and their neighbors to enhance feature learning and improve DRP. A recently proposed model, named TSGCNN, introduced drug and cell line similarities in homogeneous nodes and employed a dual-space GCN to learn features from both homogeneous and heterogeneous neighbors, eventually predicting drug responses through the construction of drug-cell line association.

Graph transformer provides a novel neural network for graph-structured data. Unlike GCNs and graph attention networks (GAT), which employ fixed convolution and attention heads, graph transformer adapts attention to prioritize relevant node connections, and has increasingly been applied in the biomedical field. Chu et al. combined graph transformer and GAT-GCN to enhance drug representation, integrated multi-omics data using CNN, and reduced noise in transcriptomics data with KernelPCA before predicting IC50 values. Despite these advancements, existing graph-based models face challenges in entirely using the structural information of drug data and adequately addressing higher-order relationships between drugs and cell lines.

### 2.2. Hypergraph learning

Hypergraphs facilitate modeling relationships encompassing more than two entities simultaneously, unlike traditional graph structures that primarily focus on pairwise relations. In a hypergraph, an edge (a hyperedge) can connect multiple nodes, making it an ideal framework for representing multi-way interactions. Hypergraph learning has demonstrated tremendous potential across various biomedical applications. For instance, Wang et al. introduced HyperTMO, a multi-omics integration approach using hypergraph convolutional networks (HGCN), which employs hypergraph structures and evidence theory for patient classification. Peng et al. proposed HRLCDR, a computational method leveraging hypergraph representation learning to predict cancer drug response, which captures higher-order interactions through heterogeneous graph convolutions and hypergraph convolutions. However, the application of hypergraphs in DRP remains limited and their potential has yet to be fully explored and validated.

## 3. Methodology

### 3.1. Problem definition

In this study, drug response prediction is formulated as a supervised classification task. Given $m$ cell lines and $n$ drugs, the prediction task is to forecast the binary drug response outcome $R \in \{0, 1\}^{m \times n}$. Cell lines are characterized by multi-omics profiles, including gene expression (gne), somatic mutation (mu), and copy number variation (cnv). Drugs are represented as canonical SMILES format. In the 2D response matrix $R \in \{0, 1\}^{m \times n}$, every entry $r_{ij} \in R^{m \times n}$ represents the response of the $i$-th cell line to the $j$-th drug, where $r_{ij} = 1$ denotes the $i$-th cell line is sensitive to the $j$-th drug and $r_{ij} = 0$ denotes the $i$-th cell line is resistant or unknown to the $j$-th drug.

### 3.2. Overview of HCLGT-DRP

The overall framework of HCLGT-DRP is depicted in Fig. 1, addressing DRP in three steps.
1.  **Cell line representation learning** incorporates hypergraph representation learning for multi-omics profiles of cell lines along with graph representation learning for cell line-drug association to capture high-order relationships among various omics data, obtaining high-quality representations of cell lines.
2.  **Drug representation learning** employs a graph transformer with molecular-specific attention that explores both the drug molecular graph structures and atomic distances to learn more effective drug representations.
3.  **Drug response prediction** calculates the linear correlation coefficients between the ultimate representations of cell lines and drugs to reconstruct the cell line-drug response matrix, predicting whether cell lines exhibit sensitivity or resistance to drugs.

### 3.3. Cell line representation learning

#### 3.3.1. Hypergraph construction for omics data

Based on the idea that similar cell lines tend to exhibit similar drug sensitivity, we construct a hypergraph for single-omics data by utilizing cell line similarity and known drug response to explore high-order relationships of cell lines. The following formula calculates the single-omics similarity firstly:

$$
S_{ij} = \begin{cases} 
e^{-\frac{\|X_i - X_j\|^2}{2\epsilon^2}} & j \in T_i \\
0 & j \notin T_i 
\end{cases}
\tag{1}
$$

where $X_i$ is the Gaussian-regularized omics expression values of $i$-th cell line. $T_i$ is the set of top $T$ cell lines that are most similar to $i$-th cell line, with $T$ fixed at 10 determined through grid search. The scale parameter $\epsilon$ is set to 3.

Inspired by recent works, we obtain high-order similarity matrix $A$ within single omics:

$$ A_1 = (S \cdot S) \odot S \tag{2} $$
$$ A_2 = (R \cdot R^T) \odot S \tag{3} $$
$$ A_3 = (S \cdot R^T) \cdot (S \cdot R^T)^T \tag{4} $$
$$ A = A_1 + A_2 + A_3 \tag{5} $$

where $R$ is the drug response matrix. $\odot$ is the element-wise product. $A_1$ captures the similarity between cell lines, $A_2$ reflects the similarity in drug responses among similar cell lines, and $A_3$ represents an indirect correlation of similar cell lines. Thus, $A$ captures the higher-order similarities between cell lines. Then, we construct a $k$-uniform hypergraph using the K-Nearest Neighbors (KNN) algorithm. Specifically, each cell line is represented as a vertex. For each vertex, its top-K nearest neighbors are grouped into a hyperedge based on high-order similarity. $K$ is set to 10. The structure of a hypergraph can be defined by its incidence matrix $H$, which can be denoted as follows:

$$
H(v, e) = \begin{cases} 
1 & \text{if } v \in e \\
0 & \text{otherwise} 
\end{cases}
\tag{6}
$$

The vertex degree matrix $D_v$ is a diagonal matrix, which defined as follows:

$$ D_v(i, i) = \sum_{e \in E} H(i, e) \tag{7} $$

Similarly, the hyperedge degree matrix $D_e$ is defined as follow:

$$ D_e(i, i) = \sum_{v \in V} H(v, i) \tag{8} $$

The raw omics data is processed through 1D convolution to serve as the initial node features $X$.

As the contribution of different nodes and hyperedges to the final representations varies, we introduce the **Hypergraph Aggregation (HGA)** mechanism to optimize the hypergraph structure within each omics. Given $H = (E = \{e_1, e_2, ...\}, V = \{v_1, v_2, ...\})$, the representation of the hyperedge $e_i$ can be formulated as follows:

$$ e_i = \text{avg}\left( \sum_{v_j \in N(e_i)} v_j \right) \tag{9} $$

where avg is the averaging operator $\text{avg}(x) = \frac{1}{M}\sum_{i=1}^M x_i$ and $M$ refers to the number of neighboring hyperedges of node $v_i$. $N(e_i)$ is the neighboring nodes connected by $e_i$. We employ a hyperedge attention for hyperedge representations $E = \{e_1, e_2, e_3, ....\}$. Three separate linear projections are performed to the hyperedge representations to get queries(Q), key(K), Value(V) by the hyperedge representations:

$$ Y = \text{softmax}\left( \frac{QK^T}{\sqrt{D_K}} \right) V \tag{10} $$

where $D_k$ is the dimension of $Q$ and $K$ vectors. $Y$ is the updated hyperedge representations.

The interaction between each node $v_i \in V$ and the relevant hyperedges is captured, which can be expressed as follows:

$$ H'_{ij} = \frac{\exp(\text{LeakyReLU}(\text{MLP}(\text{Concat}[v_i, e_j])))}{\sum_{e_s \in N(v_i)}\exp(\text{LeakyReLU}(\text{MLP}(\text{Concat}[v_i, e_s]))} \tag{11} $$

where $\text{Concat}[v_i, e_j]$ is the concatenation of the representation vector of $v_i$ and its associated hyperedges $e_j$. $N(v_i)$ is the neighboring hyperedges connected to $v_i$. MLP(·) refers to the multi-layer perceptron. LeakyReLU(·) is the activation function. $H'_{ij}$ denotes the attention weight between node $v_i$ and hyperedge $e_j$. Leveraging the normalized Laplacian operator, we apply hypergraph convolution operation as follows:

$$ X^{(k)} = \text{LeakyReLU}\left( D_v^{-1/2} (H') D_e^{-1} (H')^T D_v^{-1/2} X^{(k-1)} \theta \right) \tag{12} $$

where $X^{(k)}$ is the updated node representations at the $k$-th layer and $X^{(0)} = X$. $k$ controls propagation steps. $D_e$ and $D_v$ are diagonal matrices representing the degrees of hyperedges and nodes, respectively. $H'$ is the weighted incidence matrix and $\theta$ is the learnable weight matrix.

#### 3.3.2. Multi-omics hypergraph fusion

To explore the relationships across different omics data, we fuse multiple omics-specific hypergraphs into a unified one. A graph-level attention mechanism is introduced to integrate the significance of single-omics hypergraphs.

Our method incorporates three omics types: gene expressions, somatic mutations and copy number variations. First, let $X' = \text{Concat}[H'_{\text{gne}}, H'_{\text{mu}}, H'_{\text{cnv}}]$ be the concatenation of nodes' representations after applying the HGA within three omics. Then, we use a set of parameter vectors $z = \{z_{\text{gne}}, z_{\text{mu}}, z_{\text{cnv}}\}$ to generate the omics weights.

$$ \alpha'_i = \text{avg}(X' z_i + b) \tag{13} $$

where $i \in \{\text{gne}, \text{mu}, \text{cnv}\}$ and $b$ is the bias. The graph-level attention coefficient is normalized as follows:

$$ \alpha_i = \frac{\exp(\alpha'_i)}{\exp(\alpha'_{\text{gne}}) + \exp(\alpha'_{\text{mu}}) + \exp(\alpha'_{\text{cnv}})} \tag{14} $$

The graph-level attention weight can be denoted as $\alpha = [\alpha_{\text{gne}}, \alpha_{\text{mu}}, \alpha_{\text{cnv}}]$. Hence, the fused node representation across three omics is calculated through a weighted combination as follows:

$$ X^* = \text{READOUT}\left( \text{MLP}(\alpha_{\text{gne}} \cdot H'_{\text{gne}} + \alpha_{\text{mu}} \cdot H'_{\text{mu}} + \alpha_{\text{cnv}} \cdot H'_{\text{cnv}}) \right) \tag{15} $$

where READOUT is specified as concatenation by row vectors.

During the hyperedges fusion, we focus on the potential similarities between hyperedges from different omics. Specifically, some sub-relations can appear in multiple omics and result in the same hyperedge connections, referring to shared hyperedges.

$$ E_{\text{shared}} = E_{\text{gne}} \cap E_{\text{mu}} \cap E_{\text{cnv}} \tag{16} $$

where $E_{\text{shared}}$ denotes the set of hyperedges that are commonly shared across the three single-omics hypergraphs. We apply the graph-level attention mechanism for these shared hyperedges to fuse cross-omics hyperedges representations.

$$ Y^*_{\text{shared}} = \text{READOUT}\left( \text{MLP}(\alpha_{\text{gne}} \cdot E'_{\text{gne}} + \alpha_{\text{mu}} \cdot E'_{\text{mu}} + \alpha_{\text{cnv}} \cdot E'_{\text{cnv}}) \right) \tag{17} $$

Beyond the shared hyperedges, non-shared hyperedges represent unique connection patterns specific to individual hypergraphs. These unique hyperedges can reveal distinct interactions within particular omics.

$$ E_{\text{unique}} = (E_{\text{gne}} \cup E_{\text{mu}} \cup E_{\text{cnv}}) \setminus E_{\text{shared}} \tag{18} $$

where $E_{\text{unique}}$ denotes the set of hyperedges that are exclusive to a single omics-specific hypergraph and are not shared across the three omics. The representations of the unique hyperedges $Y^*_{\text{unique}}$ are preserved as computed in their respective original omics-specific hypergraphs. Thereby, we obtain all hyperedges $E_{\text{fused}} = E_{\text{shared}} \cup E_{\text{unique}}$ and their representations $Y_{\text{fused}} = \text{Concat}[Y^*_{\text{shared}}, Y^*_{\text{unique}}]$ in the fused hypergraph. The fused hypergraph is first processed through HGA to obtain the final hypergraph weighted incidence matrix $H^*$. Then a hypergraph convolutional layer is employed to learn the final representations of cell lines as follows:

$$ X_{\text{final}} = \text{softmax}(D_v^{-1/2} (H^*) D_e^{-1} (H^*)^T D_v^{-1/2} X^* \Theta^*) \tag{19} $$

where $\Theta^*$ is the parameter matrix. $X_{\text{final}}$ represents the final cell lines representations through hypergraph learning.

#### 3.3.3. Cell line-drug association graph learning

Previous studies have overlooked the valuable information embedded in known drug responses. We construct a response matrix based on their sensitivity and resistance as follows:

$$
R_{ij} = \begin{cases} 
1, & c_i \text{ is sensitive to } d_j \\
0, & c_i \text{ is resistant to } d_j 
\end{cases}
\tag{20}
$$

where $R_{ij} \in R^{m \times n}$. Specifically, the known cell line-drug association is represented as a heterogeneous graph, where nodes represent drugs and cell lines, and edges indicate known associations. The node representations, symbolized as $X = \begin{bmatrix} X^C \\ X^D \end{bmatrix}$, are trainable vectors initialized randomly. We integrate both sensitive and resistant response information to a graph structure, adjusting edge weights to consider both types of responses. The weight matrix $A$ can be described as follows:

$$
A_{ij} = \begin{cases} 
\alpha R_{ij} & \text{if } R_{ij} = 1 \\
\beta (1 - R_{ij}) & \text{if } R_{ij} = 0 \\
0 & \text{otherwise} 
\end{cases}
\tag{21}
$$

where $\alpha$ and $\beta$ are the weight for sensitive and resistant edges, respectively, and satisfy $\alpha > \beta$. The representation of each cell line node is updated iteratively through graph convolution layers. The $(l + 1)$-th layer output of the association graph can be represented as follows:

$$ H^{(l+1)} = \text{LeakyReLU}(D^{-1/2} A D^{-1/2} H^{(l)} W^{(l)}) \tag{22} $$

where $D$ is a diagonal degree matrix of the graph, and $H^{(0)} = X$.

#### 3.3.4. Contrastive learning

To preserve both the cell line features derived from hypergraph learning and association graph learning, we adopt a hypergraph contrastive learning approach. Specifically, for the $i$-th cell line, two representations are generated: one from hypergraph learning process denoted as $u_i$ and another from association graph learning process denoted as $v_i$. These two representations form a positive pair and representations corresponding to different cell lines are treated as negative pairs. We apply InfoNCE to enhance positive pair similarities while suppressing negative pair similarities.

$$ \mathcal{L}_{\text{HGF}}(u_i, v_i) = - \sum_{i=1}^m \log \frac{\exp(\text{sim}(u_i, v_i)/\tau)}{\exp(\text{sim}(u_i, v_i)/\tau) + \sum_{k \neq i}\exp(\text{sim}(u_i, u_k)/\tau) + \sum_{k \neq i}\exp(\text{sim}(u_i, v_k)/\tau)} \tag{23} $$

where $\text{sim}(\cdot)$ is the cosine similarity. $\tau$ is set to 0.5. Since the two views are symmetric, the loss of the association graph learning can be defined as follows:

$$ \mathcal{L}_{\text{AGF}}(v_i, u_i) = - \sum_{i=1}^m \log \frac{\exp(\text{sim}(v_i, u_i)/\tau)}{\exp(\text{sim}(v_i, u_i)/\tau) + \sum_{k \neq i}\exp(\text{sim}(v_i, v_k)/\tau) + \sum_{k \neq i}\exp(\text{sim}(v_i, u_k)/\tau)} \tag{24} $$

The overall contrastive loss function is as follows:

$$ \mathcal{L}_{cl} = \lambda \mathcal{L}_{\text{HGF}} + (1 - \lambda) \mathcal{L}_{\text{AGF}} \tag{25} $$

where $\lambda$ is a hyper-parameter balancing the contributions.

### 3.4. Drug molecular representation learning

The original drug SMILES string is converted into a molecular graph. An enhanced graph transformer is proposed, which incorporates the structural information of the molecules. The self-attention mechanism is improved by integrating the molecular graph structure and atomic distance.

Let $A$ denote the adjacency matrix of the drug molecular graph. Let $Dist$ represent the inter-atomic distance matrix obtained using RDKit. The detailed process for updating representations in the $l$-th layer is as follows:

$$ Q^{k,l}_{ij} = Q^{k,l}\text{Norm}(h^l_i), \quad K^{k,l}_{ij} = K^{k,l}\text{Norm}(h^l_j), \quad V^{k,l}_{ij} = V^{k,l}\text{Norm}(h^l_j) \tag{26} $$
$$ E^{k,l}_{ij} = E^{k,l}\text{Norm}(e^l_{ij}) \tag{27} $$
$$ w^{k,l}_{ij} = \text{softmax}_j \left( \left( \frac{Q^{k,l}_{ij} h^l_i \cdot K^{k,l}_{ij} h^l_j}{\sqrt{D_k}} + Dist_{ij} + A_{ij} \right) \cdot E^{k,l}_{ij} e^l_{ij} \right) \tag{28} $$
$$ \tilde{h}^{l+1}_i = h^l_i + O^l_h \left( \text{Concat}_{k=1}^H \left( \sum_{j \in N_i} w^{k,l}_{ij} V^{k,l}_{ij} h^l_j \right) \right) \tag{29} $$
$$ \tilde{e}^{l+1}_{ij} = e^l_{ij} + O^l_e \left( \text{Concat}_{k=1}^H \left( w^{k,l}_{ij} \right) \right) \tag{30} $$

where $Q, K, V, E, O_h, O_e$ are linear layer parameters. $H$ indicates attention heads. $\tilde{h}^{l+1}_i$ and $\tilde{e}^{l+1}_{ij}$ are passed to feed forward networks.

### 3.5. Drug response prediction

The linear correlation coefficient is utilized as a decoder to reconstruct the drug response matrix.

$$ \text{Corr}\left(h^c_i, h^d_j\right) = \frac{(h^c_i - \mu^c_i)(h^d_j - \mu^d_j)^T}{\sqrt{(h^c_i - \mu^c_i)(h^c_i - \mu^c_i)^T} \sqrt{(h^d_j - \mu^d_j)(h^d_j - \mu^d_j)^T}} \tag{31} $$

where $h^c_i$ and $h^d_j$ are the final representations of the $i$-th cell line and the $j$-th drug, respectively. Then, the output is activated:

$$ \varphi(h) = \frac{e^{-\alpha h}}{1 + e^{-\alpha h}} \tag{32} $$

The reconstruction of the association matrix $R^*$ is performed by $R^* = \varphi(\text{Corr}(h^c, h^d))$. The loss function is:

$$ \mathcal{L}(R, R^*) = - \frac{1}{m \times n} \sum_{i, j} M_{ij} [R_{ij} \log(R^*_{ij}) + (1 - R_{ij}) \log(1 - R^*_{ij})] \tag{34} $$

where $M$ is a binary indicator matrix for existing responses.

---

## 4. Experimental settings

### 4.1. Datasets

To assess HCLGT-DRP, experiments are conducted on GDSC and CCLE datasets. Preprocessing follows MOFGCN/MOLI strategies. Cell line-drug response matrices are binary. External validation is conducted using the Cancer Genome Atlas (TCGA) dataset, mapping "Complete Response" and "Partial Response" to sensitive.

**Table 1: A summary of the statistics for three datasets.**
| Dataset | Drug | Cell Line | Sensitive Sample | Resistant Sample |
| :--- | :--- | :--- | :--- | :--- |
| GDSC | 228 | 962 | 20,851 | 156,512 |
| CCLE | 24 | 436 | 1,696 | 8,768 |
| TCGA | 22 | 403 | 201 | 229 |

### 4.2. Baseline methods
We compare HCLGT-DRP with ten state-of-the-art baselines: **SRMF**, **MOLI**, **DeepForest**, **DeepCDR**, **GraOmicDRP**, **MOFGCN**, **GraphDRP**, **GraphCDR**, **DGCL**, and **RedCDR**.

### 4.3. Experimental design
*   **Test 1:** Random zeroing test (Missing response prediction).
*   **Test 2:** New cell line or drug prediction (Blinding rows/columns).
*   **Test 3:** Single drug prediction.
*   **Test 4:** Ablation studies.
*   **Test 5:** Visualization analysis (t-SNE).
*   **Test 6:** Hyper-parameters sensitivity analysis.
*   **Test 7:** External validation on *in vivo* data (TCGA).
*   **Test 8:** Case study on unknown responses.

### 4.4. Evaluation metrics
AUC, Accuracy (ACC), Precision, and F1 Score (F1).

---

## 5. Results and discussions

### 5.1. Randomly zeroing cross-validation (Test 1)
We randomly remove a specified proportion of known responses. A five-fold cross-validation is applied.

**Table 2: Performance of different methods under randomly zeroing cross-validation on two datasets. The best and second-best results are highlighted in bold and underlined, respectively.**

| Dataset | Model | AUC | ACC | Precision | F1 Score |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **GDSC** | SRMF | $0.6572 \pm 4 \times 10^{-4}$ | $0.5691 \pm 2 \times 10^{-4}$ | $0.5309 \pm 4 \times 10^{-4}$ | $0.6718 \pm 2 \times 10^{-4}$ |
| | MOLI | $0.7244 \pm 1 \times 10^{-4}$ | $0.6547 \pm 4 \times 10^{-4}$ | $0.6219 \pm 3 \times 10^{-4}$ | $0.6981 \pm 7 \times 10^{-5}$ |
| | DeepForest | $0.7292 \pm 3 \times 10^{-4}$ | $0.6503 \pm 1 \times 10^{-4}$ | $0.6217 \pm 2 \times 10^{-4}$ | $0.6894 \pm 4 \times 10^{-5}$ |
| | DeepCDR | $0.7649 \pm 4 \times 10^{-5}$ | $0.7061 \pm 5 \times 10^{-4}$ | $0.6896 \pm 6 \times 10^{-4}$ | $0.7307 \pm 2 \times 10^{-5}$ |
| | GraOmicDRP | $0.7531 \pm 1 \times 10^{-5}$ | $0.6609 \pm 2 \times 10^{-5}$ | $0.6394 \pm 4 \times 10^{-5}$ | $0.7104 \pm 4 \times 10^{-5}$ |
| | MOFGCN | $0.8665 \pm 3 \times 10^{-6}$ | $0.7768 \pm 1 \times 10^{-5}$ | $0.7473 \pm 4 \times 10^{-5}$ | $0.7902 \pm 2 \times 10^{-5}$ |
| | GraphDRP | $0.7764 \pm 2 \times 10^{-5}$ | $0.6829 \pm 4 \times 10^{-5}$ | $0.6513 \pm 2 \times 10^{-5}$ | $0.7609 \pm 3 \times 10^{-5}$ |
| | GraphCDR | $0.8143 \pm 6 \times 10^{-4}$ | $0.7088 \pm 2 \times 10^{-3}$ | $0.6813 \pm 1 \times 10^{-3}$ | $0.7686 \pm 5 \times 10^{-3}$ |
| | DGCL | $0.7935 \pm 3 \times 10^{-6}$ | $0.7413 \pm 4 \times 10^{-6}$ | $0.7393 \pm 1 \times 10^{-5}$ | $0.7716 \pm 3 \times 10^{-6}$ |
| | RedCDR | $\underline{0.8692 \pm 1 \times 10^{-5}}$ | $\underline{0.7804 \pm 6 \times 10^{-5}}$ | $\underline{0.7660 \pm 4 \times 10^{-5}}$ | $\underline{0.7994 \pm 6 \times 10^{-5}}$ |
| | **HCLGT-DRP** | $\textbf{0.8796} \pm \textbf{4} \times \textbf{10}^{-5}$ | $\textbf{0.8034} \pm \textbf{2} \times \textbf{10}^{-5}$ | $\textbf{0.7961} \pm \textbf{3} \times \textbf{10}^{-5}$ | $\textbf{0.8317} \pm \textbf{4} \times \textbf{10}^{-5}$ |
| **CCLE** | SRMF | $0.7661 \pm 5 \times 10^{-5}$ | $0.6797 \pm 3 \times 10^{-5}$ | $0.6213 \pm 5 \times 10^{-5}$ | $0.7432 \pm 1 \times 10^{-5}$ |
| | MOLI | $0.7863 \pm 1 \times 10^{-4}$ | $0.7059 \pm 5 \times 10^{-4}$ | $0.6953 \pm 3 \times 10^{-4}$ | $0.7459 \pm 3 \times 10^{-4}$ |
| | DeepForest | $0.7106 \pm 2 \times 10^{-4}$ | $0.6581 \pm 3 \times 10^{-4}$ | $0.6414 \pm 1 \times 10^{-4}$ | $0.6900 \pm 2 \times 10^{-4}$ |
| | DeepCDR | $0.8029 \pm 2 \times 10^{-4}$ | $0.7667 \pm 1 \times 10^{-4}$ | $0.7590 \pm 3 \times 10^{-4}$ | $0.7712 \pm 3 \times 10^{-4}$ |
| | GraOmicDRP | $0.7280 \pm 5 \times 10^{-5}$ | $0.6741 \pm 5 \times 10^{-5}$ | $0.6248 \pm 4 \times 10^{-5}$ | $0.6740 \pm 3 \times 10^{-5}$ |
| | MOFGCN | $0.8603 \pm 2 \times 10^{-4}$ | $0.7614 \pm 2 \times 10^{-4}$ | $0.7695 \pm 5 \times 10^{-4}$ | $0.7936 \pm 1 \times 10^{-4}$ |
| | GraphDRP | $0.7821 \pm 6 \times 10^{-4}$ | $0.7048 \pm 1 \times 10^{-5}$ | $0.6817 \pm 2 \times 10^{-5}$ | $0.7506 \pm 2 \times 10^{-5}$ |
| | GraphCDR | $0.8442 \pm 3 \times 10^{-5}$ | $0.7762 \pm 2 \times 10^{-5}$ | $0.7705 \pm 2 \times 10^{-5}$ | $0.7894 \pm 1 \times 10^{-5}$ |
| | DGCL | $0.7897 \pm 2 \times 10^{-6}$ | $0.7517 \pm 4 \times 10^{-6}$ | $0.7501 \pm 5 \times 10^{-5}$ | $0.7769 \pm 1 \times 10^{-6}$ |
| | RedCDR | $\underline{0.8453 \pm 2 \times 10^{-5}}$ | $\underline{0.7761 \pm 4 \times 10^{-5}}$ | $\underline{0.7747 \pm 3 \times 10^{-5}}$ | $\underline{0.7958 \pm 3 \times 10^{-5}}$ |
| | **HCLGT-DRP** | $\textbf{0.8703} \pm \textbf{1} \times \textbf{10}^{-5}$ | $\textbf{0.8046} \pm \textbf{3} \times \textbf{10}^{-5}$ | $\textbf{0.7854} \pm \textbf{3} \times \textbf{10}^{-5}$ | $\textbf{0.8103} \pm \textbf{2} \times \textbf{10}^{-5}$ |

Table 3 presents a comparison of model complexity. HCLGT-DRP has slightly higher complexity but remains within a practical range.

**Table 3: Comparison of model complexity.**
| Dataset | Model | Avg training time per epoch (ms) | Avg inference time (ms) | Memory usage (GB) |
| :--- | :--- | :--- | :--- | :--- |
| **GDSC** | RedCDR | 364.57 | 2.70 | 2.01 |
| | HCLGT-DRP | 558.17 | 3.83 | 2.89 |
| **CCLE** | RedCDR | 197.32 | 2.01 | 1.70 |
| | HCLGT-DRP | 278.15 | 2.79 | 1.97 |

### 5.2. Predicting response for a new drug or a new cell line (Test 2)

**Table 4: Performance in predicting response for a new cell line or a new drug.**
*(Selected results summarized, HCLGT-DRP is consistently best or second best)*

*   **GDSC (New cell line):** HCLGT-DRP achieves AUC **0.8017**, ACC **0.7883**. RedCDR is second best.
*   **GDSC (New drug):** HCLGT-DRP achieves AUC **0.7996**, ACC **0.7503**. RedCDR is second best.
*   **CCLE (New cell line):** HCLGT-DRP achieves AUC **0.8850**, ACC **0.8709**. Top performer.
*   **CCLE (New drug):** HCLGT-DRP achieves ACC **0.7029**, F1 **0.7312**. Second in AUC (0.7363) to GraphCDR (0.7514).

### 5.3. Predicting a single drug response (Test 3)

**Table 5: Performance for predicting a single drug response.**
*   **GDSC:** HCLGT-DRP achieves AUC **0.8677**, F1 **0.8483**.
*   **CCLE:** HCLGT-DRP achieves AUC **0.8603**, F1 **0.8560**.

### 5.4. Ablation studies (Test 4)
We compare six variants of HCLGT-DRP: w/o HRL, w/o HGA, w/o HF, w/o ARL, w/o MSA, and different fusion strategies (-concat, -add, -atten).

**Table 6: Results of ablation studies.**
*   HCLGT-DRP consistently outperforms all variants (w/o HRL, w/o HGA, etc.) across GDSC and CCLE datasets with statistical significance ($p < 0.05$).
*   This confirms the contribution of each component: hypergraph structure, aggregation, fusion, association graph, and molecular-specific attention.

### 5.5. Visualization of feature representation (Test 5)
t-SNE visualization (Fig. 6) shows HCLGT-DRP achieves better intra-class compactness and inter-class separability compared to MOFGCN, GraphCDR, and RedCDR.

### 5.6. Influence of key hyper-parameters (Test 6)
*   **Learning rate ($lr$):** Optimal at 1e-3.
*   **Top-K neighbors ($K$):** Optimal at 10.
*   **Walk step size ($k$):** Optimal at 5.
*   **Balance parameter ($\lambda$):** Optimal at 0.8.

### 5.7. External validation on *in vivo* data (Test 7)
Models trained on GDSC (*in vitro*) were tested on TCGA (*in vivo*).

**Table 7: Performance on TCGA dataset.**
| Model | AUC | ACC | Precision | F1 Score |
| :--- | :--- | :--- | :--- | :--- |
| DeepCDR | 0.6421 | 0.5863 | 0.5730 | 0.6617 |
| GraphCDR | 0.6635 | 0.6431 | 0.6139 | 0.7079 |
| RedCDR | 0.6638 | 0.6236 | 0.5871 | 0.6940 |
| **HCLGT-DRP** | **0.7029** | **0.6342** | **0.6266** | **0.7283** |

### 5.8. Case study on unknown responses (Test 8)
HCLGT-DRP was used to predict unknown responses for Dasatinib and GSK690693.

**Table 8: Top 10 predicted sensitive cell lines.**
*   **Dasatinib:** MCF-7, SW982, SW-1710, etc. (Literature validates MCF-7, HEY, etc.)
*   **GSK690693:** GA-10, RCH-ACV, REH, etc. (Literature validates RCH-ACV, REH, etc.)

---

## 6. Conclusions

In this study, we propose a novel model named HCLGT-DRP for predicting drug response. By leveraging hypergraph structures to model high-order relationships within single-omics data of cell lines, incorporating cell line-drug association and utilizing an enhanced graph transformer, HCLGT-DRP effectively addresses the limitations of existing approaches. Extensive experiments on two publicly available datasets and external validation on *in vivo* dataset showcase that HCLGT-DRP outperforms ten outstanding baselines across various DRP tasks, highlighting its great potential for drug response prediction.

### Acknowledgments
This work was supported by the National Science and Technology Major Project of China, the National Natural Science Foundation of China, and other key research programs. Code is available at github.com/wenz-uestc/HCLGT-DRP.