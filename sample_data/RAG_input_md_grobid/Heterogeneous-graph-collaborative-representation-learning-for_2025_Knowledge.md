# Heterogeneous graph collaborative representation learning for drug-related microbe prediction with attentive fusion and reciprocal distillation
Yanbu Guo
Quanming Guo
Shengli Song
Yihan Wang
Jinde Cao

College of Software Engineering
Zhengzhou University of Light Industry

450001
Zhengzhou
China, College of Software Engineering
Zhengzhou University of Light Industry

450001
Zhengzhou
China, College of Software Engineering
Zhengzhou University of Light Industry

450001
Zhengzhou
China, College of Software Engineering
Zhengzhou University of Light Industry

450001
Zhengzhou
China, School of Mathematics
Southeast University

211189
Nanjing
China, Purple Mountain Laboratories

211111
Nanjing
China, School of Mathematics
Southeast University

211189
Nanjing
China

Publishd on September 25, 2025

Microbes are microorganisms with biological molecules and have significant therapeutic potential for treating diseases, underscoring the need for computational methods to screen microbes targeting disease-associated drugs.However, the computational methods often consider node embedding or structure features between microbes and drugs, and have a severe class imbalance problem inherent in sparse association data.In this work, we proposed a heterogeneous graph collaborative representation learning model that combines the merits of attentive fusion and reciprocal distillation for drug-related microbe prediction.First, we constructed the heterogeneous biological information and meta-path-induced graphs of microbes and drugs.Then, a topological structure feature encoder is devised to extract complex topological and semantic interaction patterns from heterogeneous biological graphs with microbes and drugs, while an efficient transformer concurrently extracts discriminative semantic and structural information based on the graph position information of nodes.Next, a reciprocal distillation schema is developed to mitigate the adverse effects of the data imbalance problem, and enable the distribution consistency of the model between topological and semantic information extraction.Moreover, we devised a dual collaborative feature fusion schema that combines graph topological and dual metapath-based semantic features to obtain the discriminative features of microbes and drugs.Through reciprocal distillation, an efficient optimization function focuses on hard-to-classify samples of drug-related microbes via discriminative features.Extensive experiments demonstrate that our model could deal with the association sparsity problem and extract more semantics and structure.Meanwhile, case studies indicate that our model could discover reliable candidate microbes associated with a special drug.

### Introduction
Microbe communities are composed of bacteria, archaea, and eukaryotes, and often produce essential vitamins, facilitate metabolism, and protect against invasion from pathogens.The occurrence of diseases [1] is closely related to the microbial community of the human body, and microorganisms influence tumorigenesis and metastasis [2].The increasing studies of abnormal microbial responses to various drugs highlight the potential of the microbes as valuable diagnostic markers and therapeutic targets.However, discovering the drug-related microbes [3] is time-consuming and labour-intensive through biological wet experiments, and currently, computational methods [4] often consider node embedding or structure features between microbes and drugs.Consequently, exploring efficient methods is an urgent need to discover the potential association of microbes and drugs for academia and industry.

In recent years, researchers have developed various computational methods to screen drug-microbe association information, which mainly includes microbe and drug-based computational methods [5][6][7][8] and microbe, disease, and drug-based computational methods [9][10][11][12].The main differences of the above methods are that microbe, disease, and drug-based methods consider disease data as additional contextual features for accurately mining microbe-drug association information.Besides, current drug-associated microbe prediction methods [13][14][15] fail to sufficiently exploit the topology and position information, and rely solely on association matrices to extract features of drugs and microbes, and known microbe-drug associations are reliant on microbe and drug similarities.In practice, a significant amount of drug-related data has heterogeneity and long-distance correlations of multiple types of nodes and connections, and different node features have unequal dimensions and scales, and each node has a distinct structural importance.Although these methods have demonstrated remarkable performance for drug-microbe association prediction, there is still room to enhance the association mining performance for the features of microbes and drugs.Inspired by the successful applications [16,17], we injected some information about the relative or absolute position of the nodes in the graph to make use of the node order of the graph.

Graph neural networks have been applied into various fields such as polyadenylation signals [18,19], translation initiation sites [20] and miRNA-disease associations [21], and graph contrastive learning [8,13] has shown great advantages for extracting important features of drugs, microbe and drug nodes, but it fails to fully capture the complex structural information of heterogeneous biological graphs.Moreover, the performance of the contrastive learning-based models is often hampered by the severe data sparsity and class imbalance from known datasets of drug-microbe associations.Thus, how to select truly informative negative samples [13] remains a significant challenge in drug-related microbe prediction.The prediction efficacy of drug-related microbes crucially relies on the biological graph construction of positive and negative sample pairs [8,13,22], and the unobserved interactions of microbes and drugs are often treated as negative samples for microbe-drug association prediction.However, such unobserved drug-microbe pairs often reflect a lack of experimental investigation in sparse biological datasets rather than true non-interactions between microbes and drugs, leading to false negatives that can mislead training [22].

Besides, recent advances have shown promise in other biological domains such as Transformer-based models [13,23,24] and knowledge distillation techniques [25,26].However, the direct application to heterogeneous drug-microbe graphs is challenging.Transformer-based models, originally designed for sequential data like text, have difficulty effectively capturing the complex, non-Euclidean topology of biological networks.Their standard positional embeddings do not adequately represent the relative structural importance of nodes, and their uniform attention mechanisms do not adapt to the different scales of information (from local neighbor nodes to global structures) captured across graph layers.Similarly, while knowledge distillation can improve model robustness, existing methods primarily focus on teacher-student frameworks and have not been tailored to address the unique challenges of drug-microbe prediction, such as high data sparsity, the need for a framework that learns without reliable negative samples, and the fundamental challenge of learning from both topological and semantic information simultaneously.

To address the above limitations for drug-related microbe prediction, we devised a heterogeneous graph collaborative representation learning with reciprocal distillation called HGCRL for extracting structural and topological biological patterns.The model primarily represents a compositional innovation, drawing upon and adapting established techniques such as graph transformers, meta-path-based convolutions, and distillation strategies from related fields like natural language processing and computer vision.At the same time, the proposed model incorporates elements of novel design principles through specialized components, such as the layer-adaptive mechanisms and reciprocal pathways tailored to handle microbial and drug heterogeneity in sparse association scenarios.Specifically, HGCRL mainly includes heterogeneous graph construction, topological structure feature learning, metapath-based semantic representation learning, and an association predictor.We first constructed the heterogeneous biological graphs of microbes and drugs, as well as meta-path-induced graphs.Then, HGCRL takes representations of microbes and drugs extracted from meta-pathinduced graphs as input and extracts the discriminative representations via a dual collaborative feature learning schema.Moreover, the features of microbes and drugs are enhanced with the reciprocal distillation strategy to obtain discriminative representations from heterogeneous similarity graphs.The reciprocal distillation module provides a dual learning pathway to extract robust representations without reliance on explicit negative sampling.Extensive experiments demonstrate the effectiveness of the proposed model to extract discriminative features and suppress irrelevant features of microbe-drug associations.The main contributions are summarized as follows:

1) We proposed a deep drug-related microbe prediction model that combines a layer-adaptive graph transformer with reciprocal distillation in a graph collaborative representation learning way and subgraph positional encoding.The model could deal with the graph heterogeneity of drugs and microbes through node and edge-typedependent representations, and extract topological and semantic features that include position and topological features of microbe and drug nodes.

2) The layer-adaptive graph transformer is devised to extract topological and semantic patterns of microbes and drugs based on positionaware representations, which combine scaled dot-product attentive fusion, and node information aggregation.The meta-path-based semantic feature encoder is devised to extract the semantic representation of microbes and drugs based on two different meta-paths and graph convolutions 3) The reciprocal distillation module is devised to enhance graph structural and topological information of microbe and drug nodes through attentive fusion.Instead of contrasting sample pairs for drug-related microbe prediction, the special distillation module has two special paths to reciprocally distil representations of nodes, and further enforces the representation consistency of drug and microbe features.4) The efficient optimization function is designed to mitigate the association sparsity of drug-microbe associations, which enhances robust structural and topological representation learning.The special function could effectively mitigate the adverse effects of data imbalance inherent in drug-microbe association prediction.

### Related work
### Computational methods-based association prediction
Microbe and drug-based computational methods have used information related only to microbes and drugs.The shallow features of microbes and drugs extracted by traditional algorithms struggle to extract biological patterns and intricate relationships of complex biological networks.For example, Huang et al. [7] developed the graph-normalized convolutional model for the potential microbe-drug association prediction.Wang et al. [27] proposed an integrated model with graph convolutions and attention algorithms to capture interaction patterns and discriminative features of nodes.The above methods achieved great results, but they ignored positive and negative sample imbalance and the isolated node problem.Then, Tian et al. [8] incorporated structure-enhanced contrastive learning with adaptive negative sampling strategies to predict a drug-related microbe prediction model.However, microbe and drug-based computational methods have used information related only to microbes and drugs.Then, the researchers have used disease information as additional nodes to explore the microbe-drug association prediction.For example, Long et al. [9] constructed a microbe-drug and microbe-disease-drug graph and proposed a graph attentive model for potential microbe-drug association prediction.Based on a heterogeneous graph of drugs, microbes, and diseases, Fan et al. [28] obtained the known microbe-disease-drug associations, and developed stacked autoencoders with attention and a random walk to learn attributes of nodes.Similarly, Wang et al. [29] extended these ideas to microbe-disease associations, proposing GCDSAEMDA that employs multi-head graph attention and deep sparse autoencoders, with cosine distance-based k-means clustering for negative sample selection, achieving superior performance on HMDAD and Disbiome databases.After constructing heterogeneous graphs of drugs, microbes, and diseases, Li et al. [30] constructed a heterogeneity graph with drugs, microbes, and diseases, and developed a potential drug-microbe association prediction model based on matrix factorization and a three-layer heterogeneous biological graph.

### Advanced network metrics and graph reasoning methods
Beyond traditional graph neural networks, recent research has explored efficient network metrics and advanced reasoning mechanisms.Ullah et al. [31] proposed OVED-Rank, which uses effective distance to replace computationally expensive shortest-path algorithms, combining node degree, k-shell index, and triangle count for identifying influential spreaders.Similarly, Ullah et al. [32] introduced electric potential centrality (EPC) that incorporates both local connections and global network structure to identify key influencers, demonstrating superior performance in the susceptible-infected-recovered model.Additionally, Li et al. [33] designed a remarkable heterogeneous graph reasoning model that assigns attention weights to relational subgraphs and employs bidirectional propagation to integrate semantic reasoning with large language models.Heterogeneous graph neural networks have emerged as powerful tools for modeling complex graph-structured data, and these advances in network metrics and reasoning mechanisms provide valuable insights for handling computational challenges in heterogeneous biological graphs.However, the hybrid models encounter feature space discrepancies during alignment and fusion, and suffer from over-smoothing problems with multi-layer convolutions.

### Transformer-based and knowledge distillation methods
Recent advances in transformer and knowledge distillation have opened new avenues for biological network analysis.Transformer-based models have demonstrated superior capability in capturing long-range dependencies and complex patterns.For example, Zhang et al. [23] introduced metapath-based hierarchical transformers to model multi-scale interactions in drug-target networks.Qiu et al. [24] integrated graph isomorphism network, DenseNet, and BERT to create a multi-modal framework that processes both graph structures and sequence information.Li et al. [13] developed a pre-trained sequence-to-sequence model specifically for biological predictions, achieving state-of-the-art performance on adverse drug reaction tasks.Besides, knowledge distillation has emerged as a powerful technique for enhancing model performance without explicit negative sampling.For example, Xia et al. [25] employed a teacher-student framework to handle unseen proteins and compounds effectively.While these methods show promising results in their respective domains, they have not been specifically designed for drug-microbe association prediction.For example, Wang et al. [26] combined the federated knowledge distillation technique to accomplish synergistic compound-protein interaction prediction.

### Materials and methods
As shown in Fig. 1, we devised the heterogeneous graph collaborative representation learning model for drug-related microbe prediction with attentive fusion and reciprocal distillation.HGCRL includes heterogeneous graph and meta-path construction, topological structure feature encoder, meta-path-based semantic feature encoder, and association prediction.

### Datasets and similarity calculation 1) Statistics of datasets and similarity of drugs and microbes
To validate the effectiveness and robustness, the microbe-drug association database(MDAD) [34], a resource of anti-biofilm agents (aBiofilm) [35], and DrugVirus [36]datasets were employed for drug-related microbe prediction.The MDAD dataset contains 2,470 experimentally verified associations between 173 microbes and 1,373 drugs.The aBiofilm dataset comprises 2,884 microbe-drug associations involving 140 microbes and 1,720 drugs.The DrugVirus dataset consists of 933 microbe-drug associations between 95 microbes and 175 drugs.N m and N d denote the number of microbes and drugs, respectively, and the microbe-drug associations are represented by an adjacency matrix A ∈ R Nm×N d .A i,j is the value '1' when a microbe m i and a drug d j have an association relationship, and A i,j is the value '0' otherwise.

For the homogenous similarity graph construction, the original features of microbe nodes include the functional similarity and Gaussian interaction-profile-kernel-based similarity to address the potential Y. Guo et al.Knowledge-Based Systems 330 (2025) 114548

sparsity in feature-based similarities.We calculated and integrated the similarities of microbe nodes for all the microbe pairs and then constructed the homogenous microbe similarity graph, as Tian et al. did [8].

Then, the original features of drug nodes include the structure similarity and Gaussian interaction-profile-kernel-based similarity, and we calculated and integrated the similarities of drugs for all the drug pairs, as Tian et al. did [8], and then constructed the homogenous graph of drug interaction networks.

### 2) Heterogeneous graph and meta-path-based subgraph construction
The association networks between microbes and drugs are a heterogeneous biological information network with a complex structure and rich semantics.Meta-paths could comprehensively represent the structure and semantic information of heterogeneous biological information.Consequently, we established a heterogeneous graph based on a homogeneous similarity graph of drugs and microbes, and meanwhile meta-path-based subgraph for microbes and drugs according to the diverse meta-paths.Specifically, through specific sequences of node and edge types, the meta-paths are defined to capture higher-order relationships with distinct semantic information [37].First, the weighted heterogeneous graph was constructed to integrate the original features S m of microbes, the original features S d of drugs, and microbe-drug associations A.

In this work, two meta-paths are designed to establish a meta-pathbased subgraph for drugs and microbes.The first meta-path is defined as M → RMD D → RDM M and abbreviated as MDM, where M is the microbe node and D is the drug node.The second meta-path is defined as D → RDM M → RMD Dand abbreviated as DMD.R MD , and R DM represent the relationships of microbe-drug and drug-microbe from the association matrix A and its transpose A T , respectively.For the association matrix A ∈ R NmxNd of microbes and drugs, the adjacency matrix of MDM is computed as and each entry (A MDM ) ik quantifies the number of shared drugs between microbes m i and m k .Similarly, the adjacency matrix of DMD is formulated as

, where each entry (A DMD ) jl represents the count of shared microbes between drugs d j and d l .

### Topological structure feature encoder
Let X ∈ R N×din be the initial feature matrix for all N nodes in the graph, where N = N m + N d is the total number of microbes and drugs, and d in is the dimension of their initial features.The initial vectors of all the nodes are organized into a matrix H init based on the association matrix A ∈ R NmxN d of microbes and drugs.The initial features of microbes and drugs belong to different spaces, and they are transformed into the same vector space.Then, the node features H init are transformed based on a nonlinear transformation, and the calculation of node features H (0) is formulated as

, where υ is the exponential linear unit, and W 0 ∈ R din×d is a learnable weight matrix, and b 0 ∈ R 1×d is a learnable bias vector.The dimension of H (0) may be consistent with the dimension of position information extracted by the positional information extraction module.Thus, H (0) is passed into the linear transformation to obtain the same dimension features H (0)  p , and the process is formulated H (0) p = H (0) W p + b p , where W p is a learnable weight matrix and b p is a learnable bias vector.The topological structure feature encoder is composed of a layer-adaptive graph transformer (LAGT), and mainly includes positional information extraction, layeradaptive graph transformer mechanisms, and layer-adaptive aggregation of node information.

### 1) Positional information extraction
To iteratively refine the discriminative features of drug and microbe nodes, a positional information extraction module is devised based on the static positional encoding and learnable positional encoding.As shown in Fig. 1, we adopted a gated control mechanism to combine different types of node information and obtain the node representation PE f ∈ R N×d with positional embedding, and the calculation process is formulated as:

where ⊙ denotes element-wise multiplication.PE s is a static positional encoding feature, and PE l is a dynamic positional encoding feature.G is a dynamic gate control mechanism that allows the model to extract the specific positional information of microbes and drugs.The control ratio function of G is calculated by the formula:

where || denotes the concatenation operation along the last channel of representation vectors.W g ∈ R 2d×d and b g ∈ R 1×d are the weight matrix and bias vector for the gate control transformation, respectively.σ is the Sigmoid function that controls the ratio of information passing into the next layer, and its output is a value ranging from [0, 1].

For a node at a given position, its static positional encoding vector PE s ∈ R d is generated using the standard sinusoidal functions of varying frequencies.Since heterogeneous graphs of microbes and drugs lack a canonical node ordering, we leverage a node's index within the feature matrix as its unique "position".The value for each dimension of the positional encoding vector is calculated as follows:

where pos is the position of a microbe or drug node, d is the dimension of the embedding vector, and i is the dimension index (0 ≤ i < d/2).This formulation ensures that each dimension of the positional encoding corresponds to a sinusoid, assigning a unique and universal structural signature to each node based on its position.Then, the topological information is combined with the initial features of nodes to obtain the position-aware representations H (0) , and the process is formulated as H (0) = H (0)  p + PE f .

### 2) Layer-adaptive graph transformer
As shown in the LAGT of Fig. 1, we implemented the layer-adaptive transformer mechanisms to extract complex topological and semantic patterns of microbes and drugs based on position-aware representations H (0) .The LAGT architecture is composed of multiple identical layers stacked iteratively.Each layer is designed to refine the node representations by processing them through a sequence of two main modules: a scaled dot-product attention fusion (SDAF) module, followed by a node information aggregation (NIA) module.

The SDAF module is responsible for capturing feature dependencies using our enhanced attention mechanism.The NIA module then further processes these representations by applying a position-wise feed-forward network and aggregating information from the local graph topology.Let H (k) denote the representation matrix output by the k-th LAGT layer.The overall transformation within a single layer can be conceptually described as:

where f SDAF and f NIA are the transformation functions of their respective modules.In the following sections, we will detail the specific operations within each of these modules.

The scaled dot-product attention fusion (SDAF) module combines the advantages of edge-specific and global node attention to capture interaction dependencies of drug and microbe nodes.It enhances the standard multi-head attention mechanism by injecting vital topological features through two key components: edge-specific attention and global node attention.Specifically, the input feature of the SDAF module, the node representation from the previous layer H (k-1) ∈ R N×d , is first projected into query, key, and value matrices for H parallel attention heads.For the h-th head, the projections are:

### learnable, head-specific weight matrices, and d h = d/H.
Then, edge-specific attention captures the pairwise interaction between microbes and drugs.For edge (i, j) and head h, a head-specific scalar weight w (k) ij,h ∈ R is computed by a shared multilayer perceptron, and the process is formulated as w

where f e outputs a vector of dimension H, and (⋅) h selects the h-th scalar element.This weight then modulates the standard scaled dotproduct attention.The attention probability for the head h is formulated as:

where q

j,h are the query and key vectors for nodes i and j in the head h, respectively.The output head (k) i,h of a node from the head h is an aggregation of value vectors from neighbor nodes:

Next, the global node attention assesses the overall structural importance of the microbe and drug node.A gate control scoreg (k)   i is calculated by the formula:

. After the outputs for all attention heads are concatenated into a single d-dimensional vector, this scalar gate g

is broadcast to match its dimensions and applied via element-wise multiplication.This step allows the model to scale the entire feature representation of a node based on its perceived importance.The final output vector o (k)   i for the node i is computed by the formula:

Where ‖ is the concatenation operation.g (k)   i is broadcast and applied element-wise to the concatenated attention head vector, which is a scalar multiplier.W o ∈ R d×d is the output projection matrix.The final node representations of drugs and microbes are integrated via the residual connection and layer normalization.The calculation function is formulated as

, where O (k) stacks all outputs o (k) i of nodes.g ln is the layer normalization function, and solves the stability problem caused by the change in data distribution during training.

### 3) Layer-adaptive aggregation of node information
The position-wise fully connected network (PFN) is applied independently to each representation of nodes to provide further nonlinear transformation, and the PFN function consists of two nonlinear transformations, and the calculation is formulated as:

where ϑ is a rectified linear unit function.

.

Then, a graph convolution explicitly integrates local graph topology.First, the refined representations from the FFN are linearly transformed to create features for propagation:

agc .These features are then aggregated across the graph structure.The neighborhood aggregation is performed via matrix multiplication with the graph's adjacency matrix A. The aggregated information matrix is thus AM (k) .To ensure unimpeded gradient flow and training stability, this aggregated information is fused with the node representations from the previous layer via a residual connection.The final topological representations H (k) for the k-th layer are obtained as:

where g ln is the layer normalization function.

Next, the output of each internal layer propagates as input to the subsequent layer for iterative transformation, and simultaneously generates a repository C = [ H (1) , …, H (K) ] from varying receptive fields.By capturing information at multiple scales, the model preserves distinct node representations across layers.Shallower layers retain local details, while deeper layers integrate broader contextual information.Such multi-scale aggregation mitigates the loss of node-specific characteristics during repeated propagation, ensuring that features remain distinguishable even after multiple iterations [38].

After all K layers have been executed, the layer-adaptive aggregation mechanism synthesizes the multi-scale features C = [ H (1) ,…,H (K) ] .The fusion operation dynamically assigns the importance of each layer by the weights

) k from a learnable parameter vector

where g ln is the layer normalization function.Unlike graph attention networks (GAT) or GraphSAGE [39,40], which typically rely only on the last-layer output H (K) , this strategy leverages information across multiple depths.Discarding earlier representations makes standard models prone to feature convergence, as repeated neighbor averaging blurs node distinctions [41].In contrast, our aggregation preserves and adaptively fuses multi-scale features, maintaining representational diversity and mitigating the exponential decay of feature variance that commonly arises in deep graph convolutions [42].

### Meta-path-based semantic feature encoder
The semantic feature extraction module adopts two distinct metapaths to learn representations for microbes and drugs from their corresponding homogeneous subgraphs.This model allows the model to capture specific high-order structural information for each node type.As the feature learning process is analogous for both microbes and drugs, we will use microbes as a detailed example to illustrate the methodology.The process begins by taking the initial feature matrix of microbes H m ∈ R Nm×d as input.The graph structure for the operation is derived from the MDM meta-path, resulting in a microbe-microbe adjacency matrix A MDM .A graph convolutional layer [43], enhanced with a residual connection, is then applied to learn the semantic representations of the microbe nodes.The entire transformation to generate the final semantic embedding matrix for microbes Z sn m is defined as: Y. Guo et al.Knowledge-Based Systems 330 (2025) 114548

the learnable weight matrix and bias vector for the microbe-specific transformation, respectively.δ represents a parametric rectified linear unit function.The operation involves a sequence of steps: graph convolution, addition of a residual connection and the bias term, followed by a Dropout layer for regularization.To effectively regularize and prevent the co-adaptation of neurons, during training, the output elements of graph convolutions are randomly zeroed with a probability and the zeroed elements are chosen independently and are sampled from a Bernoulli distribution.

Similarly, the semantic embeddings for drug nodes Z mp d are extracted through an analogous process based on their unique DMD meta-path subgraph.To form a unified representation, the resulting semantic feature matrices for all drugs and microbes are

, which are extracted by the meta-path-based semantic feature encoder.

### Reciprocal distillation-based optimization (1) Reciprocal distillation module of microbes and drugs
In this work, inspired by SimSiam [44], we devised an asymmetric reciprocal distillation module (RDM) to enhance heterogeneous graph collaborative representation learning.By adapting SimSiam, which relies on positive pairs alone to learn invariant representations, the RDM promotes effective knowledge transfer across modalities and strengthens robustness against data heterogeneity and imbalances [45].In this work, the RDM module leads to embeddings of microbes and drugs that not only remain stable, but also maintain consistency between modalities by aligning their feature spaces without reliance on negative samples.

The RDM module includes a hybrid weight-sharing strategy and an asymmetric distillation pipeline to combine structural features Z sn ∈ R N×d with topological featuresZ mp ∈ R N×d for microbe and drug nodes.The RDM module employs a specific topological encoder f sn enc and semantic encoder f mp enc to capture the intrinsic characteristics of microbes and drugs, as shown in Fig. 2. Each encoder is a two-layer MLP with input dimension d and output dimension h based on linear layers, layer normalization, and ReLU activation.Then, the information transfer-aided matching algorithm leverages both node features of global and local perspectives to enhance the alignment between drug and microbe representations, and the feature outputs of the special encoders are mapped into a common latent space by a shared projectorf proj .The projector is a three-layer MLP with input dimension h and output dimension p.The feature calculation of a specific topological encoder f sn enc , a semantic encoder f mp enc and a shared projector f proj are formulated as:

Besides, after extracting topological and semantic features, the crosslevel alignment is needed for efficient information transfer.The RDM module consists of two distinct optimization pathways: 1) The online pathway is actively trained via backpropagation and includes the modality-specific encoders, the shared projector, and a shared predictor f pred , which transforms the online projection of one view to match the target projection of the opposing view.2) The target pathway provides stable regression targets, and mirrors the online pathway's encoders and projector but lacks a predictor.This dual-pathway architecture, particularly the asymmetry introduced by the predictor and the stop-gradient mechanism, is crucial for stabilizing the training dynamics without contrastive pairs [45].It fosters a meaningful cross-view alignment where one view can learn from a consistent target provided by the other.Besides, the parameters θ ʹ of RDM are not updated by gradients but are instead maintained as an exponential moving average (EMA) of the online parameters θ governed through the rule:θ ʹ ←τθ ʹ + (1 -τ)θ, where τ is the momentum coefficient [46].This dual-pathway architecture uses asymmetry and momentum-based updates to foster meaningful cross-view alignments, while the stop-gradient mechanism helps maintain distinct yet complementary representations, thereby improving convergence and preserving modality-specific details in heterogeneous contexts [47].This gradual alignment process enables shared-space learning while retaining modality-specific nuances, which complements the variance-covariance regularization introduced later and results in richer cross-modal representations.

Compared to self-distillation with no labels(DINO), the RDM adapts this for graphs by emphasizing reciprocal exchanges across heteroge-Fig.2. The flowchart of the reciprocal distillation module.

))

))

))

)

))

Y. Guo et al.Knowledge-Based Systems 330 (2025) 114548

neous features, enabling finer handling of node interactions without large-scale augmentations [48].Compared to bootstrap your own latent (BYOL), our module incorporates explicit regularization to further decorrelate features, enhancing performance in sparse or imbalanced networks [49].Moreover, the RDM module is optimized via a compound loss function L fusion , which linearly combines the special objectives of a cross-level alignment loss and a latent space regularization loss.The cross-level alignment loss L align is the primary objective driving the reciprocal distillation process.L align is a symmetric negative cosine similarity loss that compels the topological-level pathway prediction:

where

is the topological-level pathway prediction,

is the semantic-level projection, and D denotes the negative cosine similarity.

(2) Loss function Inspired by variance-invariance-covariance regularization (VICReg) [50], we introduced a latent space regularization loss L reg that operates directly on the topological structure projections (p sn , p mp ∈ R N×p ).This regularization component directly enforces two critical statistical properties on the projected embeddings, such as variance preservation and covariance decorrelation [50].The former prevents the embeddings from collapsing to a trivial solution, while the latter reduces feature redundancy.This is particularly beneficial for maintaining informative and disentangled representations in a shared multi-modal space.To ensure the shared latent space and avoid the dimensional collapse, the invariance term of the original VICReg is omitted as this objective is already fulfilled by L align .L reg is composed of a variance term L var and a covariance term L cov .The calculation of L reg is formulated as:

where L var encourages the variance of embeddings along each feature dimension to be close to a target value, thus preserving information.L cov decorrelates different feature dimensions, reducing redundancy.Thus, the feature fusion loss of microbe and drugs is L fusion = γ align L align + γ reg L reg , where hyperparameters γ align and γ reg balance the contributions of alignment and regularization.The fusion loss integrates cross-modal alignment and latent space regularization objectives, encouraging effective information exchange between topological-level and semantic-level learning pathway.The complete training procedure for the RDM is detailed in Algorithm 1.

To effectively address the inherent sample imbalance, as they [51] did, we designed an efficient loss function, which is denoted as a focal and distillation (FD) loss function.The novel optimization loss combined the focal loss and feature fusion loss of microbes and drugs to capture the structural and semantic information of nodes.The focal loss assigns higher attention to hard-to-classify samples while down-weighting the loss contribution from easily classified ones.The calculation of the FD loss is defined as:

where L focal is the primary task loss, and L fusion is the fusion loss from the RDM module.λ ctr balances the contribution of the fusion objective.p is the estimated probability of models for the positive label.The term γ ≥ 0 is a tunable focusing parameter.α t is a balancing parameter, which is a hyperparameter to balance the importance of positive/negative samples.The joint optimization enables the model to learn discriminative and robust features through reciprocal knowledge distillation, while simultaneously enhancing performance on imbalanced classification tasks.

### Association prediction
To derive final embeddings of nodes, the enhanced structural embeddings are integrated by a multi-layer perceptron (MLP), and layer normalization (LN).The transformation is formulated as

)

, where f f mlp is a calculation process of a multi-layer perceptron, and g f ln is a calculation process of layer normalization in the association predictor.Then, the ultimate embeddings for microbes and drugs can be represented as Z f mi andZ f dj based on MLP and LN.The representation features of microbes and drugs are combined by the elementwise multiplication to form the complete fusion representation z pair :

where f linear m and f linear d are one-layer linear transformation to obtain representations in the same dimension space for drug and microbes.

Next, z pair is subsequently fed into a prediction layer f mlp .The prediction layer consists of a linear transformation layer with layer normalization, a rectified linear unit function, and dropout optimization.The low-dimensional informative embedding of drugs and microbes is then passed to an output layer, and the output layer maps the features to a possibility p ij of whether there exists association information between a drug and a microbe as

, where f mlp represents linear transformation of two layers with rectified linear unit function and f linear is the linear transformation layer.σ is the Sigmoid function that controls the ratio of information passing into the next layer, and its output a value ranging from [0, 1].

### Results and discussions
### Experiment settings and evaluation metrics
This section introduces the experimental settings and evaluation metrics, respectively.The implementation of all models was developed by Python 3.10.8,PyTorch 2.1.2,and PyTorch Geometric 2.5.3.All experiments were executed on a server equipped with an Intel Xeon Silver 4214R processor and an NVIDIA RTX 3080Ti GPU.The parameters of models were initialized by the Glorot scheme and optimized based on the Adam algorithm.Moreover, we used a cosine annealing

### Algorithm 1
The Reciprocal Distillation Module (RDM).

Inputs: Embeddings: Z sn , Z mp Online networks: {f sn enc , f mp enc , fproj, f pred } with parameters θ Target networks: { fʹ sn enc , fʹ mp enc , fʹproj } with parameters θ ʹ Hyperparameters: EMA decay τ, loss weights γ align , γ reg , μ var , νcov Train Step: 1: Initialize online parameters θ; copy to target parameters θ ʹ ←θ 2: for each training iteration do 3: // forward pass for both views v ∈ {sn, mp} 4: // Online forward pass 5: p v ←fproj ( f v enc (Z v ) ) 6: q v ←f pred (p v ) 7: // Target pass with no gradients (sg = stop-gradient) 8: Pʹv←sg ( fʹproj ( fʹ v enc (Z v ) ) ) 9: // compute loss 10: L align ←0.5 * [ D ( q sn , p ʹ mp ) + D ( q mp , p ʹ sn )] 11: L reg ← ∑ v (μ var L var (p v ) + νcovL cov (p v )) 12: L fusion ←γ align L align + γ reg L reg 13: // update parameters 14: update θ via backpropagation on L fusion 15: update θ ʹ ←τθ ʹ + (1 -τ)θ 16: end for Y. Guo et al.Knowledge-Based Systems 330 (2025) 114548

schedule to dynamically adjust the learning rate, which was initially set to 0.0006 and decayed over 200 epochs to a lower bound of 0.00001.The LAGT module incorporated a 4-head self-attention mechanism.The embedding dimensions for both microbes and drugs, as well as the dimensions of all hidden layers, were uniformly set to 128.All models were trained for a total of 1000 epochs.For the computational cost of our model, we recorded the total training time and resource consumption for the complete 5-fold cross-validation procedure.For the MDAD dataset, the training was completed in 803 s, with a peak GPU memory consumption of approximately 4.17 GB and system memory usage around 1.66 GB.For the aBiofilm dataset, the total training time was 1387s, with peak GPU and system memory usages of 8.76 GB and 1.7 GB, respectively.Finally, the experiments on the DrugVirus dataset took 424 s, consuming around 0.21 GB of GPU memory and 1.5 GB of system memory.Then, we selected the average area under the receiver operating characteristic curve (AUC), and area under the precision-recall curve (AUPRC) metrics to evaluate models, as discussed in a previous study [52,53].Moreover, the model performance was also assessed by Accuracy (ACC), F1-score, and Matthews Correlation Coefficient (MCC).To assess the statistical significance of performance differences, we performed paired t-tests across the 5-fold CV results and reported p-values.We calculated and reported 95% confidence intervals (CI) for the key performance metrics, providing a range that likely contains the true population parameter with 95% confidence, thereby offering a measure of precision and uncertainty in our estimates.

All the known microbe-drug association pairs are treated as positive samples and form the positive sample set, whereas all the remaining unknown microbe-drug association pairs are regarded as candidate negative samples and form the candidate negative sample set.For negative sample selection, we adopt a sample selection strategy similar to that used in [53], in which negative samples are drawn from the candidate set at different ratios (1:1, 1:5, 1:10) relative to the positive samples.

### Baseline methods and performance comparison
### 1) Baseline methods
The section introduces the baseline models as follows: SCSMDA [8] employs a structure-enhanced contrastive learning strategy to learn representations from both similarity and meta-path-induced biological graphs.MDASAE [28] is a deep microbe-drug association prediction model that combines stacked autoencoders with a multi-head attention mechanism.It integrates disease-related information and employs a random walk with restart algorithm to predict associations.

GARFMDA [54] integrates a graph attention network with a bilayer random forest to infer potential microbe-drug associations, which leverage drug and microbe features from multi-source similarity networks OGNNMDA [55] introduces an ordered message-passing graph neural network to preserve layer-distinct information of neighbor nodes.

GCNATMDA [27] is a hybrid model that integrates graph convolutions to extract latent entity features and graph attention to learn complex interaction relationships for association prediction.

NRGCNMDA [2] is an integrated association prediction model that combines Node2vec with a residual-enhanced graph convolution for learning high-order features.

CLMT [13] combines a transformer-based graph attention with multi-view graph contrastive learning to capture high-order graph dependency patterns under conditions of data sparsity.

KNDM [14] predicts drug-microbe associations by combining a knowledge graph transformer with node category-sensitive contrastive learning to encode contextual relationships from multiple meta-paths.

GTFKAN [15] is a novel microbe-drug association model by using a graph transformer for node encoding and a feature kernel attention mechanism.

### 2) Model performance
In this section, we compared the HGCRL model with several remarkable methods on MDAD, aBiofilm, and DrugVirus datasets based on varying class imbalance ratios.The results of our model are reported by the mean and standard deviation, and Fig. 3 shows the corresponding ROC and PR curves during training.The HGCRL model obtains exceptional and highly stable performance across all the benchmark datasets.Specifically, the HGCRL model achieved average AUC values of 0.9943 ± 0.0010 (95% CI: 0.9929-0.9956),and AUPRC scores of 0.9946 ± 0.0009 (95% CI: 0.9933-0.9959) on the MDAD dataset, achieved average AUC scores of 0.9956 ± 0.0011 (95% CI: 0.9945-0.9968),and AUPRC scores of 0.9959 ± 0.0009 (95% CI: 0.9949-0.9969) on the aBiofilm dataset, and achieved average AUC values of 0.9854 ± 0.0026 (95% CI: 0.9818-0.9890),and AUPRC scores of 0.9862 ± 0.0033 (95% CI: 0.9815-0.9909) on the DrugVirus dataset.The consistently high performance with minimal standard deviations underscores the capability of HGCRL to accurately and reliably predict microbe-drug associations, and also validates the effectiveness and generalizability of our model across diverse datasets.

### 3) Performance comparison
Real-world microbe-drug association data are characterized by a profound class imbalance.The inherent sparsity can significantly bias predictive models and impair the performance of models.To evaluate models comprehensively, we conducted extensive experiments of microbe-drug association prediction based on three different ratios between positive and negative samples, and the ratios of positive and negative samples are '1:1' (balanced datasets), '1:5' (imbalanced datasets), and '1:10' (highly imbalanced datasets), respectively.The performance of the HGCRL model is achieved based on AUC and AUPRC with the mean and standard deviation values.Table 1 reports the comprehensive performance of HGCRL and baseline models on the MDAD, aBiofilm, and DrugVirus datasets.

In Table 1, the performance of HGCRL is consistently superior to the baseline models on positive and negative samples with three ratios, and the remarkable results indicate the effectiveness of our model.For the performance of HGCRL on positive and negative samples with a balanced ratio (1:1), HGCRL achieves the highest AUC score of 0.9943 and an AUPRC score of 0.9946, and obtains an average performance improvement by an AUC score of 2.81% and an AUPRC of 4.97% compared to baseline models on the MDAD dataset.HGCRL achieves the highest AUC score of 0.9963 and AUPRC score of 0.9965, and obtains the average performance improvement by an AUC score of 2.79% and an AUPRC score of 5.16% compared to baseline models on the aBiofilm dataset.HGCRL achieves the highest AUC score of 0.9854 and an AUPRC score of 0.9862, and obtains the average performance improvement by an AUC score of 10.69% and an AUPRC score of 12.57% compared to baseline models on the DrugVirus dataset.With the positive and negative samples of a '1:5' ratio, HGCRL obtains the average performance improvement by an AUC score of 5.67% and an AUPRC score of 25.66% at least compared to baseline models on the MDAD, aBiofilm, and DrugVirus dataset.With the positive and negative samples of a '1:10' ratio, HGCRL obtains the average performance improvement by an AUC score of 3.94% and an AUPRC score of 26.27% at least compared to baseline models on the MDAD, aBiofilm, and DrugVirus datasets.

Through the above comparison, we have the observation for microbe-drug association prediction: ①Compared with SCSMDA [8], NRGCNMDA [2], and CLMT [13], the HGCRL model obtains a remarkable performance improvement, and structural and semantic features enhance the feature capability of microbe and drug nodes, which are extracted by the similarity graphs and meta-path-induced graphs of microbes and drugs.②Compared with MDASAE [28] and GARFMDA [54], the HGCRL model could extract topological representation, semantic representations, and higher-order associations through layer-adaptive graph transformer and pathway-aware graph convolutions.The layer-adaptive graph transformer (LAGT) of HGCRL proves more effective for drug-microbe association prediction.The integrated edge-specific weights and node-level attention gates allow LAGT to dynamically capture more nuanced topological dependencies.③Compared with OGNNMDA [55], GCNATMDA [27], the improvement of the HGCRL model can be attributed to our multi-objective optimization strategy.HGCRL does not solely rely on a prediction loss.The addition of the fusion loss acts as a powerful regularization signal, forcing the model to learn better-structured embeddings, while the focal  9943±0.00100.9946±0.00090.9963±0.00110.9965±0.00090.9854±0.00260.9862±0.00331:5 SCSMDA 0.9573±0.00200.7825±0.00600.9621±0.00280.7881±0.00600.8361±0.00750.5463±0.0110MDASAE 0.9606±0.00240.7872±0.00680.9635±0.00250.7916±0.00550.8695±0.00700.5724±0.0110GARFMDA 0.9697±0.00210.8484±0.00400.9747±0.00270.8557±0.00390.8586±0.00630.6847±0.0080OGNNMDA 0.9575±0.00220.7843±0.00610.9642±0.00180.7882±0.00620.8312±0.00820.5528±0.0090GCNATMDA 0.9552±0.00490.7851±0.00700.9632±0.00380.7959±0.00560.8421±0.01150.5757±0.0140NRGCNMDA 0.9401±0.00380.7562±0.00660.9359±0.00550.7525±0.00810.9152±0.00730.6815±0.0092CLMT 0.9706±0.00170.8476±0.00260.9721±0.00290.8413±0.00360.9236±0.00490.7017±0.0081KNDM 0.9712±0.00200.8411±0.00420.9734±0.00240.8438±0.00450.8936±0.00740.7035±0.0093GTFKAN 0.9785±0.00200.9517±0.00310.9749±0.00210.9522±0.00260.8993±0.00690.8173±0.0082HGCRL 0.9916±0.00120.9729±0.00370.9933±0.00080.9768±0.00210.9693±0.00600.8842±0.01241:10 SCSMDA 0.9522±0.00220.6231±0.00780.9575±0.00300.6380±0.00700.8325±0.00840.3974±0.0138MDASAE 0.9578±0.00270.6820±0.00710.9590±0.00290.6879±0.00630.8673±0.00770.4081±0.0120GARFMDA 0.9650±0.00230.7599±0.00500.9702±0.00320.7683±0.00470.8521±0.00720.4199±0.0095OGNNMDA 0.9535±0.00260.6230±0.00730.9616±0.00200.6385±0.00710.8293±0.00880.3991±0.0104GCNATMDA 0.9501±0.00590.6430±0.00750.9602±0.00390.6417±0.00670.8383±0.01240.3990±0.0155NRGCNMDA 0.9303±0.00400.6226±0.00740.9295±0.00740.6151±0.00910.8544±0.00820.4172±0.0101CLMT 0.9658±0.00200.7375±0.00290.9526±0.00360.7686±0.00480.8795±0.00550.4271±0.0097KNDM 0.9664±0.00220.7392±0.00410.9541±0.00330.7703±0.00900.8762±0.00980.4289±0.0105GTFKAN 0.9727±0.00200.8438±0.00380.9596±0.00290.8509±0.00710.8812±0.00730.4304±0.0100HGCRL 0.9904±0.00060.9536±0.00150.9822±0.00290.9091±0.00860.9041±0.01300.4584±0.0161Y. Guo et al.Knowledge-Based Systems 330 (2025) 114548

Loss directly tackles the class imbalance that can impair standard GNN training.④ Compared with KNDM [14] and GTFKAN [15], HGCRL demonstrates notable improvements.While KNDM leverages knowledge graph transformers with contrastive learning, it shows inconsistent performance across different evaluation metrics.This suggests that KNDM may struggle with the precise ranking of positive associations.

For GTFKAN, the sophisticated graph transformer and feature kernel attention mechanism achieve strong performance, but still fall short of HGCRL's results.

### Ablation analysis 1) Effect of each module
To assess the contribution of each component of HGCRL, we designed the variant models of HGCRL in a comprehensive ablation study as follows:

■ HGCRL w/o SemanticP: The variant model removes the semantic pathway (the GCNConv module).Consequently, the reciprocal distillation module (RDM) is also omitted, and the microbeassociation predictions are derived solely from the structural representations of the LAGT pathway.

■ HGCRL w/o StructP: The variant model removes the primary structural pathway (the LAGT module).The RDM is likewise omitted, and the microbe-association predictions rely exclusively on the semantic representations from the GCNConv pathway.■ HGCRL w/o RDM: The variant model retains both the structural and semantic pathways but deactivates the reciprocal distillation objective within RDM.The microbe-association predictions are conducted based on the unfused representations from the primary LAGT pathway.

Fig. 4 shows the performance of variant models and HGCRL.The HGCRL model consistently and significantly outperformed all variant models across all datasets and metrics.The HGCRL model consistently and significantly outperformed all variant models across all datasets and metrics.The results of the models demonstrate that each component of HGCRL is vital to the efficacy of HGCRL for the microbe-drug association prediction.Specifically, removing the semantic pathway of HGCRL, the average performance of HGCRL dropped by an AUC score of 2.5% and an AUPRC score of 1.8% across the MDAD, aBiofilm, and DrugVirus datasets.Then, the impact of the structural pathway was more pronounced on the performance of HGCRL; removing the structural pathway, the performance of HGCRL dropped by an AUC score of 5.9%  (p < 0.001) and an AUPRC score of 6.2% (p < 0.001) on the MDAD dataset, dropped by an AUC score of 5.3% (p < 0.001) and an AUPRC score of 6.3% (p < 0.001) on the aBiofilm dataset, and dropped by an AUC score of 6.3% (p < 0.001) and an AUPRC score of 7.2% (p < 0.001) on the DrugVirus dataset.The outcomes underscore the necessity of integrating feature pathways, while highlighting the comparatively important contribution of deep structural representations captured by the LAGT module.The specific contribution of the reciprocal distillation module (RDM) was isolated for drug-microbe association prediction by evaluating the HGCRL w/o RDM variant.By retaining the semantic and structural pathways but deactivating the alignment loss, the performance of HGCRL still showed a noticeable decrease, which exhibits an AUC decrease of 1.5% (p < 0.01) and AUPRC decrease of 1.1% (p < 0.01) on the MDAD dataset, an AUC decrease of 1.2% (p < 0.01) and AUPRC decrease of 1.1% (p < 0.01) on the aBiofilm dataset, and an AUC decrease of 2.0% (p < 0.01) and AUPRC decrease of 2.1% (p < 0.01) on the DrugVirus dataset.The results further confirm that the RDM is not merely a passive conduit for feature learning, but plays a crucial role in synergistically enhancing and integrating the representations from the two views.Moreover, the semantic and structural pathways can align effectively to capture a comprehensive and robust predictive signal across datasets.

The integration of LAGT, GCNConv, and RDM addresses key challenges in microbe-drug association prediction, such as sparse and heterogeneous graph structures, imbalanced modalities, and noisy semantic features in datasets.LAGT (structural pathway) combines positional information extraction, edge/global attention and layer-adaptive aggregation to capture multi-scale dependencies, enhancing representation distinguishability.GCNConv (semantic pathway) uses graph convolutional layers to propagate and aggregate node-specific semantic features, effectively capturing latent similarities while mitigating noise through neighborhood smoothing.RDM employs asymmetric distillation with EMA, stop-gradient, and regularization for stable cross-modal transfer.

2) Effect of the topological structure feature encoder The section validates the impact of the topological structure feature encoder on HGCRL.Fig. 5 shows the performance variations of the HGCRL model with diverse modules on the MDAD, aBiofilm, and DrugVirus datasets.We systematically replaced the layer-adaptive graph transformer(LAGT) of the HGCRL model with four widely-used GNN modules, including graph convolutional networks (GCN) [43], graph attention networks (GAT) [39], gated graph convolution (GGC) [56], and GraphSAGE (SAGE) [40] while keeping all other model components unchanged.For ACC, AUC, AUPRC, F1, and MCC, the HGCRL model achieves the best remarkable results with the LAGT-based encoder on the MDAD, aBiofilm, and DrugVirus datasets.Consequently, for the drug-related microbe prediction task, the proposed LAGT module is an efficient topological structure feature encoder.The remarkable results underscore the effectiveness of LAGT for topological information, and also highlights that the dynamic, multi-scale feature learning capabilities of our model are highly effective for dealing with complex  microbe-drug graph data.

### 3) Analysis of Key Components within the LAGT Encoder
To evaluate the superiority of the LAGT-based encoder, we performed a finer-grained ablation study to dissect and validate the contributions of its core internal components.Specifically, we created three variants of the full HGCRL model by removing the initial Positional Encoding module, removing the final Layer-adaptive aggregation mechanism, and replacing the scaled dot-product attention fusion (SDAF) module with a standard vanilla attention mechanism.The comprehensive performance metrics for these variants, alongside the complete LAGT configuration, are summarized in Table 2. Notably, removing the positional encoding module had the most pronounced impact.Its removal led to AUC decreases of 4.8% (p < 0.001, 95% CI: 0.9360-0.9564)and AUPRC decreases of 6.1% (p < 0.001, 95% CI: 0.9178-0.9487) on the MDAD dataset, 5.3% (p < 0.001, 95% CI: 0.9323-0.9550)and 6.6% (p < 0.001, 95% CI: 0.9043-0.9572) on the aBiofilm dataset, and 11.8% (p < 0.001, 95% CI: 0.9808-0.9845)and 14.1% (p < 0.01, 95% CI: 0.9791-0.9864) on the DrugVirus dataset.Replacing the SDAF with vanilla attention also caused noticeable drops, such as AUC decreases of 3.3% (p < 0.001, 95% CI: 0.9515-0.9714)and AUPRC (p < 0.01, 95% CI: 0.9593-0.9773)decreases of 2.6% on MDAD, up to 5.9% (p < 0.01, 95% CI: 0.9031-0.9726)and 4.2% (p < 0.01, 95% CI: 0.9298-0.9792) on aBiofilm, and minor 0.3% (p not significant, 95% CI: 0.9808-0.9845)and 0.4% (p not significant, 95% CI: 0.9791-0.9864) on Drug-Virus.Similarly, removing the layer-adaptive aggregation yielded consistent degradations, with average AUC and AUPRC decreases of 2.0%-2.6%across datasets.

The observations highlight that the robust performance arises from the harmonious integration of architectural innovations.The positional encoding imparts essential structural priors to enhance node distinguishability, and the SDAF adeptly models intricate relational dependencies.Thus, the layer-adaptive aggregation optimally synthesizes multi-scale representations.

### 4) Effect of the meta-path-based semantic feature encoder
The section validates the impact of the meta-path-based semantic feature encoder on HGCRL on the MDAD, aBiofilm, and DrugVirus datasets.Table 3 shows the performance variations of the HGCRL model with diverse modules on the MDAD, aBiofilm, and DrugVirus datasets.The GCN module of HGCRL was replaced with GAT, GraphSAGE, GGC, and the LAGT proposed by this paper, respectively.As presented in Table 3, we observed that the performance remained remarkably stable, indicating that increasing the complexity of the semantic encoder does not translate to better prediction outcomes.This is likely because the semantic feature encoder operates on curated meta-path-induced subgraphs, which are inherently more structured and less complex than the global heterogeneous biological graph.In the prediction task, the feature extraction of a standard GCN is sufficiently powerful to capture the relevant relational patterns between microbes and drugs.Consequently, we used GCN to design the meta-path-based semantic feature encoder, adhering to the principle of model parsimony.This decision not only enhances computational efficiency, but also reinforces that the key innovation of the work lies in the reciprocal distillation between distinct structural and semantic embeddings, rather than the individual complexity of the encoders.

### 5) Analysis of the special loss function and class imbalance
The section discussed and validated the impact of the positive-tonegative sample ratios based on the performance of HGCRL with focal loss and standard binary cross-entropy loss (BCE) loss.All experiments were conducted across three positive-to-negative sample ratios (1:1, 1:5, 1:10).Based on the MDAD, aBiofilm, and DrugVirus datasets, Fig. 6 shows a performance comparison of HGCRL with the Focal and BCE loss under various ratios of positive and negative samples.From Fig. 6, when the ratio of positive-to-negative samples is 1:1, the HGCRL model performs excellently in AUC and AUPRC under balanced conditions, indicating the ability of HGCRL to effectively extract informative features between positive and negative samples.Through the analysis of the special loss function and class imbalance, selecting an appropriate positive-to-negative sample ratio can enhance the prediction capability and adaptability of HGCRL across various situations.When dealing with a scarcity of positive samples, the oversampling or other balancing methods may improve the drug-related microbe prediction performance, and further enhance the effectiveness and reliability in practical applications.

Besides, HGCRL with focal loss consistently outperformed HGCRL with BCE loss in AUPRC scores across all scenarios.On the MDAD dataset, HGCRL with focal loss achieved AUPRC improvements of 1.1% (1:1), 4.5% (1:5), and 8.0% (1:10) over HGCRL with BCE Loss.The aBiofilm dataset demonstrated corresponding gains of 1.0%, 4.2%, and 2.1%, respectively.The DrugVirus dataset exhibited the most substantial improvements: 6.2% at the 1:1 ratio, 22.7% at the 1:5 ratio, and 16.4% at the 1:10 ratio.Similar performance improvement of HGCRL is observed for AUC metrics on three datasets.These results demonstrate that the advantages of focal loss become more pronounced as class imbalance intensifies.The dynamic sample weighting mechanism effectively down-weights well-classified samples of drug-microbe associations, enabling the model to focus on challenging samples of drugmicrobe associations.This successfully mitigates the adverse effects of skewed data distributions and enhances the model's capacity to identify authentic microbe-drug associations in imbalanced datasets.

### Parameter analysis
This section assessed the robustness and adaptability of HGCRL, and all experiments were performed under a 5-fold cross-validation.The parameters mainly include the number of attention heads, the weight of the reciprocal distillation module(λ ctr ), the focal loss parameters γ and α, and the key parameters within the RDM module(γ 1 , γ 2 and μ var , ν cov ).

### 1) Impact of attention heads
First, we analyzed the number of attention heads in the multi-head attention mechanism within the range [1,4,8,16].Fig. 7 shows the results of HGCRL with the number of attention heads, and indicates that the model performance is optimal when attention heads are 4.The multi-head attention allows the model to capture diverse feature representations from different subspaces, which is beneficial for modeling complex microbe-drug associations.However, too few heads (e.g., 1) limit the representation capacity, while too many heads (e.g., 8 or 16) may introduce redundant information and noise, increase parameter complexity, and thereby degrade performance.Thus, an appropriate number of heads, such as 4, achieves a good balance between expressiveness and stability.

### 2) Impact of the overall distillation weight
In this section, we evaluated the performance of HGCRL with the weight λ ctr of RDM.Specifically, we tested the performance of HGCRL with different values in the range [0.1, 0.2, 0.3, 0.4, 0.5].Fig. 8 shows that the HGCRL model achieved the best performance at λ ctr = 0.3.A lower weight (e.g., 0.1 or 0.2) is insufficient for the model to fully benefit from the self-supervised representations, making it harder to enrich feature embeddings.Conversely, a higher weight (e.g., 0.4 or 0.5) overemphasizes the auxiliary distillation objective, which interferes   with the primary prediction task and leads to performance degradation.Therefore, setting λ ctr = 0.3 provides a proper balance between leveraging self-supervised signals and preserving task-specific optimization, resulting in more stable and accurate predictions.

### 3) Analysis of focal loss parameters
The experimental analysis was conducted based on parameters γ and α for the focal loss part, which regulates the weight between easy/hard and positive/negative samples, respectively.We conducted a grid search and constructed the parameter heatmap shown in Fig. 9 based on AUC score.The heatmap reveals that the model achieved optimal performance when γ = 2.0 and α = 1.0.This setting allows the model to emphasize hard-to-classify samples without excessively down-weighting easier ones, while maintaining a balanced treatment of positive and negative samples.In particular, γ = 2.0 effectively reduces the dominance of easily classified pairs, forcing the model to focus on more informative and challenging cases, and α = 1.0 prevents bias toward either class under imbalanced conditions.Therefore, this parameter combination mitigates class imbalance, enhances robustness, and ensures that the learned embeddings of microbe-drug pairs are both discriminative and interpretable.

### 4) Balancing alignment and regularization in RDM
For the reciprocal distillation module, we investigated the interplay between the weights γ align and γ reg .The parameters balance the crossmodal alignment loss L align and the latent space regularization loss L reg , respectively.The heatmap analysis in Fig. 10 shows that performance is optimal for microbe-drug association prediction when γ align is approximately 1.5 and γ reg is 0.1, indicating the primary importance of the cross-modal alignment objective.This setting highlights that effective prediction relies more on aligning heterogeneous microbe and drug representations into a common latent space, while only a small amount of regularization is sufficient to maintain representation stability.If γ align is too low, the embeddings of microbes and drugs cannot be well aligned, limiting predictive capacity.On the other hand, an overly large γ reg may constrain the latent space excessively and suppress useful information.Therefore, the chosen balance ensures that embeddings remain discriminative, interpretable, and generalizable across different datasets.

### 5) Analysis of variance and covariance regularization weights
For regularization parameters (μ var and ν cov ) in the internal RDM, a grid search was also performed on the MDAD, aBiofilm, and DrugVirus datasets.As illustrated in the heatmap in Fig. 11, the results show that the best performance is achieved with μ var = 30.0and ν cov = 1.0.This setting strikes a proper balance in structuring the shared latent space.

μ var = 30.0ensures sufficient variance across embedding dimensions, which prevents feature collapse and improves the expressiveness of representations, while ν cov = 1.0 effectively decorrelates feature dimensions, reducing redundancy and overfitting.If the variance weight is too small, embeddings may become degenerate and lack diversity.If too large, they may introduce noise and instability.Similarly, excessive covariance penalization could overly constrain the latent space and harm predictive performance.Thus, the parameter combination provides the stability and discriminability, and the embeddings of microbe-drug pairs are interpretable and well-suited for association prediction.

### Case studies
While the pathogenic mechanisms of microbes in response to drugs remain incompletely understood, existing studies indicate their partial involvement in disease treatment processes.Given the complexity and time-intensive nature of elucidating drug mechanisms, computational methods can accelerate the development of new therapeutic strategies.To assess HGCRL's performance in realistic scenarios, we conducted case studies on Curcumin and Epigallocatechin gallate (EGCG).

Curcumin, a natural polyphenol from turmeric rhizomes, is renowned for its antioxidant, anti-inflammatory, and antimicrobial properties [57].It inhibits microbial biofilm formation and quorum sensing, as shown in studies on Pseudomonas aeruginosa [58] and Candida albicans, where it also enhances sensitivity to antifungal drugs [59].Despite poor bioavailability, its broad-spectrum activity positions it as a promising candidate for combination therapies.Fig. 12(a) presents the UMAP visualization of drug-microbe associations centred on Curcumin.Curcumin clusters with predicted microbial targets: Serratia marcescens, Proteus mirabilis, and Actinomyces oris.This proximity in embedding space, driven by shared high-dimensional features learned by the model, suggests common molecular characteristics-such as membrane structures or metabolic pathways-making them susceptible to Curcumin.Confirmed interactions exist for Serratia marcescens and Proteus mirabilis (PMID: 31180643 and PMID: 25914690), while Actinomyces oris is a novel prediction with similar features.

EGCG, the primary catechin in green tea, exhibits potent antioxidant and antimicrobial effects [60].It synergizes with β-lactam antibiotics against multidrug-resistant Staphylococcus aureus by inhibiting β-lactamase [61] and disrupts S. aureus growth, toxin production, and cell membranes via gene transcription changes [62].In case studies, the model was first trained on all known and previously unseen associations between microbes and drugs, and then, the candidate microbes related to drugs were ranked in descending order based on the predicted scores.During the training, drug-microbe

### Conclusion
Accurate microbe-drug association prediction is essential for drug development and precision medicine, yet existing methods struggle with complex biological graph topologies and data imbalance.In this work, we developed an efficient computational model combining layeradaptive graph transformer with reciprocal distillation to extract global and local features, while avoiding explicit negative sampling for   robust learning from sparse data.Extensive experiments demonstrated superior performance compared to state-of-the-art methods, and our model accurately predicts potential drug-related microbes and could contribute to early disease detection and precision medicine applications.

Future work will focus on two key directions.First, incorporating physicochemical properties (molecular descriptors, drug solubility, and microbe metabolic profiles) will capture drug-microbe interaction mechanisms at the molecular level, improving predictions for novel drugs with limited experimental data.Second, applying the model to large-scale biological networks will enable discovery of rare microbe-drug associations across diverse microbial ecosystems.However, scaling to other biomedical tasks presents challenges including computational scalability for multi-million node networks, domain-specific feature engineering requirements, and maintaining model interpretability across heterogeneous biological data types.These developments will advance microbiome-informed precision medicine.Quanming Guo: Writingreview & editing, Visualization, Software, Investigation, Data curation.Shengli Song: Validation, Supervision, Resources, Methodology, Formal analysis, Conceptualization.Yihan Wang: Visualization, Validation, Software, Investigation.Jinde Cao: Resources, Methodology, Investigation.

### CRediT authorship contribution statement
### Declaration of competing interest
We declare that we have no conflict of interest.

Fig. 1.Illustrative diagram of HGCRL, which includes heterogeneous graph and meta-path construction, topological structure feature encoder, meta-path-based semantic feature encoder, and association prediction.The self-paced negative sampling is used to select informative negative samples to train the classifier.

×d , and b (k) 2 ∈ R 1×d are the layer-specific learnable parameters for the PFN.The transformation function uses different parameters from layer to layer across different positions.The output is processed with residual connection and layer normalization H (k)

where ÃMDM = A MDM + I is the adjacency matrix with self-loops added, and DMDM is its corresponding diagonal degree matrix.W m and b m are Y.Guo  et al.Knowledge-Based Systems 330 (2025) 114548

Fig. 3.The AUC and AUPR scores of HGCRL on the MDAD, aBiofilm, and DrugVirus datasets.

Fig. 4. The impact of different components on the performance of the HGCRL model.

.Guo  et al.Knowledge-Based Systems 330 (2025) 114548

Fig. 5. Performance of HGCRL with different encoders on the MDAD, aBiofilm, and DrugVirus datasets.

.Guo  et al.Knowledge-Based Systems 330 (2025) 114548

Fig. 6.Comparison of the focal and BCE loss under various imbalance ratios of positive and negative samples.

Fig. 7. Impact of the number of attention heads of HGCRL on microbe-drug association prediction.

Fig. 12(b) shows the UMAP visualization for EGCG, with tight clustering of Candida albicans, Vibrio vulnificus, Vibrio cholerae, and Serratia marcescens.This spatial arrangement indicates shared vulnerabilities, potentially in cell membrane integrity or oxidative stress responses, based on the model's learned embeddings.Literature supports interactions with Candida albicans and Vibrio cholerae (PMID: 26263544 and PMID: 2381042), while Vibrio vulnificus is a novel target with comparable characteristics.

Fig. 8. Impact of the weight λ ctr in RDM on the performance of HGCRL.

Fig. 9. Parameter analysis of γ and α in the focal loss of HGCRL on the MDAD, aBiofilm, and DrugVirus datasets.

Fig. 10.Parameter analysis of RDM on the MDAD, aBiofilm, and DrugVirus datasets.

Fig. 11.Parameter analysis of RDM on the MDAD, aBiofilm, and DrugVirus datasets.

Writingreview & editing, Writingoriginal draft, Methodology, Investigation, Data curation, Conceptualization.

Fig. 12. Case study validation of predicted drug-microbe associations using UMAP.

Performance comparison of HGCRL and baselines.Note: The best results are marked in bold.

Performance of HGCRL variants with key LAGT components.

Performance of different GNN encoders for meta-path-based semantic feature encoder.


### Acknowledgements

The authors thank the editors and anonymous reviewers for constructive comments.This work was supported by the National Natural Science Foundation of China (62403437, 62573122，62576098 and 62573176), the Project of Science and Technology in Henan Province (252102211070, 252102211066 and 252102211069), the Key Program of Higher Education of Henan Province (25A120003) and the Key Research and Development Program of Shaanxi (2024GX-YBXM545).

62403437


62573122，62576098


62573176


252102211070


252102211066


252102211069


25A120003


2024GX-YBXM545

### Data availability

Data will be made available on request.


## References
**[1]** Neural networks-based framework for recognizing streaming patterns in magnetized Maxwell-Oldroyd-B blood blended with tetrahybrid nanoparticles and microbes over stenosis in an elastic artery *R Adhikari et al.* *Eng. Appl. Artif. Intell* pp. 109048.
**[2]** NRGCNMDA: microbe-drug association prediction based on residual graph convolutional networks and conditional random fields *X Du et al.* *Interdiscip. Sci. Comput. Life Sci*.
**[3]** Gut microbiota-based pharmacokinetic-pharmacodynamic study and molecular mechanism of specnuezhenide in the treatment of colorectal cancer targeting carboxylesterase *H Yu et al.* *J. Pharm. Anal*.
**[4]** Computational approaches for predicting drug-disease associations: a comprehensive review *Z Huang et al.* *Front. Comput. Sci* pp. 195909.
**[5]** Association mining to identify microbe drug interactions based on heterogeneous network embedding representation *Y Long and J Luo* *IEEE J. Biomed. Health Inform*.
**[6]** Graph2MDA: a multi-modal variational graph embedding model for predicting microbe-drug associations *L Deng et al.* *Bioinformatics*.
**[7]** GNAEMDA: microbe-drug associations prediction on graph normalized convolutional network *H Huang et al.* *IEEE J. Biomed. Health Inform*.
**[8]** Predicting microbe-drug associations with structure-enhanced contrastive learning and self-paced negative sampling strategy *Z Tian et al.* *Brief Bioinform* pp. 634.
**[9]** Ensembling graph attention networks for human microbe-drug association prediction *Y Long et al.* *Bioinformatics*.
**[10]** GSAMDA: a computational model for predicting potential microbe-drug associations based on graph attention network and sparse autoencoder *Y Tan et al.* *BMC Bioinform* pp. 492.
**[11]** Generalized matrix factorization based on weighted hypergraph learning for microbe-drug association prediction *Y Ma and Q Liu* *Comput. Biol. Med* pp. 105503.
**[12]** GACNNMDA: a computational model for predicting potential human microbe-drug associations based on graph attention network and CNN-based classifier *Q Ma et al.* pp. 35.
**[13]** AMCF-RDP: a self-attention-based multi-source and cascade framework for the identification of drug-protein relationships *Z Li et al.* *Mol. Divers*.
**[14]** KNDM: a knowledge graph transformer and node category sensitive contrastive learning model for drug and microbe association prediction *D Chen et al.* *J. Chem. Inf. Model*.
**[15]** GTFKAN: a novel microbe-drug association prediction model based on Graph Transformer and Fourier Kolmogorov-Arnold Networks *J Lai et al.* *J. Mol. Biol* pp. 169201.
**[16]** Predicting gene expression from DNA sequence using deep learning models *L Barbadilla-Martínez et al.* *Nat. Rev. Genet*.
**[17]** Transformers and genome language models *M Consens et al.* *Nat. Mach. Intell*.
**[18]** Deep effective k-mer representation learning for polyadenylation signal prediction via co-occurrence embedding *Y Guo et al.* *Knowl. Based Syst* pp. 109887.
**[19]** Deep dual dynamic gated convolutional model with interpretable pooling for genomic signal prediction *Y Guo et al.* *Data Intell* https://doi.org/10.3724/2096-7004.di.2025.0051 [doi.org](https://doi.org/10.3724/2096-7004.di.2025.0051) [doi.org](https://doi.org/10.3724/2096-7004.di.2025.0051).
**[20]** Learning spatiotemporal embedding with gated convolutional recurrent networks for translation initiation site prediction *W Li et al.* *Pattern Recognit* pp. 109234.
**[21]** Deep gate information bottleneck-based prediction model for complex disease-related micro-ribonucleic acids via heterogeneous biological networks *Y Guo et al.* *Eng. Appl. Artif. Intell* pp. 111222.
**[22]** ProGCL: rethinking hard negative mining in graph contrastive learning *J Xia et al.*.
**[23]** Mhtan-dti: metapath-based hierarchical transformer and attention network for drug-target interaction prediction *R Zhang et al.* *Brief Bioinform* pp. 79.
**[24]** Fang, GK BertDTA: a graph representation learning and semantic embedding-based framework for drug-target affinity prediction *X Qiu et al.* *Comput. Biol. Med* pp. 108376.
**[25]** Heterogeneous sampled subgraph neural networks with knowledge distillation to enhance double-blind compound-protein interaction prediction *Y Xia et al.* *Structure* pp. 4.
**[26]** FedKD-CPI: combining the federated knowledge distillation technique to accomplish synergistic compound-protein interaction prediction *X Wang et al.* *Methods*.
**[27]** Microbe-drug association prediction model based on graph convolution and attention networks *B Wang et al.* *Sci. Rep* pp. 22327.
**[28]** A novel microbe-drug association prediction model based on stacked autoencoder with multi-head attention mechanism *L Fan et al.* *Sci. Rep* pp. 7396.
**[29]** Predicting potential microbe-disease associations based on heterogeneous graph attention network and deep sparse autoencoder *B Wang et al.* *Eng. Appl. Artif. Intell* pp. 110301.
**[30]** Prediction of potential drug-microbe associations based on matrix factorization and a three-layer heterogeneous network *H Li et al.* *Comput. Biol. Chem* pp. 107857.
**[31]** OVED-rank: a ranking scheme to evaluate complex network spreaders' influence through the concept of effective distance and orbital velocity *A Ullah et al.* *Inf. Process. Manag* pp. 104201.
**[32]** Towards investigating influencers in complex social networks using electric potential concept from a centrality perspective *A Ullah et al.* *Inform. Fusion* pp. 102439.
**[33]** Adaptive heterogeneous graph reasoning for relational understanding in interconnected systems *B Li et al.* *J. Supercomput* pp. 112.
**[34]** MDAD: a special resource for microbe-drug associations *Y Sun et al.* *Front. Cell. Infect. Microbiol* pp. 424.
**[35]** aBiofilm: a resource of anti-biofilm agents and their potential implications in targeting antibiotic drug resistance *A Rajput et al.* *Nucleic Acids Res*.
**[36]** Discovery and development of safe-in-man broad-spectrum antiviral agents *P Andersen et al.* *Int. J. Infect. Dis*.
**[37]** Metapath aggregated graph neural network for heterogeneous graph embedding *X Fu et al.*.
**[38]** Demystifying oversmoothing in attentionbased graph neural networks *X Wu et al.* *Adv. Neural Inf. Process. Syst*.
**[39]** Graph attention networks *P Veličković et al.*.
**[40]** Inductive representation learning on large graphs *W Hamilton et al.* *Adv. Neural Inf. Process. Syst*.
**[41]** Measuring and relieving the oversmoothing problem for graph neural networks from the topological view *D Chen et al.*.
**[42]** Graph neural networks exponentially lose expressive power for node classification *K Oono and T Suzuki*.
**[43]** Semi-supervised classification with graph convolutional networks *T Kipf and M Welling*.
**[44]** Exploring simple siamese representation learning *X Chen and K He*.
**[45]** How does simsiam avoid collapse without negative samples? a unified understanding with self-supervised contrastive learning *C Zhang et al.*.
**[46]** Mean teachers are better role models: weight-averaged consistency targets improve semi-supervised deep learning results *A Tarvainen and H Valpola* *Adv. Neural Inf. Process. Syst*.
**[47]** Self-supervised generative-contrastive learning of multi-modal euclidean input for 3d shape latent representations: a dynamic switching approach *C Wu et al.* *IEEE Trans. Multimed*.
**[48]** Self-supervised graph representation learning for neuronal morphologies *M Weis et al.*.
**[49]** Large-scale representation learning on graphs via bootstrapping *S Thakoor et al.*.
**[50]** VICReg: variance-invariance-covariance regularization for self-supervised learning *A Bardes et al.*.
**[51]** Focal loss for dense object detection *T Ross and G Dollár*.
**[52]** Neighborhood topologyaware knowledge graph learning and microbial preference inferring for drugmicrobe association prediction *J Gu et al.* *J. Chem. Inf. Model*.
**[53]** Drug-target interaction prediction with collaborative contrastive learning and adaptive self-paced sampling strategy *Z Tian et al.* *BMC Biol* pp. 216.
**[54]** A novel microbe-drug association prediction model based on graph attention networks and bilayer random forest *H Kuang et al.* *BMC Bioinform* pp. 78.
**[55]** OGNNMDA: a computational model for microbe-drug association prediction based on ordered message-passing graph neural networks *J Zhao et al.* *Front. Genet* pp. 1370013.
**[56]** Gated graph sequence neural networks *Y Li et al.*.
**[57]** Curcumin: biological, pharmaceutical, nutraceutical, and analytical aspects *R Kotha and D Luthria* *Molecules* pp. 24.
**[58]** Inhibitory effect of natural compounds on quorum sensing system in Pseudomonas aeruginosa: a helpful promise for managing biofilm community *A Shariati et al.* *Front. Pharmacol* pp. 1350391.
**[59]** Investigation of the antifungal effects of curcumin against nystatin-resistant Candida albicans *S Hajifathali et al.* *Dent. Res. J* pp. 50.
**[60]** Epigallocatechin Gallate: a review of its beneficial properties to prevent metabolic syndrome *S Legeay et al.* *Nutrients*.
**[61]** Restoration of antibacterial activity of beta-lactams by epigallocatechin gallate against beta-lactamase-producing species depending on location of beta-lactamase *W Zhao et al.* *J. Pharm. Pharmacol*.
**[62]** Effect of epigallocatechin gallate on gene expression of Staphylococcus aureus *A Kitichalermkiat et al.* *J. Glob. Antimicrob. Resist*.
