Computers in Biology and Medicine 196 (2025) 110438 Contents lists available at ScienceDirect Computers in Biology and Medicine journal homepage: www.elsevier.com/locate/compbiomed 

**==> picture [61 x 72] intentionally omitted <==**

## Drug-target interaction/affinity prediction: Deep learning models and advances review 

Ali Vefghi , Zahed Rahmati ∗, Mohammad Akbari ∗ _Department of Mathematics and Computer Science, Amirkabir University of Technology, Tehran, Iran_ 

**==> picture [30 x 29] intentionally omitted <==**

|A R T I C L E I N F O|A B S T R A C T|
|---|---|
|_Keywords:_|Drug discovery remains a slow and expensive process that involves many steps, from detecting the target|
|Drug-target interaction prediction|structure to obtaining approval from the Food and Drug Administration (FDA), and is often riddled with safety|
|Drug-target affinity prediction<br>Drug discovery|concerns. Accurate prediction of how drugs interact with their targets and the development of new drugs by<br>using better methods and technologies have immense potential to speed up this process, ultimately leading|
||to faster delivery of life-saving medications. Traditional methods used for drug-target interaction and affinity|
||prediction show limitations, particularly in capturing complex relationships between drugs and their targets.|
||As an outcome, deep learning models have been presented to overcome the challenges of interaction prediction|
||through their precise and efficient end results. By outlining promising research avenues and models, each with|
||a different solution but similar to the problem, this paper aims to give researchers a better idea of methods|
||for even more accurate and efficient prediction of drug-target interaction/affinity, ultimately accelerating the|
||development of more effective drugs. A total of 180 methods for drug-target interaction/affinity prediction|
||were analyzed throughout the period spanning 2016 to 2025 using different frameworks based on machine|
||learning, mainly deep learning and graph neural networks. Additionally, this paper discusses the novelty,|
||architecture, and input representation of these models.|



1. **1. Introduction** 

Developing drugs is a slow and complex process which involves multiple stages of research, development, and testing.[1] These stages of development aims to ensure the safety, efficacy, and quality of pharmaceutical products before public access and patient use [1]. The diagram presented in Fig. 1 shows this process and its phases. The initial step of drug development is usually drug discovery, where potential drug candidates are identified through different stages like identifying a specific target that binds to a chemical compound, determining the lead compound of the binding chemical and lead optimization to enhance the efficiency as well as the specificity [2,3]. A discovery leading to approved medicine takes about 12 to 15 years and requires total investment of 1.8 billion US dollars, and many potential drugs never make it to market due to safety concerns, lack of efficacy, or other factors [4–6]. On average, a million molecules undergo screening but the final product ends up being just one drug that reaches latephase clinical trials and becomes available for patients. Once promising candidates are identified, pre-clinical testing assesses safety, efficacy, and pharmacokinetics in animal models. Clinical trials become the next step once the drug demonstrates potential for approval by testing it on 

human volunteers. These trials are typically divided into three phases: Phase I evaluates safety and tolerability, Phase II assesses efficacy and determines the optimal dosage, and Phase III confirms effectiveness and safety in a larger patient population. The drug manufacturer sends the New Drug Application (NDA) to the FDA for review after concluding successful clinical trials. The FDA evaluates the NDA, including data from pre-clinical and clinical studies, to determine whether the drug meets safety and efficacy standards. If approved, the drug can be marketed and prescribed to patients [7]. 

Drug-target specificity is a crucial factor in drug design which refers to the ability of a drug to be selectively bind to its intended target, while minimizing interactions with other targets. Multiple research suggests that certain drugs interact with more than one target sites, known as poly-pharmacology [8] and also some diseases have shown that they need multiple factors to be manipulated simultaneously in order to be treated effectively, which has led to the development of drug repositioning. 

Drug re-purposing or repositioning [9–12] is a promising technique that helps significantly speed up the drug development process, reduce time-to-market, and lower financial costs by finding novel uses outside 

> ∗ Corresponding authors. 

_E-mail addresses:_ alivefghi@aut.ac.ir (A. Vefghi), zrahmati@aut.ac.ir (Z. Rahmati), akbari.mo@aut.ac.ir (M. Akbari). 1 bioagilytix.com 

https://doi.org/10.1016/j.compbiomed.2025.110438 Received 28 February 2025; Received in revised form 29 April 2025; Accepted 3 May 2025 Available online 2 July 2025 0010-4825/© 2025 Elsevier Ltd. All rights are reserved, including those for text and data mining, AI training, and similar technologies. 

**==> picture [244 x 124] intentionally omitted <==**

**Fig. 1.** Overview of drug development process. 

the scope of the original medical indication for existing drugs after FDA approval or abandoned drugs before FDA approval. The main point is that the already known drugs or approved drugs mostly have identified side effects and safety of their usage is known, therefore it can accelerates the study of these drugs. Understanding how marketed drugs interact with novel targets and predicting these interactions with high precision can guide researchers in selecting the best potential candidates and optimizing their use for specific applications [13]. The pharmacological principle also suggests that a medicine which has therapeutic effects on one target can have side effects on multiple other targets at the same time. Studying these phenomenon lead to a method called Drug side effect profiling [14,15] which is a critical research area according to [16]. 

Drug-target interaction, affinity prediction (DTI/DTA), identifying binding sites and interaction types are crucial tasks in drug discovery, facilitating the identification of new therapeutic agents, optimizing existing ones, and assessing the interaction potential of various molecules for disease treatment [17]. Desired therapeutics, target specificity, long residence, and drug resistance delay can be obtained from the intensity of binding between a drug and its target protein, therefore, its prediction is considered a very important task in drug discovery [18]. 

Classic experimental methods are time-consuming and expensive, making computational approaches increasingly valuable. Machine learning algorithms and AI techniques have emerged as promising tools for DTI/DTA prediction, leveraging large-scale datasets and complex computational models to accurately predict interactions between components and their targets.[2] 

Many other studies have been conducted to review or survey the literature on the domain and subdomains of DTI/DTA prediction. Some of these studies are focused on specific methods like graph neural networks (GNNs) [19,20], while others are focused on broader scopes like machine learning and computational methods [21–23]. Zhang et al. [24] proposed a combo of models for DTI prediction and compared various models on different datasets. Sachdev et al. [25] reviewed the feature-based methods for DTI prediction. Jung et al. [26] reviewed the literature on network-based DTI prediction methods. Some other studies are focused on component–protein interactions (CPI) [27] or protein-ligand interaction (PLI) [28–31,31]. 

Chen et al. [32] provide an AI-oriented review of aptamer–target binding, emphasizing structure-based modeling pipelines and in silico SELEX simulation, with limited attention to deep learning architectures or standard DTI settings. Fallah et al. [33] further extend this by applying AI approaches specifically to aptamer affinity prediction, but remain constrained to a subdomain of DTI and do not generalize to small-molecule or protein–target interaction frameworks. 

Closest study to our work are the studies by Zeng et al. [34], Abbasi et al. [35] (focused on the architectures), and Zhang et al. [36] which 

> 2 biostrand.ai 

are comprehensive reviews of the literature on deep learning models for prediction of drug target affinity. 

Zeng et al. offer a broad survey of DTI modeling pipelines, with particular attention to input encoding and training strategies. However, their classification does not include interaction-level or utilitybased representations. Abbasi et al. focus more narrowly on architectural types and optimization strategies, providing in-depth discussions on deep learning mechanics but less on comparative performance across inputs. Zhang et al. presented a detailed survey of binding affinity prediction models, emphasizing model performance on benchmark datasets. Their study emphasizes performance metrics, training datasets, and architectural variations within a limited set of representative models. While informative, their scope is mostly confined to sequence-based models and does not delve into broader classes of deep learning frameworks or input representation diversity. 

While these studies offer valuable insights, our work differs significantly in both scope and structure. We present a broader, systematized categorization of over 180 models across five distinct input data modalities, including emerging utility-network-based models. Furthermore, our review places special emphasis on architectural design of models based on input representation, and interpretability of models, which are less emphasized in the cited works. Our objective is to provide a structured, integrative and rich resource that supports both newcomers and experienced researchers in navigating the evolving DTI/DTA modeling landscape. Our paper expands on previous works by providing a more comprehensive review of the literature on DTI/DTA prediction, focusing on the input representations and reviewing more deep learning models used throughout the history of DTI/DTA prediction research. 

This paper offers a clear perspective and categorization of nearly over 180 methods presented from 2016 to 2025 on the DTA/DTI problem and serves as a preliminary overview guide for researchers who want to have a general idea of what the models and solutions to DTA/DTI are. Models are categorized into three main categories based on their input representations including sequence-based, structurebased, sequence-structure-based, and two secondary groups including complex-based, and utility-based models. Supplementary data which includes Metrics, datasets, baselines, and other information of all models are available here.[3] 

The structure of paper is as follows: 

- • Section 1 provides an introduction to the drug discovery process and the importance of DTI/DTA prediction. 

- • Section 2 provides an overview of input representations and the definition of drugs, proteins, and the problem used in the literature. 

- • Section 3 presents the models used in the literature in different categories. 

- • Section 4 discusses the datasets and evaluation metrics which are most used in the literature. 

- • Section 5 discusses the challenges and future directions in the field and concludes the paper. 

## **2. Input representations** 

This section provides an overview of various input representations used in the literature from two aspects of the problem which are proteins and drugs. The proper representation is a crucial part in analyzing and extracting the right features from proteins and drugs for learning the best pattern that the selected features can offer. Existing methods may use different representations for drugs and proteins or both can be represented in the same way. For example, One side can use sequence representation while the other side use graph representation, and then train a model on both representations. 

> 3 github.com/agmlcenter/Bioinformatics 

## _A. Vefghi et al._ 

**==> picture [244 x 137] intentionally omitted <==**

**Fig. 2.** Overview of various input representations. 

As Fig. 2 shows, inputs of DTI/DTA models can be string of sequences, graphs, vectors of information (e.g. physico-chemical properties) or any other form of data. The most common input representations for drugs are Simplified Molecular Input Line Entry System (SMILES), fingerprints, and molecular graphs, while for proteins, the most common representations are primary sequences, fingerprints, and protein graphs. To feed these inputs into the interaction learning models, encoding modules exist in most of models to convert the input data into a form that the model can understand. 

There are lots of programs and software that can be used to manipulate and visualize drugs or proteins, e.g. PyMOL [37] is a commonly used software. 

## _2.1. Drugs as ligands/compounds_ 

Drugs are often micro-molecules that interact with cellular constituents by causing a change in constituent function that results in an overall physiological response intended for therapeutic reasons. Drugs can activate a particular cell function in the body (Agonist), block a function (Antagonist), or even do the opposite of a function (Inverse agonist). Drug action describes the influence of a drug molecule on our cells in which it binds with at least one of the target’s binding sites. Individual drug classes bind to specific targets and individual targets recognize only specific classes of drugs, while no drug acts with complete specificity. Drugs are also referred as ligands which is just an expression for the small drug molecules attaching to proteins. In general, Molecules that bind to a target are called ligands, therefore, all drugs are ligands, but not all ligands are drugs. Examples of other types of ligands other than drugs are endogenous ligands (like hormones, neurotransmitters, and other signaling molecules), toxins, and environmental pollutants (like heavy metals). 

## _2.1.1. Drug sequences_ 

Simplified Molecular Input Line Entry System (SMILES) [38] is a commonly used representation for drugs which can be obtained and processed via the RDKit [39] library. SMILES is a common notation system for drugs that can use a canonicalization algorithm to generate unique ASCII string notations for each drug in respect to the threedimensional structure of drugs. In another words, SMILES of a drug consists of a series of characters representing atoms and bonds. With its compact nature and simple data handling system, SMILES provides standardized and unique molecular descriptions. 

The canonicalization algorithms first convert the SMILES to an internal representation of the molecular structure and then produces a unique SMILES string with another algorithm from that structure. One way of acquiring SMILES is through PubChem compound database based on the drug PubChem CIDs(or CHEMBL IDs) [40]. 

SELF-referencIng Embedded Strings (SELFIES) [41] are another notation system which are introduced so that all of the tokens or words of 

the SELFIES correspond to chemically valid molecules, while SMILES respective characters do not always correspond to chemically valid molecules. 

SMILES Arbitrary Target Specification (SMARTS) [42] is a powerful extension of the SMILES notation system, enabling the definition of molecular patterns beyond the representation of individual molecules. While SMILES provides a linear representation of a complete chemical structure, SMARTS allows for the specification of sub-structural motifs, functional groups, and other chemical features within a molecule. 

Embedding of SMILES strings can be obtained with pre-training Word2Vec [43], use a pre-trained model like Mol2Vec [44], or simply encode SMILES with One-hot encoding. Mol2Vec is an unsupervised learning method that generates vector representations of molecular substructures, drawing inspiration from word embedding in natural language processing. By training on a large corpus of molecules, it learns to encode chemical information, capturing relationships between substructures within a continuous vector space. 

## _2.1.2. Structural keys: Fingerprints_ 

Molecular fingerprints are conventional methods for encoding chemical compounds. They represent molecules as unique identifiers based on the presence or absence of specific molecular features within a defined radius around each atom. These features can include Motifs (specific substructures), functional groups, and other chemical properties. One common approach is to represent these features as a binary vector, where each bit corresponds to a specific feature. If a molecule possesses a particular feature, the corresponding bit is considered one; otherwise, it is zero. Fingerprint methods can also incorporate more complex representations, such as feature counts or continuous values. Some commonly used fingerprints are Extended-Connectivity Fingerprints (ECFPs)/Functional-Class Fingerprints (FCFPs)/Morgan fingerprint [45], ErG fingerprint [46], Daylight fingerprint [47], MACCS Keys [48], and The PubChem fingerprint [49] which can be acquired via RD-Kit. 

Morgan fingerprints are a class of circular fingerprints that encode the local chemical environment surrounding each atom within a molecule. These fingerprints are generated by iteratively expanding a circular neighborhood around each atom, considering neighboring atoms and their bond types. At each iteration, the atom’s environment is hashed into an integer, representing a unique fingerprint. This process captures the structural complexity of the molecule within a fixed-size bit vector, enabling efficient comparison and analysis. 

ECFPs are a specific type of Morgan fingerprint that has become a widely used standard in chemo-informatics. ECFPs are generated by extending the circular neighborhood around each atom to a specified radius, typically two or three bonds. This approach captures more extensive structural information compared to simpler fingerprints, including longer-range interactions and more complex sub-structural motifs. 

Another fingerprint that can be used for compounds is algebraic graph-based fingerprints (AG-FPs), which generate low-dimensional molecular representations with element-specific weighted colored algebraic graphs while preserving essential physical/chemical information and physical insight [50]. 

PaDEL-Descriptor [51] is a software using Java language to calculate the chemical small molecules descriptors. It includes 134-dimensional 3D descriptors, 1444-dimensional 1D, 2D descriptors, and 10 various fingerprints. 

## _2.1.3. Two-dimensional molecular topology graphs_ 

In this kind of representation, a 2D molecular graph is used which captures both the chemical and topological information (molecular formula, atomic type, bond type, and spatial arrangement). Atoms and chemical bonds are represented as nodes and edges of the graph in this form. To generate the node feature vectors in the drug graph physical– chemical properties of atoms or SMILES can be used. Graphs can be fed 

## _A. Vefghi et al._ 

into the models in the form of adjacency matrices, node features, and edge features. 

Some studies use R-radius sub-graphs as input representation of drugs [52]. R-radius sub-graphs are graphs where the graph’s vertices are the aggregation of all neighboring vertices and edges information within a radius r. 

Chemistry software tools such as DGL-lifeSci [53] (or DGLGraph [54]), Open Babel [55], and RDKit can be employed to convert SMILES to molecular graphs (using structure diagram generation (SDG) algorithms [56]) and extract useful features including, chemical bonds, hydrogen presence, electron properties, whether the atom is aromatic, and so on. 

## _2.1.4. Three-dimensional spatial structures_ 

In 3D structural format, atoms serve as vertices and bonds act as edges in a 3D graph. Like drug 2D graphs, node features can be calculated from SMILES or other properties. 

Researchers aim for representing drug molecules to be as accurate as possible while capturing their structural information. In these methods, the mesh representation splits 3D space into regular mesh units that function as volume elements. With the point cloud[4] representation method the three-dimensional molecular structure gets converted into a collection of discrete points where each point shows the position of atom elements. Voxel representation divides three-dimensional space into a series of small cube units, which are called voxels and maps atoms in molecules to the nearest voxel. 

Also, there are new ways to represent molecules in three-dimensional space like in [57] which is a novel representation of drug 3D structures and enhancement of the TSR-based method for probing drug and target interactions. 

## _2.2. Proteins as targets_ 

Drug-targets are mostly proteins macro-molecules like receptors (controlling signaling in the body), enzymes (catalyzing chemical reactions), carrier molecules (transporters like hemoglobin), and Ion channels. In this paper, we consider targets as proteins, which are the most common drug targets. Proteins exist as linked amino acids arranged in particular orders like a chain. The molecular unit called amino acid functions as the basic structural component that builds proteins. Twenty main types of amino acids are found in the proteins of living things, and the properties of a protein are determined by its particular amino acid sequence. 

Proteins have four levels of structure: primary, secondary, tertiary, and quaternary. The simplest level of protein structure, known as primary structure, is simply the sequence of amino acids in a polypeptide chain. The sequence of a protein is determined by the DNA of the gene that encodes the protein. The next level of protein structure, secondary structure, refers to local folded structures that form within a poly-peptide due to interactions between atoms of the backbone. The most common types of secondary structures are the alpha helix and the Beta pleated sheet. The overall three-dimensional structure of a polypeptide is called its tertiary structure. The tertiary structure is primarily due to interactions between the R groups of the amino acids that make up the protein. Lastly, protein sub-units come together and they give the protein its quaternary structure. 

Proteins are a lot more complicated to represent comparing to drugs due to various reasons. Some reasons are the lengthy sequence of proteins, different foldings, different conformations,[5] and vastness of combinations for proteins which are composed of different amino 

> 4 A point cloud is a set of data points in a three-dimensional coordinate system defined by X, Y, Z coordinates. 

> 5 the spatial arrangement of its constituent atoms, which determine the overall shape of the macro-molecule. 

acids. Another reason is the unknown protein structures which nowadays is to some extent handled via structure prediction models like Alpha-fold [58]. 

A protein pocket is a concave surface region on a protein where small molecules, such as drugs, can bind. These pockets are essential for the protein’s biological function. They often serve as active sites for enzymatic reactions or as binding sites for small molecules, including substrates, co-factors, and inhibitors. Some pocket detection models are [59–64] which are using 3D structure or other structures of proteins. The binding sites generally possess large and flat areas with high hydrophobicity. [65]. Additionally, large conformational changes in the binding region, such as the transition between open and closed states of the binding pocket, and the local secondary structure changes induced by the ligand, are associated with the ligand binding affinity [66]. Some studies have used probe points named ‘‘anchors’’ describing protein pockets for better prediction of DTI [67]. 

## _2.2.1. Protein sequences_ 

The most common approach of representing proteins involves the Protein sequences representation in which each protein is represented using the ordered text string of its different unique characters for each amino acid in the linear poly-peptide chain. No further information is accessible through this representation other than the names of amino acids in text form and their order in the protein chain sequence, therefore there is a need for text feature extraction including natural language processing techniques in these representations [30]. These methods take the amino acid sequence as input and try to capture sequence and structural patterns by learning the relative positions between amino acids in 1D representation to produce the best sequence embedding [68]. 

Common pre-processing for Protein sequences, involves converting amino acid sequences into N-gram segments (biological words) [69,70] or integers [71] sequences inspired by methods in NLP [72]. Protein sequences are commonly encoded as one-hot or labels or other novel methods [73]. One example of sequences is proposed by [74] which is called FASTA sequences (sequences of amino acids represented with specific characters). 

For capturing informative features from the protein sequences different algorithms prior to the main model can be used. For example, the Smith-Waterman algorithm compares these amino acid sequences to identify regions of similarity, which can indicate functional or evolutionary relationships between proteins. Alignment-free algorithms like Lempel Ziv Markov chain algorithm (LZMA)[6] can also be used. 

There are other traditional methods to process and extract features from the Protein sequences of proteins such as position-specific score matrix (PSSM) [75], and Hidden Markov Matrix (HMM) [76]. A PSSM is a matrix that represents the probability of amino acid occurrences at each position in protein sequences [77]. It is derived from a multiple sequence alignment (MSA) of homologous proteins. HMMs are statistical models that can be used to model biological sequences, including proteins. They are particularly effective for identifying protein classes, families and domains, which are often defined by specific patterns in the Protein sequences. Other popular protein sequence descriptors include Auto-correlation, CTD (Composition, Transition and Distribution) descriptor, Quasi-sequence order, and Protein Sequence Composition (PSC) [78]. 

Some models leverage pre-trained Word2Vec [43,79–85] or pretrained protein language models [86,87] to make the embeddings more expressive. Pre-trained Protein sequences protein models are trained on massive datasets of protein sequences, therefore, it is capable of predicting protein structures with high accuracy, even for challenging protein families [88]. ESM-2 [89], ProtBERT (BERT-based 

> 6 http://www.7zip.org/7z.html 

## _A. Vefghi et al._ 

pre-trained model on protein sequences using a masked language modeling objective.) [90], Prot2Vec [91], TAPE (Tasks Assessing Protein Embeddings) [92], and UniRep [93] are examples of these pre-trained Protein sequences protein models. 

One of the access points for Protein sequences is UniProt protein database based on gene names/RefSeq accession numbers (or UniProt IDs) [94]. 

## _2.2.2. Protein fingerprints_ 

A protein fingerprint is a unique pattern that characterizes a specific protein or a group of related proteins. This fingerprint can be derived from various properties of the protein, including its amino acid sequence, its 3D structure, or its biochemical properties. PROSITE and Pfam are two datasets that contain protein fingerprints. PROSITE contains protein domains, families, and functional sites represented as patterns and profiles [95]. Pfam contains a large collection of protein families, represented as multiple sequence alignments and hidden Markov models (HMMs) [96]. Also, Structural property sequences (SPS) (Secondary Structure, Solvent Accessibility, Hydrophobicity/Hydrophilicity, Charge, Flexibility/Rigidity) can be generated via SSPro [97] from protein sequences. 

Secondary Structure Elements (SSEs) are the localized, regular arrangements of the poly-peptide backbone within a protein. The most common SSEs are alpha helices and beta sheets, which are stabilized by hydrogen bonds between the backbone atoms. SSEs and Physicochemical characteristics of Amino Acids (e.g. non-polar, polar, acidic, basic) can be used as protein fingerprints. 

## _2.2.3. Protein feature graphs_ 

These methods represents proteins in graphical form and visual information, where nodes represent amino acids, atoms, or residues, and edges represent their real or custom made relationships. 

One common graph that is used instead of the whole 3D graph of proteins is the contact map graph. The whole protein structure produces complex graph topology together with prolonged training duration because proteins contain numerous atomic elements. Instead, a contact map (a form of adjacency matrix), which reflects the high-dimensional structure of a protein, can be used to reveal the interactions between protein residues (as they are less in number, only a few hundred) [98, 99]. Generally, two Cb atoms of residues in Euclidean space are in contact if the distance between them is less than a certain threshold. The structural features of Protein can directly be extracted from contact maps through CNN models or contact maps can be transformed into network topology to utilize GNNs. These interactions between residues make the contact map, which can be acquired using Pconsc4 [100] (uses a U-net architecture, which operates on the 72 features calculated from each position in the MSA) or evolutionary scale modeling (ESM) models [101]. ESM models can save alignment time by predicting contact maps without requiring protein sequence alignment. After predicting the contact map a threshold is used to create the edges in graph. 

Another graph that can be used is 2D pocket graphs which are constructed based on distances of amino acids in pocket regions of proteins. These graphs are subsets of the whole protein graph and only contain the pocket area of the protein. 

## _2.2.4. Protein 3D structure_ 

Three dimensional graph of proteins can be used to represent proteins in a more detailed way. Each node of the graph can be amino acids or atoms and edges can be the bonds between them, but this representation is not common due to the complexity of the structure and the vast number of atoms in proteins. 

Protein 3D structure prediction is the process of predicting the three-dimensional structure of a protein from its amino acid sequence which is a challenging problem in drug discovery. Traditionally, for 

acquiring the 3D structure of proteins, researchers use X-ray Crystallography, Nuclear Magnetic Resonance (NMR), or 3D Electron Microscopy [102–104]. However, these methods are too slow and costly. Other computational approaches tried to solve this problem like homology modeling techniques (comparative modeling, protein threading and segmenting and etc.). Crystallography makes better resolution than NMR but some proteins cannot be crystallized; therefore, NMR is needed which can present different conformations of proteins. The state-of-the-art computational method, Alpha-fold model, uses deep learning approaches to predict the 3D structure of proteins by utilizing attention heads and Multiple sequence alignment (MSA) on evolutionary similar Protein sequences [58]. Protein structure prediction with pre-trained models provides key information for CPI and DTA prediction, however, selecting a fast and accurate method to improve the efficiency is very important. 

Another graph that is used recently is pocket graph representation of proteins. In this representation, the protein is represented as a graph just in the pocket area and not the whole graph, therefore, the construction of graphs can be more manageable. 

## _2.3. Drug-target complexes_ 

In these form of representations drugs and targets are not treated individually, instead, they are considered as complexes and structures from crystallized forms. Approaches based on this representation are limited to known protein ligand complex structures. As these structures are often unavailable, they often need to be first predicted by docking individual structures of proteins and compounds together. 

Features like each atom’s element type, hybridization, bonding information, structural properties (hydrophobicity, aromaticity, hydrogen bonding), partial charge, molecule type (protein or ligand), and van der Waals radius can be extracted and used from the 3D structure of the complexes. Open-Babel cheminformatic tool [55] can be used to extract these features from the 3D structure of the complexes. 

## _2.3.1. Interaction network graph representation_ 

The construction of interaction network graphs relies on threedimensional drug-target complex structures. Researchers generate the graph by choosing particular atoms between the drug molecules and target proteins. Typically, they choose the carbon alpha atoms of the amino acids in the target protein, as well as all atoms from the drug molecule. An edge is connected between the corresponding nodes in the graph if the distance between two atoms is less than a predefined threshold. Any atoms or amino acids that are not involved in any interactions are removed. This graph can then be used as input for models to predict the binding affinity or other properties of the drug-target interaction. 

## _2.3.2. 3D structural spatial grid representation_ 

While interaction network graphs offer valuable insights, they may overlook certain interactions by focusing on a subset of atoms. To capture the complete spatial arrangement of all atoms, 3D spatial grid representations are employed. These representations, coupled with 3D Convolutional Neural Networks (3D-CNNs), can effectively extract key structural features important for drug-target binding. 

## **3. Overview of DTI/DTA prediction methods** 

In this section, an overview of the models used in the literature for DTI/DTA prediction is provided. First, some traditional methods are discussed, then the problem is formulated in two main tasks, and finally deep learning methods are presented in three main categories and two secondary groups. 

## _A. Vefghi et al._ 

## _3.1. Non-computational approaches_ 

The field of drug-target interaction (DTI) has evolved significantly over time, with early research primarily relying on classical methods involving chemical-biological experiments. These experiments, often conducted in ‘‘wet laboratories’’, utilize a variety of experimental techniques to investigate the interactions between drugs and biological targets.[7] These methods include both in-vivo[8] and in-vitro[9] Most of these experiments are well known to be accurate but time consuming and costly. These limitations arise from the need for extensive laboratory setups, animal models, and the long timescales required to observe biological effects. As more compounds are being synthesized and new diseases are being introduced, the need for more accurate, faster and efficient methods to handle large amounts of datasets and component properties rises. 

## _3.2. Computational methods_ 

In response to the mentioned challenges in previous section, computational methods and in-silico approaches have emerged as powerful alternatives. These methods offer significant advantages, such as the ability to handle large datasets, model complex biological systems, and simulate drug interactions without the need for physical experimentation. Computational approaches, including molecular docking, quantitative structure–activity relationship (QSAR) modeling, and machine learning-based prediction, have been widely adopted to reduce the search space for potential drug candidates, predict their efficacy, and prioritize compounds for further testing. These methods not only improve efficiency but also significantly reduce the costs associated with experimental research, allowing for high-throughput screening of compounds and facilitating the discovery of novel therapeutics.[105] 

Machine learning (ML) is a subset of computational approaches in drug-target interaction (DTI) prediction, characterized by data-driven modeling and pattern recognition. While all ML methods are computational, not all computational approaches involve learning; many rely on structural, rule-based, or simulation techniques. ML has gained prominence for its predictive capabilities, often complementing traditional methods to improve performance and generalizability. 

In most classic machine learning approaches, the hand-crafted features are used [106]. In recent years, however, it is shown that integrating feature learning capabilities into machine learning-based models improves prediction performance [107–110]. Some traditional machine learning method for drug-target interaction prediction are similarity-based (Bipartite local models (BLM) [111], K-nearest neighbor (KNN) [112], Kronecker Regularized Least Squares (KronRLS) [113], COSINE [114], KRONRLS-MKL [115], BLM-NII [116]), feature-vectorbased (Support Vector machine (SVM) [117], Adaptive Boosting Support Vector machine (Adaboost-SVM) [118]), and semi-supervised (Restricted Boltzmann machines (RBMs) [119], Gaussian Interaction Profiles (GIP/RLS-Kron) [120], and Laplacian Regularized Least Squares (LapRLS) [121]). Most of these methods cannot automatically extract high-level hidden features from drugs and proteins [122], however, deep learning models can overcome this limitation [123]. 

> 7 A wet lab is a laboratory where drugs, chemicals, and other biological materials are analyzed and tested using various liquids and reagents, such as in vitro cell cultures or animal tissues. 

> 8 Research conducted on living organisms, where the drug is administered, and its effects are observed in the biological context of the whole organism. This can provide valuable insights into pharmacodynamics, toxicology, and efficacy. 

> 9 Research conducted in controlled laboratory environments, such as test tubes, petri dishes, or cell cultures. This method allows researchers to isolate specific interactions without the complexity of a whole organism, often used for initial screening of drug efficacy and toxicity. 

KronRLS [113] uses kernels built from molecular descriptors of the drugs and targets within a regularized least squares regression (RLS) framework. Following standards of kernel learning methods, they first defined an objective function where the kernel function indicated the similarity of two drug-target pairs in the Hilbert space. Then, they regarded the problem of learning a prediction function as finding a minimizer of the objective function with the aim of binding affinities prediction. 

SimBoost [124] uses the affinity similarities among drugs and among targets to build new features. After training gradient boosting machine based on final features of drug-target pairs, SimBoost can be applied to predict binding affinities of unknown drug-target pairs. 

The following subsections outline key categories of computational approaches commonly used for drug-target interaction (DTI) and drugtarget affinity (DTA) prediction, reflecting the core strategies in modern in-silico drug discovery. 

## _3.2.1. Scoring methods_ 

Scoring models estimate the likelihood of a drug-target interaction. Main difference between these algorithms and others is that most of them they try to score an interaction between a drug and a protein when they have the interaction site information. Models like AGL-Score (Algebraic Graph Learning Score) [125], X-Score (based on empirical force field calculations) [126], ChemScore, ChemPLP [127,128], AutoDock Vina, and AutoDock (calculates score by docking simulation) [129] are classic scoring models. Newer scoring methods are RF-Score (Random Forest Score) [130], kNN-Score, OnionNet, K-DEEP, Pafnucy. Some of these models require significant computational resources and are limited. 

Because of the simplicity of calculation and their close relationship with physics-based interactions, empirical scoring functions are still used. The empirical scoring functions have been implemented to various docking programs: DOCK [131,132], AutoDock [133], AutoDock Vina [134], Glide [135], GOLD [136], FlexX [137], and Surflex-DOCK [138]. 

Knowledge-based scoring functions basic assumption is highly frequent atomic pairs (distances) contribute more to a binding affinity than the less frequent ones. The advantage of knowledge-based scoring functions is the computing cost since they only require distance calculation. Examples of knowledge-based scoring functions are DrugScore [139], IT-Score [140], SMoG [141], DFIRE [142], and PMF [143]. 

## _3.2.2. Similarity/distance-based methods_ 

These methods assume that similar ligands bind to similar proteins, and vice versa and show similar properties and biological activities [144]. In these methods, different similarity measures can be used, including, chemical/expression/ligand/annotation/side effectbased for drugs [145] and Smith-Waterman alignment algorithm for proteins [113]. One example of these approaches is QSAR uses machine learning methods to compare a candidate ligand with the set of all known ligands to infer its binding capability [146,147]. These methods have some shortcomings, for instance conformation complexity, or in ligand-based methods, not using protein information and just relying on the similarity between ligands, therefore limiting the search space to ligand space only. Also, they need a large amount of ligands to form a good information space to use for the interaction prediction whereas there are not sufficient ligands for each particular protein. 

## _3.2.3. Structural methods_ 

Structure-based methods use the structural information of proteins or drugs, such as 3D coordinates or secondary structures or sequences, as input to represent protein and drug molecules. 

Some of these approaches use the 3D structure of proteins and ligands (which may not be available for all of them) and an interaction scoring function like molecular docking simulation to calculate the 

## _A. Vefghi et al._ 

binding energy [134,148]. These 3D structures can be obtained from experimental methods like X-ray crystallography or NMR spectroscopy, or predicted using computational methods [102,149]. Structural methods can be divided into three categories by the type of scoring function: the classic scoring function methods [150], machine learning scoring function methods [151,152] and deep learning scoring function methods [82,153]. The main part of these methods is to accurately model the three-dimensional structure of proteins and compounds. The limitations of traditional structural approaches are the vastness of search space (therefore time consuming on large scale), unknown protein 3D structures, and unfeasiblity of applying methods like docking simulation on some cases [154,155]. Moreover, there are other non-machine learning methods available for computing affinity, such as FEP (Free-Energy Perturbation) [156] and MM/GBSA (or MM/PBSA) [157]. These traditional methods are very slow and require significant amount of computation resources. Drug compounds can directly dock to determine binding affinity when proteins have well-established structure information. However, numerous proteins lack such structural details, and even with extensive time dedicated to homology modeling, obtaining comprehensive structural information remains uncertain [158]. 

## _3.2.4. Feature-based methods_ 

In these approaches, Feature vectors of drug-target pairs are obtained from their properties or by learning from raw data, and then fed into various classifiers or regressors [25]. Since both ligand-based and target-based aspects are considered in feature-based methods, they can be assigned to the so called ‘‘Chemo-genomic’’ approaches. 

Chemo-genomics approaches use the information of proteins and drugs altogether and unify the chemical space of drugs (molecular weight, logP, hydrogen bond donors/acceptors, functional groups, etc.) and genomic space of proteins (protein sequences, structures, functions, pathway information, etc.) to make interaction predictions. chemogenomics deals with the systematic analysis of chemical-biological interactions and can use extensive biological data that is readily available in public datasets. These data often represent high-level biological relationships and associations as features [105,159]. The chemo-genomics methods can further be classified into feature-based and similaritybased methods [160]. The feature-based methods represent the drugtarget pair with a vector of descriptors. The various properties of drugs, as well as the proteins, are encoded as corresponding features. The inputs of these methods are different feature vectors that may be produced by combining the properties of drug and targets and then they are fed into various machine learning models. On the other hand, a variety of similarity-based methods have also been developed to calculate the similarity between the drug compounds and target proteins. Various kernel functions have been defined that make use of similarity matrices which are computed using different techniques and measures. 

## _3.2.5. Matrix factorization-based models_ 

The approach for these models often involves decomposing the drug-target interaction matrix into two lower dimensional matrices using matrix factorization method. NRLMF [161] focuses on modeling the drug-target interaction probability by logistic matrix factorization, where the properties of drugs and targets are represented by drugspecific and target-specific latent vectors, respectively. This model proposes regularization to incorporate neighborhood information for the local structure of the drug-target interaction data. NRLMF _𝛽_ [162] is NRLMF with beta distribution rescoring which addresses the issue of limited sample information leading to inaccurate predictions. KBMF2K [163] employs Bayesian matrix factorization on kernel matrices obtained from drug and target information. SPLCMF [164] uses collaborative matrix factorization techniques and utilizes a self-paced learning strategy based on weighted low-rank approximation to progressively select training samples and control the feature learning process. 

**==> picture [241 x 192] intentionally omitted <==**

**Fig. 3.** Overview of general frameworks used in deep learning methods. Red blocks are seen in most of the models. Blue blocks are modules that models have. 

## _3.3. Deep learning methods_ 

Predicting the potential space of binding sites and extracting the best features related to these sites is a key challenge in DTI/DTA. Many Deep learning-based methods tried to overcome the challenges with various models and mechanisms including The convolutional neural networks (CNNs) [165,166], graph neural networks (GNNs) [167– 172], non-Euclidean-structured data in GNNs [173–175], equivariant graph neural networks (EGNNs) [176,177], feed forward neural networks (FNNs) [178], long short term memory networks (LSTMs), recurrent neural networks (RNNs) [179], attentions (multihead attentions, self attentions, cross attentions) [180–184], autoencoders [185– 188], pre-training [189], transformers [190–193], bidirectional encoder representations from transformer (BERT) [194,195], language models [196,197], image inputs [198,199], Hierarchical learning and modeling [200,201], neural factorization machine (NFM) [202,203], constrastive learning [204], and interactive learning [205]. Some models try to be the fastest models to predict DTA [206–208], some try to overcome the limitations of models like CNNs which only works on a particular region of information, excluding comprehensive details, and some try to learn the best interaction by using interactive learning modules. 

Except some novel studies [209,210], as Fig. 3 shows, deep-learningbased methods include data pre-processing and encoder, a drug feature extraction module, a protein feature extraction module, combination module, and a prediction module in general and unlike traditional methods, these methods can extract high-level features automatically [211]. Most methods in drug-target prediction which are called Y-shaped by this review [21], extract features from both drugs and proteins, then run deep learning model on them to get an embedding for each side, and concatenate them and apply head modules like a fully connected layer (FC) to get the final prediction output. Furthermore, deep learning methods in DTI or DTA sometimes have two different kinds of model as the type of the drug input or protein input can be different. For example, GNN as a structural model can handle the feature extraction of molecular graphs of drugs while LSTM as a sequence model handles the feature extraction of string protein sequences. 

In the context of drug–target interaction prediction, architectural choices directly impact the model’s ability to capture complex biological and chemical relationships. While Convolutional Neural Networks have been widely used for extracting local patterns from sequences (e.g., SMILES or FASTA formats), they exhibit inherent limitations in 

## _A. Vefghi et al._ 

representing non-Euclidean molecular structures. CNN-based models such as DeepDTA [212] and WideDTA [213] demonstrate strong performance on sequence-based tasks but often fail to incorporate the topological intricacies of molecular graphs. CNNs are computationally efficient and suitable for scenarios where structural data is unavailable or noisy. However, their reliance on fixed receptive fields may overlook global dependencies unless supplemented with deep stacks or attention mechanisms. 

Graph Neural Networks (GNNs), on the other hand, operate directly on graph-structured data, such as molecular graphs or protein interaction networks. This structural flexibility allows GNNs to model intricate spatial dependencies, such as atom–atom or residue–ligand interactions, that are critical in DTI tasks. In particular, models like GraphDTA [71] and DGraphDTA [98] have shown that graph-based encoding leads to superior generalization in tasks involving molecular docking, binding pose estimation, and structure-aware prediction. GNNs outperform sequence-based architectures in 3D settings or tasks involving protein–ligand docking, where the spatial configuration is essential. 

GNNs outperform CNNs in scenarios where drug molecules are better represented as graphs and targets require relational encoding beyond linear sequences. Their message-passing mechanisms allow for contextual aggregation of node-level features, capturing subtle pharmacophore or binding site configurations. Moreover, recent advances in hybrid models have integrated CNNs for learning sequence-derived motifs and GNNs for structural context modeling, demonstrating synergistic gains in performance. 

RNNs, particularly LSTM and GRU variants, perform well in tasks where the sequential nature of inputs plays a dominant role — such as modeling SMILES strings or amino acid sequences of proteins. Their ability to capture long-range dependencies makes them suitable for learning latent representations of molecular sequences. For instance, DeepAffinity [179] utilizes bidirectional RNNs to encode both drug and protein sequences and achieves strong performance on sequenceonly DTI datasets. However, RNNs struggle with parallelization and are less effective for capturing spatial structures, limiting their utility in structure-aware DTI scenarios. 

Transformers have recently gained traction in DTI tasks due to their attention mechanisms, which effectively capture global dependencies in long sequences. Their scalability and ability to integrate multiple input types make them well-suited for multimodal DTI tasks involving textual, graph, and structural features. MolTrans [214], for instance, applies self-attention to drug substructures and protein domains, enabling the model to learn inter-molecular dependencies across representation types. Transformers are especially advantageous in zeroshot or few-shot DTI learning settings. Transformers require large volumes of labeled training data to effectively learn representations. This poses a challenge in DTI prediction where gold-standard labeled datasets (e.g., BindingDB, Davis, KIBA) are often small or imbalanced. In such scenarios, Transformers may overfit to limited examples and fail to generalize, especially in zero-shot learning or cold-start scenarios (i.e., unseen drugs or targets). Furthermore, transformers require explicit encoding of sequence order using sinusoidal or learnable positional encodings. However, such encodings may not fully capture biological notions of residue proximity, active sites, or flexible motifs, especially when modeling variable-length proteins or circular/multichain binding sites. 

Some studies [84,215] try to learn the interactive features of drugs and proteins alongside the two separate pipelines. Because most of the models are hybrids of other models as we are dealing with two spaces of problems (drug and protein space), therefore the categorization of the methods is better not to be based on model architecture type, instead it should be based on type of the inputs. 

Some mentioned models are ligand-target or compound-target interaction prediction methods, and are used for predicting the interaction between a ligand and a target protein, Drug-target interactions are a 

specific type of protein-ligand interactions, where the ligand is a drug molecule. Many of the fundamental principles and modeling techniques used in protein-ligand interaction studies are directly applicable to drug-target interactions. Discussing protein-ligand interaction models can provide a broader context and deeper understanding of the underlying principles involved in drug-target interactions. Most of the DTA models mentioned in the following sections can also be used for DTI task with applying a threshold on binding affinity datasets, changing the head of the framework and altering the loss of the model. 

## _3.4. Formulating the drug–target problem_ 

Given a set of drug molecules and a set of potential target proteins, the objective is to predict whether a drug molecule will bind to a target protein and, if so, with what binding strength. In most cases, the binding site of the proteins are unknown and the only information is the structure of drug and protein. Consequently, the objective is not to predict a specific binding interaction at a known site, but rather to determine the likelihood of any potential interaction between the drug and the target. This problem can be formulated in two major ways: as a binary classification task or as a continuous regression task. 

## _3.4.1. Binary drug–target interaction (DTI) prediction_ 

In this task formulation, the model aims to predict whether a drug– target pair will interact, producing a binary outcome: 1 (interaction) or 0 (no interaction). This is typically done by applying a threshold on experimentally derived binding values (e.g., IC50, Kd, or Ki). If _𝐴_ ( _𝑑𝑖, 𝑡𝑗_ ) _>_ threshold, the pair is labeled as interacting; otherwise, it is non-interacting. This binary classification task is commonly referred to as Drug–Target Interaction (DTI) prediction or Drug–Target Pair prediction. 

## _3.4.2. Continuous binding affinity (DTA) prediction_ 

In the regression formulation, for drug molecules _𝐷_ = { _𝑑_ 1 _, 𝑑_ 2 _,_ … _, 𝑑𝑛_ } and target proteins _𝑇_ = { _𝑡_ 1 _, 𝑡_ 2 _,_ … _, 𝑡𝑚_ }, the goal is to predict _𝐴_ ( _𝑑𝑖, 𝑡𝑗_ ), which represents the continuous-valued binding affinity of drug _𝑑𝑖_ to target _𝑡𝑗_ . A higher value of _𝐴_ ( _𝑑𝑖, 𝑡𝑗_ ) indicates stronger binding. This formulation is referred to as Drug–Target Affinity (DTA) prediction and is more informative but also more challenging, as it must model nuanced physicochemical properties such as steric hindrance and electrostatic compatibility. 

Protein–ligand interaction prediction is a related task that focuses specifically on interactions between proteins and small ligands. Similarly, Component–Protein Interaction (CPI) prediction generalizes the interaction modeling to include ligands, drugs, and other small molecules as components. These tasks can be addressed using both binary classification and regression strategies, depending on the experimental or application context. 

Throughout this paper, since DTI and DTA address closely related problems and often share many features like input representations, we did not separate them entirely. However, we made sure to mention DTI and DTA methods separately where needed – e.g., in the next section – to maintain clarity. 

## _3.5. Deep learning methods categorization based on input representation_ 

As Fig. 4 shows Deep learning approaches are divided into three main categories: sequence-based methods, structure-based methods, and sequence-structure-based methods. Sequence-based methods deal with drug and protein sequence inputs, structure-based methods get both drug and protein inputs as graphs, and sequence-structure-based methods are the models that get hybrid inputs of drug and protein graphs and sequences. It is important to note that methods employing utility and complex drug target networks, while fitting into these categories based on their input types, represent a distinct and significant 

_A. Vefghi et al._ 

**==> picture [244 x 96] intentionally omitted <==**

**Fig. 4.** Overview of Categorization for DTI/DTA Deep Learning (DL) Models. Models are categorized into three primary categories (sequence-based, structure-based, and hybrid-based) and two secondary categories (utility-based and complex-based). Each model is further classified according to its specific task (DTI or DTA). 

approaches within drug–protein relation prediction, therefore they are discussed in separate sections. 

Appendix D provides the publication timeline of the models and their relative importance based on citation counts sourced from Google Scholar. 

## _3.5.1. Sequence-based methods_ 

Sequence-based deep learning methods mainly use the sequences of drug and proteins as inputs which can be SMILES and primary sequences [216]. These methods mainly ignore the topologies of drugs and protein molecules, therefore, they cannot utilize the structure information of the molecules. However, they are relatively less timeconsuming and faster in feature engineering and model prediction modules than other methods because they deal only with some strings of sequences. In the following paragraphs, an overview of some sequencebased methods is provided and tabulated in Table 1. Corresponding inputs for each model is shown in the table in Appendix C. 

## _(a) continuous affinity prediction methods_ 

- • DeepDTA [212] employed two separate 1D-CNN modules to learn representations from the Protein sequences and SMILES strings (encoded as label encodings) and combine these two representations to feed into three fully connected layers block which was called DeepDTA. They evaluate the effectiveness of CNN blocks by replacing one pipeline with similarity matrices (with S-W and PubchemSim algorithms) and testing different combinations of it. DeepDTA compares its results to the KronRLS [113] algorithm and SimBoost [124] in which both used traditional machine learning algorithms and utilized 2D-representations of the compounds in order to obtain similarity information. In DeepDTA study, 1D representation of protein and drugs were preferred over 3Dstructures of the binding complexes because there were limited to known protein ligand complex structures, with only 25 000 ligands reported in PDB in that time [217]. 

- • WideDTA model [213] is an extension of DeepDTA in which the sequences of the drugs and proteins are first summarized as higher-order features. For example, the drugs are represented by the most common sub-structures (the Ligand Maximum Common Substructures (LMCS) [218]), while the proteins are represented by the most conserved sub-sequences (the Protein Domain profiles or Motifs (PDM) from PROSITE [219]). There are four inputs (protein sequence words, ligand sequence words, LMCS, PDM) to the 2 layered CNN models and output is followed by a concatenation and three FC layer. 

- • Deepaffinity [179] used a seq2seq auto-encoder model to learn protein and compound representation in an unsupervised manner. Next, the output is fed into an attention layer, and the output is given to a one-dimensional convolutional layer. The outputs of proteins convolutional layer and compounds convolutional layer are concatenated and fed into the fully connected layers. 

- • MT-DTI [220] propose a new MBERT drug molecule representation based on the self-attention mechanism and a MaxPool representation and CNNs module for proteins, followed by multilayered interaction dense layers to predict affinity scores. 

- • Co-VAE (co-regularized variational autoencoder) [221] used two variational autoencoders for generating drug SMILES and protein sequences, respectively, and a co-regularization part for generating the binding affinities. This model tries to maximize the lower bound of the joint likelihood of drug, target and their affinity. 

- • GANsDTA [222] comprises two GANs for feature extraction and a regression network for prediction. Each GAN model gets drugs or proteins sequences and learn them with a discriminator module and a generator module which produces fake noisy data. 

- • DeepCDA [223] uses two modules which are a combination of convolutional neural networks and long short-term memory networks, to analyze the structure of both the compound and the protein. CNN captures local patterns while LSTM learns the global patterns and far dependent sections. A key innovation is the use of a two-sided attention mechanism, which allows the model to be more interpretable and also focus on the most important parts of the compound and protein structures. Additionally, the model incorporates an adversarial discriminative domain adaptation method (ADDA) to improve its performance on new, unseen datasets and do the inference in cold setting. The effectiveness of this new method is demonstrated through experiments on three widely used datasets: KIBA, Davis, and BindingDB. 

- • DeepDTAF [224] integrates global and local features of proteins including protein sequence, protein-binding pockets, and secondary structural properties and SMILES of drugs. These features are then fed into embedding layers, dilated convolutions, and convolution layers for DTA prediction. DeepDTAF utilizes the pockets obtained from the protein compound complex, which suggests that the pockets used in the DeepDTAF are the ones where the interaction occurs, therefore it cannot generalize to unseen drug-target complexes. 

- • ML-DTI [225] formulated the DTA problem from a global perspective by adding mutual learning layers between the two pipelines. The mutual learning layers consist of multi-head attention and position-aware attention. 

- • MATT-DTI [226] uses a relative self attention for drug sequences and a Multi Head Attention to combine the results. CNNs are used for FASTA sequences of proteins. 

- • SimCNN-DTA [227] calculates the Smith-Waterman and Tanimoto similarity of proteins and drugs, respectively and uses 2D CNN for their outer product to predict DTA. 

- • FingerDTA [228] utilizes CNNs to extract local patterns from drug and protein one-hot vectors and use generated fingerprints as a guide to predict DTA. 

- • MultiscaleDTA [229] uses multiscale CNNs and pooling with self attention for both drugs and protein sequences. The extraction of different scale of features allow the model to learn the features in multiple levels. 

- • CSatDTA [230] enhances the DTA prediction with CNNs by using a convolution model with self-attention mechanisms on molecular drug and target sequences. Furthermore, a web server was used to implement the CSatDTA model.[10] 

- • AttentionDTA [231] utilizes a label encoder, embedding layer and a 1D-CNN block to extract features from both drugs and proteins separately. A bilateral multi-head attention and a multi layer perceptron layer is used for the head of the framework to predict the affinity. 

> 10 http://nsclbio.jbnu.ac.kr/tools/CSatDTA/ 

_A. Vefghi et al._ 

**Table 1** 

Summary of sequence-based models. 

|**Table** **1**<br>Summaryofsequence-basedmodels|||||
|---|---|---|---|---|
|.<br> Model<br>Task<br>Architecture|Drug/Ligand|models|Protein/Target models|Extra models|
|FastDTI<br>DTA<br>Comb-FC<br>Dense<br>Dense<br>Dense<br> DeepDTA<br>DTA<br>Comb-FC<br>CNN<br>CNN<br>N/A<br> WideDTA<br>DTA<br>Comb-FC<br>CNN<br>CNN<br>CNN<br> MATT-DTI<br>DTA<br>MHA-FNN<br>SA, FNN and CNN<br>CNN<br>MHA<br> TC-DTA<br>DTA<br>Comb-FC<br>CNN<br>Encoder blocks<br>N/A<br> BiComp-DTA<br>DTA/DTI<br>Comb-FC<br>CNN<br>3 FCs<br>N/A<br> DeepDTAF<br>PLA<br>Comb-FC<br>Dilated conv<br>Dilated conv<br>3 Convs<br> CAPLA<br>PLA<br>Comb-FC<br>1D-Dilated Conv<br>1D-Dilated Conv<br>CA<br> DeepAffinity<br>CPA<br>Comb-FC<br>RNN-Attention-CNN<br>RNN-Attention-CNN<br>N/A<br> ImageDTA<br>DTA<br>Comb-FC<br>Multiscale 2D-CNNs<br>1D-CNN<br>BiLSTM, Skip concatenations<br> FingerDTA<br>DTA<br>Comb-FC<br>Dense Convolutional Block CNN, FC<br>Dense Convolutional Block CNN, FC<br>N/A<br> DCGAN-DTA<br>DTA<br>Comb-FC<br>DCGAN+CNN<br>DCGAN+CNN<br>BLOSUM encoding for protein<br> SimCNN-DTA<br>DTA/DTI<br>1pipe-FC<br>2D-CNN<br>2D-CNN<br>N/A<br> MT-DTI<br>DTA/DTI<br>Comb-Multilayered FFN-FC<br>Transformer<br>CNN<br>Dense network<br> ML-DTI<br>DTA<br>Comb-FC<br>3Convs+maxpool<br>3Convs+maxpool<br>Mutual learning blocks<br> MT-DTA<br>DTA<br>Comb-FC<br>CNN + Transformer<br>CNN + Transformer<br>Mutual learning with SA<br> MDF-DTA<br>DTA<br>Comb-FC<br>Mol2Vec, GIN, E2NN<br>ProVec, BERT, ESM-Fold<br>N/A<br> MultiscaleDTA<br>DTA/DTI<br>Comb-FC<br>Multi-scale CNNs+SA<br>Multi-scale CNNs+SA<br>N/A<br> AttentionDTA<br>DTA<br>Comb-BAH-FC<br>Encoder-CNN<br>Encoder-CNN<br>N/A<br> ArkDTA<br>DTA<br>Comb-FC<br>MHA+Pooling, Pooling by MHA<br>MHA+Pooling, Pooling by MHA<br>N/A<br> CSatDTA<br>DTA<br>Comb-FC<br>SA augmented Conv block<br>SA augmented Conv block<br>N/A<br> MRBDTA<br>DTA<br>Comb-Attention-FC<br>Modified Transformer<br>Modified Transformer<br>N/A<br> DTITR<br>DTA<br>Comb-FC<br>(CA) Transformer-encoder<br>(CA) Transformer-encoder<br>N/A<br> DGDTA<br>DTA<br>Comb-FC<br>GATv2, GATv2+GCN<br>BiLSTM+CNN<br>Dense layers<br> TransVAE-DTA<br>DTA<br>Comb-FC<br>Drug encoder<br>Target encoder<br>Adaptive attention pooling<br> DEAttentionDTA<br>DTA<br>Comb-FC<br>Dynamic word embedding+MHA<br>Dynamic word embedding+MHA<br>SA<br> GANsDTA<br>DTA/DTI<br>Comb-Convolutional regressor<br>GAN<br>GAN<br>convolutional regressor<br> TEFDTA<br>DTA<br>Comb-FC<br>Transformer encoder<br>CNN<br>N/A<br> PLAPT<br>PLA<br>Comb-Linear, FC<br>ChemBERTa<br>ProtBert<br>N/A<br> MREDTA<br>DTA<br>Comb-Linear<br>BERT, Transformer encoder<br>Transformer encoders<br>N/A<br> DeepCDA<br>CPA/CPI<br>Comb-BAH<br>CNN-LSTM<br>CNN-LSTM<br>N/A<br> FusionDTA<br>DTA<br>Comb-Attention-MLP<br>BiLSTM<br>BiLSTM<br>DNN<br> Co-VAE<br>DTA<br>Comb-FC<br>VAE<br>VAE<br>Co-regularization part<br> AffinityVAE<br>PLA<br>Mutual learning, Comb-Resnet<br>GRUMultiEncode<br>Pretrained Model, GRU<br>VAE<br> ELECTRA-DTA<br>DTA<br>Comb-FC<br>Pretrained ELECTRA + SE<br>Pretrained ELECTRA + SE<br>N/A<br> PCNN-DTA<br>DTA<br>Comb-FC<br>Feature pyramid network<br>Feature pyramid network<br>2 MHA, RegressionNet|||||
|BridgeDPI<br>DPI<br>Comb-FFN<br>Conv+POOL, FFN<br>Conv+POOL, FFN<br>3Graph-Conv<br> PHCDTI<br>DTI<br>Comb-FC<br>1D-CNN<br>1D-CNN<br>MHA, Pair-interaction layer<br> DeepConv-DTI<br>DTI<br>Comb-FC<br>FC<br>CNN<br>N/A<br> EnsembleDLM<br>DTI<br>Comb-FC<br>Linear and Conv1D<br>Linear and Conv1D<br>N/A<br> Hu et al.<br>DTI<br>Representation Comb-1 pipe<br>2D-CNN<br>2D-CNN<br>N/A<br> MCL-DTI<br>DTI<br>Comb-FC<br>CNN backbone+MSA, MSA+MCA<br>MSA+MCA<br>N/A<br> CWI-DTI<br>DTI<br>Comb-FC<br>SDSAE<br>SDSAE<br>CNN<br> HypAttentionDTI<br>DPI<br>Comb-FC<br>CNN<br>CNN<br>Attention+Pooling<br> MPS2IT-DTI<br>DTI/DTA<br>Comb-FC<br>Conv 2D layers<br>Conv 2D layers<br>Dense layers<br> MFDR<br>DTI<br>1pipe-FC<br>Stacked auto-encoder, SVM<br>Stacked auto-encoder, SVM<br>N/A<br> DeepDTI<br>DTI<br>1pipe-FC<br>Deep Belief Network<br>Deep Belief Network<br>N/A<br> MolTrans<br>DTI<br>Interaction module-Decoder<br>Transformer<br>Transformer<br>FCS mining module<br> AMMVF-DTI<br>DTI<br>Comb-MLP<br>BERT-Attention<br>GAT-Attention<br>NTN, ITM<br> DeFuseDTI<br>DTI<br>Comb-MLP<br>GCN<br>CNN residual connection blocks<br>Multiview attention learning<br> DrugVQA<br>DPI<br>Comb-FC<br>BiLSTM, MHA<br>DynCNN, Sequential attention<br>N/A<br> FOTF-CPI<br>CPI<br>Comb-FC<br>Transformer encoder<br>Transformer encoder<br>Local affinity attention<br> CA-DTI<br>DTI/DTA<br>Comb-FC<br>Transformer encoder<br>Transformer encoder<br>CA|||||



- • MRBDTA [232] consists of three main parts including, embedding and positional encoding, Trans block, and the head. This models utilizes transformers and skip connections for drug and protein sequences to predict DTA and offer some interpretability as it uses attention weights. 

- binding affinity. Furthermore, FusionDTA leverages knowledge distillation to combine the predictions from multiple models. 

- • AffinityVAE [236] (Affinity variational autoencoder) uses interaction feature mapping and a variational autoencoder, which consists of A multi-objective model that combines the affinity prediction and ligand generation based on data augmentation to validate the prediction performance. The design of the adaptive autoencoder of target chemical properties and interaction feature maps allows them to generate new ligands similar to known ligands and add them to the original training set. The protein sequences are first encoded on a pre-trained protein language model to fully capture their local and global structural information of the protein. For the ligand SMILES sequence, the first branch represents SMILES as an atom graph to extract the high-order structure information of the ligand, while the second branch feeds the ligand into a one-dimensional sequence feature extraction module in order to extract its atomic-level information. Furthermore, the extracted protein and ligand features are fed into the mutual 

• DTITR [233] proposes an end-to-end transformer-based architecture with cross attention transformer encoders for predicting DTA. 

- • ELECTRA-DTA [234] incorporates an unsupervised learning mechanism to pre-train two ELECTRA-based contextual embedding models and uses it alongside a squeeze-and-excitation (SE) convolutional neural network block stacked over three fully connected layers. 

- • FusionDTA [235] encodes drug molecules as SMILES strings, and proteins as word embeddings. The LSTM layers are designed to construct the basic blocks of the encoder layer. The intermediate carriers of drug molecules and proteins are imported into the fusion layer to obtain an output carrier representation of 

attention module to capture the influence of different parts of the protein or ligand on the interaction. Based on the binding of proteins and ligands at the residue and atomic levels, innovative protein-ligand feature interaction module (ARCM) captures local features and constructs feature maps to identify the most important interaction features. A final prediction module employs the captured features to determine the affinity of the pairs of features. • ArkDTA [237] incorporates non-covalent interactions (NCIs) knowledge with multi-head attention modules to obtain better results. This model use FASTA sequence of proteins with ESM and SMILES of drugs with Morgan fingerprint as inputs and two novel modules which are called Pooling by Multi-head Attention (PMA) and Multi-head Attention Block (MAB) as model to predict DTA. 

- • CAPLA [238] employs the cross attention mechanism to capture the mutual effect of protein binding pockets and ligands. Dilated convolution and 1D convolution is used for ligands/proteins and protein pockets, respectively. 

- • BiComp-DTA [239] argues that similarity-based information, such as Smith-Waterman scores have shown poor prediction performances, or depends on employing multiple information types. Therefore, this model employs Lempel–Ziv-Markov chain algorithm (LZMA) alongside with Smith-Waterman to construct the unified measure for the DTA prediction task. The novelty of this study is the BiComp encoding module which is the Hadamard product [240] of the normalized Smith-Waterman (SW) and normalized compression distance (NCD) [241] similarity matrices. 

- • MT-DTA [242] utilizes mutual learning/Information interaction learning with self-attention between the drug and protein learning pipelines for DTA prediction. A label encoding layer, an embedding layer, a CNN block and a Transformer block is used for both pipelines. 

- • PCNN-DTA [243] employs two feature pyramid network (FPN) with skip-connections and multi-head self-attentions (MHSA) as heads for drug and protein pipelines. FPN fuses the features obtained in each layer of a multilayer convolution network to have more low-level feature information. 

- • DGDTA [244] uses a dynamic graph attention network for drugs and a bidirectional long short-term memory (Bi-LSTM) network with CNN for proteins to predict DTA. 

- • FastDTI [207] is a fast framework that uses pre-trained models like Grover [245], ProtBERT, and ChemBERTa to construct multimodal inputs and concatenates them via dense layers to predict DTA. 

- • TransVAE-DTA [246] consists of a VAE module, a transformer module, and an adaptive attention pooling (AAP) module. AAP block for feature fusion significantly improves the prediction performance. 

- • ImageDTA [247] treats word vector-encoded SMILES sequences as images and applies multiple single-layer multi-scale 2D-CNNs horizontally. CNN is used for protein sequences and BiLSTM is utilized as a final model to predict the task. 

- • TEFDTA [248] applies a transformer encoder on fingerprint representation (MACCS) of drugs and CNN on protein sequences (FASTA with label encoding) for bonded and non-bonded drugtarget affinities. 

- • DCGAN-DTA [249] inspires from generative adversarial networks (GAN) and applies a deep convolutional GAN (DCGAN) on drug and protein sequences. This model uses CNN as discriminator and generator and tries to distinguish between real or fake (adding noise) SMILES and real or fake protein sequences. 

- • PLAPT [250] utilizes two pre-trained models (ProtBERT and ChemBERTa) and a branching neural network for DTA prediction. 

- • DEAttentionDTA [251] is based on dynamic word embeddings and a self-attention mechanism. SMILES, protein, and pocket sequences are fed into a dynamic word-embedding layer based on a 1D convolutional neural network. 

   - • MREDTA [252] utilizes BERT and Transformer encoders in BERTTrans block and Multi-Trans block to capture the relations between sequences in drugs and proteins seperately and concatanates them for DTA prediction. 

   - • MDF-DTA [253] uses 1D, 2D, and 3D representations obtained from different pretrained models for both drugs (Mol2Vec, GIN, E3NN) and targets (ProVec, BERT, ESM-Fold). 

- _(b) binary interaction prediction methods_ 

   - • MFDR [254] used Auto-Encoders as building blocks of deep network for reconstructing drug and protein features to lowdimensional new representations, followed by a support vector machine module. 

   - • DeepDTI [255] models DTI using Deep Belief Network (DBN), which is a stack of Restricted Boltzmann Machines (RBMs) [256, 257]. It uses the concatenation of ECFP2, ECFP4, ECFP6 as the drug feature and uses protein surface classification for protein features. 

   - • DeepConv-DTI [153] performs convolution on various lengths of amino acids subsequences to capture local residue patterns of generalized protein classes. For drugs it uses Morgan/Circular fingerprints and a fully connected layer to extract drug features. 

   - • Hu et al. [258] used a 2D-CNN on drug-target augmented matrices of drug-target pairs to predict DTI. Drugs were obtained from PaDEL descriptor program and targets were from different physicochemical properties of amino acids in Protein sequences. 

   - • DrugVQA [259] utilizes DynCNN and Sequential attention for 2D distance map of proteins and BiLSTM with Multi head attention for Smiles of drugs. This study is the first to utilize protein 2D distance map for predicting drug–protein interaction. 

   - • MolTrans [214] utilized knowledge inspired sub-structural pattern mining algorithm (FCS) and interaction modeling module and an augmented transformer encoder to better extract and capture the semantic relations among sub-structures extracted from massive unlabeled biomedical data. 

   - • EnsembleDLM [260] utilizes different fingerprints and combination of 1Dconv and linears and integrate multiple models by taking the arithmetic mean on the predicted binding affinity scores of different models. 

   - • CA-DTI [182] uses two Transformer encoders as feature extractors and the Cross Attention as a task executor, key regions of interest for novel drug candidates were found. 

   - • BridgeDPI [261] constructed a learnable drug–protein association network, which has drug nodes, protein nodes and new nodes which are called ‘‘bridge nodes’’. A 3-layer graph-conv layer and 2 FFN layers are applied to predict DPI. 

   - • HyperAttentionDTI [262] models complex non-covalent intermolecular interactions among atoms and amino acids using an attention module and assign an attention vector to each atom or amino acid. 

   - • MPS2IT-DTI [263] encodes protein and drug sequences to images by reshaping the normalized k-mer count vectors and pass them through 2D CNNs, separately. 

   - • AMMVF-DTI [80] employs two modules named ITM (interaction transformers) and NTN (neural tensor networks) for node level embeddings and graph level embeddings of drugs and proteins, respectively. ITM consists of two parallel interacting transformer encoders. This module serves to extract node-level interaction features between drugs and targets. NTN is employed to explore potential K major associations between drugs and targets as interactive eigenvector outputs. To get the graph level embeddings of proteins and drugs, BERT and an attention layer is used for node level embedding of drugs which is acquired with word2vec model and GAT and an attention layer is utilized for node level embeddings of drugs. Outputs of NTN and ITM is concatenated and fed into a MLP for the classification task. 

## _A. Vefghi et al._ 

- • MCL-DTI [264] utilize both molecular image and chemical features of drugs. The image of the drug mainly has the structural information and spatial features of the drug, while the chemical information includes its functions and properties. The framework consists of feature decoder and encoder block with Multi-head self attention (MSA) and Multi-head cross attention (MCA) modules. 

- • FOTF-CPI [215] uses encoders to extract features of fragmented proteins and drugs, learns each one with fully connected layers, and also learns the interaction between these features with local affinity attention. This study experiments with different methods such as character-based slicing (CS), BRICS [265], Byte Pair Encoding (BPE) [266], FCS [214], and FSOT (their method) and comes to a conclusion that FSOT is the better slicing strategy for fragmenting. 

- • DeFuseDTI [267] includes base encoder and detail encoder to extract locally aggregated features and detailed features of each target residue and drug atom. The detail encoder (utilizing Invertible Neural Networks for targets and graph transformers for drugs) can capture the features of each atom and residue. Protein output and output of GCN feeded with molecular drugs are fed into the Multi-view Fusion Attention learning module (MFA). 

- • PHCDTI [268] handles combinatorial effects (i.e., high-order crossover between drugs and proteins) when multiple non-covalent interactions coexist by a multi-channel parallel high-order prediction model. A tri-channel parallel model structure is used, allowing each channel to independently learn the interaction patterns (designed from low-order to high-order, incorporating linear, inner-product, and pair-interaction feature crossover methods). The stacking of residual connections enables the model to effectively model high-order crossover. Multi-head attention mechanisms and squeeze-excitation networks (SENET) is used for inner product and pair-interaction, respectively. 

- • CWI-DTI [269] employ an innovative auto-encoder framework which is called Stacked De-noising Sparse Auto-encoders (SDSAE) to fuse multiple drug/target topological similarity matrices. This model compare its results in different datasets from Chinese and Western medicine. 

## _3.5.2. Structural-based methods_ 

Since the 1D sequence is not a natural representation for molecules, some important structural information of drugs could be lost, degrading model prediction performance. Structural features can be acquired from 3D or 2D structures of drugs and proteins to predict the interaction between them. Modeling the 3D structure of proteins is a challenging task, and the 3D structure of proteins is not always available. For unknown or rare protein structures and functions, models prediction effectiveness may be limited. Table 2 shows the summary of structuralbased models and corresponding inputs are shown in the table in Appendix C. 

## _(a) continuous affinity prediction methods_ 

- 1. DGraphDTA [98] constructs target graphs (contact maps) from the corresponding protein sequences via the protein structure prediction methods and applies GNNs to mine structural information hidden in drug molecular graphs and target molecular graphs. 

- 2. GEFA (Graph Early Fusion Affinity) [270] transfers a drug molecule graph to a protein graph for learning via an attention mechanism which is called fusion. This fusion enables the model to learn the interaction between drugs and proteins in a novel approach. This model uses GCNs for molecular graph of drugs and contact map graphs of proteins. After the fusion, GEFA concatenates the outputs and uses a FC layer for DTA prediction. 

- 3. GSAML-DTA [271] used the molecular graph representation for drug Smiles and protein graphs created from contact maps to feed the separately into a GAT-GCN learning module. The output features were concatenated and optimized via mutual information and fed into a FC head for affinity prediction. 

- 4. HGRL-DTA [272] utilized a hierarchical graph representation learning model for predicting DTA. Drug-target binding affinity data was represented as an affinity graph, with drugs and targets as vertices within the graph. Also, drugs and targets were represented as molecular graphs, respectively. GNN was used to learn global-level affinity relationship within the affinity graph and another GNN was also used to separately capture the local chemical structural features of drugs and proteins. Through a message propagation mechanism, the learned hierarchical graph information was integrated, and the structural features of drugs and targets were refined using GCN. Finally, features were combined and a FC network was used to predict DTA. 

- 5. WGNN-DTA [273] constructs weighted protein and molecular graphs through sequence and SMILES that can effectively reflect their structures. To utilize the detail contact information of protein, graph neural networks (GAT,GCN) are used to extract features and predict the binding affinity/interaction. Unlike DGraphDTA which required extensive database scanning, particularly during the sequence alignment step, WGNN-DTA uses Contact map of proteins which are carefully built by the ESM model. 

- 6. Ma et al. [274] used the graph structure of drugs and proteins (graph from contact maps acquired from Pconsc4 with PSSM features) and tested different graph models (S2GC, GCN, GAT, GraphConv, SAGE) for DTA prediction. 

- 7. MSGNN-DTA [275] employed a multi-scale graph construction approach. Two graphs (atomic level and motif level graph) were constructed for drugs and one graph (weighted graph from target sequence contact map using ESM-1b [276]) for proteins. After learning each one with GNNs, attention was employed to fuse the multi-scale structural features and generate a join feature representation. For the prediction of DTA, a FC head was used. 

- 8. PLANET [277] takes the graph represented 3D structure of the binding pockets on the target proteins as input of Equivariant Graph Convolutional Layer (EGCL) and the 2D chemical structure of the ligand molecules as input of a multi-head attention mechanism and updates the features using a protein ligand communication module (cross-attention). This model is trained through a multi objective process with three tasks, including deriving the protein-ligand binding affinity, protein-ligand contact map, and intra-ligand distance matrix. 

- 9. HiSIF-DTA [278] is a hierarchical semantic information fusion framework for DTA prediction. In this framework, a hierarchical protein graph is constructed that includes not only contact maps as low-order structural semantics but also protein–protein interaction (PPI) networks as high-order functional semantics. 

- 10. CGraphDTA [279] transforms the protein structure into graph with node features calculated by PSSM, HMM, and DSSP [280] and drug SMILES to molecular graphs with node features calculated by pre-training features from Mol2Vec. Neural network layer (NNL), Convolutional neural network with kernel _𝑥_ (CNNX), and Variant GNN (VGNN) is used to predict DTA. 

- 11. S2DTA [281] creates a heterogeneous graph from protein graph, pocket graph (enriched with 1D CNN semantic feature extraction from both Protein sequences and pocket sequences), and molecular graph of drugs which a GNN (GCN) is applied on it. Final features are concatenated and a FC is used for DTA prediction. 

- 12. NG-DTA [282] takes molecular graphs of drugs and n-gram molecular sub-graphs of proteins as inputs which are then processed by graph neural networks and GNNs with a Conformer 

## _A. Vefghi et al._ 

**Table 2** 

Summary of structural-based models. 

|<br> Model|.<br>Task|Architecture|Drug/Ligand models|Protein/Target models|Extra models|
|---|---|---|---|---|---|
|DGraphDTA<br> WGNN-DTA|DTA<br>DTA/DTI|Comb-FC<br>Comb-FC|GNN(GCN, GAT)<br>GNN(GCN, GAT)|GNN(GCN, GAT)<br>WGNN(GCN, GAT)|N/A<br>N/A|
|HGRL-DTA<br> Ma et al.|DTA<br>DTA|Comb-MLP readout-FC<br>Comb-FC|GCN<br>GNNs (GCN, GAT,|GCN<br>GNNs (GCN, GAT,|GCN<br>N/A|
||||GraphConv, SAGE,|GraphConv, SAGE,||
||||SGC)|SGC)||
|GSAML-DTA<br> MSGNN-DTA<br> GEFA|DTA<br>DTA<br>DTA|Comb-FC<br>Comb-Attention-FC<br>EF-Comb-Linear|GAT-GCN<br>GCN-GAT<br>GCN with residual|GAT-GCN<br>GCN-GAT<br>GCN with residual|N/A<br>GCN-GAT<br>N/A|
|de Fusion<br> S2DTA<br> HGTDP-DTA<br> NG-DTA|DTA<br>DTA<br>DTA|Comb-FC<br>Comb-FC<br>Comb-FC|blocks,<br>Linear, Max pooling<br>GNN (GCN)<br>GCN<br>GNN|blocks, Linear<br>GNN (GCN)<br>GCN<br>GNN+Conformer|1D-CNN<br>Transformer+Multi<br>view fusion<br>N/A|
|||||+Attention weighted||
|||||sum||
|GraphScoreDTA|PLA|Comb-Dense|Bi-transport+GNN-GRU|Bi-transport+GNN-GRU|Distance dependent|
||||||GNN+SCs|
|CGraphDTA|DTA|Comb-FC|NN, CNN with|NN, CNN with|Mol2vec, PSSM, HMM|
||||kernel X, Variant GNN|kernel X, Variant GNN||
|GNPDTA|DTA|Comb-FC|Pre-trained|Pre-trained|N/A|
||||GIN+2D-CNN|GIN+2D-CNN||
|AttentionMGT-DTA|DTA|Comb-attention-FC|Graph Transformer|Graph Transformer,|ESM-2|
|||||cross CA||
|GTAMP-DTA<br> PLANET<br> EMPDTA|DTA<br>PLA<br>DTA|Comb-attention-FC<br>Comb-FC<br>Comb-DNN|Graph Transformer<br>Graph encoder(JT-VAE)<br>RGCN, MolFormer|Graph Transformer<br>EGCL<br>Cloud Points Sampling|ESM-2, Mol2Vec<br>CA, Conformation<br>and Interaction<br>Modules<br>ESM-2, GearNet|
|||||+Quasi-Geodesic||
|||||Convolution||
|||||+MLP||
|CASTER-DTA|DTA|Comb-FC|Geometric Vector|Geometric Vector|CA|
||||Perceptron|Perceptron||
|Graph-CNN<br> AttentionSiteDTI|DTI<br>DTI/DTA|Comb(Average)-FC<br>Comb-MLP|GCN<br>Topology Adaptive|GCN<br>Topology Adaptive|N/A<br>SA|
||||Graph CNN|Graph CNN||
|STAMP-DPI/X-DPI|DPA/DPI|Comb-FC|GCN, Mol2Vec|GCN, TAPE|Transformer decoder|
||||||(BERT)|



   - block, respectively. A Conformer block consists of a feed-forward module, a multi-head self attention module, and a convolution module. 

- 13. GraphscoreDTA [283] takes the combination of GNNs (GRUGNN), bi-transport information mechanism, and physics-based distance vina terms into account. This model uses 2D graphs of proteins (from contact maps), ligand-protein sub-graphs (from interaction contact maps), and graphs of drugs to predict the DTA task. 

- 14. HGTDP-DTA [284] utilizes dynamic prompts (context-specific prompts for each drug-target pair) within a hybrid GraphTransformer framework. 

- 15. GTAMP-DTA [285] uses two separate graph transformer on molecular graph of drugs and pocket graph of proteins. After using an attention layer, it concatenates features from pretrained Mol2Vec and ESM-2 with its current output features and utilizes a MLP layer to predict the task. 

- 16. AttentionMGT-DTA [286] is a method very similar to GTAMPDTA which uses two attention modules alongside graph transformer module on pocket graph and molecular graph of drugs. 

- 17. GNPDTA [287] uses two pre-training models which are utilized to extract low-level features from drug atom graphs and target residue graphs. Then, two 2D convolutional neural networks are employed to combine the extracted drug atom features and 

target residue features into high-level representations of drugs and targets. 

- 18. EMPDTA [288] integrates protein pocket prediction and DTA prediction. This framework consists of pocket online detection (POD), multi-modal representation learning for affinity prediction, and multi-task joint training. EMPDTA uses MolFormer and RGCN for drug graphs, ESM-2b and GearNet for pocket graphs, and POD module (Cloud Points Sampling, Quasi-Geodesic Convolution, and MLP) for protein structures from Alpha-fold structures. 

- 19. CASTER-DTA [177] makes use of an SE(3)-equivariant graph neural network to learn more robust protein representations alongside a standard graph neural network. This model uses Geometric Vector Perceptron (GVP) with GNN (Graph Isomorphism Network with Edge Enhancement) for drugs and GVP-GNN for proteins. Finally, a cross attention module fuses two pipelines together for DTA prediction. 

- _(b) binary interaction prediction methods_ 

- • Graph-CNN [289] uses protein pocket graphs and molecular graphs for drugs and two GCN layers and a FC as a head to predict DTI. 

- • STAMP-DPI/X-DPI [99,290] constructed a structure-aware graph neural network method from the protein sequence by combining 

## _A. Vefghi et al._ 

- predicted contact maps and graph neural networks. This method utilizes Mol2Vec for drugs to obtain drug drug associations, and a pre-trained BERT to learn embedded representations from a large set of unlabeled protein sequences provided by TAPE. A transformer decoder head is applied on the output embeddings from drug and protein pipelines. 

- • AttentionSiteDTI [291] utilizes attention in molecular graphs of drugs and binding pocket graphs of proteins to find the important nodes and edges and predict DTI/DTA more accurately. 

## _3.5.3. Sequence-structural-based methods_ 

These methods use the structural features and sequences of drugs and Proteins and try to capture the local and global patterns of the proteins and drugs. The structural features allow the model to learn the relations in 2D/3D structure of the proteins and drugs, while the sequence features provide the model with the amino acid and atom level information. 

Table 3 shows the summary of hybrid-based models and corresponding inputs are shown in the table in Appendix C. 

- _(a) continuous affinity prediction methods_ 

   - • Interpretable drug-target Prediction Using Deep Neural Representation [292] uses LSTMs for protein sequences, and modified CNNs for Drug 2D molecular graph, and a FC for head. 

   - • PADME [293] introduces two model architectures named PADMEECFP and PADME-GraphConv which are trained with each drugtarget pairs. PADME-ECFP uses ECFP and PSC with MLP and PADME-GraphConv uses embeddings from Molecular Graph Convolution (MGC) and PSC with MLP to predict DTA. 

   - • Wang et al. [72] propose a DTA model based on dipeptide frequency of word frequency encoding and a hybrid graph convolutional network. Word frequency characteristics of natural language are used to improve the frequency characteristics of peptides to express target proteins. The obtained protein features and drug graph structure are used as the input of convolution neural network and the input of graph convolution neural network, respectively. 

   - • DeepGS [83] utilizes Smi2vec with BiGRU, and molecular graphs with GATfor drugs, and Prot2Vec with CNN for proteins. All of these outputs are concatenated together and were fed into a FC layer for prediction. The contextual information contained in protein and drug sequences are considered using Prot2Vec and Smi2Vec. 

   - • DeepRelations/DeepAffinity+ [294] use protein sequences and compound graphs in DeepRelations model with three novel module called Rel-CPI to integrate different relations in drug–protein interaction prediction learning. These relations, including predicted solvent exposure, intermediate predicted k-mer binding residues, intermediate predicted binding residues, and predicted protein contact map, were used as inputs to different Rel-CPI modules. 

   - • DeepH-DTA [295] propose using a heterogeneous graph attention (HGAT) for topological information of compound molecules, bidirectional ConvLSTM layers for modeling spatio-sequential information in SMILES, and a squeezed-excited dense convolutional network (SE) for protein sequences. 

   - • GanDTI [296] employs a residual graph neural network for the compound molecular fingerprint data and forms a vector that could project product-based attention on the protein sequence to determine the binding importance on the sequence. Then the two parts of the data are concatenated and a MLP is used for prediction. The results are reported for both DTI and DTA tasks. 

   - • DeepFusionDTA [297] utilizes sequence (SMILES and Protein sequences) and structure information (protein secondary structure, molecular fingerprint) of protein and drugs to generate fusion feature map of candidate protein and drug pair through StruM 

(Dilated-CNN) and SeqM (fusion of Dilated-CNN and BiLSTM) modules. Then it applies bagging-based ensemble learning strategy for regression prediction with Light Gradient-Boosting Machines. Similar framework to DeepFusionDTA is DFDTA-MultiAtt [298] which uses a dilated-CNN block and Bi-LSTM with a multiattention module. 

- • GraphDTA [71] leveraged the structural features of drugs meaning molecular graphs and one-hot encoding of protein sequences. A 3-layer GNN (GCN, GAT, GIN, GAT-GCN) for the extraction of structural features for drugs, a 3-layer 1D-CNN for Protein sequences and FC as head was used to predict DTA. 

- • SAG-DTA [299] introduces global or hierarchical pooling with GCN to aggregate node representations weightedly for molecular drugs. 1D-CNNs are used for proteins and two FC layers for the final output. 

- • EmbedDTI [300] leverages GloVe for pre-training amino acid feature embeddings, which are then fed into a 1D-TextCNN. Both an atom graph and a substructure graph is constructed to capture structural information at different levels for drugs, used by GCN. Finally, the outputs are concatenated and FC layers are applied to predict DTA and labels. 

- • DEELIG [301] used different features for pocket protein structure and ligands. This model employed atomic (one pipeline) and composite (two pipelines) models with protein-ligand and ligand features. 

- • SSGraphCPI [302] is composed of RNNs with an attentional mechanism and GCNNs on SPS, SMILES and molecular graph data. 

- • PLA-MoRe [303] applies an autoencoder model on bio-active property of drugs, GIN on molecular graph of drugs and transformer encoder on protein sequences. 

- • MGraphDTA [304] also, used the graph of drugs and target sequences in form of an embedded vector. However, it enhanced the global structural features extraction by employing a deeper multi-scale GNN (MGNN) (GCN with 27 layers), inspired by dense connections. Simultaneously, multi-scale CNN (MCNN) was applied to extract multi-scale features from target sequences. The resulting fused features were concatenated to form a combined representation of drug-target pair. Finally, the combined representation was fed into MLP to predict DTA/DTI. Drug-Online is an online platform for drug-target interaction that uses MGraphDTA and other models. [305] 

- • Tian et al. [306] improved GraphDTA model and changed the model’s channel to a triple-channel. They interpreted the protein sequences as time series and used LSTM, used GNNs for drug molecular graphs and BiGRU for local chemical background of drugs. 

- • DeepNC (Deep Neural Computation) [307] utilized Generalized Aggregation Networks (GENConv), Graph Convolutional Networks (GCNConv), and Hypergraph Convolution-Hypergraph Attention (HypergraphConv). This framework learns the features of drugs and targets by the layers of GNN and 1D convolution network, respectively. Then, representations of the drugs and targets are fed into fully-connected layers to predict the binding affinity values. This study also proposes Allergy dataset to test their model further. 

- • DeepGLSTM [308] uses a parallel GCN module composed of three GCNs with different layers for molecular graphs. Alongside the drug module, it adopts a bi-LSTM for protein sequences. 

- • GDGRU-DTA [309] utilizes GRU/BiGRU for proteins and GNNs for compounds. The GRU model processes the same task more quickly than LSTM because it has a different and more simple internal structure. 

- • BACPI [81] uses a bidirectional attention module on the outputs of GAT for molecular graphs for drugs and CNN for amino acid sequences of proteins in 3 character words. 

_A. Vefghi et al._ 

**Table 3** 

Summary of structural-sequence-based models. 

|<br> Model|Task|.<br>Architecture|Drug/Ligand models|Protein/Target models|Extra models|
|---|---|---|---|---|---|
|ViDTA<br> PADME<br> Wang et al.<br> GraphDTA<br> LSTM-SAGDTA|DTA<br>DTA<br>DTA<br>DTA<br>DTA|Comb-FC<br>Comb-FC<br>Comb-FC<br>Comb-FC<br>Comb-FC|Graph transformer<br>GCN+MLP/MLP<br>GNN(GCN, GAT, GIN,<br>GAT-GCN)<br>GCN, GAT, GIN, GAT-GCN<br>GCN+GAT+SAG-pool|1D-CNN<br>MLP<br>CNN with TF-IDF<br>CNN<br>LSTM+1D-CNN|Attention<br>N/A<br>N/A<br>N/A<br>N/A|
|T-GraphDTA<br> SAG-DTA<br> DeepGLSTM<br> DeepNC<br> Xia et al.|DTA<br>DTA/DTI<br>DTA<br>DTA<br>DTA|Comb-FC<br>Comb-two FC<br>Comb-FC<br>Comb-FC<br>Comb-FC|GAT-GCN<br>GCN+SAGpool<br>(hiearchichal and global)<br>multiblock GCN<br>GEN, HGC-GCN<br>GCN|Pretraining module<br>1D-CNN<br>BiLSTM<br>1D Convs<br>2D-CNN with word2Vec|N/A<br>N/A<br>GCN, Global pooling<br>N/A<br>N/A|
|GPCNDTA<br> MGraphDTA<br> GanDTI<br> Tian et al.|DTA<br>DTA/DTI<br>DTA/DTI<br>DTA|Comb-FC<br>Comb-MLP<br>Comb-MLP<br>Comb-FC|Residual CensNET<br>Deep multi-scale GNN<br>Residual GNN<br>GNN|Residual EW-GCN<br>Multi-scale CNN<br>Attention on other<br>pipelines<br>LSTM|SA, CA<br>N/A<br>N/A<br>BiGRU|
|SSR-DTA|DTA|Comb-FC|MLP, Multilayer GNN with|Multilayer GNN with|SSA-Fusion block|
||||GAT|BIGNN||
|PocketDTA<br> ColdDTA<br> KC-DTA<br> AGraphDTA<br> PGraphDTA<br> EmbedDTI|DTA<br>DTA<br>DTA<br>DTA<br>DTA<br>DTA/DTI|Comb-FC<br>Comb-Attention head-FC<br>Comb-FC<br>Comb-FC<br>Comb-FC<br>Comb-FC|FCN, GraphMVP-Decoder<br>GNN<br>GNN<br>GNN<br>GAT<br>Graph attention layer|FCN, GVP-GNN layers<br>CNN<br>2D-CNN, 3D-CNN<br>GNN, CNN<br>PLMs (DistilProtBert,<br>ProtBert, Seq2Vec)<br>1D-TextCNN|MHBAN<br>N/A<br>FC<br>N/A<br>N/A<br>GloVe for proteins|
||||and GCN+Pooling|||
|DeepRelations|CPA/CPI|Inter-attentionin Rel-CPI-FC|GCN, Attention|RNN, Attention|N/A|
|PSG-BAR|PLA|Comb-Linear|RGATs+Pool|RGATs+Attention weighted|Interaction attention|
|||||pooling|module|
|GEFormerDTA|DTA|Comb-FC|Attention, Maxpool|GCN, res blocks, graph|Linear|
|||||pooling||
|GraphCL-DTA|DTA|Comb-FC|GCN|1D-CNN|Graph constrastive learning|
|DeepFusionDTA|DTA|Comb-FC-LightGBMs|StruM(Dilated-CNN),|N/A||
||||SeqM(Fusion of|||
||||Dilated-CNN and BiLSTM)|||
|BACPI|CPI/CPA|Comb-BiAttention-FC|GAT|CNN|Bidirectional Attention|
|SSGraphCPI|CPA|Comb-FC|RNN encoding,|RNN encoding,|GCNN+Attention|
||||Attention 1D-CNN|Attention 1D-CNN||
|DEELIG<br> DLSSAffinity<br> GDGRU-DTA<br> DeepGS<br> DeepH-DTA<br> PLA-MoRe|PLA<br>DTA<br>DTA<br>DTA<br>DTA/DTI<br>PLA|Comb-FC/1pipe-FC<br>Comb-FC<br>Comb-FC<br>Comb-FC<br>Comb-FC<br>Comb-FC|FC<br>CNNs<br>Gated<br>graph+TransformerConv<br>GAT, BiGRU with Smi2Vec<br>Bi-Directional ConvLSTM<br>GIN|3D-CNN<br>CNNs<br>GRU/BiGRU<br>CNN with Prot2Vec<br>Dense+SE block<br>Transformer encoder|N/A<br>FCNNs<br>N/A<br>N/A<br>HeteroGAT<br>Auto encoder|
|DeepTGIN<br> NHGNN-DTA<br> HBDTA<br> GK BertDTA<br> MFR-DTA<br> 3DProtDTA<br> SubMDTA<br> DataDTA|PLA<br>DTA<br>DTA<br>DTA<br>DTA/DTI<br>DTA<br>DTA<br>DTA|Comb-FC<br>Comb-FC<br>Comb-FC<br>Comb-MLP<br>Comb-Attention-FC<br>Comb-FC<br>Comb-FC<br>Comb-Attention-MLP|GIN<br>BiLSTM, Multilayer GIN<br>MHGAT+GCNs/<br>MHGAT+GenConv<br>GIN, KB-BERT<br>BioMLP Block<br>GNNs+Dense network<br>pretraining GIN encoder<br>Linear, Residual|Transformer<br>BiLSTM, Multilayer GIN<br>multi-layer BiLSTM<br>DenseSENet<br>BioCNN Block<br>GNNs+Dense network<br>BiLSTMs<br>Linear, Residual dilated|Transformer<br>MHSA<br>Attention<br>yes<br>Elem feature fusion block<br>Dense layers<br>N/A<br>Dual-interaction module|
||||dilated gated CNN|gated CNN||
|UCMPNN-DTA<br> IMAEN<br> TDGraphDTA|DTA<br>DTA/DTI<br>DTA|Comb-FC<br>Comb-FC<br>Comb-FC|Undirected-CMPNN<br>MSAM<br>Diffusion-based graph|MLM and CPCprot<br>ISCEM<br>Convs+skip maxpools|Attention<br>N/A<br>Multi scale interaction|
||||optimization+graph conv||block|
|DrugBAN|DTI|Comb-FC|GCN|CNN|Bilinear interaction|
||||||attention|
||||||module+pooling, CDAN|
|Lin et al.<br> GraphCPI<br> TransformerCPI<br> FDTIIT|DTI<br>CPI<br>CPI<br>DTI|EarlyComb-FC<br>Comb-FC<br>Comb-TransformerDecoder-FC<br>Comb-FC|GCN<br>GNN (GCN/GAT/GIN)<br>GCN<br>GCN|GCN<br>Prot2Vec + CNN<br>(Conv1D) with gated linear<br>units<br>multilayer CNN|N/A<br>N/A<br>N/A<br>Mutual attention fusion|
||||||network,|
||||||Interaction information|
||||||tradeoff|
|Kim et al.|DPI|Comb-FC|GraphNet|Transformer+CNN|N/A<br>(_continued_ _on_ _next_ _page_)|



## _A. Vefghi et al._ 

**Table 3** ( _continued_ ). 

|.||||||
|---|---|---|---|---|---|
|Model|Task|Architecture|Drug/Ligand models|Protein/Target models|Extra models|
|DeepMGT-DTI<br> IIFDTI|DTI<br>DTI|Comb-FC<br>Comb-FC|MCGCN+Transformer<br>GAT|CNN+FC<br>CNN|N/A<br>Bidirectional encoder|
|MINDG|DTI|Comb-FC|MPNN+CNN|MPNN+CNN|decoder<br>HOAGCN|
|DTIAM|DTI/DTA/MoA<br>Comb-FC||Transformer,|Transformer,|N/A|
|DeepCPI, GNN-CPI<br> CPGL<br> MHSADTI<br> CPInformer<br> CaoDTI<br> DrugormerDTI<br> CSDTI|CPI<br>CPI<br>DTI<br>CPI<br>DTI<br>DTI<br>DTI|Comb-Attention-Softmax<br>Vertical Comb-FC-Attention<br>Comb-FC<br>Comb-Conv-FC<br>Comb-FC<br>Comb-FC<br>Comb-FC|MaskedLM+DescriptorPred+<br>FunctionalPred<br>MaskedLM+ContactPred<br>GNN<br>CNN<br>GAT<br>BiLSTM<br>GAT<br>GAT<br>SA<br>Prob SA<br>GraphSAGE<br>Transformer<br>Drug encoder<br>Protein encoder<br>Drug molecule aggregator<br>Encoder (Conv1D)||Attention<br>Two-sided attention<br>MHSA<br>N/A<br>Co-attention module<br>Transformer decoder<br>CA|



- • Xia et al. [85] proposes a DTA model based on graph neural networks and word2vec. In this model, the word embedding method is used to convert proteins sequence into sentences containing words to capture the local chemical information. SMILES is used to convert drug molecules into graphs. After feature fusion, DTA is predicted by graph convolutional networks. 

   - • MFR-DTA [316] uses amino acid embedding and word embedding for protein feature representation, and uses functional-connectivity fingerprints (FCFPs) and graph neural network (GNN) features for drugs. The proposed BioMLP module assists the model in extracting individual features of sequence elements and an Elem feature fusion block to refine the extracted features. A MixDecoder block was designed to extract drug-target interaction information and predicts their binding regions. 

- • PSG-BAR (Protein Structure Graph-Binding Affinity Regression) [310] utilizes 3D structural information of proteins, ESM of Protein sequences, and 2D graph of ligands. Framework consists of residual graph attention layers (RGAT), pooling for drugs, attention weighted pooling for graphs of protein contact maps, and an interaction attention module learning the interaction between two pipelines. Output of RGAT for drugs, RGAT for protein graphs, and ESM for protein sequences are concatenated and are used for linear layers to predict PLA. 

   - • UCMPNN-DTA [317] uses an undirected cross graph message passing neural network (CMPNN) for molecular embedding and combines CPCProt and MLM models for protein embedding. This model also uses an attention to find the important parts of proteins. MLP head was used to predict the final result and framework is evaluated with MSE and CI. 

   - • KC-DTA [318] utilizes sequence information learning and converts protein sequences to 2D and 3D matrices using k-mer analysis and Cartesian product calculation. This model applies GNN for drug molecular graphs and 2D and 3D CNNs for the calculated matrices. 

- • DLSSAffinity [311] uses the pocket-ligand structural pairs as the local information to predict short-range direct interactions and uses the full-length protein sequence and ligand SMILES as the global information to predict long-range indirect interactions. GeneralizedDTA [312] introduces pre-training tasks for drugs and proteins and a multi-task learning model with dual adaptation mechanism (MAML-based updating strategy [313]) for addressing the forgetting problem of pre-training parameters. 

   - • SubMDTA [69] pre-trains a GIN encoder using constrastive learning method for drug feature extraction. This model also uses 3 Bidirectional LSTMs for 2,3, and 4 gram protein sequences. 

   - • PGraphDTA [87] utilizes GAT and CNN for molecular graphs of drugs and proteins, respectively. It also uses several protein language models for protein sequences and adds contact maps as an extra input to improve its results. 

- • T-GraphDTA [189] developed a novel protein pre-training method (PTR) for protein representation learning, then proposed a DTA prediction framework based on PTR and hybrid graph neural network (GAT-GCN). 

   - • TDGraphDTA [319] employs diffusion-based optimization for drug molecular graphs and uses Convs for protein sequences. This model utilizes a multi head (two) cross-attention module which uses a drug query matrix, a protein key matrix and a protein value matrix for one cross attention and the other cross attention uses the rest of the matrices. 

- • AGraphDTA [168] employs GNNs to extract graph features of drugs and proteins. Then it employs CNN to extract amino acid sequence features. Also, a fusing block is employed to generate the fusion feature that represent the complex information of proteins. 

   - • GPCNDTA [320] utilizes GNN module, the linear projection and self attention layer to extract features from graphs of drugs (from SMILES) and proteins (from protein data bank and Alpha-fold structure predictions) and sequences of drugs (pharmacophore, SMILES) and proteins (FASTA). This model used residual CensNet and the residual EW-GCN to correspondingly extract features of drug and protein graphs and devised intramolecular and intermolecular cross-attention to respectively fuse and interact features of drugs and proteins. 

- • ColdDTA [314] enhanced the model’s generalization performance by data augmentation and attention-based feature fusion techniques. It used structural knowledge of drugs and target sequence information. Firstly, a new drug-target pair was generated by removing a sub-graph from the original graph of drug. Next, the structural features of drug and the sequence features of target were extracted using GNN and CNN, respectively. These extracted features were then fused via an attention-based fusion block and the fused features were fed into MLP to predict DTA. 

   - • 3DProtDTA [321] uses structures obtained from Alpha-fold model for proteins, sequences (Morgan fingerprints) and structures of drugs with GNNs. 

   - • NHGNN-DTA [322] feed the text embeddings into an adaptive feature generator including a tokenizer, BiLSTM and LayerNorm layers and the output is fed into the multi-head self-attention layer. This model combines the graphs of proteins and drugs with a central node and integrates adaptive node features, which are 

- • DataDTA [315] uses four different inputs, including Protein sequences and drug SMILES strings, as well as binding pocket descriptors (acquired from a pre-trained scorer) and AG-FPs. Then, it is concatenated after an embedding module with CNN submodules and the fusion strategy with a highway block and a multihead attention block (dual-interaction module) was designed to integrate and capture multi-scale interaction information. Finally, a MLP is used for the DTA prediction. 

then fed into a multilayer GIN. The sequence-based and graphbased prediction results are integrated to obtain the final DTA prediction. 

   - • GraphCL-DTA [323] employs a graph constrastive learning framework for drugs which allows the model to preserve the semantic information of drugs without data augmentation methods i.e. dropout-based augmentation strategies. GCN and 1DCNN is used for drug graphs and protein sequences, respectively. 

   - • IMAEN [324] employs a molecular augmentation mechanism in its Molecular Structure Enhancement Module (MSAM) to enhance drug molecular structures by fully aggregating molecular node neighborhood information. It then uses multi-scale GCN and CNN in its interpretable stack convolutional encoding module (ISCEM) for drug and protein processing, respectively. 

   - • ViDTA [325] adds virtual nodes to drug molecular graphs and applies a graph-transformer-based encoder. This model uses 1DCNNs for protein sequences and fuses the features using an attention-based linear feature fusion block. 

   - • DeepTGIN [326] uses graph isomorphism network (GIN) encoder and transformer encoder on molecular graphs and protein/pocket residue sequences, respectively. 

   - • PocketDTA [327] enhances the generalization performance by using pre-trained models like ESM-2 and GraphMVP. This framework utilizes both sequences and structural information alongside pocket information for precise DTA prediction. GVP-GNN layers are used for pocket inputs and a multi-head bilinear attention network is used for generating and learning the interaction matrix. 

   - • GEFormerDTA [328] proposes a framework that considers bond encoding, degree centrality encoding, spatial encoding of drug molecule graphs, and the structural information of proteins such as secondary structure and accessible surface area. This method uses a graph early fusion module that fuses drugs and protein graphs and applies GCN to obtain graph-based representation of proteins. Information in this framework is passed between protein and drug pipelines to learn the interaction better. 

   - • LSTM-SAGDTA [329] utilizes LSTM and CNN for protein sequences from seqvec (ELMo) model and two encoders consisting GCN, GAT, and SAG-Pool in different order for molecular graphs of drugs. 

   - • HBDTA [330] employs multi-head graph attention networks (Multi-head GAT), generalized aggregation networks (GENConv), and graph convolutional networks (GCNConv) for drugs. This model utilizes a multi-layer bi-directional long short-term memory 

   - (MBLSTM) with residual blocks to extract protein features. 

   - • GK BertDTA [331] utilized GIN for molecular graphs of drugs, DenseSENet for proteins, and knowledge-based BERT semantic model on SMILES of drugs to obtain rich pre-trained semantic embeddings. 

   - • SSR-DTA [332] uses BIGNN and a multi-layer graph network capable of adapting to diverse structural sizes, which enables the capture of molecular motifs across different scales, ranging from atomic to macro-cyclic motifs. 

- _(a) binary interaction prediction methods_ 

   - • DeepCPI/GNN-CPI [82] used a GCN to learn compound features and used CNN to learn protein sequence features. They used an attention mechanism to compute the attention coefficients, which considers the affinity, and the protein’s feature vector is obtained using the weighted sum of protein sub-sequence’s features along with attention coefficients. 

   - • GraphCPI [79] employed 3-gram encoding with pretrained Word2Vec (Prot3Vec) to process protein sequences, followed by a CNN to handle the protein embeddings. Drug molecular graphs are fed into a GCN to extract their features, and the outputs are 

combined and a FC layer is used. This work claims that they were first to combine the local chemical context and topological structure to learn the interaction between compound protein pairs. 

- • TransformerCPI [333] used word2vec for protein sequences and transformer encoder (1Dconv) and GCN for molecular representation of drugs. This model aims to learn the interaction with transformer decoder module. 

- • Kim et al. [86] used transfer learning in encoding protein sequences with a pre-trained model, which trains general sequence representations in an unsupervised manner. GraphNet model is used for molecular graphs of drugs and 1D CNNs is utilized for proteins. They used a Bayesian neural network to make a robust model by estimating the data uncertainty. 

- • MHSADTI [334] employs GAT model for drugs and proteins with multi-head self-attention mechanism. 

- • CaoDTI [335] incorporates the Co-attention mechanism to learn the interaction between drugs and targets. This method uses graphSAGE for R-radius sub-graphs from SMILES of drugs and a transformer for protein sequences. 

- • IIFDTI [84] considers interactive features of local substructures of drug-target pairs with bidirectional encoder decoder and independent features for both targets and drugs with CNN and GAT, respectively. 

- • Lin et al. [336] constructed a drug-target interaction graph based on fusing drug and target similarity graphs using similarity network fusion (SNF) method. Graph isomorphic network (GIN) and TextCNN were used for drugs and proteins, respectively and GCN is used for the constructed DTI graph. 

- • CPGL [337] uses GAT and Bidirectional LSTM for drug substructures and 3-grams of Protein sequences, respectively. CPGL also utilizes a two-sided attention mechanism to capture the interaction between drugs and proteins and utilizes a FC to predict DTI based on concatenated features of proteins and compounds. This model experiments on label reversal datasets to ensure its robustness and generalization. 

- • CPInformer [338] extracts heterogeneous compound features, including structural graph features and functional class fingerprints, to reduce prediction errors caused by similar structural compounds. Then, they combine local and global features using dense connections and apply ProbSparse self-attention to protein features, under the guidance of compound features, to eliminate information redundancy. 

- • DeepMGT-DTI [339] utilizes a transformer network incorporating multilayer graph information for drug graphs and a CNN for protein embeddings. 

- • CSDTI [340] utilizes a molecular aggregator to learn the structural representation of drug graphs and uses a protein encoder for protein representations acquired from Prot2Vec model. This model fuses these representations using a cross attention block, receiving protein features as key and values and drug features as queries. 

- • DrugormerDTI [191] uses Graph Transformer on the input molecule graph and protein embeddings from Resudual2vec. 

- • DTIAM [341] proposes a unified framework that uses transformer encoder and pre-training for drug molecular substructures and protein sequences and predicts DTI, DTA, and mechanism of action/activation/inhibition (MoA). 

- • DrugBAN [342] employs GCN and CNN blocks to encode molecular graph and protein sequences, respectively. Then they use a bilinear attention network module to learn local interactions between the representations of drugs and proteins and generate an interaction map. This model also tries to generalize to out of domain datasets and integrates a Conditional Adversarial Domain Adaptation (CDAN) module to its framework to better predict DTA. 

_A. Vefghi et al._ 

**Table 4** 

Summary of complex-based models. 

|<br> Model|Task|.<br>Architecture|Representation|Model|
|---|---|---|---|---|
|Kdeep<br> DeepBindRG<br> Onionnet<br> DeepAtom<br> AK-Score<br> OctSurf<br> Jones et al.<br> APMNet<br> SIGN<br> GAT-Score<br> BAPA<br> IMCP-SF<br> Sfcnn<br> KIDA<br> SS-GNN<br> MBP<br> InterGraph|PLA<br>PLA<br>PLA<br>PLA<br>PLA<br>PLA<br>PLA<br>PLA<br>PLA<br>PLA<br>PLA<br>PLA<br>PLA<br>DTA<br>DTA<br>PLA<br>PLA|1pipe-FC<br>1pipe<br>1pipe-FC<br>1pipe<br>1pipe-Dense<br>1pipe-FC<br>Comb-FC<br>1pipe-Linear<br>1pipe-MLP<br>1 pipe<br>1pipe-FC<br>Comb-FC<br>1pipe<br>Comb-FC<br>1Pipe-MLP<br>1pipe<br>1pipe|Complex<br>3D-CNN+Subsampling<br>Complex (interface spatial info in 2D format)<br>2D-CNN model and ResNet<br>3D-Complex<br>CNN<br>Voxelized complex<br>3D PWConvs and 3D DWConvs<br>Complex<br>Ensemble-based residual network 3D convolutional<br>Protein pocket ligand complex<br>3D-CNN/ResNet/VGG<br>Complex<br>3D-CNN, SG-CNN<br>Complex<br>Linear, ARMA graph conv, MPNN<br>Complex interaction graph<br>PGAL, PiPool<br>Graph of complex<br>GAT<br>Complex using intermolecular descriptors<br>1D Conv layer, attention layer<br>Profiles of intermolecular contacts<br>RF<br>3D<br>3DCNN<br>Drug 2D graph, protein pocket as 2D chemical graphs, ball query graph<br>MPNN, EGNN+student and teacher blocks<br>Complex<br>MLP, GNN(GIN)+global graph add pool<br>Graph<br>encoder+interacting module+readout<br>Graph using pairwise atomic distances in complexes<br>GCN||
|GNN-DTI|DTI|1pipe-FC|Complex|Embedding and distance-aware graph attention mechanism|



- • FDTIIT [343] uses flexible mutual attention to extract interaction information about drugs and targets, and then limit the dependence between them with an interactive information trade-off module to avoid redundant information. This model uses GCN and multiplayer CNN for drugs and proteins, respectively. 

- • MINDG [344] utilizes a mixed deep network (MPNN and CNN) to extract sequence features of drugs and proteins, a higher-order graph attention convolutional network (HOAGCN) is proposed to better extract and capture structural features, and a multi-view adaptive integrated decision module (concatenation). 

## _3.5.4. Complex-based models_ 

Deep learning methods have been introduced to predict DTIs by direct use of 3D protein-compound complexes [345–347]. Studies like PLIG [348], PaxNet [349], GLI [350], GIGN [351], IGN [352], PotentialNet [353], SchNet [354], FGNN [355] are examples of these methods. In some studies, input features were based on 3D matrix defined around pocket-ligand complexes instead of the whole complex. These methods generated a large number of input variables, and had the problem of limited number of training set. To overcome this problem, some studies used voxelization, which limits a regular cube range to reduce the number of input variables. Most of the complex-based models rely heavily on the time-consuming docking process, but they provide more interpretability than complex-free models. The protein structure prediction models like AlphaFold [356,357] and RoseTTA [358] can provide better and more accurate templates for target proteins, resulting in better DTI/DTA prediction. Table 4 summarizes the complex-based models. 

## _(a) continuous affinity prediction methods_ 

- • AtomNet is a deep CNN for modeling bioactivity and chemical interactions [359]. 

- • Atomic convolutional neural network (ACNN) [360] was developed for binding affinity by generating new pooling and convolutional layers specific to atoms. 

- • 3D-CNN [361] used 3D CNN with molecular representation of 3D voxels assigned to various physicochemical property channels. 

- • Cang and Wei [362] represented 3D structures in novel 1D topology invariants in multiple channels for CNN. 

- • TopologyNet [362] uses protein ligand complex 3D structures and the element-specific persistent homology (ESPH) method and CNNs to generate representations of these structures for prediction. 

- • Pafnucy [130] utilizes a 3D convolution neural network to produce a feature map of protein ligand 3D structures, followed by dense layers for predicting affinity values. Also, a voxel representation of protein and ligand complexes is used, which allows the visualization of protein and ligand structures and interactions. Using a regularization technique, their designed network focused on capturing the general properties of interactions between proteins and ligands. 

- • DeepAtom [363] designed a light-weight model based on 3DCNN which includes Atom information integration block, 3D shuffle groups (3D PW/DwConvs), 3D pointwise Conv, and FCs to minimize two losses for PLA prediction. 

- • OnionNet-1 [364,365] used features of all inter molecular contacts in circles which are called onions to predict DTA usign a CNN network. Also, in OnionNet-2, the protein-ligand interactions are characterized by the number of contacts between protein residues and ligand atoms in multiple distance shells. 

- • DeepBindRG [366] applied a 2D CNN and ResNet on proteinligand complexes in the 2D format of interface spatial information. 

- • AK-score [367] utilizes ensemble of several residual networks with multiple channels of 3D convolutional neural network layers to improve the DTA prediction tasks (scoring, ranking, and docking). 

- • Jones et al. [368] fused spatial graph convolutional neural network (SG-CNN) for distance of pairs and 2D molecular graphs of drug-targets and 3D-CNN for complexes in two levels (mid and late). 

- • SIGN [369] attempts to model the 3D structural complex and protein-ligand spatial interactions with representing complexes as a complex interaction graph and feeding it into polar-inspired graph attention layer (PGAL) and pairwise interactive pooling layer (PiPool). PGAL can propagate the node’s and edge’s embeddings alternately with learning the spatial distance and angle information. PiPool performs on the edges’ representations to obtain the atomic type-based interaction matrix of the complexes which tries to approximate the overall interactions. 

- • GAT-Score [370] designed a dynamic feature mechanism to enable the model to deal with bond features for graph of drug-target complexes. Also, a virtual super node is introduced to aggregate node-level features into graph-level features, so that the model can be used in the graph-level regression problems. 

- • OctSurf [371] uses a novel space partitioning structure which has 

- a flexible search hierarchy [372]. This paper shows the higher 

- _A. Vefghi et al._ 

performance of this new representation against dense voxel representation in DTA prediction via 3D-CNN, ResNet, and VGG models. 

   - • BAPA [373] employs 1D conv layers and attention layer for 1D vector of intermolecular descriptors of protein-ligand complexes. Descriptors were generated focused on contacted protein and ligand atom pairs using nine heavy atoms commonly observed in protein-ligand complexes. 

   - • APMNet [374] integrate the ARMA graph convolution (based on an auto-regressive moving average filter) [375] method and the graph convolution layer in the MPNN module [376]. 

   - • Sfcnn [377] employed 3D-CNN to generate a score function for DTA prediction. Drug-target complexes were transformed into a 3D grid representation. This grid served as input to 3D-CNN, which learned high-level structural features. Finally, multiple density layers were applied to the extracted features for DTA prediction. 

   - • IMCP-SF [378] uses profiles of intermolecular contacts (IMCP, IMCPiDB, IMC, IMCiDB, ECIF, APIF, SPLIF, PLEC FP) of proteins and ligands with random forest to score the interaction. 

   - • KIDA [379] builds a complex-free model inspired by knowledge distillation framework and implements a method for modeling protein atomic features by fusing atomic chemical and spatial position features. This model needs ball query graph and pocket 2D graph of proteins, drug 2D graphs and bipartite graph of complexes to use EGNN, MPNN, student block and teacher block to predict the drug-target affinity. 

   - • SS-GNN [380] constructs a single undirected graph based on a distance threshold for protein-ligand interactions and applies GNNs and MLP layers. The novelty of this framework causes the scale of the graph data to be greatly reduced. 

   - • InterGraph [381] modeled protein-ligand complexes as 3D topological multi-graphs (generated interaction spheres around each ligand atom, specifically to enclose proximity-based contacts) and fed them to a four-layer graph convolutional neuronal network. 

   - • MBP [382] proposes a pre-training framework for structure-based PLA prediction which constructs a pre-training dataset called ChEMBL-Dock with more than 300k experimentally measured affinity labels and about 2.8M docked 3D structures. By introducing multi-task pre-training to treat the prediction of different affinity labels as different tasks and classifying relative rankings between samples from the same bio-assay. 

- _(b) binary interaction prediction methods_ 

   - • GNN-DTI [383] employed a GNN which directly incorporates the 3D structure of a protein-ligand complex. They also applied a distance-aware graph attention algorithm with gate augmentation for DTI prediction. 

## _3.5.5. Utility networks and heterogeneous graph-based models_ 

Network-based methods make their prediction based on various biological networks such as drug-drug interaction graph (DDI), protein– protein interaction graph (PPI), or drug-disease graphs (DDi) [384, 385]. Most of traditional approaches cannot learn the complex relations between ligands and proteins as they are learning just from utility networks in a non-detailed way, however, different methods do not have this limitation, recently. These methods may use or combine the utility networks [386–391] or make a new heterogeneous graph from ligands and proteins [154,392–395]. Methods can be similarity-based (DTINet [396], deepDTNET [397], MEDTI [398], NEDTP [399], MultiDTI [400], HAS-DTI [401]), knowledge graph-based (DistMult [402], KGE-NFM [203]), GNN-based (NeoDTI [403], IMCHGAN [404], DTIMGNN [405], SGCL-DTI [406], MAGNN [407], MHGNN [408], MLGANN [409], MVGCN [410]). Some methods apply hierarchical learning (MHADTI [411]) or use metapaths (AMGDTI [412], DTI-HAN [413]) or hybrids of them (MHTAN-DTI [394]). Table 5 summarizes the utility based models. 

- _(a) continuous affinity prediction methods_ 

   - • Affinity2Vec [414] constructed a weighted heterogeneous graph that integrates data from several sources including similarities and predict binding affinity using s several computational techniques from feature representation learning, graph mining, and machine learning. 

   - • MSF-DTA [415] gathers additional information for the proteins from its biologically related neighboring proteins in protein– protein interaction and sequence similarity networks to get prior knowledge. The representation was learned using a graph pretraining framework, VGAE, which could not only gather node features but also learn topological connections, therefore contributing to a richer protein representation. 

- _(b) binary interaction prediction methods_ 

   - • DTINet [396] learns low-dimensional representations of drugs and targets by Random Walk with Restart (RWR) and diffusion component analysis (DCA). Then, DTINet finds the optimal projection from the drug space to the target space and predicts new drug-target interactions based on the geometric proximity of the mapping vector in the unified space. 

   - • NeoDTI [403] in close relation of DTINet [396] integrates various information from different heterogeneous networks including drug structure similarities, drug side effect associations, drugprotein interactions, drug drug interactions, drug disease associations, protein sequence similarities, protein drug interactions, protein disease associations, protein protein interactions, disease protein associations, disease drug associations, side effect drug associations. This model learns topology-preserving representations of drugs and targets to predict DTIs by adopting a neighborhood information aggregation operation. 

   - • DTI-CNN [416] utilizes seven graphs including, drug side-effect graph, drug-drug interaction graph, drug-disease association graph and drug-disease similarity graph, protein–protein graph, proteindisease association graph, and protein-disease similarity graph. This model applies two jacquard similarity, two Random walk with restart (RWR), and a de-niosing auto-encoder for features extraction and a CNN module for drug-target interaction prediction. 

   - • SBGDTI [417] constructed a semi-bipartite graph by known DTIs and drug-drug and protein–protein similarity. They used Weisfeiler– Leman algorithm in graph labeling process and employed deep neural network to learn the complex pattern of interacting pairs from embedded graphs. 

   - • GCN-DTI [418] constructs DPP networks and assigns equal weights to directly and indirectly related DPP pairs. GCN is used to learn the topological structure and obtain features and DNN is utilized for prediction. 

   - • EEG-DTI [419] constructs a heterogeneous network with multiple entities (i.e. drug, protein, disease, side-effect) and multiple types of edges. They propose a HGCN-based method to learn the drug and target feature representation based on a heterogeneous network. Finally, they concatenate the two outputs and predict the DTI task. 

   - • SGCL-DTI [406] learns representations of drugs and proteins in heterogeneous networks through meta-paths using attention. The topology and semantic structure of the DPP network are then constructed, and a novel contrastive optimization module is used to generate a collaborative contrastive loss of the two views, and guide the model optimization in a supervised manner. 

   - • MHGNN [408] simulates complex biological entity inter-relationships and uses them for DTI prediction by way of capturing the contextual relationships of the meta-paths. The meta-paths of the MHGNN are heterogeneous graphs, and thus can learn complex biological relationships well. GAT is used for graphs and GCN in utilized for the DTP correlation graph at the end. 

## **Table 5** 

Summary of utility-based models. 

|<br> Model|.<br>Task|Architecture|Representation|Model|
|---|---|---|---|---|
|Affinity2Vec|DTA/DTI|Comb-FC|SMILES, Protein sequences,|ML regressor+ Min-Max|
||||DTBA Matrix and weighted graph|normalization|
|MSF-DTA|DTA/DTI|Comb-FC|Molecular graphs, PPI, PSeqS|GCNs+Maxpool+FC, VGAE+FC|
|DTINet|DTI/DRep|1pipe|Heterogenous graphs|RWR+Diffusion component|
|||||analysis (DCA)|
|NeoDTI|DTI|1pipe|DSS, DDI, PSS,|neighborhood information|
||||PPI, DDA, DiDA,|aggregation|
||||side effect, DPI, PDiA||
|GCN-DTI<br> SBGDTI<br> DTI-CNN|DTI<br>DTI<br>DTI|Comb-DNN<br>1pipe-MLP<br>Comb-Autoencoder-|DPP graph<br>BiPartite Graph+G17<br>DSide, DDI, DDi|GCN+DNN<br>Weisfeiler-Lehmanalgorithm, MLP<br>Jaccard similarity,|
|||CNN-FC|and similarities, PPI,|RWR, deniosing autoencoder,|
||||PDi and similarities|CNN|
|EEG-DTI|DTI|Comb-FC|Heterogenous graph|GCN|
|KGE-NFM|DTI|Comb-MLP|DDi, DDI, PPI, PDi, DPI, other|DistMult, NFM, Bi-Interaction|
||||relations|layer|
|SGCL-DTI<br> MHGNN|DTI<br>DTI|Comb-FC<br>Comb|Metapaths in heterographs<br>Metapath-based graphs|GCN<br>GAT, GCN|
|MHTAN-DTI<br> EDC-DTI|DTI<br>DTI|Comb-FC<br>Comb-FC|Heterogeneous graphs<br>Tanimoto coefficient,|Transformer, Attention<br>GAT with memory|
|TripletMulti-|DTI|Comb-Triplet loss-FC|DDI, Smith-Waterman score,<br>PPI, similarity of disease DAGs,<br>DsideA,<br>DDiA, DPA, PDiA<br>SMILES, Protein sequences, DDI|units+MLP+2DConv<br>CNN, Node2Vec|
|DTI|||and PPI||
|DeepTraSyn-|DTI,|Comb-MLP-3 output|SMILES, PPI, DTI|transformer, Node2Vec, Synergy|
|ergy|toxic effect,|heads||module, MHSA|
||and drug||||
||synergy||||
|TTGCN|DPI|Comb-FC|Neighbor graph based on|ResGCN, GAT+Attention,|
||||metapaths from hetero networks|inductive matrix completion|
|CCL-DTI|DTI|Comb-FC|SMILES, protein sequences, PPI,|CNN, Node2Vec|
||||DDI||
|GSL-DTI|DTI|Comb-MLP|MetaPath subgraph|Attention, filter gate, GCN|
|MSH-DTI|DTI|Comb-FC|Molecular graph from SMILES,|InfoGraph/CPCProt+GCN+Atten-|
|DrugMAN|DTI|Comb-FC|Target sequences,<br>PPI, DDI, DDS, PDI<br>DDi, DSide, Transcriptome-based|tion<br>GAT, MHSA+FC+skips|
||||drug similarity,||
||||Structure-based drug similarity,||
||||Gene-disease,||
||||Gene-pathway, Gene-chromosomal||
||||location,||
||||Transcriptome-based gene sim,||
||||PPI,||
||||Gene-coexpress, Protein sequence||
||||sim||



- • KG-DTI [420] propose a novel knowledge graph-based deep learning method for DTIs predictions. Specifically, a knowledge graph of 29,607 positive drug-target pairs is constructed by DistMult embedding method. A Conv-Conv module is proposed to extract features of drug-target pairs, which is followed by a FC layer for DTIs prediction. 

- • TripletMultiDTI [421] uses DDI and PPI networks and feed them into node2vec modules, then combines it with the output of CNN blocks for drug and proteins with a triplet loss function. 

- • DeepTraSynergy [422] is a model for drug combinations which proposes a new architecture that effectively combines drug-target interaction, PPI, and cell target interaction to incorporate drug synergy prediction using transformers. Their approach is a multitask approach that predicts three outputs including the drugtarget interaction, its toxic effect, and drug combination synergy. Drug combination synergy is the main task and the two other ones are the auxiliary tasks that help the approach to learn a better model. 

- • EDC-DTI [423] employs ontology-based feature construction (Tanimoto coefficient, Smith-Waterman score, similarity of disease 

- DAGs) and graph topology-based feature construction (DDI, PPI, drug-side-effect, drug-disease, drug–protein and protein-disease associations) and learns them via graph attention network with memory units, MLP and 2DConv. 

- • DrugMAN [424] used utility networks such as Drug-Disease, Drug side effect, transcriptome-based drug similarity, structure-based drug similarity, gene-disease, gene-pathway, gene-chromosomal location, transcriptome-based gene similarity, protein–protein, gene-coexpress, protein sequence similarity networks. This model applies GAT on all of them and concatenates the drug output with protein output and feed it to 5 blocks of multi-head self attention and FC. 

- • GSL-DTI [425] constructs a heterogeneous network by integrating data from various sources, employs a GCN to learn representations of proteins and drugs by utilizing meta-paths that encode relationships between various types of nodes, constructs the network of Drug–Protein Pairs (DPPs) using a filter gate on the affinity scores of DPPs, and learns low-dimensional representations for each node in this network using another GCN. 

## _A. Vefghi et al._ 

- • MSH-DTI [426] uses self-supervised learning methods (CPCProt and InfoGraph) and heterogeneous aggregation from DDI, PPi, and DDS networks with GCN and attention layers. 

- • TTGCN [427] utilizes ResGCN and GAT and attention on drug and target neighbor graphs obtained from meta-paths from diverse heterogeneous networks. Novelty of this framework is that it uses an inductive matrix completion technique to forecast DTIs while preserving the network’s node connectivity and topological structure. 

- • KGE-NFM [203] learns a low-dimensional representation for various entities in the KG, and then integrates the multi-modal information via neural factorization machine (NFM). 

- • MHTAN-DTI [394] is a meta-path-based hierarchical transformer and attention network which applies meta-path instance-level transformer, single-semantic attention and multi-semantic attention to generate low-dimensional vector representations of drugs and proteins. Meta-path instance-level transformer employs internal aggregation on the meta-path instances, and models global context information to capture long-range dependencies. Singlesemantic attention learns the semantics of a certain meta-path type, introduces the central node weight and assigns different weights to different meta-path instances to obtain the semantic specific node embedding. Multi-semantic attention captures the importance of different meta-path types and performs weighted fusion to obtain the final node embedding. 

- • CCL-DTI [428] used multi-modal knowledge (DDI, PPI, sequences) as input and proposed an attention-based fusion technique. They also investigated how utilizing constrastive loss functions (maxmargin contrastive loss function, triplet loss function, Multi-class N-pair Loss Objective, and NT-Xent loss function) could help the prediction. 

## **4. Datasets and evaluation metrics** 

## _4.1. Datasets and databases_ 

There are currently lots of various datasets available for the tasks of DTI or DTA. The most used resources are Davis [429], KIBA [430], PDBbind [431], BindingDB [432], Metz [433], Human [434], and C.elegans [82]. Other used datasets are ToxCast [435], DUD-E [436], DTC (drug-target Commons) [437], Allergy [307], and GPCR [333]. In learnings with utility networks HPRD [438], SIDER [439], and CTD [440] are used. Human and C. elegans datasets are specifically used in DTI task while other datasets are usually used in DTA Tasks. Datasets used for DTA tasks are all convertible to datasets for DTI task by selecting an appropriate threshold on affinity score. Usually, In twopipeline methods datasets are combined and gathered from multiple resources as there are more than one area to consider (proteins and drugs). Fig. 5 shows the portion of dataset occurrence in examined models. 

Some datasets can have missing information or there may be a need for more information on drugs or proteins, therefore supplementary databases are commonly used in the literature. Some of these databases are UniProt [441], UniRef. [442], PDB [443], STITCH [444], and ZINC [445]. 

- • The Davis dataset contains selectivity assays of the kinase protein family and the relevant inhibitors with their respective dissociation constant ( _𝐾𝑑_ ) values. It comprises all interactions of 442 proteins and 68 ligands, which is 30,056 interactions. All drugtarget pairs that cannot be experimentally measured for bioactivity are assigned a _𝑝𝐾𝑑_ of 5 (bio-activity value of 10 _𝜇_ M). Filtered Davis dataset is generated by omitting pairs with _𝑝𝐾𝑑_ of 5, as there are lots of these interactions which their _𝑝𝐾𝑑_ is 5. 

**==> picture [244 x 122] intentionally omitted <==**

**Fig. 5.** Portion of dataset occurrence in examined models. 

- • The KIBA database originated from an approach called KIBA, in which kinase inhibitor bio-activities from different sources such as _𝑘𝑖_ , _𝑘𝑑_ , and _𝐼𝐶_ 50 were combined (KIBA score ranges from 0.0 to 17.2). KIBA scores were constructed to optimize the consistency between _𝑘𝑖_ , _𝑘𝑑_ , and _𝐼𝐶_ 50 by utilizing the statistical information they contained. The KIBA dataset originally comprised 467 targets and 52,498 drugs. Filtered KIBA contains only drugs and targets with at least 10 interactions yielding a total of 229 unique proteins and 2111 unique drugs. 

- • PDBbind involves a collection of experimentally measured binding affinity data ( _𝑘𝑖_ , _𝑘𝑑_ , and _𝐼𝐶_ 50) for biomolecules complexed from the Protein Data Bank (PDB), which also have multiple versions (PDBbind2008-2021) with default version and refined version. This dataset consist of drug SMILES, target sequences, 3D structure of targets, target pocket information. Refined versions exclude several cases including, ligands, ternary complexes, steric hindrance complexes with resolution higher than 2.5 Å(Angstrom), instances of covalent bonding, and complexes missing _𝑘𝑖_ or _𝑘𝑑_ , or _𝑘𝑑_ lower than 1 pM (picomolar). PDBbind version 2020 provides binding affinity data for a total of 23,496 biomolecular complexes in PDB, including protein-ligand (19,443), protein–protein (2852), protein-nucleic acid (1052), and nucleic acid-ligand complexes (149). PDBbind2020 general set consist of 14,127 samples and 5316 samples in its refined set. Moreover,some CASF [446, 447] core datasets are derived from PDBbind refined sets. 

- • The BindingDB is a public and web-accessible dataset with drugtarget pairs for _𝑘𝑖_ , _𝑘𝑑_ , _𝐼𝐶_ 50, and _𝐸𝐶_ 50 labels which can provide drug SMILES and target sequences. 

- • The Metz dataset provides the _𝑝𝐾𝑖_ as a measure of binding affinity. It consist of 1423 drugs and 170 targets with 35,259 pairs. 

- • ToxCast contains toxicology data obtained from in vitro highthroughput screening of drugs (i.e., chemicals). Several companies have done ToxCast curation with 61 different measurements of binding affinity scores. 

- • C. elegans, a simple nematode worm, has emerged as a powerful model organism for drug discovery and repurposing research. Its genetic simplicity, rapid life cycle, and conserved biological pathways with humans make it an ideal system for studying the effects of drugs on various biological processes. C. elegans drug datasets, which often include information on drug concentration, exposure time, and phenotypic outcomes, provide valuable insights into drug efficacy, toxicity, and potential mechanisms of action. C. elegans can be acquired from ChEMBL and DrugBank and is provided with highly confident negative samples. 

- • Human drug dataset provide comprehensive information on the efficacy, safety, and pharmacokinetics of various drugs, derived from clinical trials, observational studies, and electronic health 

records. By analyzing this dataset, researchers can identify potential drug-targets, optimize drug dosing, and predict adverse drug reactions. Human dataset, like C. elegans dataset, is also provided with highly confident negative samples. 

- • UniProt is a comprehensive database of over 220 million protein sequences and functional information. It has the ability to add new protein entries and update publicly available annotation information. 

- • The ZINC database is a free massive collection of commercially available compounds, often used in drug discovery and virtual screening. It provides both 2D and 3D representations of molecules, making it a valuable resource for researchers working with molecular data. It contains over 230 million purchasable compounds in ready-to-dock, 3D formats. 

- • UniRef is a database of protein sequences that are clustered based on sequence similarity. It provides three levels of clustering: UniRef100, UniRef90, and UniRef50. These clusters help to reduce redundancy in protein sequence data and improve search efficiency. For example, UniRef50 is built by clustering UniRef90 seed sequences that have at least 50 percent sequence identity to. 

- • The Protein Data Bank (PDB) is a global repository of experimentally determined 3D structures of biological macromolecules, such as proteins and nucleic acids. PDB entries contain detailed information about the molecule’s structure, including atomic coordinates, bond lengths, and angles. This data allows researchers to visualize and analyze the molecule’s shape, interactions, and potential binding sites. 

- • STITCH (Search Tool for Interactions of Chemicals) includes information on interactions between 43,000 compounds and 9,643,763 proteins from 2031 species. Each interaction in STITCH database is assigned a score value. STITCH also provides information on compounds that are similar to the drug of target, along with their similarity scores. 

- • The ChEMBL database contains compound bio-activity data against drug-targets. Bio-activity is reported in _𝑘𝑖_ , _𝑘𝑑_ , _𝐼𝐶_ 50, and _𝐸𝐶_ 50. ChEMBL version 2 (ChEMBL02) included 2.4 million bio-assay measurements covering 622,824 compounds, including 24,000 natural products. ChEMBL08 was launched with over 2.97 million bio-assay measurements covering 636,269 compounds. ChEMBL10 saw the addition of the PubChem confirmatory assays, in order to integrate data that is comparable to the type and class of data contained within ChEMBL. 

- • PubChem is a public chemical information database maintained by the National Center for Biotechnology Information (NCBI). It provides a vast repository of chemical substances, including small molecules, proteins, and bio-assays. Researchers can use PubChem to search for compounds by name, structure, or properties. It also offers information on the biological activities of compounds, including their interactions with proteins and their effects on cells. 

- • DrugBank is a comprehensive, freely accessible online database which combines detailed drug (chemical, pharmacological, and pharmaceutical) data with comprehensive drug-target (sequence, structure, and pathway) information. It provides information on Drugs, targets, drug interactions and drug side effects. 

- • The Therapeutic Target Database (TTD) provides information on known and explored therapeutic protein and nucleic acid targets, the targeted diseases, pathway information, and the corresponding drugs directed at each of these targets. 

- • DUD-E benchmark consists of 102 targets, a set of active compounds known to bind these targets, and a lot of decoys for each active one. The DUD-E is a huge dataset consisting of over one million compounds and every target has a different number of active compounds to bind it. 

- • BioSNAP [214,448] is a collection of diverse biomedical networks, including protein–protein interaction networks, single-cell similarity networks, and drug-drug interaction networks. The BioSNAP dataset is created from the DrugBank database by [214, 448], consisting of 4510 drugs and 2181 proteins. It is a balanced dataset with validated positive interactions and an equal number of negative samples randomly obtained from unseen pairs. The MINER DTI dataset from the BIOSNAP collection [448] includes 13,741 DTI pairs. 

- • DTC/TDC serves as a valuable repository for researchers investigating DTIs. This platform provides a curated collection of standardized datasets encompassing various DTI-related aspects, such as binding affinity, IC50 values, and Ki constants. 

- • GPCR dataset is constructed from GLASS database [449]. GPCR dataset contains 15,343 interactions between 5359 drugs and 356 targets and has a 6.0 threshold for negative and positive sample separations. 

## _4.1.1. Binding affinity measures_ 

Binding affinity indicates the strength of the interaction between drug-target pair. It is usually expressed in measures such as dissociation constant ( _𝐾𝑑_ ), inhibition constant ( _𝐾𝑖_ ) or the half maximal inhibitory concentration ( _𝐼𝐶_ 50) [450]. Since all of these three measures are concentrations, the lower the measure number, the higher the affinity is. ( _𝐾𝑑_ ) and ( _𝐾𝑖_ ) values are usually represented in terms of ( _𝑝𝐾𝑑_ ) or ( _𝑝𝐾𝑖_ ), the negative logarithm of the dissociation or inhibition constants. For example Eq. (1) shows the negative logarithm of the dissociation constant. 

_𝑘𝑑 𝑝𝑘𝑑_ = − _𝑙𝑜𝑔_ 10 ( 1 _𝑒_ 9 ) 

(1) 

- • Dissociation Constant ( _𝐾𝑑_ ) represents the concentration of drug at which half of the target sites are occupied. Lower Kd values indicate higher affinity, meaning the drug binds more tightly to the target. Dissociation Constant can be acquired via various experimental techniques, including Radio-ligand Binding Assays, Surface Plasmon Resonance (SPR), Fluorescence Spectroscopy, and Isothermal Titration Calorimetry (ITC). 

- • Inhibition constant ( _𝐾𝑖_ ) [451] represents the concentration of inhibitor required to reduce the enzyme activity by half when the substrate concentration is constant. Inhibition constant is essentially an equilibrium dissociation constant for the inhibitortarget complex. Inhibition constant can be determined by Dixon Plot, Lineweaver–Burk Plot or Direct Binding Assays like ITC and SPR. 

- • Half maximal inhibitory concentration ( _𝐼𝐶_ 50) is a measure of a substance’s potency in inhibiting a specific biological function. It represents the concentration of a drug or compound required to inhibit a specific biological process or component by half. IC50 can be influenced by factors like the experimental conditions, the specific assay used, and the mechanism of action of the compound. IC50 can be acquired from different assays, including Enzyme Inhibition, Cell-Based, and Biochemical assays. 

- • Half maximal effective concentration _𝐸𝐶_ 50 and Half Maximal Active Concentration _𝐴𝐶_ 50 represent the concentration of a drug that induces a 50 percent response compared to the maximum possible effect. A lower EC50 value indicates a more potent drug, as it requires a lower concentration to achieve the same effect. 

## _4.2. Common evaluation metrics_ 

One major challenge in drug-target interaction research is the absence of a unified evaluation framework and benchmarks. This makes it difficult to compare and assess the performance of different models and methods, therefore, in this paper, models are not compared with each other with numbers. However, Information regarding the datasets, baselines, and evaluation metrics used in the models are provided in the supplementary data. In this section, several common evaluation metrics for both regression and classification tasks are mentioned. 

## _4.2.1. Drug-target affinity prediction evaluation metrics_ 

Common evaluation metrics for drug-target regression task are Mean Absolute Error, Mean squared error, Root mean squared error, R-squared, Pearson correlation coefficient, Spearman correlation coefficient, and Confidence interval count. 

- • Mean Absolute Error (MAE) Eq. (2) indicates the size of actual prediction error. It measures the absolute mean of differences between predicted and real values. _𝑛_ is the number of samples, _𝑦𝑖_ is the vector of actual value, _̂𝑦𝑖_ is the prediction vector. 

**==> picture [232 x 26] intentionally omitted <==**

- • MAPE (Mean Absolute Percentage Error) is Eq. (3) and sMAPE (Symmetric Mean Absolute Percentage Error) is Eq. (4). These formulas are designed for situations where both _̂𝑦𝑖_ and _𝑦𝑖_ are non-negative. sMAPE is generally preferred over MAPE because it avoids issues when _𝑦𝑖_ is close to or equal to zero. 

**==> picture [232 x 55] intentionally omitted <==**

- • Mean squared error (MSE) Eq. (5) is defined as the average squared difference between the predicted and actual binding affinity scores. 

**==> picture [232 x 26] intentionally omitted <==**

- • Root mean squared error (RMSE) Eq. (6) is defined as the root of MSE. In this equation and equations before, the smaller the value is, the better the prediction because the final score shows the error rate of the model. 

**==> picture [232 x 36] intentionally omitted <==**

• Standard deviation (SD) of the regression Eq. (7) can also be used. Terms a and b are the slope of interception of the linear regression line of predicted and measured _𝑦_ datapoints. 

**==> picture [232 x 36] intentionally omitted <==**

• R-squared ( _𝑅_[2] ) Eq. (8)/Squared correlation coefficient (Regression towards the Mean Index) ( _𝑟_[2] _𝑚_[index)][[][452][]][Eq.][(10)][are] measures used to show how well the prediction value fits the actual value (the degree of match). The more closer the score is to 1, the better the model is. 

_̄𝑦_ is the average value of all actual values _𝑦𝑖_ . _𝑟_ 2 is the squares of the correlation coefficients with intercept and _𝑟_[2] 0[is][the][squares][of] the correlation coefficients without intercept. 

**==> picture [232 x 87] intentionally omitted <==**

- • Pearson correlation coefficient ( _𝑃𝐶𝐶_ ) Eq. (11) is used to measure the mutual relationship (linear correlation) between two variables X and Y. PCC score ranges from −1 to +1, showing the strength of correlation. _𝑐𝑜𝑣_ ( _𝑋, 𝑌_ ) represents the covariance of two variables, _𝜎𝑋_ is the standard deviation of X, and _𝜎𝑌_ is the standard deviation 

of Y. If the score is positive, the variables are positively correlated, if the score is negative, the variables are negatively correlated, and if the score is zero, the variables are not correlated. 

**==> picture [232 x 21] intentionally omitted <==**

- • Spearman correlation coefficient ( _𝑆𝐶𝐶_ ) Eq. (12) is another correlation metric which is a nonparametric measure of the dependence of two variables. _𝑑𝑖_ is the difference between prediction value and actual value of each group. Like Pearson correlation the closer score is to −1 or +1, the stronger the correlation is. _𝜌_ = 1 − 6[∑] _𝑑𝑖_[2] (12) _𝑛_ ( _𝑛_[2] ) 

- • Confidence interval count ( _𝐶𝐼_ ) Eq. (13) evaluates the ranking performance of the model in discrimination. _𝐶𝐼_ ranges from 0 to 1, and the closer the score to 1, the better the model fit is. Where _𝑏𝑖_ is the prediction value for affinity _𝜎𝑖_ , _𝑏𝑗_ is the prediction value for affinity _𝜎𝑗_ , _𝑍_ is a normalization constant. For function _𝜑_ ( _𝑥_ ), it is 1 if the value of _𝑥_ is greater than 0, 0.5 if the value of _𝑥_ is equal to 0, and 0 if the value of _𝑥_ is less than 0. 

**==> picture [232 x 26] intentionally omitted <==**

_4.2.2. Drug-target interaction prediction evaluation metrics_ 

Common evaluation metrics for drug-target classification task are accuracy, precision, recall, specificity, F1-score, and area under the precision–recall curve. 

- • Accuracy (14) is the proportion of correct predictions. 

_𝐴𝑐𝑐𝑢𝑟𝑎𝑐𝑦_ = ( _𝑇𝑃_ + _𝑇𝑁_ )∕( _𝑇𝑃_ + _𝑇𝑁_ + _𝐹𝑃_ + _𝐹𝑁_ ) (14) 

- • Precision (15) is the proportion of positive predictions that are actually positive. 

- _𝑃𝑟𝑒𝑐𝑖𝑠𝑖𝑜𝑛_ = _𝑇𝑃_ ∕( _𝑇𝑃_ + _𝐹𝑃_ ) (15) 

- • Recall (Sensitivity) (16) is the proportion of actual positive cases that are correctly identified. 

- _𝑅𝑒𝑐𝑎𝑙𝑙_ = _𝑇𝑃_ ∕( _𝑇𝑃_ + _𝐹𝑁_ ) (16) 

- • Specificity (17) is the proportion of actual negative cases that are correctly identified. 

- _𝑆𝑝𝑒𝑐𝑖𝑓𝑖𝑐𝑖𝑡𝑦_ = _𝑇𝑁_ ∕( _𝑇𝑁_ + _𝐹𝑃_ ) (17) 

- • F1-Score (18) is the harmonic mean of precision and recall. 

**==> picture [138 x 8] intentionally omitted <==**

   - ( _𝑃𝑟𝑒𝑐𝑖𝑠𝑖𝑜𝑛_ + _𝑅𝑒𝑐𝑎𝑙𝑙_ ) (18) 

- • Matthews correlation coefficient (MCC) Eq. (19) 

- _𝑀𝐶𝐶_ = ( _𝑇𝑃_ ∗ _𝑇𝑁_ ) −( _𝐹𝑃_ ∗ _𝐹𝑁_ )∕ √( _𝑇𝑃_ + _𝐹𝑃_ )( _𝑇𝑃_ + _𝐹𝑁_ )( _𝑇𝑁_ + _𝐹𝑃_ )( _𝑇𝑁_ + _𝐹𝑁_ ) (19) 

- • Area Under the Precision–Recall Curve (AUPR/AUCPR/PRC) is a measure of the trade-off between precision and recall. It is The area under the curve plotted with precision on the _𝑦_ -axis and recall on the _𝑥_ -axis. 

- • Area Under the Receiver Operating Characteristic Curve (AUROC) is the area under the plot of the true positive rate (sensitivity) against the false positive rate (1-specificity) for various threshold values. 

The AUPR assesses a binary model by averaging the precision across all recall values. Some datasets in DTI are imbalanced and have skewed distribution. Therefore, AUPR should be chosen as the right evaluation metric because the precision–recall curve is more appropriate than the receiver operating characteristic (ROC) curve for imbalanced data. AUPR is suitable for tasks in which there is a significant skew in the class distribution. 

_A. Vefghi et al._ 

**==> picture [244 x 146] intentionally omitted <==**

**Fig. 6.** Overview of drug-target interaction problem in different settings. BA: binding affinity, I: binary interaction. (a) Warm setting, (b), Cold protein setting (c), Cold drug setting, (d) Cold drug–protein setting. 

## **5. Discussion** 

Despite extensive research over the past years, the field of drug– target interaction (DTI) prediction continues to face several unresolved challenges and opportunities for further advancement. Key issues that persist include the lack of interpretability in predictive models, the absence of standardized evaluation protocols, and difficulties in constructing reliable negative samples. These limitations affect both the performance and the practical applicability of DTI models, especially in real-world drug discovery scenarios. The following sections address each of these critical challenges in detail and explore potential solutions and emerging research directions. 

## _5.1. Towards unified evaluation protocols_ 

As shown in Fig. 6, there are four different experimental settings [113] for drug-target interaction. Warm setting is the same as the traditional setting where the training and test sets are randomly split. Cold setting is the most challenging setting where the test set contains drug-target pairs that are not present in the training set. Methods tried to test their frameworks in cold settings to evaluate the robustness and generalizability of their models. 

Using label reversal dataset [337] is another technique to show how models generalize in unseen situations. A ligand in the training set appears only in one class of interaction, whereas, in the test set, the same ligand appears only in the opposite class of interaction. 

- • Warm setting (Random split): Both drug and protein of pairs in test and validation sets can also be seen in the training samples. Any protein or ligand may be repeated; however, interactions are not duplicated across the two splits. 

- • Cold target setting (Orphan-target split): Test protein targets are not observed in the training set. 

- • Cold drug setting (Orphan-drug split): Test drug compounds are not observed in the training set. 

- • Cold setting: Both test drugs and protein targets are not observed during the training phase. 

The development of robust and reliable Drug-Target Interaction prediction models has been advancing steadily, but one of the key challenges lies in ensuring that models are evaluated under standardized conditions. Inconsistent evaluation protocols, dataset splits, and performance metrics often lead to inflated or misleading results, making it difficult to compare the effectiveness of different models [24]. A significant issue arises from the random splitting strategies typically 

employed in DTI studies. These strategies often cause overlap between the compounds or targets present in both the training and test sets, which can artificially increase performance metrics. This overlap does not reflect real-world drug discovery scenarios, where new compounds and targets are encountered in test environments. Thus, to improve the evaluation and generalization of models, it is crucial to adopt more consistent and realistic evaluation strategies. 

One key proposal for improving model evaluation is the adoption of stratified cold-start splits, a technique aimed at simulating real-world drug discovery conditions. This approach evaluates the model’s ability to make predictions for previously unknown entities, which is crucial for drug repurposing or discovering new indications. By incorporating these cold-start strategies, the evaluation mimics the challenges faced in actual drug discovery, providing a more accurate picture of model performance in real-world applications. 

Another essential component of a unified evaluation protocol is ensuring that models are assessed based on their specific input modalities. Different models rely on varied data representations, such as sequence-based representations (e.g., FASTA or SMILES), structurebased representations (e.g., PDBbind), or graph-based representations (e.g., molecular graphs in datasets). By grouping models according to their input type and testing them on datasets tailored to these input modalities, the evaluation becomes more fair and meaningful. This approach ensures that comparisons are made between models working under similar conditions, avoiding discrepancies that could arise from mismatched data types. 

Cross-dataset generalization is another key evaluation strategy. This involves training models on one dataset, such as BindingDB, and testing them on another, like KIBA or DAVIS. This type of testing is vital for evaluating a model’s ability to generalize across different datasets, which is particularly important in transfer learning and fewshot learning scenarios. It helps identify models that are overfitted to a particular dataset and exposes their limitations when applied to different types of data. Cross-dataset testing ensures that the model is not simply memorizing dataset-specific patterns, but is genuinely learning to predict drug-target interactions in a way that can transfer to other contexts. 

Finally, a unified set of evaluation metrics should be established to ensure consistent performance assessment. For regression tasks, metrics such as Mean Squared Error (MSE), Concordance Index, and Pearson’s correlation coefficient (r) are recommended. For classification tasks, metrics like Area Under the Precision–Recall Curve (AUPR), Receiver Operating Characteristic-Area Under the Curve (ROC-AUC), and Matthews Correlation Coefficient (MCC) should be used. These metrics provide a comprehensive evaluation of a model’s performance across various aspects of prediction. Additionally, it is crucial to report the standard deviation over multiple runs to account for the inherent randomness in model initialization and data splits, which ensures that the reported performance is robust and not just a result of a single, potentially unrepresentative evaluation. 

## _5.2. Interpretability of the models_ 

While research into DTI and DTA prediction is fairly mature, generalizability and interpretability are not always addressed in the existing works in this field. By leveraging explainable AI techniques, researchers can develop more accurate, reliable, and interpretable AI models for DTA and DTI prediction. Also, it is necessary in some cases for researchers in drug discovery to understand the reasoning of the models and important parts of proteins and drugs which are responsible for the prediction results. It is difficult to understand how deep learning black box models reach their prediction results and the contribution of each input feature to the results due to the large number of hidden layers and parameters. Currently, the main methods of interpretation are general methods for neural networks that cannot be easily adapted to biology. 

## _A. Vefghi et al._ 

In order to ensure the model could focus on the important parts of the proteins, the attention mechanism is usually used, some intuitive explanations can be provided by attention mechanisms. Some methods that use attention modules can check the weights and find the binding cites that are predicted through their model. The attention mechanism is not always able to provide a clear explanation of the model’s decision-making process. 

Gradient-weighted Affinity/Class Activation Mapping (Grad-AAM/ Grad-CAM) is utilized in some research like MGraphDTA [304] to identify hot-spots for binding affinity prediction task. This technique detects the sum of the magnitude of gradients that activated the nodes of the last layer and highlights the important parts of a molecule that contribute to the predicted drug-target affinity. The model’s gradients are calculated with respect to the input molecule’s features, the gradients are used to weight the activation maps of the model’s layers, and the weighted activation maps are visualized as heat-maps. However, the binding of proteins and ligands is based on the potential contact of amino acids and atoms. Therefore, this mechanism for providing interpretability through attention alone has a low accuracy. 

MONN (Li et al. 2020) is a multi-objective model for the prediction of non-covalent interactions and binding affinity between proteins and ligands and provides some interpretability for the final affinity prediction results. AttentionSiteDTI [291] which utilizes a graphbased attention mechanism to identify the protein binding sites that contribute most to the drug-target interaction. ICAN (Interpretable Cross-Attention Network) [453] which employs a cross-attention mechanism to capture the complex interactions between drug molecules and target proteins and analyzes the interpretability via attentions. BindingSiteAugmentedDTA [454] reduces the search space of potential binding sites of the protein and can provide a deeper understanding of its underlying prediction mechanism by mapping attention weights back to protein binding sites. The limitations of affinity prediction in terms of interpretability are tackled in AffinityVAE [236] by proposing the concept of a protein-ligand interaction feature map. 

SHAP (SHapley Additive exPlanations) [426] and LIME (Local Interpretable Model-Agnostic Explanations) can also be used to explain and optimize the existing methods. Ru et al. [455] utilized SHAP values and the incremental feature selection approach to obtain the high-quality features. 

## _5.3. Handling of negative samples in DTI modeling_ 

A critical challenge in binary DTI prediction tasks is the handling of negative (not-binding) samples that affects the model’s performance (recognizing the best and real negative samples is challenging) [456]. Unlike positive (pairs that exhibit interactions or have high affinity) interactions, which are supported by experimental evidence, the absence of interaction between a drug and target is rarely confirmed and often assumed. As a result, many datasets include ‘‘unknown’’ pairs as negative samples (pairs that do not exhibit interactions or have low affinity), which introduces the risk of false negatives and biases the model towards overfitting on spurious patterns [457]. To mitigate this, several strategies have been developed: 

- • **Random Negative Sampling** : Common in early DTI studies, where unobserved drug–target pairs are randomly sampled as negatives. While easy to implement, this may introduce a large proportion of false negatives. 

- • **Decoy-Based Sampling** : This approach uses biologically plausible decoys—molecules structurally similar to actives but experimentally verified as non-binders—to build more realistic negative sets [82,359]. This is more common in structure-based virtual screening. 

- • **Semi-Supervised Learning** : Semi-supervised methods treat unlabeled pairs as ‘‘weak negatives’’ or probabilistic labels [458]. These approaches use algorithms such as positive-unlabeled (PU) learning to estimate true interaction likelihoods [459]. This enables the model to learn under label uncertainty and improves robustness to noise. 

- • **Transfer Learning and Pretraining** : Pretraining models on large interaction graphs or knowledge bases (e.g., DrugBank, STITCH) allows better initialization for downstream DTI prediction. Transfer learning helps generalize across domains where true negatives are hard to define. Transformer-based models like MolTrans also benefit from large-scale pretraining on compound–protein pairs [214]. 

- • **Contrastive and Self-Supervised Learning** : Emerging paradigms such as graph contrastive learning (e.g. GraphCL [323]) leverage unlabeled data by maximizing agreement between augmented views of drugs and targets. These methods reduce reliance on explicit negative sampling by focusing on relational consistency. 

Furthermore, Several DTI studies use four major datasets (Enzymes (E), Ion-Channels (IC), G-protein-coupled receptors (GPCR), and nuclear receptors (NR) which drug-target interactions are acquired from KEGG BRITE, BRENDA, SuperTarget, and DrugBank) in which DT pairs with no known binding information are treated as negative samples [159]. Some DTI studies that rely on databases with binding affinity information have been providing more realistic datasets created with a specific binding affinity threshold [460]. Formulating the drugtarget prediction task as a binding affinity prediction problem enables the creation of more realistic datasets, where the binding affinity values are directly used and the challenge of selecting the best threshold is avoided. 

## _5.4. Limitations of deep learning architectures_ 

While deep learning models have transformed drug–target interaction (DTI) prediction, they are not without critical limitations, especially when applied to complex biological systems. Understanding these shortcomings is vital for guiding future improvements. 

GNNs are powerful in modeling the static structure of molecules and protein–ligand complexes, but they struggle with representing dynamic conformational flexibility, a crucial aspect in real binding interactions. Most current GNN-based models operate on a single conformation (e.g., a crystal structure or minimized ligand pose), ignoring how drug or target structure might fluctuate under physiological conditions. For example, GraphDTA [71] demonstrated excellent performance on static graph inputs, but failed to generalize to DTI scenarios involving induced-fit binding modes or allosteric modulators. Advanced techniques like dynamic graph modeling or integration with molecular dynamics remain underexplored. 

Transformers, while versatile, require large datasets and high computational overhead. Their global attention mechanism lacks inherent inductive biases for spatial or graph topology, making them less suited for structure-driven prediction unless modified. Moreover, as shown in MolTrans [214], Transformers can be sensitive to minor perturbations in sequence input and may overfit in low-data regimes, especially for rare or novel targets. 

CNNs perform well in extracting local sequence patterns but struggle to capture long-range spatial interactions important in drug binding. RNNs can model sequence dependency, but are computationally less efficient and are challenged by protein–ligand interactions spanning distant residues, as observed in DeepAffinity [179]. Furthermore, both architectures are limited when 3D structural data is essential. 

## _A. Vefghi et al._ 

## _5.5. Conclusion and future work_ 

There are also other challenges in DTI/DTA predictions. One of the challenges in DTI prediction lies in accurately capturing the conformational flexibility of both drugs and proteins. Proteins are dynamic entities that undergo constant conformational changes, and drugs can also exhibit multiple conformations. Current methods often rely on rigid or simplified representations of these molecules, limiting their ability to accurately predict binding affinities and understand the nuances of the interaction. Future work should focus on developing more sophisticated computational methods like using dynamic graph neural networks that can effectively sample the conformational space of both drug and protein molecules. Additionally, advancements in experimental techniques that can provide more detailed information about the dynamic behavior of protein-ligand complexes will be crucial for refining and validating these models. 

New interaction and binding information can be extracted from the protein-ligand complex structures. Pocket information is mostly ignored in the current DTA/DTI prediction framework because binding pocket prediction is regarded as another prediction task than drug-target prediction. This task can be integrated into the DTI/DTA prediction framework to improve the performance of the models. Also, finding the best combination of informative features for the models is still a challenge. One major challenge in drug-target interaction research is learning the mutual information between proteins and drugs. Another challenge is how to find and highlight the important atoms of the drugs and residues of the proteins. 

The Alpha-fold 3 [357] model, with its remarkable accuracy in predicting protein structures within drug-target complexes, has significantly impacted the field of DTI prediction. This will lead to improvements in DTI prediction models, as they can now leverage highly accurate protein structures as input, leading to more reliable predictions of binding affinities. By integrating Alpha-fold 3 predictions with existing DTI prediction models, researchers can develop more accurate and reliable models for drug discovery and re-purposing. 

This review aimed to provide a comprehensive review of the evolving field of drug–target interaction (DTI) and affinity (DTA) prediction. We presented an extensive overview of over 180 models, covering traditional approaches, classical machine learning, and state-of-theart deep learning techniques. Importantly, we categorized all of these 180 models into three main clearly distinct groups and two secondary categories. 

Unlike prior reviews focused solely on model architectures or benchmark scores, we tried to expand the categorization to as many models as possible to provide researchers with a rich resource for understanding DTI/DTA prediction literature. We also addressed common pitfalls, including model overfitting due to biased benchmarks, underexplored interpretability, and lack of unified evaluation protocols 

While substantial progress has been made, several challenges persist: 

- • Insufficient experimental data and poor-quality negative samples continue to hinder model training and evaluation. 

- • Many deep learning architectures remain opaque, limiting their usability in sensitive domains like drug discovery. 

- • The lack of standardized benchmarks and meaningful evaluation protocols complicates model comparison across studies. 

To advance the field further, we recommend that future research prioritize: 

- • Leveraging multimodal pretraining and self-supervised learning to overcome data scarcity. 

- • Promoting benchmark standards, such as cold-start evaluation and cross-dataset generalization. 

- • Enhancing model interpretability using domain-aware attention mechanisms, gradient-based saliency, or causality-inspired techniques. 

In summary, DTI prediction remains a fertile and rapidly advancing research domain. With improvements in representation learning, evaluation rigor, and interpretability, these models hold great promise in reshaping the future of drug discovery pipelines. We hope that by providing this comprehensive review, we paved the way for future research in this field. 

## **CRediT authorship contribution statement** 

**Ali Vefghi:** Writing – original draft, Methodology. **Zahed Rahmati:** Writing – review & editing, Supervision, Methodology. **Mohammad Akbari:** Writing – review & editing, Supervision, Methodology. 

## **Declaration of competing interest** 

The authors declare that they have no known competing financial interests or personal relationships that could have appeared to influence the work reported in this paper. 

## **Appendix A. Abbreviations** 

**CNN** : Convolutional Neural Network **Adaboost** : Adaptive Boost **ADDA** : Adversarial discriminative domain adaptation **AG-FP** : algebraic graph-based fingerprints **AGL-Score** : Algebraic Graph Learning Score **AI** : Artificial Intelligence **Att** : Attention **BERT** : Bidirectional Encoder Representations from Transformer **Bi** : Bidirectional **BiGRU** : Bidirectional Gated recurrent unit **BiLSTM** : Bi directional Long short term memory network **BLA** : Biologics License Application **BLM** : Bipartite local model **BPE** : Byte Pair Encoding **CA** : Cross Attention **CNN** : Convolutional Neural Network **Comb** : Combinator **Conv** : Convolution **CPA** : component–protein affinity prediction **CPI** : component–protein interaction prediction **CS** : Character-based slicing **CTD** : Composition, Transition and Distribution **DBN** : Deep Belief Network **Dda** : Drug-drug association **DDI** : Drug-drug interaction **DDi** : Drug-disease **DNA** : Deoxyribonucleic Acid **DPA** : Drug–protein affinity prediction **DPI** : Drug–protein interaction prediction **DPP** : Drug–protein pair **Dside** : Drug side effect **DTA** : Drug-target affinity prediction **DTI** : Drug-target interaction prediction **E** : Enzyme **ECFP** : Extended-Connectivity Fingerprint **EF** : Early fusion **EGCL** : Equivariant Graph Convolutional Layer **EGNN** : Equivariant graph neural network **ErG** : ElectroRetinoGraphy **ESM** : Evolutionary Scale Modeling **FC** : Fully Connected 

## _A. Vefghi et al._ 

**FCFP** : Functional-Class Fingerprint **FDA** : Food and Drug Administration **FEP** : Free-Energy Perturbation **FNN** : Feed forward neural network **FP** : Fingerprint **GAN** : Generative Adversarial Network **GAT** : Graph Attention Network **GCN** : Graph Convolutional Network **GIN** : Graph Isomorphism Network **GIP** : Gaussian Interaction Profile **GNN** : graph neural network **GPCR** : G-protein-coupled receptor **Grad-AAM/Grad-CAM** : Gradient-weighted Affinity/Class Activation Mapping **GRU** : Gated recurrent unit **HMM** : Hidden Markov Matrix 

**IC** : Ion-Channel **ID** : Identification Number **IND** : Investigational New Drug Application **KNN** : K-nearest neighbor **KronRLS** : Kronecker Regularized Least Square **LapRLS** : Laplacian Regularized Least Square **LM** : Language model **LMCS** : Ligand Maximum Common Substructure **LSTM** : Long short term memory network **LZMA** : Lempel Ziv Markov chain algorithm **MAB** : Multihead Attention Block **MACCS** : MELCOR Accident Consequence Code System **MCA** : Multihead cross attention **MFA** : Multiview Fusion Attention **MGC** : Molecular Graph Convolution **MHSA/MSA** : Multihead Self Attention Block **MLP** : Multi Layer Perceptron **MM/GBSA** : Molecular Mechanics/Generalized Born Surface Area **MM/PBSA** : Molecular Mechanics Poisson–Boltzmann Surface Area **MPNN** : Message Passing Neural Network **MSA** : Multiple sequence alignment **N/A** : Not Applicable **NDA** : New Drug Application **NFM** : Neural factorization machine **NLP** : Natural Language Processing **NMR** : Nuclear Magnetic Resonance **NNL** : Neural network layer **NR** : Nuclear receptor **NTN** : Neural Tensor Network **PDi** : Protein-disease **PDM** : Protein Domain profiles or Motif **PLA** : Protein-ligand affinity prediction **PLI** : Protein-ligand interaction prediction **PPa** : Protein–protein association **PPI** : Protein–protein interaction **PSC** : Protein Sequence Composition **Pside** : Protein side effect **PSSM** : Position-specific score matrix **QSAR** : Quantitative StructureActivity Relationship **RBM** : Restricted Boltzmann machine **ResGCN** : Residual GCN **RGCN** : Relational GCN **RNN** : recurrent neural network **SA** : Self Attention **SC** : Skip Connection **SDG** : structure diagram generation **SE** : Squeeze-and-excitation **SELFIES** : SELF-referencIng Embedded String **SHAP** : SHapley Additive exPlanation 

## **Table B.6** 

Available official codes of Models. Models which do not have official codes are not mentioned here. In order to access the codes click on the corresponding models. Official code links 

**==> picture [252 x 358] intentionally omitted <==**

**----- Start of picture text -----**<br>
||||
|---|---|---|
|3DProtDTA|DrugBAN|MCL-DTI|
|Affinity2Vec|DrugMAN|MDF-DTA|
|AMMVF-DTI|DrugormerDTI|MFR-DTA|
|ArkDTA|DTIAM|MGraphDTA|
|AttentionMGT-DTA|DTI-CNN|MHGNN|
|AttentionSiteDTI|DTINet|MHTAN-DTI|
|BACPI|DTITR|MINDG|
|BAPA|EDC-DTI|ML-DTI|
|BiComp-DTA|EEG-DTI|MolTrans|
|BridgeDPI|ELECTRA-DTA|MONN|
|CaoDTI|EmbedDTI|MRBDTA|
|CAPLA|EMPDTA|MSGNN-DTA|
|CCL-DTI|FingerDTA|MSH-DTI|
|CGraphDTA|FOTF-CPI|MT-DTA|
|ColdDTA|FusionDTA|NeoDTI|
|CPGL|GanDTI|NHGNN-DTA|
|CWI-DTI|GCN-DTI|OctSurf|
|DataDTA|GEFA|Onionnet|
|DCGAN-DTA|GEFormerDTA|PADME|
|DEAttentionDTA|GeneralizedDTA|PGraphDTA|
|DEELIG|GK-BertDTA|PHCDTI|
|DeepAffinity|GNPDTA|PLA-MoRe|
|DeepBindRG|GPCNDTA|PLANET|
|DeepCDA|GraphDTA|PLAPT|
|DeepConv-DTI|GraphScoreDTA|PocketDTA|
|DeepCPI/GNN-CPI|GSL-DTI|PSG-BAR|
|DeepDTA|HGRL-DTA|S2DTA|
|DeepDTAF|HyperAttentionDTI|Sfcnn|
|DeepDTI|ICAN|SGCL-DTI|
|DeepFusionDTA|IIFDTI|SIGN|
|DeepGLSTM|IMAEN|SS-GNN|
|DeepGS|ImageDTA|SSR-DTA|
|DeepH-DTA|IMCP-SF|SubMDTA|
|DeepMGT-DTI|InterGraph|TDGraphDTA|
|DeepNC|Jonesetal.|TEFDTA|
|DeepTGIN|KC-DTA|TransformerCPI|
|DeepTraSynergy|KGE-NFM|TripletMultiDTI|
|DeFuseDTI|KIDA|UCMPNN-DTA|
|DGDTA|Kimetal.|WGNN-DTA|
|DGraphDTA|LSTM-SAGDTA|
|DLSSAffinity|MBP|
**----- End of picture text -----**<br>


**SMARTS** : SMILES Arbitrary Target Specification 

**SMILES** : Simplified Molecular Input Line Entry System **SPS** : Structural Property String **SSE** : Secondary Structure Element **SVM** : Support Vector machine 

**S-W** : Smith-Waterman 

**TAPE** : Tasks Assessing Protein Embedding **TSR** : Triangular Spatial Relationship 

**Appendix B. Available official codes of models** 

See Table B.6. 

**Appendix C. Other tables** 

See Tables C.7–C.9. 

**Appendix D. Other figures** 

See Figs. D.7 and D.8. 

## _A. Vefghi et al._ 

## **Table C.7** 

Summary of sequence-based models input representations. 

|<br> Model|.<br>Drug/Ligand representation|Protein/Target representation|Extra representation/input|
|---|---|---|---|
|DeepAffinity<br> DeepCDA<br> BridgeDPI|SMILES<br>SMILES<br>SMILES, Morgran FP,|Structural property strings<br>Protein sequences<br>Protein sequences, onehot,|N/A<br>N/A<br>Bridge graph|
||Physiochemical features|1/2/3-mer features||
|DeepDTA<br> WideDTA|SMILES<br>SMILES (8 words)|Protein sequences<br>Protein sequences (3 words)|N/A<br>LMCS, Protein Domains and|
|MATT-DTI<br> ML-DTI<br> Co-VAE<br> FusionDTA<br> ELECTRA-DTA<br> AttentionDTA|SMILES<br>SMILES<br>SMILES<br>SMILES<br>SMILES<br>SMILES|FASTA<br>Protein sequences<br>Protein sequences<br>Protein sequences<br>FASTA<br>Protein sequences|Motifs<br>N/A<br>N/A<br>N/A<br>N/A<br>N/A<br>N/A|
|DTITR<br> CSatDTA<br> MRBDTA<br> FingerDTA<br> PCNN-DTA<br> MT-DTA<br> ArkDTA<br> DGDTA<br> TEFDTA<br> TransVAE-DTA<br> DCGAN-DTA<br> DEAttentionDTA<br> ImageDTA<br> TC-DTA<br> MultiscaleDTA<br> GANsDTA<br> SimCNN-DTA<br> BiComp-DTA|SMILES<br>SMILES<br>SMILES<br>SMILES onehot<br>SMILES<br>SMILES<br>SMILES and Morgan FP<br>SMILES<br>SMILES to MACCS FP<br>SMILES<br>SMILES<br>SMILES<br>SMILES<br>SMILES<br>SMILES<br>SMILES<br>Tanimoto drug-drug<br>similarity<br>SMILES|Protein sequences, FCS+BPE<br>Protein sequences<br>FASTA<br>AminoAcid onehot<br>Protein sequences<br>Protein sequences<br>FASTA with ESM<br>Protein sequences<br>FASTA<br>Protein sequences<br>Protein sequences<br>Protein Sequences<br>Protein Sequences<br>Protein Sequences<br>Amino Acid strings<br>Protein Sequences<br>Smith Waterman similarity<br>Protein sequences with LZMA,|N/A<br>N/A<br>N/A<br>Drug and target fingerprints<br>(ECFP4)<br>N/A<br>N/A<br>N/A<br>N/A<br>N/A<br>N/A<br>N/A<br>Pocket sequences<br>N/A<br>N/A<br>N/A<br>N/A<br>N/A<br>N/A|
|||Smith-Waterman and BiCOMP||
|||encoding||
|MFDR|881 dim fingerprints|Protein Sequences|N/A|
|DeepDTI|Extended-Connectivity|Protein sequence composition|N/A|
||Fingerprints (ECFP)|descriptors (PSC)||
|DeepConv-DTI|Morgan/Circular drug|Protein Sequences|N/A|
||fingerprints|||
|MolTrans|SMILES|Protein Sequences|N/A|
|EnsembleDLM|Daylight, ErG, Morgan FP,|AAC, character-based embedding|N/A|
||SMILES 1-char embeddings|of FASTA||
|MT-DTI<br> DeepDTAF|SMILES<br>SMILES|FASTA<br>Protein Sequences|N/A<br>SSE, physicochemical chars,|
|CAPLA|SMILES|AA sequences, SSEs,|sequence+structural property<br>pocket input|
|||physicochemical||
|||of residues of protein and pockets||
|AffinityVAE<br> PLAPT<br> Hu et al.<br> DrugVQA|SMILES<br>SMILES<br>PaDEL-Descriptor<br>SMILES|Protein Sequences<br>Amino Acid strings<br>Physicochemical properties of<br>Amino Acids<br>2D pairwise distance map|N/A<br>N/A<br>data augmentation<br>N/A|
|CA-DTI<br> HyperAttentionDTI<br> MPS2IT-DTI<br> FastDTI<br> MCL-DTI|Compound feature from<br>molecular graph<br>SMILES<br>SMILES<br>Chemical properties,<br>Grover, ChemBERTa<br>Image and the chemical|Protein Sequences<br>Amino Acid sequences<br>Protein Sequences<br>Protein properties, ProtBert<br>FASTA k-gram|N/A<br>N/A<br>N/A<br>Yes<br>Yes|
||features text|||
|AMMVF-DTI<br> FOTF-CPI|SMILES<br>Fragmented SMILES|Protein Sequences<br>Fragmented Protein Sequences|N/A<br>N/A|
|MDF-DTA<br> DeFuseDTI<br> PHCDTI SMILES<br> MREDTA<br> CWI-DTI|SMILES<br>Molecular graph from<br>SMILES<br>FASTA<br>SMILES<br>SMILES and FPs|Protein Sequences<br>Protein Sequences<br>N/A<br>Protein Sequences<br>protein sequences|N/A<br>N/A<br>N/A<br>Similarity of drug and target<br>structures|



## _A. Vefghi et al._ 

## **Table C.8** 

Summary of structural-based models input representations. 

|**Table** **C.8**<br>Summaryofstructural-basedmodelsinputrepresentations|||
|---|---|---|
|.<br> Model<br>Drug/Ligand representation|Protein/Target representation|Extra representation/input|
|Graph-CNN<br>Molecular graph from SMILES<br>Protein pocket graph<br>N/A<br> STAMP-DPI/X-DPI<br>Molecular graph+Mol2vec embedding<br>Contact map graph+TAPE embedding<br>N/A<br> AttentionSiteDTI<br>Molecular graph from SMILES<br>Binding pocket graphs<br>N/A<br> DGraphDTA<br>Molecular graph from SMILES<br>Protein Graph from contact maps<br>N/A<br> GEFA<br>Molecular graph from SMILES<br>TAPE embeddings and Protein Graph from contact maps<br>N/A<br> WGNN-DTA<br>Molecular graph from SMILES<br>Weighted Protein Graph from contact maps<br>N/A<br> HGRL-DTA<br>Molecular graph from SMILES<br>Graph from contact maps<br>Affinity graph<br> Ma et al.<br>Molecular graph from SMILES<br>Graph of contact maps (Pconsc4) and PSSM features<br>N/A<br> GSAML-DTA<br>Molecular graph from SMILES<br>Graph from contact maps<br>N/A<br> MSGNN-DTA<br>Drug Atom-Level Graph from SMILES<br>Weighted Protein Graph from contact maps<br>Drug Motif-Level Graph<br> GraphScoreDTA<br>Molecular graphs<br>Graph from Contact maps<br>subgraphs from contact maps, Vina terms<br> PLANET<br>Graph in 2D space<br>Protein pocket graph<br>N/A<br> CGraphDTA<br>Molecular graph<br>PSSM and HMM graphs<br>Secondary structure features using DSSP<br> AttentionMGT-DTA<br>Molecular graphs<br>Protein pocket graphs<br>N/A<br> GTAMP-DTA<br>Molecular graphs<br>Protein pocket graph<br>N/A<br> S2DTA<br>Graphs<br>Protein graphs (PSSM and HMM)<br>Pocket graphs<br> NG-DTA<br>Molecular graphs from SMILES<br>N-gram graphs from protein sequences<br>N/A<br> EMPDTA<br>Molecular graphs<br>Protein structures from ALPHAFOLD<br>Pocket graphs<br> HGTDP-DTA<br>Molecular graph from SMILES<br>Contact map graphs<br>Affinity graph<br> GNPDTA<br>Graphs<br>Graphs<br>N/A<br> CASTER-DTA<br>Molecular SMILES<br>Protein graphs from PDBank or AlphaFOLD2<br>N/A|||



## **Table C.9** 

## Summary of structural-sequence-based models input representations. 

|<br> Model|.<br>Drug/Ligand representation|Protein/Target representation|Extra representation/input|
|---|---|---|---|
|DTIAM<br> DeepCPI<br> GraphCPI<br> TransformerCPI<br> Kim et al.<br> DeepMGT-DTI<br> CPInformer<br> CaoDTI<br> CPGL<br> DrugormerDTI<br> CSDTI<br> MINDG<br> FDTIIT<br> PADME<br> Wang et al.<br> DeepGS<br> DeepH-DTA<br> GraphDTA<br> DeepRelations|Substructures of Molecular graphs<br>R-radius subgraphs<br>Molecular graph from SMILES<br>Molecular graph from SMILES<br>molecular graphs<br>Molecular graphs<br>Molecular graphs, FCFPs from SMILES<br>R-radius subgraphs from SMILES<br>R-radius subgraphs<br>Molecular graphs<br>Molecular graphs from SMILES<br>SMILES,<br>Molecular graphs from SMILES<br>SMILES, ECFP/graphs<br>Molecular graphs<br>SMILES (Smi2Vec), Molecular graph<br>from SMILES<br>SMILES<br>Molecular graph from SMILES<br>Molecular graphs|Protein sequences<br>Protein sequences<br>3-gram encoding with pretrained<br>Word2Vec<br>Amino Acid sequence<br>Protein sequences<br>Sequence embeddings<br>Protein sequences<br>Protein sequence<br>3-gram from Protein sequences<br>Residual2vec embeddings<br>Protein sequences<br>Protein sequences<br>FASTA<br>Protein sequences (PSC)<br>Protein sequences<br>Amino Acid sequences (Prot2vec)<br>Protein sequences<br>Protein sequences-Onehot encoding<br>Protein sequences|N/A<br>N/A<br>N/A<br>N/A<br>N/A<br>N/A<br>yes<br>N/A<br>N/A<br>N/A<br>N/A<br>Binding affinity graph<br>N/A<br>N/A<br>N/A<br>yes<br>Molecular graphs<br>N/A<br>Predicted solvant exposure,<br>intermediate predicted<br>k-mer binding residues,|
|GanDTI|Molecular graph from SMILES|Protein sequences (3 words)|intermediate predicted<br>binding residues,<br>predicted protein<br>contact map<br>N/A|
|DEELIG|PaDEL-Descriptor, FPs,|Atomic level, Amino acid|N/A|
||QikProp to get ADMET|level protein-pocket 3D||
|DeepFusionDTA|SMILES|Protein sequences|Protein secondary structures,|
||||Molecular fingerprints|
|SAG-DTA<br> EmbedDTI<br> MGraphDTA<br> BACPI<br> Tian et al.<br> SSGraphCPI<br> DLSSAffinity<br> DeepGLSTM<br> GDGRU-DTA<br> DeepNC<br> Lin et al.<br> IIFDTI<br> PSG-BAR<br> Xia et al.<br> PLA-MoRe|Molecular graph from SMILES<br>Atom graph and substructure graph<br>Molecular graph from SMILES<br>Molecular graph from SMILES, ECFPs<br>Molecular structures<br>SMILES, Molecular graph from SMILES<br>SMILES<br>Molecular graphs<br>Molecular graph from SMILES<br>Molecular graph from SMILES<br>constructed DDI graphs<br>Molecular graph from SMILES<br>Attributed graphs<br>Molecular graphs<br>Molecular graph|Amino Acid sequences<br>Protein sequences<br>Protein sequences-integer encoding<br>Protein sequences (3 word)<br>Protein sequences<br>Structure property sequences<br>Complete Protein sequences<br>Amino Acid sequences<br>Protein sequences<br>Protein sequences-one hot<br>similarity graph with TEXTCNN<br>Protein sequences<br>Attributed graphs from contact maps<br>Amino Acid sequence<br>Protein sequences|N/A<br>Substructure network for drugs<br>N/A<br>N/A<br>Chemical background sequences<br>yes<br>Pocket-ligand structural pairs<br>Molecular graphs paths<br>N/A<br>N/A<br>N/A<br>Smi2Vec, Prot2Vec<br>ESM with Protein sequences<br>N/A<br>Bioactive proprety of drugs<br>(_continued_ _on_ _next_ _page_)|



_A. Vefghi et al._ 

|**Table** **C.9** (_continued_).||||
|---|---|---|---|
|Model|Drug/Ligand representation|Protein/Target representation|Extra representation/input|
|MFR-DTA|FCFPs and GNN features|Amino Acid embedding (AAE)|yes|
|||and word embedding (WE)||
|DrugBAN<br> 3DProtDTA<br> NHGNN-DTA<br> ColdDTA<br> SubMDTA<br> DataDTA<br> UCMPNN-DTA<br> GPCNDTA<br> PGraphDTA<br> IMAEN|Molecular graph from SMILES<br>Graph, Morgan FP<br>SMILES, Molecular graphs<br>Graph<br>Molecular graph from SMILES<br>AG-FP(3D structures), SMILES<br>Molecular graph from SMILES<br>Molecular graph from SMILES<br>Molecular graph from SMILES<br>Molecular graph from SMILES|Protein sequences<br>Graphs from AlphaFold<br>Protein sequences, Pconsc4 graphs<br>Protein sequences<br>Protein sequences (2,3,4 grams)<br>Pockets, Protein sequences<br>Protein sequences<br>Protein graphs from distances<br>Protein sequences<br>Protein sequences|N/A<br>N/A<br>yes<br>N/A<br>N/A<br>yes<br>N/A<br>Pharmacophore, SMILES, protein FASTA<br>Contactmaps with Pconsc4 and DiffDock<br>N/A|
|TDGraphDTA<br> KC-DTA<br> GraphCL-DTA<br> AGraphDTA<br> HBDTA<br> LSTM-SAGDTA<br> T-GraphDTA<br> GEFormerDTA<br> GK BertDTA<br> SSR-DTA<br> PocketDTA|Molecular graph from SMILES<br>Molecular graph from SMILES<br>Molecular graph<br>Graph<br>molecular graph from SMILES<br>Molecular graph from SMILES<br>Molecular graph from SMILES<br>ESC from SMILES, graph<br>Molecular structures using SMILES<br>Molecular fingerprints and molecular<br>maps, ECFP<br>Molecular Morgan fingerprint, 2D|Protein sequences<br>2D and 3D Protein sequences<br>Protein sequences<br>Graph, sequences<br>Protein sequences<br>SeqVec model (ELMo)<br>Protein sequences<br>Graph from distance map<br>Amino Acid sequence<br>3D-structural information of proteins<br>Protein sequences with ESM-2, pocket|N/A<br>yes<br>N/A<br>yes<br>N/A<br>N/A<br>N/A<br>N/A<br>SMILES<br>yes<br>yes|
||molecular graphs from SMILES|graphs||
|ViDTA|Molecular graph from SMILES with|Protein sequences|N/A|
||virtual node|||
|DeepTGIN|molecular graph|Protein residue sequences|pocket residue sequences|



**==> picture [361 x 197] intentionally omitted <==**

**Fig. D.7.** Published date of models timeline. 

**==> picture [241 x 135] intentionally omitted <==**

## **References** 

- [1] N. Singh, P. Vayer, S. Tanwar, J.-L. Poyet, K. Tsaioun, B.O. Villoutreix, Drug discovery and development: introduction to the general public and patient groups, Front. Drug Discov. 3 (2023) http://dx.doi.org/10.3389/fddsv.2023. 1201419, URL https://www.frontiersin.org/journals/drug-discovery/articles/ 10.3389/fddsv.2023.1201419. 

- [2] A. Lavecchia, C. Di Giovanni, Virtual screening strategies in drug discovery: a critical review, Curr. Med. Chem. 20 (23) (2013) 2839–2860. 

- [3] L. Yao, J.A. Evans, A. Rzhetsky, Novel opportunities for computational biology and sociology in drug discovery: corrected paper, Trends Biotechnol. 28 (4) (2010) 161–170. 

- [4] A.B. Deore, J.R. Dhumane, R. Wagh, R. Sonawane, The stages of drug discovery and development process, Asian J. Pharm. Res. Dev. 7 (6) (2019) 62–67. 

- [5] S.M. Paul, D.S. Mytelka, C.T. Dunwiddie, C.C. Persinger, B.H. Munos, S.R. Lindborg, A.L. Schacht, How to improve r & d productivity: the pharmaceutical industry’s grand challenge, Nat. Rev. Drug Discov. 9 (3) (2010) 203–214. 

- [6] H. Chen, Z. Zhang, A semi-supervised method for drug-target interaction prediction with consistency in networks, PLoS One 8 (5) (2013) e62975. 

**Fig. D.8.** Importance of Models based on number of citations obtained from google scholar, recent years have stronger weights. Made by https://www.wordclouds.com/. 

- [7] J. Hughes, S. Rees, S. Kalindjian, K. Philpott, Principles of early drug discovery, Br. J. Pharmacol. 162 (6) (2011) 1239–1249, http://dx.doi.org/10.1111/j.14765381.2010.01127.x, arXiv:https://bpspubs.onlinelibrary.wiley.com/doi/pdf/10. 

1111/j.1476-5381.2010.01127.x, URL https://bpspubs.onlinelibrary.wiley.com/ doi/abs/10.1111/j.1476-5381.2010.01127.x. 

- . 

- [8] J.-J. Lu, W. Pan, Y.-J. Hu, Y.-T. Wang, Multi-target drugs: the trend of drug research and development, PLoS One 7 (6) (2012) e40262. 

- [9] J.T. Dudley, T. Deshpande, A.J. Butte, Exploiting drug–disease relationships for computational drug repositioning, Brief. Bioinform. 12 (4) (2011) 303–311. 

- [10] S.J. Swamidass, Mining small-molecule screens to repurpose drugs, Brief. Bioinform. 12 (4) (2011) 327–335. 

- [11] F. Moriaud, S.B. Richard, S.A. Adcock, L. Chanas-Martin, J.-S. Surgand, M. Ben Jelloul, F. Delfaud, Identify drug repurposing candidates by mining the protein data bank, Brief. Bioinform. 12 (4) (2011) 336–340. 

- [12] A.A. Kumar, S. Bhandary, S.G. Hegde, J. Chatterjee, Knowledge graph applications and multi-relation learning for drug repurposing: A scoping review, Comput. Biol. Chem. (2025) 108364. 

- [13] S.M. Strittmatter, Overcoming drug development bottlenecks with repurposing: old drugs learn new tricks, Nature Med. 20 (6) (2014) 590–591. 

- [14] E. Lounkine, M.J. Keiser, S. Whitebread, D. Mikhailov, J. Hamon, J.L. Jenkins, P. Lavan, E. Weber, A.K. Doak, S. Côté, et al., Large-scale prediction and testing of drug activity on side-effect targets, Nature 486 (7403) (2012) 361–367. 

- [15] E. Pauwels, V. Stoven, Y. Yamanishi, Predicting drug side-effect profiles: a chemical fragment-based approach, BMC Bioinformatics 12 (2011) 1–13. 

- [16] K.M. Giacomini, R.M. Krauss, D.M. Roden, M. Eichelbaum, M.R. Hayden, Y. Nakamura, When good drugs go bad, Nature 446 (7139) (2007) 975–977. 

- [17] A.L. Hopkins, Predicting promiscuity, Nature 462 (7270) (2009) 167–168. 

- [18] R.A. Copeland, D.L. Pompliano, T.D. Meek, Drug–target residence time and its implications for lead optimization, Nat. Rev. Drug Discov. 5 (9) (2006) 730–739. 

- [19] Z. Zhang, L. Chen, F. Zhong, D. Wang, J. Jiang, S. Zhang, H. Jiang, M. Zheng, X. Li, Graph neural network approaches for drug-target interactions, Curr. Opin. Struct. Biol. 73 (2022) 102327. 

- [20] Y. Zhang, Y. Hu, N. Han, A. Yang, X. Liu, H. Cai, A survey of drug-target interaction and affinity prediction methods via graph neural networks, Comput. Biol. Med. 163 (2023) 107136. 

- [21] W. Shi, D. Peng, J. Luo, G. Chen, H. Yang, L. Xie, X.-X. Yin, Y. Zhang, A review on predicting drug target interactions based on machine learning, in: International Conference on Health Information Science, Springer, 2023, pp. 283–295. 

- [22] A. Suruliandi, T. Idhaya, S. Raja, Drug target interaction prediction using machine learning techniques–a review, 2024. 

- [23] X. Chen, C.C. Yan, X. Zhang, X. Zhang, F. Dai, J. Yin, Y. Zhang, Drugtarget interaction prediction: databases, web servers and computational models, Briefings Bioinform. 17 (4) (2016) 696–712. 

- [24] X. Zhang, J. Wu, J. Xie, T. Chen, K. Zhou, Benchmark on drug target interaction modeling from a structure perspective, 2024, arXiv preprint arXiv:2407.04055. 

- [25] K. Sachdev, M.K. Gupta, A comprehensive review of feature based methods for drug target interaction prediction, J. Biomed. Inform. 93 (2019) 103159. 

- [26] L.S. Jung, Y.-R. Cho, Survey of network-based approaches of drug-target interaction prediction, in: 2020 IEEE International Conference on Bioinformatics and Biomedicine, BIBM, IEEE, 2020, pp. 1793–1796. 

- pp. 

- [27] S. Lim, Y. Lu, C.Y. Cho, I. Sung, J. Kim, Y. Kim, S. Park, S. Kim, A review on compound-protein interaction prediction methods: data, format, representation and model, Comput. Struct. Biotechnol. J. 19 (2021) 1541–1556. 

- [28] L. Zhao, Y. Zhu, J. Wang, N. Wen, C. Wang, L. Cheng, A brief review of protein–ligand interaction prediction, Comput. Struct. Biotechnol. J. 20 (2022) 2831–2838. 

- [29] G.A. Abdelkader, J.-D. Kim, Advances in protein-ligand binding affinity prediction via deep learning: A comprehensive study of datasets, data preprocessing techniques, and model architectures, Curr. Drug Targets 25 (15) (2024) 1041–1065. 

- [30] J. Michels, R. Bandarupalli, A.A. Akbari, T. Le, H. Xiao, J. Li, E.F. Hom, Natural language processing methods for the study of protein-ligand interactions, 2024, arXiv preprint arXiv:2409.13057. 

- [31] H. Wang, Prediction of protein–ligand binding affinity via deep learning models, Brief. Bioinform. 25 (2) (2024) bbae081. 

- [32] Z. Chen, L. Hu, B.-T. Zhang, A. Lu, Y. Wang, Y. Yu, G. Zhang, Artificial intelligence in aptamer–target binding prediction, Int. J. Mol. Sci. 22 (7) (2021) 3605. 

- [33] A. Fallah, S.A. Havaei, H. Sedighian, R. Kachuei, A.A.I. Fooladi, Prediction of aptamer affinity using an artificial intelligence approach, J. Mater. Chem. B 12 (36) (2024) 8825–8842. 

- [34] X. Zeng, S.-J. Li, S.-Q. Lv, M.-L. Wen, Y. Li, A comprehensive review of the recent advances on predicting drug-target affinity based on deep learning, Front. Pharmacol. 15 (2024) 1375522. 

- [35] K. Abbasi, P. Razzaghi, A. Poso, S. Ghanbari-Ara, A. Masoudi-Nejad, Deep learning in drug target interaction prediction: current and future perspectives, Curr. Med. Chem. 28 (11) (2021) 2100–2113. 

- [36] H. Zhang, X. Liu, W. Cheng, T. Wang, Y. Chen, Prediction of drug-target binding affinity based on deep learning models, Comput. Biol. Med. (2024) 108435. 

- [37] W.L. DeLano, et al., Pymol: An open-source molecular graphics tool, CCP4 Newsl. Protein Crystallogr. 40 (1) (2002) 82–92. 

- [38] D. Weininger, Smiles, a chemical language and information system. 1. introduction to methodology and encoding rules, J. Chem. Inf. Comput. Sci. 28 (1) (1988) 31–36. 

- [39] G. Landrum, Rdkit: Open-source cheminformatics, 2006, Google Scholar (2006). 

- [40] E.E. Bolton, Y. Wang, P.A. Thiessen, S.H. Bryant, Pubchem: integrated platform of small molecules and biological activities, in: Annual Reports in Computational Chemistry, Vol. 4, Elsevier, 2008, pp. 217–241. 

- pp. 

- [41] M. Krenn, F. Häse, A. Nigam, P. Friederich, A. Aspuru-Guzik, Self-referencing embedded strings (selfies): A 100% robust molecular string representation, Mach. Learn.: Sci. Technol. 1 (4) (2020) 045024. 

- [42] R. Schmidt, E.S. Ehmki, F. Ohm, H.-C. Ehrlich, A. Mashychev, M. Rarey, Comparing molecular patterns using the example of smarts: theory and algorithms, J. Chem. Inf. Model. 59 (6) (2019) 2560–2571. 

- [43] T. Mikolov, I. Sutskever, K. Chen, G.S. Corrado, J. Dean, Distributed representations of words and phrases and their compositionality, Adv. Neural Inf. Process. Syst. 26 (2013). 

- [44] S. Jaeger, S. Fulle, S. Turk, Mol2vec: unsupervised machine learning approach with chemical intuition, J. Chem. Inf. Model. 58 (1) (2018) 27–35. 

- [45] D. Rogers, M. Hahn, Extended-connectivity fingerprints, J. Chem. Inf. Model. 50 (5) (2010) 742–754. 

- [46] N. Stiefl, I.A. Watson, K. Baumann, A. Zaliani, Erg: 2d pharmacophore descriptions for scaffold hopping, J. Chem. Inf. Model. 46 (1) (2006) 208–220. 

- [47] D. Toolkit, Daylight chemical information systems, Inc.: Aliso Viejo, CA, 2007. [48] J.L. Durant, B.A. Leland, D.R. Henry, J.G. Nourse, Reoptimization of mdl keys for use in drug discovery, J. Chem. Inf. Comput. Sci. 42 (6) (2002) 1273–1280. 

- use 

- [49] N. I. of Health (NIH), Pubchem database, 2019, URL https://pubchem.ncbi.nlm. nih.gov/. 

- . 

- [50] D. Chen, K. Gao, D.D. Nguyen, X. Chen, Y. Jiang, G.-W. Wei, F. Pan, Algebraic graph-assisted bidirectional transformers for molecular property prediction, Nat. Commun. 12 (1) (2021) 3521. 

- [51] C.W. Yap, Padel-descriptor: An open source software to calculate molecular descriptors and fingerprints, J. Comput. Chem. 32 (7) (2011) 1466–1474. 

- [52] F. Costa, K.D. Grave, Fast neighborhood subgraph pairwise distance kernel, in: Proceedings of the 27th International Conference on International Conference on Machine Learning, 2010, pp. 255–262. 

- on pp. 

- [53] M. Li, J. Zhou, J. Hu, W. Fan, Y. Zhang, Y. Gu, G. Karypis, Dgl-lifesci: An open-source toolkit for deep learning on graphs in life science, ACS Omega 6 (41) (2021) 27233–27238. 

- [54] M. Wang, D. Zheng, Z. Ye, Q. Gan, M. Li, X. Song, J. Zhou, C. Ma, L. Yu, Y. Gai, et al., Deep graph library: A graph-centric, highly-performant package for graph neural networks, 2019, arXiv preprint arXiv:1909.01315. 

- [55] N.M. O’Boyle, M. Banck, C.A. James, C. Morley, T. Vandermeersch, G.R. Hutchison, Open babel: An open chemical toolbox, J. Cheminformatics 3 (2011) 1–14. 

- [56] H.E. Helson, Structure diagram generation, Rev. Comput. Chem. 13 (1999) 313–398. 

- [57] T.I. Milon, Y. Wang, R.L. Fontenot, P. Khajouie, F. Villinger, V. Raghavan, W. Xu, Development of a novel representation of drug 3d structures and enhancement of the tsr-based method for probing drug and target interactions, Comput. Biol. Chem. 112 (2024) 108117, http://dx.doi.org/10.1016/ j.compbiolchem.2024.108117, https://www.sciencedirect.com/science/article/ pii/S1476927124001051. 

- . 

- [58] J. Jumper, R. Evans, A. Pritzel, T. Green, M. Figurnov, O. Ronneberger, K. Tunyasuvunakool, R. Bates, A. Žídek, A. Potapenko, et al., Highly accurate protein structure prediction with alphafold, Nature 596 (7873) (2021) 583–589. 

- [59] V. Le Guilloux, P. Schmidtke, P. Tuffery, Fpocket: an open source platform for ligand pocket detection, BMC Bioinformatics 10 (2009) 1–11. 

- [60] A. Volkamer, A. Griewel, T. Grombacher, M. Rarey, Analyzing the topology of active sites: on the prediction of pockets and subpockets, J. Chem. Inf. Model. 50 (11) (2010) 2041–2052. 

- [61] H. Zhu, M.T. Pisabarro, Mspocket: an orientation-independent algorithm for the detection of ligand binding pockets, Bioinformatics 27 (3) (2011) 351–358. 

- [62] A. Abibi, A.D. Ferguson, P.R. Fleming, N. Gao, L.I. Hajec, J. Hu, V.A. Laganas, D.C. McKinney, S.M. McLeod, D.B. Prince, et al., The role of a novel auxiliary pocket in bacterial phenylalanyl-trna synthetase druggability, J. Biol. Chem. 289 (31) (2014) 21651–21662. 

- [63] D. Rooklin, C. Wang, J. Katigbak, P.S. Arora, Y. Zhang, Alphaspace: Fragmentcentric topographical mapping to target protein–protein interaction interfaces, J. Chem. Inf. Model. 55 (8) (2015) 1585–1599. 

- [64] S.M. Saberi Fathi, J.A. Tuszynski, A simple method for finding a protein’s ligand-binding pockets, BMC Struct. Biol. 14 (2014) 1–9. 

- [65] J. Katigbak, H. Li, D. Rooklin, Y. Zhang, Alphaspace 2.0: representing concave biomolecular surfaces using _𝛽_ -clusters, J. Chem. Inf. Model. 60 (3) (2020) 1494–1508. 

- [66] I. Yasuda, K. Endo, E. Yamamoto, Y. Hirano, K. Yasuoka, Differences in ligand-induced protein dynamics extracted from an unsupervised deep learning approach correlate with protein–ligand binding affinities, Commun. Biology 5 (1) (2022) 481. 

- [67] S. Li, T. Tian, Z. Zhang, Z. Zou, D. Zhao, J. Zeng, Pocketanchor: Learning structure-based pocket representations for protein-ligand interaction prediction, Cell Syst. 14 (8) (2023) 692–705. 

## _A. Vefghi et al._ 

- [68] J. Zhang, B. Liu, A review on the recent developments of sequence-based protein feature extraction methods, Curr. Bioinform. 14 (3) (2019) 190–199. 

- [69] S. Pan, L. Xia, L. Xu, Z. Li, Submdta: drug target affinity prediction based on substructure extraction and multi-scale features, BMC Bioinformatics 24 (1) (2023) 334. 

- [70] Q.-W. Dong, X.-l. Wang, L. Lin, Application of latent semantic analysis to protein remote homology detection, Bioinformatics 22 (3) (2006) 285–290. 

- [71] T. Nguyen, H. Le, T.P. Quinn, T. Nguyen, T.D. Le, S. Venkatesh, Graphdta: predicting drug–target binding affinity with graph neural networks, Bioinformatics 37 (8) (2021) 1140–1147. 

- [72] X. Wang, Y. Liu, F. Lu, H. Li, P. Gao, D. Wei, Dipeptide frequency of word frequency and graph convolutional networks for dta prediction, Front. Bioeng. Biotechnol. 8 (2020) 267. 

- [73] S.R. Eddy, Where did the blosum62 alignment score matrix come from? Nature Biotechnol. 22 (8) (2004) 1035–1036. 

- [74] D.J. Lipman, W.R. Pearson, Rapid and sensitive protein similarity searches, Science 227 (4693) (1985) 1435–1441. 

- [75] S.F. Altschul, T.L. Madden, A.A. Schäffer, J. Zhang, Z. Zhang, W. Miller, D.J. Lipman, Gapped blast and psi-blast: a new generation of protein database search programs, Nucleic Acids Res. 25 (17) (1997) 3389–3402. 

- programs, 

- [76] M. Remmert, A. Biegert, A. Hauser, J. Söding, Hhblits: lightning-fast iterative protein sequence searching by hmm-hmm alignment, Nature Methods 9 (2) (2012) 173–175. 

- [77] Z. Mousavian, S. Khakabimamaghani, K. Kavousi, A. Masoudi-Nejad, Drug– target interaction prediction from pssm based evolutionary information, J. Pharmacol. Toxicol. Methods 78 (2016) 42–51. 

- [78] D.-S. Cao, Q.-S. Xu, Y.-Z. Liang, Propy: a tool to generate various modes of chou’s pseaac, Bioinformatics 29 (7) (2013) 960–962. 

- pseaac, 

- [79] Z. Quan, Y. Guo, X. Lin, Z.-J. Wang, X. Zeng, Graphcpi: Graph neural representation learning for compound-protein interaction, in: 2019 IEEE International Conference on Bioinformatics and Biomedicine, BIBM, IEEE, 2019, pp. 717–722. 

- [80] L. Wang, Y. Zhou, Q. Chen, Ammvf-dti: A novel model predicting drug–target interactions based on attention mechanism and multi-view fusion, Int. J. Mol. Sci. 24 (18) (2023) 14142. 

- [81] M. Li, Z. Lu, Y. Wu, Y. Li, Bacpi: a bi-directional attention neural network for compound–protein interaction and binding affinity prediction, Bioinformatics 38 (7) (2022) 1995–2002. 

- [82] M. Tsubaki, K. Tomii, J. Sese, Compound–protein interaction prediction with end-to-end learning of neural networks for graphs and sequences, Bioinformatics 35 (2) (2019) 309–318. 

- [83] X. Lin, K. Zhao, T. Xiao, Z. Quan, Z.-J. Wang, P.S. Yu, Deepgs: Deep representation learning of graphs and sequences for drug-target binding affinity prediction, in: ECAI 2020, IOS Press, 2020, pp. 1301–1308. 

- pp. 

- [84] Z. Cheng, Q. Zhao, Y. Li, J. Wang, Iifdti: predicting drug–target interactions through interactive and independent features based on attention mechanism, Bioinformatics 38 (17) (2022) 4153–4161. 

- [85] M. Xia, J. Hu, X. Zhang, X. Lin, Drug-target binding affinity prediction based on graph neural networks and word2vec, in: International Conference on Intelligent Computing, Springer, 2022, pp. 496–506. 

- pp. 

- [86] Q. Kim, J.-H. Ko, S. Kim, N. Park, W. Jhe, Bayesian neural network with pretrained protein embedding enhances prediction accuracy of drug-protein interaction, Bioinformatics 37 (20) (2021) 3428–3435. 

- [87] R. Bal, Y. Xiao, W. Wang, Pgraphdta: Improving drug target interaction prediction using protein language models and contact maps, 2023, arXiv preprint arXiv:2310.04017. 

- . 

- [88] A. Elnaggar, M. Heinzinger, C. Dallago, G. Rehawi, Y. Wang, L. Jones, T. Gibbs, T. Feher, C. Angerer, M. Steinegger, et al., Prottrans: Toward understanding the language of life through self-supervised learning, IEEE Trans. Pattern Anal. Mach. Intell. 44 (10) (2021) 7112–7127. 

- [89] Z. Lin, H. Akin, R. Rao, B. Hie, Z. Zhu, W. Lu, A. dos Santos Costa, M. FazelZarandi, T. Sercu, S. Candido, et al., Language models of protein sequences at the scale of evolution enable accurate structure prediction, 2022, BioRxiv 2022, 500902. 

- [90] N. Brandes, D. Ofer, Y. Peleg, N. Rappoport, M. Linial, Proteinbert: a universal deep-learning model of protein sequence and function, Bioinformatics 38 (8) (2022) 2102–2110. 

- [91] E. Asgari, M.R. Mofrad, Continuous distributed representation of biological sequences for deep proteomics and genomics, PLoS One 10 (11) (2015) e0141287. 

- [92] R. Rao, N. Bhattacharya, N. Thomas, Y. Duan, P. Chen, J. Canny, P. Abbeel, Y. Song, Evaluating protein transfer learning with tape, Adv. Neural Inf. Process. Syst. 32 (2019). 

- [93] E.C. Alley, G. Khimulya, S. Biswas, M. AlQuraishi, G.M. Church, Unified rational protein engineering with sequence-based deep representation learning, Nature Methods 16 (12) (2019) 1315–1322. 

- [94] T UniProt Consortium, Uniprot: the universal protein knowledgebase, Nucleic Acids Res. 46 (5) (2018) 2699–2699. 

- [95] N. Hulo, C.J. Sigrist, V. Le Saux, P.S. Langendijk-Genevaux, L. Bordoli, A. Gattiker, E. De Castro, P. Bucher, A. Bairoch, Recent improvements to the prosite database, Nucleic Acids Res. 32 (suppl_1) (2004) D134–D137. 

- [96] A. Bateman, L. Coin, R. Durbin, R.D. Finn, V. Hollich, S. Griffiths-Jones, A. Khanna, M. Marshall, S. Moxon, E.L. Sonnhammer, et al., The pfam protein families database, Nucleic Acids Res. 32 (suppl_1) (2004) D138–D141. 

- [97] C.N. Magnan, P. Baldi, Sspro/accpro 5: almost perfect prediction of protein secondary structure and relative solvent accessibility using profiles, machine learning and structural similarity, Bioinformatics 30 (18) (2014) 2592–2597. 

- [98] M. Jiang, Z. Li, S. Zhang, S. Wang, X. Wang, Q. Yuan, Z. Wei, Drug–target affinity prediction using graph neural network and contact maps, RSC Adv. 10 (35) (2020) 20701–20712. 

- [99] P. Wang, S. Zheng, Y. Jiang, C. Li, J. Liu, C. Wen, A. Patronov, D. Qian, H. Chen, Y. Yang, Structure-aware multimodal deep learning for drug–protein interaction prediction, J. Chem. Inf. Model. 62 (5) (2022) 1308–1317. 

- [100] M. Michel, D. Menéndez Hurtado, A. Elofsson, Pconsc4: fast, accurate and hassle-free contact predictions, Bioinformatics 35 (15) (2019) 2677–2679. 

- [101] R. Rao, J. Meier, T. Sercu, S. Ovchinnikov, A. Rives, Transformer protein language models are unsupervised structure learners, 2020, Biorxiv 2020–12. 

- [102] L. Maveyraud, L. Mourey, Protein x-ray crystallography and drug discovery, Molecules 25 (5) (2020) 1030. 

- [103] R. Kaptein, R. Boelens, R. Scheek, W. Van Gunsteren, Protein structures from nmr, Biochemistry 27 (15) (1988) 5389–5395. 

- nmr, 

- [104] J. Esquivel-Rodríguez, D. Kihara, Computational methods for constructing protein structure models from 3d electron microscopy maps, J. Struct. Biol. 184 (1) (2013) 93–102. 

- [105] A. Ezzat, M. Wu, X.-L. Li, C.-K. Kwoh, Computational prediction of drug– target interactions using chemogenomic approaches: an empirical survey, Brief. Bioinform. 20 (4) (2019) 1337–1357. 

- [106] Z. He, J. Zhang, X.-H. Shi, L.-L. Hu, X. Kong, Y.-D. Cai, K.-C. Chou, Predicting drug-target interaction networks based on functional groups and biological features, PLoS One 5 (3) (2010) e9603. 

- [107] G. Fu, Y. Ding, A. Seal, B. Chen, Y. Sun, E. Bolton, Predicting drug target interactions using meta-path-based semantic network analysis, BMC Bioinformatics 17 (2016) 1–10. 

- [108] K. Huang, T. Fu, L.M. Glass, M. Zitnik, C. Xiao, J. Sun, Deeppurpose: a deep learning library for drug–target interaction prediction, Bioinformatics 36 (22–23) (2020) 5545–5547. 

- [109] Q. Yuan, J. Gao, D. Wu, S. Zhang, H. Mamitsuka, S. Zhu, Druge-rank: improving drug–target interaction prediction of new candidate drugs or targets by ensemble learning to rank, Bioinformatics 32 (12) (2016) i18–i27. 

- [110] I. Lee, H. Nam, Identification of drug-target interaction by a random walk with restart method on an interactome network, BMC Bioinformatics 19 (2018) 9–18. 

- on an 

- [111] K. Bleakley, Y. Yamanishi, Supervised prediction of drug–target interactions using bipartite local models, Bioinformatics 25 (18) (2009) 2397–2403. 

- [112] J.-Y. Shi, J.-X. Li, H.-M. Lu, Y. Zhang, Predicting drug-target interactions between new drugs and new targets via pairwise k-nearest neighbor and automatic similarity selection, in: Intelligence Science and Big Data Engineering. Big Data and Machine Learning Techniques: 5th International Conference, IScIDE 2015, Suzhou, China, June 14–16, 2015, Revised Selected Papers, Part II 5, Springer, 2015, pp. 477–486. 

- pp. 

- [113] T. Pahikkala, A. Airola, S. Pietilä, S. Shakyawar, A. Szwajda, J. Tang, T. Aittokallio, Toward more realistic drug–target interaction predictions, Brief. Bioinform. 16 (2) (2015) 325–337. 

- [114] H. Lim, P. Gray, L. Xie, A. Poleksic, Improved genome-scale multi-target virtual screening via a novel collaborative filtering approach to cold-start problem, Sci. Rep. 6 (1) (2016) 38860. 

- [115] A.C. Nascimento, R.B. Prudêncio, I.G. Costa, A multiple kernel learning algorithm for drug-target interaction prediction, BMC Bioinformatics 17 (2016) 1–16. 

- [116] J.-P. Mei, C.-K. Kwoh, P. Yang, X.-L. Li, J. Zheng, Drug–target interaction prediction by learning from local information and neighbors, Bioinformatics 29 (2) (2013) 238–245. 

- [117] J.-L. Faulon, M. Misra, S. Martin, K. Sale, R. Sapra, Genome scale enzyme–metabolite and drug–target interaction predictions using the signature molecular descriptor, Bioinformatics 24 (2) (2008) 225–233. 

- [118] M.-y. Wang, P. Li, P.-l. Qiao, The virtual screening of the drug protein with a few crystal structures based on the adaboost-svm, Comput. Math. Methods Med. 2016 (1) (2016) 4809831. 

- [119] Y. Wang, J. Zeng, Predicting drug-target interactions using restricted boltzmann machines, Bioinformatics 29 (13) (2013) i126–i134. 

- [120] T. Van Laarhoven, S.B. Nabuurs, E. Marchiori, Gaussian interaction profile kernels for predicting drug–target interaction, Bioinformatics 27 (21) (2011) 3036–3043. 

- [121] Z. Xia, L.-Y. Wu, X. Zhou, S.T. Wong, Semi-supervised drug-protein interaction prediction from heterogeneous biological spaces, in: BMC Systems Biology, Vol. 4, Springer, 2010, pp. 1–16. 

- [122] L. Peng, B. Liao, W. Zhu, Z. Li, K. Li, Predicting drug–target interactions with multi-information fusion, IEEE J. Biomed. Heal. Inform. 21 (2) (2015) 561–572. 

- [123] H.T. Rube, C. Rastogi, S. Feng, J.F. Kribelbauer, A. Li, B. Becerra, L.A. Melo, B.V. Do, X. Li, H.H. Adam, et al., Prediction of protein–ligand binding affinity from sequencing data with interpretable machine learning, Nature Biotechnol. 40 (10) (2022) 1520–1527. 

- [124] T. He, M. Heidemeyer, F. Ban, A. Cherkasov, M. Ester, Simboost: a read-across approach for predicting drug–target binding affinities using gradient boosting machines, J. Cheminformatics 9 (2017) 1–14. 

- [125] D.D. Nguyen, G.-W. Wei, Agl-score: algebraic graph learning score for protein– ligand binding scoring, ranking, docking, and screening, J. Chem. Inf. Model. 59 (7) (2019) 3291–3304. 

- [126] R. Wang, L. Lai, S. Wang, Further development and validation of empirical scoring functions for structure-based binding affinity prediction, J. Comput. Aided Mol. Des. 16 (2002) 11–26. 

- [127] M.A. Khamis, W. Gomaa, Comparative assessment of machine-learning scoring functions on pdbbind 2013, Eng. Appl. Artif. Intell. 45 (2015) 136–151. 

- [128] O. Korb, T. Stutzle, T.E. Exner, Empirical scoring functions for advanced protein- ligand docking with plants, J. Chem. Inf. Model. 49 (1) (2009) 84–96. 

- [129] T. Gaillard, Evaluation of autodock and autodock vina on the casf-2013 benchmark, J. Chem. Inf. Model. 58 (8) (2018) 1697–1706. 

- [130] M.M. Stepniewska-Dziubinska, P. Zielenkiewicz, P. Siedlecki, Development and evaluation of a deep learning model for protein–ligand binding affinity prediction, Bioinformatics 34 (21) (2018) 3666–3674. 

- [131] D.T. Moustakas, P.T. Lang, S. Pegg, E. Pettersen, I.D. Kuntz, N. Brooijmans, R.C. Rizzo, Development and validation of a modular, extensible docking program: Dock 5, J. Comput. Aided Mol. Des. 20 (2006) 601–619. 

- [132] D.M. Lorber, B.K. Shoichet, Hierarchical docking of databases of multiple ligand conformations, Curr. Top. Med. Chem. 5 (8) (2005) 739–749. 

- [133] G.M. Morris, R. Huey, W. Lindstrom, M.F. Sanner, R.K. Belew, D.S. Goodsell, A.J. Olson, Autodock4 and autodocktools4: Automated docking with selective receptor flexibility, J. Comput. Chem. 30 (16) (2009) 2785–2791. 

- [134] O. Trott, A.J. Olson, Autodock vina: improving the speed and accuracy of docking with a new scoring function, efficient optimization, and multithreading, J. Comput. Chem. 31 (2) (2010) 455–461. 

- [135] R.A. Friesner, J.L. Banks, R.B. Murphy, T.A. Halgren, J.J. Klicic, D.T. Mainz, M.P. Repasky, E.H. Knoll, M. Shelley, J.K. Perry, et al., Glide: a new approach for rapid, accurate docking and scoring. 1. method and assessment of docking accuracy, J. Med. Chem. 47 (7) (2004) 1739–1749. 

- accuracy, 

- [136] G. Jones, P. Willett, R.C. Glen, A.R. Leach, R. Taylor, Development and validation of a genetic algorithm for flexible docking, J. Mol. Biol. 267 (3) (1997) 727–748. 

- [137] M. Rarey, B. Kramer, T. Lengauer, G. Klebe, A fast flexible docking method using an incremental construction algorithm, J. Mol. Biol. 261 (3) (1996) 470–489. 

- [138] A.N. Jain, Surflex-dock 2.1: robust performance from ligand energetic modeling, ring flexibility, and knowledge-based search, J. Comput. Aided Mol. Des. 21 (2007) 281–306. 

- [139] H.F. Velec, H. Gohlke, G. Klebe, Drugscorecsd knowledge-based scoring function derived from small molecule crystal data with superior recognition rate of nearnative ligand poses and better affinity prediction, J. Med. Chem. 48 (20) (2005) 6296–6303. 

- [140] S.-Y. Huang, X. Zou, Inclusion of solvation and entropy in the knowledge-based scoring function for protein- ligand interactions, J. Chem. Inf. Model. 50 (2) (2010) 262–273. 

- [141] A.V. Ishchenko, E.I. Shakhnovich, Small molecule growth 2001 (smog2001): An improved knowledge-based scoring function for protein- ligand interactions, J. Med. Chem. 45 (13) (2002) 2770–2780. 

- [142] C. Zhang, S. Liu, Q. Zhu, Y. Zhou, A knowledge-based energy function for protein–ligand, protein–protein, and protein–dna complexes, J. Med. Chem. 48 (7) (2005) 2325–2335. 

- [143] I. Muegge, Pmf scoring revisited, J. Med. Chem. 49 (20) (2006) 5895–5902. [144] M.A. Johnson, G.M. Maggiora, et al., Concepts and applications of molecular similarity, 1990. 

- [145] L. Perlman, A. Gottlieb, N. Atias, E. Ruppin, R. Sharan, Combining drug and gene similarity measures for drug-target elucidation, J. Comput. Biol. 18 (2) (2011) 133–145. 

- [146] D. Butina, M.D. Segall, K. Frankcombe, Predicting adme properties in silico: methods and models, Drug Discov. Today 7 (11) (2002) S83–S88. 

- [147] K. Roy, S. Kar, R.N. Das, Understanding the Basics of QSAR for Applications in Pharmaceutical Sciences and Risk Assessment, Academic Press, 2015. 

- [148] D.R. Koes, M.P. Baumgartner, C.J. Camacho, Lessons learned in empirical scoring with smina from the csar 2011 benchmarking exercise, J. Chem. Inf. Model. 53 (8) (2013) 1893–1904. 

- [149] M.J. Howard, Protein nmr spectroscopy, Curr. Biol. 8 (10) (1998) R331–R333. 

- [150] L. Wang, Z.-H. You, X. Chen, S.-X. Xia, F. Liu, X. Yan, Y. Zhou, K.-J. Song, A computational-based method for predicting drug–target interactions by using stacked autoencoder deep neural network, J. Comput. Biol. 25 (3) (2018) 361–373. 

- [151] L. Xie, S. He, X. Song, X. Bo, Z. Zhang, Deep learning-based transcriptome data classification for drug-target interaction prediction, BMC Genomics 19 (2018) 93–102. 

- [152] M. Wójcikowski, P. Siedlecki, P.J. Ballester, Building machine-learning scoring functions for structure-based prediction of intermolecular binding affinity, in: Docking Screens for Drug Discovery, 2019, pp. 1–12. 

- [153] I. Lee, J. Keum, H. Nam, Deepconv-dti: Prediction of drug-target interactions via deep learning with convolution on protein sequences, PLoS Comput. Biol. 15 (6) (2019) e1007129. 

- [154] M.A. Yildirim, K.-I. Goh, M.E. Cusick, A.-L. Barabasi, M. Vidal, Drug-target network., Nature Biotechnol. 25 (10) (2007) 1119–1126. 

- [155] S.J. Opella, Structure determination of membrane proteins by nuclear magnetic resonance spectroscopy, Annu. Rev. Anal. Chem. 6 (1) (2013) 305–328. 

- [156] W.L. Jorgensen, L.L. Thomas, Perspective on free-energy perturbation calculations for chemical equilibria, J. Chem. Theory Comput. 4 (6) (2008) 869–876. 

- [157] S.S. Çınaroğlu, E. Timuçin, Comprehensive evaluation of the mm-gbsa method on bromodomain-inhibitor sets, Brief. Bioinform. 21 (6) (2020) 2112–2125. 

- [158] A.R. Yadav, S.K. Mohite, Homology modeling and generation of 3d-structure of protein, Res. J. Pharm. Dos. Forms Technol. 12 (4) (2020) 313–320. 

- [159] Y. Yamanishi, M. Araki, A. Gutteridge, W. Honda, M. Kanehisa, Prediction of drug–target interaction networks from the integration of chemical and genomic spaces, Bioinformatics 24 (13) (2008) i232–i240. 

- spaces, 

- [160] Z. Mousavian, A. Masoudi-Nejad, Drug–target interaction prediction via chemogenomic space: learning-based methods, Expert. Opin. Drug Metab. Toxicol. 10 (9) (2014) 1273–1287. 

- [161] Y. Liu, M. Wu, C. Miao, P. Zhao, X.-L. Li, Neighborhood regularized logistic matrix factorization for drug-target interaction prediction, PLoS Comput. Biol. 12 (2) (2016) e1004760. 

- [162] T. Ban, M. Ohue, Y. Akiyama, Nrlmf _𝛽_ : Beta-distribution-rescored neighborhood regularized logistic matrix factorization for improving the performance of drug–target interaction prediction, Biochem. Biophys. Rep. 18 (2019) 100615. 

- [163] M. Gönen, Predicting drug–target interactions from chemical and genomic kernels using bayesian matrix factorization, Bioinformatics 28 (18) (2012) 2304–2310. 

- [164] L.-Y. Xia, Z.-Y. Yang, H. Zhang, Y. Liang, Improved prediction of drug–target interactions using self-paced learning with collaborative matrix factorization, J. Chem. Inf. Model. 59 (7) (2019) 3340–3351. 

- [165] Y. Lu, J. Liu, T. Jiang, Z. Cui, H. Wu, Drug-target binding affinity prediction based on three-branched multiscale convolutional neural networks, Curr. Bioinform. 18 (10) (2023) 853–862. 

- [166] S. Wang, Z. Du, M. Ding, R. Zhao, A. Rodriguez-Paton, T. Song, Ldcnn-dti: a novel light deep convolutional neural network for drug-target interaction predictions, in: 2020 IEEE International Conference on Bioinformatics and Biomedicine, BIBM, IEEE, 2020, pp. 1132–1136. 

- pp. 

- [167] J. Son, D. Kim, Development of a graph convolutional neural network model for efficient prediction of protein-ligand binding affinities, PLoS One 16 (4) (2021) e0249404. 

- [168] D. Wang, X. Chen, X. Bao, K. Zhou, Agraphdta: An efficient model for drugtarget affinity prediction with feature fusion, in: 2023 International Conference on New Trends in Computational Intelligence, NTCI, vol. 1, IEEE, 2023, pp. 360–364. 

- [169] T. Szocinski, D.D. Nguyen, G.-W. Wei, Awegnn: Auto-parametrized weighted element-specific graph neural networks for molecules, Comput. Biol. Med. 134 (2021) 104460. 

- [170] H. Qi, T. Yu, W. Yu, C. Liu, Drug–target affinity prediction with extended graph learning-convolutional networks, BMC Bioinformatics 25 (1) (2024) 75. 

- [171] H. Wang, G. Zhou, S. Liu, J.-Y. Jiang, W. Wang, Drug-target interaction prediction with graph attention networks, 2021, arXiv preprint arXiv:2107. 06099. 

- . 

- [172] Y. Sun, Y.Y. Li, C.K. Leung, P. Hu, Ingnn-dti: prediction of drug–target interaction with interpretable nested graph neural network and pretrained molecule models, Bioinformatics 40 (3) (2024) btae135. 

- [173] M. Sun, S. Zhao, C. Gilvary, O. Elemento, J. Zhou, F. Wang, Graph convolutional networks for computational drug development and discovery, Brief. Bioinform. 21 (3) (2020) 919–935. 

- [174] Z. Wu, S. Pan, F. Chen, G. Long, C. Zhang, S.Y. Philip, A comprehensive survey on graph neural networks, IEEE Trans. Neural Netw. Learn. Syst. 32 (1) (2020) 4–24. 

- [175] X. Yue, Z. Wang, J. Huang, S. Parthasarathy, S. Moosavinasab, Y. Huang, S.M. Lin, W. Zhang, P. Zhang, H. Sun, Graph embedding on biomedical networks: methods, applications and evaluations, Bioinformatics 36 (4) (2020) 1241–1251. 

- [176] X. Tu, Z. Li, W. Lin, Se-dta: a spatial equivariant network for drug-target binding affinity prediction, in: 2024 9th International Conference on Intelligent Computing and Signal Processing, ICSP, IEEE, 2024, pp. 993–998. 

- [177] R. Kumar, J.D. Romano, M.D. Ritchie, Caster-dta: Equivariant graph neural networks for predicting drug-target affinity, 2024, bioRxiv 2024–11. 

- [178] A.S. Rifaioglu, R. Cetin Atalay, D. Cansen Kahraman, T. Doğan, M. Martin, V. Atalay, Mdeepred: novel multi-channel protein featurization for deep learningbased binding affinity prediction in drug discovery, Bioinformatics 37 (5) (2021) 693–704. 

- [179] M. Karimi, D. Wu, Z. Wang, Y. Shen, Deepaffinity: interpretable deep learning of compound–protein affinity through unified recurrent and convolutional neural networks, Bioinformatics 35 (18) (2019) 3329–3338. 

- [180] Z. Huang, Q. Xiao, T. Xiong, W. Shi, Y. Yang, G. Li, Predicting drug–protein interactions through branch-chain mining and multi-dimensional attention network, Comput. Biol. Med. 171 (2024) 108127. 

- [181] J. Deng, Y. Zhang, Y. Pan, X. Li, M. Lu, Multidta: drug-target binding affinity prediction via representation learning and graph convolutional neural networks, Int. J. Mach. Learn. Cybern. (2024) 1–10. 

- [182] K. Koyama, K. Kamiya, K. Shimada, Cross a ention dti: Drug-target interaction prediction with cross a ention module in the blind evaluation setup, 2020, BIOKDD2020. 

- [183] X. Li, Q. Yang, G. Luo, L. Xu, W. Dong, W. Wang, S. Dong, K. Wang, P. Xuan, X. Gao, Sagdti: self-attention and graph neural network with multiple information representations for the prediction of drug–target interactions, Bioinform. Adv. 3 (1) (2023) vbad116. 

- [184] X. Cheng, X. Yang, Y. Guan, Y. Feng, Ert-gfan: A multimodal drug–target interaction prediction model based on molecular biology and knowledge-enhanced attention mechanism, Comput. Biol. Med. 180 (2024) 109012. 

- [185] H. Wang, J. Wang, C. Dong, Y. Lian, D. Liu, Z. Yan, A novel approach for drugtarget interactions prediction based on multimodal deep autoencoder, Front. Pharmacol. 10 (2020) 1592. 

- [186] Z. Liu, Q. Chen, W. Lan, H. Pan, X. Hao, S. Pan, Gadti: graph autoencoder approach for dti prediction from heterogeneous network, Front. Genet. 12 (2021) 650821. 

- [187] L. Zhao, Y. Zhu, N. Wen, C. Wang, J. Wang, Y. Yuan, Drug-target binding affinity prediction in a continuous latent space using variational autoencoders, IEEE/ACM Trans. Comput. Biol. Bioinform. (2024). 

- [188] W. Wang, H. Liang, S. Liang, D. Liu, H. Zhang, J. Shang, Y. Zhou, X. Wang, Mdgae-dti: Drug-target interactions prediction based on multi-information integration and graph auto-encoder, in: International Conference on Intelligent Computing, Springer, 2024, pp. 232–242. 

- pp. 

- [189] Y. Wu, Y. Lin, Y. Peng, R. Zhang, L. Cai, T-graphdta: A drug-target binding affinity prediction framework based on protein pre-training model and hybrid graph neural network, in: International Conference on Applied Intelligence, Springer, 2023, pp. 113–123. 

- pp. 

- [190] J. Wang, X. Li, H. Zhang, Gnn-pt: enhanced prediction of compound-protein interactions by integrating protein transformer, 2020, arXiv preprint arXiv: 2009.00805. 

- . 

- [191] J. Hu, W. Yu, C. Pang, J. Jin, N.T. Pham, B. Manavalan, L. Wei, Drugormerdti: Drug graphormer for drug–target interaction prediction, Comput. Biol. Med. 161 (2023) 106946. 

- [192] N.R. Monteiro, J.L. Oliveira, J.P. Arrais, Tag-dta: Binding-region-guided strategy to predict drug-target affinity using transformers, Expert Syst. Appl. 238 (2024) 122334. 

- [193] M. Gao, D. Zhang, Y. Chen, Y. Zhang, Z. Wang, X. Wang, S. Li, Y. Guo, G.I. Webb, A.T. Nguyen, et al., Graphormerdti: a graph transformer-based approach for drug-target interaction prediction, Comput. Biol. Med. 173 (2024) 108339. 

- [194] W. Chen, G. Chen, L. Zhao, C.Y.-C. Chen, Predicting drug–target interactions with deep-embedding learning of graphs and sequences, J. Phys. Chem. A 125 (25) (2021) 5633–5642. 

- [195] L. Wei, W. Long, L. Wei, Mdl-cpi: Multi-view deep learning model for compound-protein interaction prediction, Methods 204 (2022) 418–427. 

- [196] R. Sharma Meda, A. Barati Farimani, Bapulm: Binding affinity prediction using language models, 2024, arXiv e-prints arXiv–2411. 

- [197] Y. Hua, Z. Feng, X. Song, X.-J. Wu, J. Kittler, Mmdg-dti: Drug–target interaction prediction via multimodal feature fusion and domain generalization, Pattern Recognit. 157 (2025) 110887. 

- [198] Y. Qian, X. Li, J. Wu, A. Zhou, Z. Xu, Q. Zhang, Picture-word order compound protein interaction: Predicting compound-protein interaction using structural images of compounds, J. Comput. Chem. 43 (4) (2022) 255–264. 

- [199] Y. Qian, J. Wu, Q. Zhang, Cat-cpi: Combining cnn and transformer to learn compound image features for predicting compound-protein interactions, Front. Mol. Biosci. 9 (2022) 963912. 

- [200] Y. Zhang, Z. Wei, W. Huang, C. Li, Hieraffinity: Predicting protein-ligand binding affinity with hierarchical modeling, in: International Conference on Database Systems for Advanced Applications, Springer, 2024, pp. 37–52. 

- [201] X. Gong, Q. Liu, J. He, Y. Guo, G. Wang, Multigrandti: an explainable multigranularity representation framework for drug-target interaction prediction, Appl. Intell. 55 (2) (2025) 1–19. 

- [202] P. Lei, C. Yuan, H. Wu, X. Zhao, Drug–target interaction prediction based on graph neural network and recommendation system, in: International Conference on Intelligent Computing, Springer, 2022, pp. 66–78. 

- [203] Q. Ye, C.-Y. Hsieh, Z. Yang, Y. Kang, J. Chen, D. Cao, S. He, T. Hou, A unified drug–target interaction prediction framework based on knowledge graph and recommendation system, Nat. Commun. 12 (1) (2021) 6775. 

- [204] J. Hu, M. Bewong, S. Kwashie, W. Zhang, V.M. Nofong, G. Wu, Z. Feng, A heterogeneous network-based contrastive learning approach for predicting drug-target interaction, 2024, arXiv preprint arXiv:2411.00801. 

- [205] Z. Zhu, X. Zheng, G. Qi, Y. Gong, Y. Li, N. Mazur, B. Cong, X. Gao, Drug–target binding affinity prediction model based on multi-scale diffusion and interactive learning, Expert Syst. Appl. 255 (2024) 124647. 

- [206] T. Liyaqat, T. Ahmad, C. Saxena, Tem-dtba: Time-efficient drug target binding affinity prediction using multiple modalities with lasso feature selection, J. Comput. Aided Mol. Des. 37 (12) (2023) 573–584. 

- [207] M. Boezer, M. Tavakol, Z. Sajadi, Fastdti: drug-target interaction prediction using multimodality and transformers, in: Proceedings of the Northern Lights Deep Learning Workshop, vol. 4, 2023. 

- [208] U. Veleiro, J. de la Fuente, G. Serrano, M. Pizurica, M. Casals, A. Pineda-Lucena, S. Vicent, I. Ochoa, O. Gevaert, M. Hernaez, Gennius: an ultrafast drug–target interaction inference method based on graph neural networks, Bioinformatics 40 (1) (2024) btad774. 

- [209] J. Gao, Q. Fu, J. Sun, Y. Wang, Y. Xia, Y. Lu, H. Wu, J. Chen, Qldti: A novel reinforcement learning-based prediction model for drug-target interaction, Curr. Bioinform. 19 (4) (2024) 352–374. 

- [210] D. Yu, G. Liu, N. Zhao, X. Liu, M. Guo, Fpsc-dti: drug–target interaction prediction based on feature projection fuzzy classification and super cluster fusion, Mol. Omics 16 (6) (2020) 583–591. 

- [211] D. Iliadis, B. De Baets, T. Pahikkala, W. Waegeman, A comparison of embedding aggregation strategies in drug–target interaction prediction, BMC Bioinformatics 25 (1) (2024) 59. 

- [212] H. Öztürk, A. Özgür, E. Ozkirimli, Deepdta: deep drug–target binding affinity prediction, Bioinformatics 34 (17) (2018) i821–i829. 

- [213] H. Öztürk, E. Ozkirimli, A. Özgür, Widedta: prediction of drug-target binding affinity, 2019, arXiv preprint arXiv:1902.04166. 

- . 

- [214] K. Huang, C. Xiao, L.M. Glass, J. Sun, Moltrans: molecular interaction transformer for drug–target interaction prediction, Bioinformatics 37 (6) (2021) 830–836. 

- [215] Z. Yin, Y. Chen, Y. Hao, S. Pandiyan, J. Shao, L. Wang, Fotf-cpi: A compoundprotein interaction prediction transformer based on the fusion of optimal transport fragments, Iscience 27 (1) (2024). 

- [216] X. Yang, Z. Niu, Y. Liu, B. Song, W. Lu, L. Zeng, X. Zeng, Modality-dta: multimodality fusion strategy for drug–target affinity prediction, IEEE/ACM Trans. Comput. Biol. Bioinform. 20 (2) (2022) 1200–1210. 

- [217] P.W. Rose, A. Prlić, A. Altunkaya, C. Bi, A.R. Bradley, C.H. Christie, L.D. Costanzo, J.M. Duarte, S. Dutta, Z. Feng, et al., The rcsb protein data bank: integrative view of protein, gene and 3d structural information, Nucleic Acids Res. (2016) gkw1000. 

- [218] M. Woźniak, A. Wołos, U. Modrzyk, R.L. Górski, J. Winkowski, M. Bajczyk, S. Szymkuć, B.A. Grzybowski, M. Eder, Linguistic measures of chemical diversity and the keywords of molecular collections, Sci. Rep. 8 (1) (2018) 7598. 

- [219] C.J. Sigrist, L. Cerutti, E. De Castro, P.S. Langendijk-Genevaux, V. Bulliard, A. Bairoch, N. Hulo, Prosite, a protein domain database for functional characterization and annotation, Nucleic Acids Res. 38 (2010) D161–D166. 

- [220] B. Shin, S. Park, K. Kang, J.C. Ho, Self-attention based molecule representation for predicting drug-target interaction, in: Machine Learning for Healthcare Conference, PMLR, 2019, pp. 230–248. 

- [221] T. Li, X.-M. Zhao, L. Li, Co-vae: Drug-target binding affinity prediction by coregularized variational autoencoders, IEEE Trans. Pattern Anal. Mach. Intell. 44 (12) (2021) 8861–8873. 

- [222] L. Zhao, J. Wang, L. Pang, Y. Liu, J. Zhang, Gansdta: Predicting drug-target binding affinity using gans, Front. Genet. 10 (2020) 1243. 

- [223] K. Abbasi, P. Razzaghi, A. Poso, M. Amanlou, J.B. Ghasemi, A. Masoudi-Nejad, Deepcda: deep cross-domain compound–protein affinity prediction through lstm and convolutional neural networks, Bioinformatics 36 (17) (2020) 4633–4642. 

- [224] K. Wang, R. Zhou, Y. Li, M. Li, Deepdtaf: a deep learning method to predict protein–ligand binding affinity, Brief. Bioinform. 22 (5) (2021) bbab072. 

- [225] Z. Yang, W. Zhong, L. Zhao, C.Y.-C. Chen, Ml-dti: mutual learning mechanism for interpretable drug–target interaction prediction, J. Phys. Chem. Lett. 12 (17) (2021) 4247–4261. 

- [226] Y. Zeng, X. Chen, Y. Luo, X. Li, D. Peng, Deep drug-target binding affinity prediction with multiple attention blocks, Brief. Bioinform. 22 (5) (2021) bbab117. 

- [227] J. Shim, Z.-Y. Hong, I. Sohn, C. Hwang, Prediction of drug–target binding affinity using similarity-based convolutional neural network, Sci. Rep. 11 (1) (2021) 4416. 

- [228] X. Zhu, J. Liu, J. Zhang, Z. Yang, F. Yang, X. Zhang, Fingerdta: a fingerprintembedding framework for drug-target binding affinity prediction, Big Data Min. Anal. 6 (1) (2022) 1–10. 

- [229] H. Chen, D. Li, J. Liao, L. Wei, L. Wei, Multiscaledta: A multiscale-based method with a self-attention mechanism for drug-target binding affinity prediction, Methods 207 (2022) 103–109. 

- [230] A. Ghimire, H. Tayara, Z. Xuan, K.T. Chong, Csatdta: prediction of drug–target binding affinity using convolution model with self-attention, Int. J. Mol. Sci. 23 (15) (2022) 8453. 

- [231] Q. Zhao, G. Duan, M. Yang, Z. Cheng, Y. Li, J. Wang, Attentiondta: Drug–target binding affinity prediction by sequence-based deep learning with attention mechanism, IEEE/ACM Trans. Comput. Biol. Bioinform. 20 (2) (2022) 852–863. 

- [232] L. Zhang, C.-C. Wang, X. Chen, Predicting drug–target binding affinity through molecule representation block based on multi-head attention and skip connection, Brief. Bioinform. 23 (6) (2022) bbac468. 

- [233] N.R. Monteiro, J.L. Oliveira, J.P. Arrais, Dtitr: End-to-end drug–target binding affinity prediction with transformers, Comput. Biol. Med. 147 (2022) 105772. 

- [234] J. Wang, N. Wen, C. Wang, L. Zhao, L. Cheng, Electra-dta: a new compoundprotein binding affinity prediction model based on the contextualized sequence encoding, J. Cheminformatics 14 (1) (2022) 14. 

- [235] W. Yuan, G. Chen, C.Y.-C. Chen, Fusiondta: attention-based feature polymerizer and knowledge distillation for drug-target binding affinity prediction, Brief. Bioinform. 23 (1) (2022) bbab506. 

- [236] M. Wang, W. Li, X. Yu, Y. Luo, K. Han, C. Wang, Q. Jin, Affinityvae: a multiobjective model for protein-ligand affinity prediction and drug design, Comput. Biol. Chem. 107 (2023) 107971. 

- [237] M. Gim, J. Choe, S. Baek, J. Park, C. Lee, M. Ju, S. Lee, J. Kang, Arkdta: attention regularization guided by non-covalent interactions for explainable drug–target binding affinity prediction, Bioinformatics 39 (Supplement_1) (2023) i448–i457. 

- [238] Z. Jin, T. Wu, T. Chen, D. Pan, X. Wang, J. Xie, L. Quan, Q. Lyu, Capla: improved prediction of protein–ligand binding affinity by a deep learning approach based on a cross-attention mechanism, Bioinformatics 39 (2) (2023) btad049. 

- [239] M. Kalemati, M. Zamani Emani, S. Koohi, Bicomp-dta: Drug-target binding affinity prediction through complementary biological-related and compression-based featurization approach, PLoS Comput. Biol. 19 (3) (2023) e1011036. 

- [240] R. Reams, Hadamard inverses, square roots and products of almost semidefinite matrices, Linear Algebra Appl. 288 (1999) 35–43. 

- [241] R. Cilibrasi, P.M. Vitányi, Clustering by compression, IEEE Trans. Inform. Theory 51 (4) (2005) 1523–1545. 

- [242] Z. Zhu, Z. Yao, G. Qi, N. Mazur, P. Yang, B. Cong, Associative learning mechanism for drug-target interaction prediction, CAAI Trans. Intell. Technol. 8 (4) (2023) 1558–1577. 

- [243] Y. Chen, Y. Zhu, Z. Zhang, J. Wang, C. Wang, Prediction of drug protein interactions based on variable scale characteristic pyramid convolution network, Methods 211 (2023) 42–47. 

- [244] H. Zhai, H. Hou, J. Luo, X. Liu, Z. Wu, J. Wang, Dgdta: dynamic graph attention network for predicting drug–target binding affinity, BMC Bioinformatics 24 (1) (2023) 367. 

- [245] Y. Rong, Y. Bian, T. Xu, W. Xie, Y. Wei, W. Huang, J. Huang, Self-supervised graph transformer on large-scale molecular data, Adv. Neural Inf. Process. Syst. 33 (2020) 12559–12571. 

- [246] C. Zhou, Z. Li, J. Song, W. Xiang, Transvae-dta: Transformer and variational autoencoder network for drug-target binding affinity prediction, Comput. Methods Programs Biomed. 244 (2024) 108003. 

- [247] L. Han, L. Kang, Q. Guo, Imagedta: A simple model for drug–target binding affinity prediction, ACS Omega 9 (26) (2024) 28485–28493. 

- [248] Z. Li, P. Ren, H. Yang, J. Zheng, F. Bai, Tefdta: a transformer encoder and fingerprint representation combined prediction method for bonded and non-bonded drug–target affinities, Bioinformatics 40 (1) (2024) btad778. 

- [249] M. Kalemati, M. Zamani Emani, S. Koohi, Dcgan-dta: Predicting drug-target binding affinity with deep convolutional generative adversarial networks, BMC Genomics 25 (1) (2024) 411. 

- [250] T. Rose, N. Monti, N. Anand, T. Shen, Plapt: Protein-ligand binding affinity prediction using pretrained transformers, 2024, bioRxiv 2024–02. 

- [251] X. Chen, J. Huang, T. Shen, H. Zhang, L. Xu, M. Yang, X. Xie, Y. Yan, J. Yan, Deattentiondta: Protein-ligand binding affinity prediction based on dynamic embedding and self-attention, Bioinformatics (2024) btae319. 

- [252] X. Sun, J. Huang, Y. Fang, Y. Jin, J. Wu, G. Wang, J. Jia, Mredta: A bert and transformer-based molecular representation encoder for predicting drug-target binding affinity, FASEB J. 38 (19) (2024) e70083. 

- [253] A. Ranjan, A. Bess, C. Alvin, S. Mukhopadhyay, Mdf-dta: A multi-dimensional fusion approach for drug-target binding affinity prediction, J. Chem. Inf. Model. (2024). 

- [254] P.-W. Hu, K.C. Chan, Z.-H. You, Large-scale prediction of drug-target interactions from deep representations, in: 2016 International Joint Conference on Neural Networks, IJCNN, IEEE, 2016, pp. 1236–1243. 

- [255] M. Wen, Z. Zhang, S. Niu, H. Sha, R. Yang, Y. Yun, H. Lu, Deep-learning-based drug–target interaction prediction, J. Proteome Res. 16 (4) (2017) 1401–1409. 

- [256] G.E. Hinton, Deep belief networks, Scholarpedia 4 (5) (2009) 5947. [257] G. Hinton, A practical guide to training restricted boltzmann machines, in: Neural Networks: Tricks of the Trade, Springer, 2012. 

- [258] S. Hu, C. Zhang, P. Chen, P. Gu, J. Zhang, B. Wang, Predicting drug-target interactions from drug structure and protein sequence using novel convolutional neural networks, BMC Bioinformatics 20 (2019) 1–12. 

- [259] S. Zheng, Y. Li, S. Chen, J. Xu, Y. Yang, Predicting drug–protein interaction using quasi-visual question answering system, Nat. Mach. Intell. 2 (2) (2020) 134–140. 

- [260] P.-Y. Kao, S.-M. Kao, N.-L. Huang, Y.-C. Lin, Toward drug-target interaction prediction via ensemble modeling and transfer learning, in: 2021 IEEE International Conference on Bioinformatics and Biomedicine, BIBM, IEEE, 2021, pp. 2384–2391. 

- [261] Y. Wu, M. Gao, M. Zeng, J. Zhang, M. Li, Bridgedpi: a novel graph neural network for predicting drug–protein interactions, Bioinformatics 38 (9) (2022) 2571–2578. 

- [262] Q. Zhao, H. Zhao, K. Zheng, J. Wang, Hyperattentiondti: improving drug– protein interaction prediction by sequence-based deep learning with attention mechanism, Bioinformatics 38 (3) (2022) 655–662. 

- [263] J.G. De Souza, M.A. Fernandes, R. de Melo Barbosa, A novel deep neural network technique for drug–target interaction, Pharmaceutics 14 (3) (2022) 625. 

- [264] Y. Qian, X. Li, J. Wu, Q. Zhang, Mcl-dti: using drug multimodal information and bi-directional cross-attention learning method for predicting drug–target interaction, BMC Bioinformatics 24 (1) (2023) 323. 

- [265] J. Degen, C. Wegscheid-Gerlach, A. Zaliani, M. Rarey, On the art of compiling and using’drug-like’chemical fragment spaces, ChemMedChem 3 (10) (2008) 1503. 

- [266] R. Sennrich, Neural machine translation of rare words with subword units, 2015, arXiv preprint arXiv:1508.07909. 

- . 

- [267] B.-M. Feng, Y.-Y. Zhang, H.-Y. Zheng, J.-L. Wang, W.-F. Feng, et al., Defusedti: Interpretable drug target interaction prediction model with dual-branch encoder and multiview fusion, Future Gener. Comput. Syst. 161 (2024) 239–247. 

- [268] Y. Ye, X. Zhang, M. Kong, H. Hu, Z. Xu, Phcdti: A multichannel parallel highorder feature crossover model for dtis prediction, Expert Syst. Appl. 256 (2024) 124873. 

- [269] Y. Li, X. Zhang, Z. Chen, H. Yang, Y. Liu, H. Wang, T. Yan, J. Xiang, B. Wang, Accurate prediction of drug-target interactions in chinese and western medicine by the cwi-dti model, Sci. Rep. 14 (1) (2024) 25054. 

- [270] T.M. Nguyen, T. Nguyen, T.M. Le, T. Tran, Gefa: early fusion approach in drug-target affinity prediction, IEEE/ACM Trans. Comput. Biol. Bioinform. 19 (2) (2021) 718–728. 

- [271] J. Liao, H. Chen, L. Wei, L. Wei, Gsaml-dta: an interpretable drug-target binding affinity prediction model based on graph neural networks with self-attention mechanism and mutual information, Comput. Biol. Med. 150 (2022) 106145. 

- [272] Z. Chu, F. Huang, H. Fu, Y. Quan, X. Zhou, S. Liu, W. Zhang, Hierarchical graph representation learning for the prediction of drug-target binding affinity, Inform. Sci. 613 (2022) 507–523. 

- [273] M. Jiang, S. Wang, S. Zhang, W. Zhou, Y. Zhang, Z. Li, Sequence-based drugtarget affinity prediction using weighted graph neural networks, BMC Genomics 23 (1) (2022) 449. 

- [274] D. Ma, S. Li, Z. Chen, Drug-target binding affinity prediction method based on a deep graph neural network, Math. Biosci. Eng. 20 (2022) 269–282. 

- [275] S. Wang, X. Song, Y. Zhang, K. Zhang, Y. Liu, C. Ren, S. Pang, Msgnn-dta: multiscale topological feature fusion based on graph neural networks for drug–target binding affinity prediction, Int. J. Mol. Sci. 24 (9) (2023) 8326. 

- [276] A. Rives, J. Meier, T. Sercu, S. Goyal, Z. Lin, J. Liu, D. Guo, M. Ott, C.L. Zitnick, J. Ma, et al., Biological structure and function emerge from scaling unsupervised learning to 250 million protein sequences, Proc. Natl. Acad. Sci. 118 (15) (2021) e2016239118. 

- [277] X. Zhang, H. Gao, H. Wang, Z. Chen, Z. Zhang, X. Chen, Y. Li, Y. Qi, R. Wang, Planet: a multi-objective graph neural network model for protein–ligand binding affinity prediction, J. Chem. Inf. Model. 64 (7) (2023) 2205–2220. 

- [278] X. Bi, S. Zhang, W. Ma, H. Jiang, Z. Wei, Hisif-dta: a hierarchical semantic information fusion framework for drug-target affinity prediction, IEEE J. Biomed. Heal. Informatics (2023). 

- [279] K. Wang, M. Li, Fusion-based deep learning architecture for detecting drugtarget binding affinity using target and drug sequence and structure, IEEE J. Biomed. Heal. Informatics (2023). 

- [280] W. Kabsch, C. Sander, Dictionary of protein secondary structure: pattern recognition of hydrogen-bonded and geometrical features, Biopolym.: Orig. Res. Biomol. 22 (12) (1983) 2577–2637. 

- [281] X. Zeng, K.-Y. Zhong, B. Jiang, Y. Li, Fusing sequence and structural knowledge by heterogeneous models to accurately and interpretively predict drug–target affinity, Molecules 28 (24) (2023) 8005. 

- [282] L.-I. Tsui, T.-C. Hsu, C. Lin, Ng-dta: drug-target affinity prediction with n-gram molecular graphs, in: 2023 45th Annual International Conference of the IEEE Engineering in Medicine & Biology Society, EMBC, IEEE, 2023, pp. 1–4. 

- [283] K. Wang, R. Zhou, J. Tang, M. Li, Graphscoredta: optimized graph neural network for protein–ligand binding affinity prediction, Bioinformatics 39 (6) (2023) btad340. 

- [284] X. Xiao, W. Wang, J. Xie, L. Zhu, G. Chen, Z. Li, T. Wang, M. Xu, Hgtdp-dta: Hybrid graph-transformer with dynamic prompt for drug-target binding affinity prediction, 2024, arXiv preprint arXiv:2406.17697. 

- [285] C. Tian, L. Wang, Z. Cui, H. Wu, Gtamp-dta: Graph transformer combined with attention mechanism for drug-target binding affinity prediction, Comput. Biol. Chem. 108 (2024) 107982. 

- [286] H. Wu, J. Liu, T. Jiang, Q. Zou, S. Qi, Z. Cui, P. Tiwari, Y. Ding, Attentionmgtdta: A multi-modal drug-target affinity prediction using graph transformer and attention mechanism, Neural Netw. 169 (2024) 623–636. 

- [287] Q. Ye, Y. Sun, Graph neural pre-training based drug-target affinity prediction, Front. Genet. 15 (2024) 1452339. 

- [288] D. Huang, J. Xie, Empdta: An end-to-end multimodal representation learning framework with pocket online detection for drug–target affinity prediction, Molecules 29 (12) (2024) 2912. 

- [289] W. Torng, R.B. Altman, Graph convolutional neural networks for predicting drug-target interactions, J. Chem. Inf. Model. 59 (10) (2019) 4131–4149. 

- [290] P. Wang, S. Zheng, Y. Jiang, C. Li, J. Liu, C. Wen, A. Patronov, D. Qian, H. Chen, Y. Yang, X-dpi: A structure-aware multi-modal deep learning model for drug-protein interactions prediction, 2021, bioRxiv 2021-06. 

- [291] M. Yazdani-Jahromi, N. Yousefi, A. Tayebi, E. Kolanthai, C.J. Neal, S. Seal, O.O. Garibay, Attentionsitedti: an interpretable graph-based model for drugtarget interaction prediction using nlp sentence-level relation classification, Brief. Bioinform. 23 (4) (2022) bbac272. 

- [292] K.Y. Gao, A. Fokoue, H. Luo, A. Iyengar, S. Dey, P. Zhang, et al., Interpretable drug target prediction using deep neural representation, in: IJCAI, vol. 2015, 2018, pp. 3371–3377. 

- pp. 

- [293] Q. Feng, E. Dueva, A. Cherkasov, M. Ester, Padme: A deep learning-based framework for drug-target interaction prediction, 2018, arXiv preprint arXiv: 1807.09741. 

- . 

- [294] M. Karimi, D. Wu, Z. Wang, Y. Shen, Explainable deep relational networks for predicting compound–protein affinities and contacts, J. Chem. Inf. Model. 61 (1) (2020) 46–66. 

- [295] M. Abdel-Basset, H. Hawash, M. Elhoseny, R.K. Chakrabortty, M. Ryan, Deephdta: deep learning for predicting drug-target interactions: a case study of covid-19 drug repurposing, IEEE Access 8 (2020) 170433–170451. 

- [296] S. Wang, P. Shan, Y. Zhao, L. Zuo, Gandti: a multi-task neural network for drug-target interaction prediction, Comput. Biol. Chem. 92 (2021) 107476. 

- [297] Y. Pu, J. Li, J. Tang, F. Guo, Deepfusiondta: drug-target binding affinity prediction with information fusion and hybrid deep-learning ensemble model, IEEE/ACM Trans. Comput. Biol. Bioinform. 19 (5) (2021) 2760–2769. 

- [298] B. Jha, A. Deepak, V. Kumar, G. Krishnasamy, Original research article dfdtamultiatt: Multi-attention based deep learning ensemble fusion network for drug target affinity prediction, J. Auton. Intell. 7 (5) (2024). 

- [299] S. Zhang, M. Jiang, S. Wang, X. Wang, Z. Wei, Z. Li, Sag-dta: prediction of drug–target affinity using self-attention graph network, Int. J. Mol. Sci. 22 (16) (2021) 8993. 

- [300] Y. Jin, J. Lu, R. Shi, Y. Yang, Embeddti: enhancing the molecular representations via sequence embedding and graph convolutional network for the prediction of drug-target interaction, Biomolecules 11 (12) (2021) 1783. 

- [301] A. Ahmed, B. Mam, R. Sowdhamini, Deelig: A deep learning approach to predict protein-ligand binding affinity, Bioinform. Biology Insights 15 (2021) 11779322211030364. 

- [302] X. Wang, J. Liu, C. Zhang, S. Wang, Ssgraphcpi: A novel model for predicting compound-protein interactions based on deep learning, Int. J. Mol. Sci. 23 (7) (2022) 3780. 

- [303] Q. Li, X. Zhang, L. Wu, X. Bo, S. He, S. Wang, Pla-more: a protein–ligand binding affinity prediction model via comprehensive molecular representations, J. Chem. Inf. Model. 62 (18) (2022) 4380–4390. 

- [304] Z. Yang, W. Zhong, L. Zhao, C.Y.-C. Chen, Mgraphdta: deep multiscale graph neural network for explainable drug–target binding affinity prediction, Chem. Sci. 13 (3) (2022) 816–833. 

- [305] X. Zeng, G.-P. Su, S.-J. Li, S.-Q. Lv, M.-L. Wen, Y. Li, Drug-online: an online platform for drug-target interaction, affinity, and binding sites identification using deep learning, BMC Bioinformatics 25 (1) (2024) 156. 

- [306] Q. Tian, M. Ding, H. Yang, C. Yue, Y. Zhong, Z. Du, D. Liu, J. Liu, Y. Deng, Predicting drug-target affinity based on recurrent neural networks and graph convolutional neural networks, Comb. Chem. & High Throughput Screen. 25 (4) (2022) 634–641. 

- [307] H.N.T. Tran, J.J. Thomas, N.H.A.H. Malim, Deepnc: a framework for drug-target interaction prediction with graph neural networks, PeerJ 10 (2022) e13163. 

- [308] S. Mukherjee, M. Ghosh, P. Basuchowdhuri, Deepglstm: deep graph convolutional network and lstm based approach for predicting drug-target binding affinity, in: Proceedings of the 2022 SIAM International Conference on Data Mining, SDM, SIAM, 2022, pp. 729–737. 

- pp. 

- [309] L. Zhijian, J. Shaohua, L. Yigao, G. Min, Gdgru-dta: predicting drug-target binding affinity based on gnn and double gru, 2022, arXiv preprint arXiv: 2204.11857. 

- . 

- [310] M. Pandey, M. Radaeva, H. Mslati, O. Garland, M. Fernandez, M. Ester, A. Cherkasov, Ligand binding prediction using protein structure graphs and residual graph attention networks, Molecules 27 (16) (2022) 5114. 

- [311] H. Wang, H. Liu, S. Ning, C. Zeng, Y. Zhao, Dlssaffinity: protein–ligand binding affinity prediction via a deep learning model, Phys. Chem. Chem. Phys. 24 (17) (2022) 10124–10133. 

- [312] S. Lin, C. Shi, J. Chen, Generalizeddta: combining pre-training and multi-task learning to predict drug-target binding affinity for unknown drug discovery, BMC Bioinformatics 23 (1) (2022) 367. 

- [313] C. Finn, P. Abbeel, S. Levine, Model-agnostic meta-learning for fast adaptation of deep networks, in: International Conference on Machine Learning, PMLR, 2017, pp. 1126–1135. 

- pp. 

- [314] K. Fang, Y. Zhang, S. Du, J. He, Colddta: utilizing data augmentation and attention-based feature fusion for drug-target binding affinity prediction, Comput. Biol. Med. 164 (2023) 107372. 

- [315] Y. Zhu, L. Zhao, N. Wen, J. Wang, C. Wang, Datadta: a multi-feature and dualinteraction aggregation framework for drug–target binding affinity prediction, Bioinformatics 39 (9) (2023) btad560. 

- [316] Y. Hua, X. Song, Z. Feng, X. Wu, Mfr-dta: a multi-functional and robust model for predicting drug–target binding affinity and region, Bioinformatics 39 (2) (2023) btad056. 

- [317] L. Xia, L. Xu, S. Pan, D. Niu, B. Zhang, Z. Li, Drug-target binding affinity prediction using message passing neural network and self supervised learning, BMC Genomics 24 (1) (2023) 557. 

- [318] M. Jiang, Y. Shao, Y. Zhang, W. Zhou, S. Pang, A deep learning method for drug-target affinity prediction based on sequence interaction information mining, PeerJ 11 (2023) e16625. 

- [319] Z. Zhu, Z. Yao, X. Zheng, G. Qi, Y. Li, N. Mazur, X. Gao, Y. Gong, B. Cong, Drug– target affinity prediction method based on multi-scale information interaction and graph optimization, Comput. Biol. Med. 167 (2023) 107621. 

- [320] L. Zhang, C.-C. Wang, Y. Zhang, X. Chen, Gpcndta: prediction of drugtarget binding affinity through cross-attention networks augmented with graph features and pharmacophores, Comput. Biol. Med. 166 (2023) 107512. 

- [321] T. Voitsitskyi, R. Stratiichuk, I. Koleiev, L. Popryho, Z. Ostrovsky, P. Henitsoi, I. Khropachov, V. Vozniak, R. Zhytar, D. Nechepurenko, et al., 3Dprotdta: a deep learning model for drug-target affinity prediction based on residue-level protein graphs, RSC Adv. 13 (15) (2023) 10261–10272. 

- [322] H. He, G. Chen, C.Y.-C. Chen, Nhgnn-dta: a node-adaptive hybrid graph neural network for interpretable drug-target binding affinity prediction, Bioinformatics 39 (6) (2023) btad355. 

- [323] X. Yang, G. Yang, J. Chu, Graphcl-dta: a graph contrastive learning with molecular semantics for drug-target binding affinity prediction, IEEE J. Biomed. Heal. Informatics (2024). 

- [324] J. Zhang, Z. Liu, Y. Pan, H. Lin, Y. Zhang, Imaen: An interpretable molecular augmentation model for drug–target interaction prediction, Expert Syst. Appl. 238 (2024) 121882. 

- [325] M. Li, Z. Guo, Y. Wu, P. Guo, Y. Shi, S. Hu, W. Wan, S. Hu, Vidta: Enhanced drug-target affinity prediction via virtual graph nodes and attention-based feature fusion, 2024, arXiv preprint arXiv:2412.19589. 

- [326] G. Wang, H. Zhang, M. Shao, Y. Feng, C. Cao, X. Hu, Deeptgin: a novel hybrid multimodal approach using transformers and graph isomorphism networks for protein-ligand binding affinity prediction, J. Cheminformatics 16 (2024) 147. 

- [327] L. Zhao, H. Wang, S. Shi, Pocketdta: an advanced multimodal architecture for enhanced prediction of drug- target affinity from 3d structural data of target binding pockets, Bioinformatics 40 (10) (2024) btae594. 

- [328] Y. Liu, L. Xing, L. Zhang, H. Cai, M. Guo, Geformerdta: drug target affinity prediction based on transformer graph for early fusion, Sci. Rep. 14 (1) (2024) 7416. 

- [329] W. Qiu, Q. Liang, L. Yu, X. Xiao, W. Qiu, W. Lin, Lstm-sagdta: Predicting drug-target binding affinity with an attention graph neural network and lstm approach, Curr. Pharm. Des. 30 (6) (2024) 468. 

- [330] Y. Wu, Y. Jin, P. Sun, Z. Ding, Hbdta: Hierarchical bi-lstm networks for drug-target binding affinity prediction, Eng. Lett. 32 (2) (2024). 

- [331] X. Qiu, H. Wang, X. Tan, Z. Fang, Gk bertdta: a graph representation learning and semantic embedding-based framework for drug-target affinity prediction, Comput. Biol. Med. 173 (2024) 108376. 

- [332] Y. Liu, X. Xia, Y. Gong, B. Song, X. Zeng, Ssr-dta: Substructure-aware multi-layer graph neural networks for drug–target binding affinity prediction, Artif. Intell. Med. 157 (2024) 102983. 

- [333] L. Chen, X. Tan, D. Wang, F. Zhong, X. Liu, T. Yang, X. Luo, K. Chen, H. Jiang, M. Zheng, Transformercpi: improving compound–protein interaction prediction by sequence-based deep learning with self-attention mechanism and label reversal experiments, Bioinformatics 36 (16) (2020) 4406–4414. 

- [334] Z. Cheng, C. Yan, F.-X. Wu, J. Wang, Drug-target interaction prediction using multi-head self-attention and graph attention network, IEEE/ACM Trans. Comput. Biol. Bioinform. 19 (4) (2021) 2208–2218. 

- [335] L. Huang, J. Lin, R. Liu, Z. Zheng, L. Meng, X. Chen, X. Li, K.-C. Wong, Coadti: multi-modal co-attention based framework for drug–target interaction annotation, Brief. Bioinform. 23 (6) (2022) bbac446. 

- [336] X. Lin, S. Xu, X. Liu, X. Zhang, J. Hu, Detecting drug–target interactions with feature similarity fusion and molecular graphs, Biology 11 (7) (2022) 967. 

- [337] M. Zhao, M. Yuan, Y. Yang, S.X. Xu, Cpgl: Prediction of compound-protein interaction by integrating graph attention network with long short-term memory neural network, IEEE/ACM Trans. Comput. Biol. Bioinform. 20 (3) (2022) 1935–1942. 

- [338] Y. Hua, X. Song, Z. Feng, X.-J. Wu, J. Kittler, D.-J. Yu, Cpinformer for efficient and robust compound-protein interaction prediction, IEEE/ACM Trans. Comput. Biol. Bioinform. 20 (1) (2022) 285–296. 

- [339] P. Zhang, Z. Wei, C. Che, B. Jin, Deepmgt-dti: Transformer network incorporating multilayer graph information for drug–target interaction prediction, Comput. Biol. Med. 142 (2022) 105214. 

- [340] Y. Pan, Y. Zhang, J. Zhang, M. Lu, Csdti: an interpretable cross-attention network with gnn-based drug molecule aggregation for drug-target interaction prediction, Appl. Intell. 53 (22) (2023) 27177–27190. 

- [341] Z. Lu, C. Lei, K. Wang, L. Qin, J. Tang, M. Li, Dtiam: A unified framework for predicting drug-target interactions, binding affinities and activation/inhibition mechanisms, 2023, arXiv preprint arXiv:2312.15252. 

[342] P. Bai, F. Miljković, B. John, H. Lu, Interpretable bilinear attention network with domain adaptation improves drug–target prediction, Nat. Mach. Intell. 5 (2) (2023) 126–136. 

- [343] Y. He, C. Sun, L. Meng, Y. Zhang, R. Mao, F. Yang, Flexible drug-target interaction prediction with interactive information extraction and trade-off, Expert Syst. Appl. 249 (2024) 123821. 

- [344] H. Yang, Y. Chen, Y. Zuo, Z. Deng, X. Pan, H.-B. Shen, K.-S. Choi, D.-J. Yu, Mindg: a drug–target interaction prediction method based on an integrated learning algorithm, Bioinformatics 40 (4) (2024) btae147. 

- [345] J. Wee, K. Xia, Forman persistent ricci curvature (fprc)-based machine learning models for protein–ligand binding affinity prediction, Brief. Bioinform. 22 (6) (2021) bbab136. 

- [346] Z. Cang, L. Mu, G.-W. Wei, Representability of algebraic topology for biomolecules in machine learning based scoring and virtual screening, PLoS Comput. Biol. 14 (1) (2018) e1005929. 

- [347] P.J. Ballester, J.B. Mitchell, A machine learning approach to predicting protein– ligand binding affinity with applications to molecular docking, Bioinformatics 26 (9) (2010) 1169–1175. 

- [348] M.A. Moesser, D. Klein, F. Boyles, C.M. Deane, A. Baxter, G.M. Morris, Proteinligand interaction graphs: Learning from ligand-shaped 3d interaction graphs to improve binding affinity prediction, 2022, BioRxiv 2022–03. 

- [349] S. Zhang, Y. Liu, L. Xie, Efficient and accurate physics-aware multiplex graph neural networks for 3d small molecules and macromolecule complexes, 2022, arXiv preprint arXiv:2206.02789. 

- . 

- [350] Y. Zhang, G. Zhou, Z. Wei, H. Xu, Predicting protein-ligand binding affinity via joint global-local interaction modeling, in: 2022 IEEE International Conference on Data Mining, ICDM, IEEE, 2022, pp. 1323–1328. 

- [351] Z. Yang, W. Zhong, Q. Lv, T. Dong, C. Yu-Chian Chen, Geometric interaction graph neural network for predicting protein–ligand binding affinities from 3d structures (gign), J. Phys. Chem. Lett. 14 (8) (2023) 2020–2033. 

- [352] D. Jiang, C.-Y. Hsieh, Z. Wu, Y. Kang, J. Wang, E. Wang, B. Liao, C. Shen, L. Xu, J. Wu, et al., Interactiongraphnet: A novel and efficient deep graph representation learning framework for accurate protein–ligand interaction predictions, J. Med. Chem. 64 (24) (2021) 18209–18232. 

- [353] E.N. Feinberg, D. Sur, Z. Wu, B.E. Husic, H. Mai, Y. Li, S. Sun, J. Yang, B. Ramsundar, V.S. Pande, Potentialnet for molecular property prediction, ACS Central Sci. 4 (11) (2018) 1520–1530. 

- [354] K. Schütt, P.-J. Kindermans, H.E. Sauceda Felix, S. Chmiela, A. Tkatchenko, K.-R. Müller, Schnet: A continuous-filter convolutional neural network for modeling quantum interactions, in: Advances in Neural Information Processing Systems, vol. 30, 2017. 

- [355] L. Dong, S. Shi, X. Qu, D. Luo, B. Wang, Ligand binding affinity prediction with fusion of graph neural networks and 3d structure-based complex graph, Phys. Chem. Chem. Phys. 25 (35) (2023) 24110–24120. 

- [356] K. Tunyasuvunakool, J. Adler, Z. Wu, T. Green, M. Zielinski, A. Žídek, A. Bridgland, A. Cowie, C. Meyer, A. Laydon, et al., Highly accurate protein structure prediction for the human proteome, Nature 596 (7873) (2021) 590–596. 

- [357] J. Abramson, J. Adler, J. Dunger, R. Evans, T. Green, A. Pritzel, O. Ronneberger, L. Willmore, A.J. Ballard, J. Bambrick, et al., Accurate structure prediction of biomolecular interactions with alphafold 3, Nature (2024) 1–3. 

- [358] M. Baek, F. DiMaio, I. Anishchenko, J. Dauparas, S. Ovchinnikov, G.R. Lee, J. Wang, Q. Cong, L.N. Kinch, R.D. Schaeffer, et al., Accurate prediction of protein structures and interactions using a three-track neural network, Science 373 (6557) (2021) 871–876. 

- [359] I. Wallach, M. Dzamba, A. Heifets, Atomnet: a deep convolutional neural network for bioactivity prediction in structure-based drug discovery, 2015, arXiv preprint arXiv:1510.02855. 

- . 

- [360] J. Gomes, B. Ramsundar, E.N. Feinberg, V.S. Pande, Atomic convolutional networks for predicting protein-ligand binding affinity, 2017, arXiv preprint arXiv:1703.10603. 

- . 

- [361] J. Jiménez, M. Skalic, G. Martinez-Rosell, G. De Fabritiis, K deep: protein–ligand absolute binding affinity prediction via 3d-convolutional neural networks, J. Chem. Inf. Model. 58 (2) (2018) 287–296. 

- [362] Z. Cang, G.-W. Wei, Topologynet: Topology based deep convolutional and multitask neural networks for biomolecular property predictions, PLoS Comput. Biol. 13 (7) (2017) e1005690. 

- [363] Y. Li, M.A. Rezaei, C. Li, X. Li, Deepatom: A framework for protein-ligand binding affinity prediction, in: 2019 IEEE International Conference on Bioinformatics and Biomedicine, BIBM, IEEE, 2019, pp. 303–310. 

- [364] L. Zheng, J. Fan, Y. Mu, Onionnet: a multiple-layer intermolecular-contact-based convolutional neural network for protein–ligand binding affinity prediction, ACS Omega 4 (14) (2019) 15956–15965. 

- [365] Z. Wang, L. Zheng, Y. Liu, Y. Qu, Y.-Q. Li, M. Zhao, Y. Mu, W. Li, Onionnet2: a convolutional neural network model for predicting protein-ligand binding affinity based on residue-atom contacting shells, Front. Chem. 9 (2021) 753002. 

- [366] H. Zhang, L. Liao, K.M. Saravanan, P. Yin, Y. Wei, Deepbindrg: a deep learning based method for estimating effective protein–ligand affinity, PeerJ 7 (2019) e7362. 

- [367] Y. Kwon, W.-H. Shin, J. Ko, J. Lee, Ak-score: accurate protein-ligand binding affinity prediction using an ensemble of 3d-convolutional neural networks, Int. J. Mol. Sci. 21 (22) (2020) 8424. 

- [368] D. Jones, H. Kim, X. Zhang, A. Zemla, G. Stevenson, W.D. Bennett, D. Kirshner, S.E. Wong, F.C. Lightstone, J.E. Allen, Improved protein–ligand binding affinity prediction with structure-based deep fusion inference, J. Chem. Inf. Model. 61 (4) (2021) 1583–1592. 

- [369] S. Li, J. Zhou, T. Xu, L. Huang, F. Wang, H. Xiong, W. Huang, D. Dou, H. Xiong, Structure-aware interactive graph neural networks for the prediction of proteinligand binding affinity, in: Proceedings of the 27th ACM SIGKDD Conference on Knowledge Discovery & Data Mining, 2021, pp. 975–985. 

- [370] H. Yuan, J. Huang, J. Li, Protein-ligand binding affinity prediction model based on graph attention network, Math. Biosci. Eng. 18 (6) (2021) 9148–9162. 

- [371] Q. Liu, P.-S. Wang, C. Zhu, B.B. Gaines, T. Zhu, J. Bi, M. Song, Octsurf: Efficient hierarchical voxel-based molecular surface representation for protein-ligand affinity prediction, J. Mol. Graph. Model. 105 (2021) 107865. 

- [372] G. Riegler, A. Osman Ulusoy, A. Geiger, Octnet: Learning deep 3d representations at high resolutions, in: Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition, vol. 2017, pp. 3577–3586. 

- [373] S. Seo, J. Choi, S. Park, J. Ahn, Binding affinity prediction for protein–ligand complex using deep attention mechanism based on intermolecular interactions, BMC Bioinformatics 22 (2021) 1–15. 

- [374] H. Shen, Y. Zhang, C. Zheng, B. Wang, P. Chen, A cascade graph convolutional network for predicting protein–ligand binding affinity, Int. J. Mol. Sci. 22 (8) (2021) 4023. 

- [375] F.M. Bianchi, D. Grattarola, L. Livi, C. Alippi, Graph neural networks with convolutional arma filters, IEEE Trans. Pattern Anal. Mach. Intell. 44 (7) (2021) 3496–3507. 

- [376] J. Gilmer, S.S. Schoenholz, P.F. Riley, O. Vinyals, G.E. Dahl, Neural message passing for quantum chemistry, in: International Conference on Machine Learning, PMLR, 2017, pp. 1263–1272. 

- pp. 

- [377] Y. Wang, Z. Wei, L. Xi, Sfcnn: a novel scoring function based on 3d convolutional neural network for accurate and stable protein–ligand affinity prediction, BMC Bioinformatics 23 (1) (2022) 222. 

- [378] D.D. Wang, M.-T. Chan, Protein-ligand binding affinity prediction based on profiles of intermolecular contacts, Comput. Struct. Biotechnol. J. 20 (2022) 1088–1096. 

- [379] R. Lu, J. Wang, P. Li, Y. Li, S. Tan, Y. Pan, H. Liu, P. Gao, G. Xie, X. Yao, Improving drug-target affinity prediction via feature fusion and knowledge distillation, Brief. Bioinform. 24 (3) (2023) bbad145. 

- [380] S. Zhang, Y. Jin, T. Liu, Q. Wang, Z. Zhang, S. Zhao, B. Shan, Ss-gnn: a simplestructured graph neural network for affinity prediction, ACS Omega 8 (25) (2023) 22496–22507. 

- [381] N. Mekni, H. Fooladi, U. Perricone, T. Langer, Encoding protein-ligand interactions: binding affinity prediction with multigraph-based modeling and graph convolutional network, 2023. 

- [382] J. Yan, Z. Ye, Z. Yang, C. Lu, S. Zhang, Q. Liu, J. Qiu, Multi-task bioassay pre-training for protein-ligand binding affinity prediction, Brief. Bioinform. 25 (1) (2024) bbad451. 

- [383] J. Lim, S. Ryu, K. Park, Y.J. Choe, J. Ham, W.Y. Kim, Predicting drug–target interaction using a novel graph neural network with 3d structure-embedded graph representation, J. Chem. Inf. Model. 59 (9) (2019) 3981–3988. 

- [384] R.S. Olayan, H. Ashoor, V.B. Bajic, Ddr: efficient computational method to predict drug–target interactions using graph mining and machine learning approaches, Bioinformatics 34 (7) (2018) 1164–1173. 

- [385] M. Hao, S.H. Bryant, Y. Wang, Predicting drug-target interactions by dualnetwork integrated logistic matrix factorization, Sci. Rep. 7 (1) (2017) 40376. 

- [386] N. Zong, H. Kim, V. Ngo, O. Harismendy, Deep mining heterogeneous networks of biomedical linked data to predict novel drug–target associations, Bioinformatics 33 (15) (2017) 2337–2344. 

- [387] X.-Y. Yan, S.-W. Zhang, C.-R. He, Prediction of drug-target interaction by integrating diverse heterogeneous information source with multiple kernel learning and clustering methods, Comput. Biol. Chem. 78 (2019) 460–467. 

- [388] Y. Yue, S. He, Dti-hene: a novel method for drug-target interaction prediction based on heterogeneous network embedding, BMC Bioinformatics 22 (2021) 1–20. 

- [389] P. Xuan, B. Chen, T. Zhang, Y. Yang, Prediction of drug–target interactions based on network representation learning and ensemble learning, IEEE/ACM Trans. Comput. Biol. Bioinform. 18 (6) (2020) 2671–2681. 

- [390] Q. Ning, Y. Wang, Y. Zhao, J. Sun, L. Jiang, K. Wang, M. Yin, Dmhgnn: Double multi-view heterogeneous graph neural network framework for drug-target interaction prediction, Artif. Intell. Med. 159 (2025) 103023. 

- [391] M. Chen, Y. Jiang, X. Lei, Y. Pan, C. Ji, W. Jiang, H. Xiong, Drug-target interactions prediction based on signed heterogeneous graph neural networks, Chin. J. Electron. 33 (1) (2024) 231–244. 

- [392] L. Yu, W. Qiu, W. Lin, X. Cheng, X. Xiao, J. Dai, Hgdti: predicting drug–target interaction by using information aggregation based on heterogeneous graph neural network, BMC Bioinformatics 23 (1) (2022) 126. 

- [393] L. Peng, Z. Bai, L. Liu, L. Yang, X. Liu, M. Chen, X. Chen, Dti-mvsca: An anti-over-smoothing multi-view framework with negative sample selection for predicting drug-target interactions, IEEE J. Biomed. Heal. Informatics (2024). 

- [394] R. Zhang, Z. Wang, X. Wang, Z. Meng, W. Cui, Mhtan-dti: Metapath-based hierarchical transformer and attention network for drug–target interaction prediction, Brief. Bioinform. 24 (2) (2023) bbad079. 

- [395] Z. Liu, Q. Chen, W. Lan, H. Lu, S. Zhang, Ssldti: A novel method for drug-target interaction prediction based on self-supervised learning, Artif. Intell. Med. 149 (2024) 102778. 

- [396] Y. Luo, X. Zhao, J. Zhou, J. Yang, Y. Zhang, W. Kuang, J. Peng, L. Chen, J. Zeng, A network integration approach for drug-target interaction prediction and computational drug repositioning from heterogeneous information, Nat. Commun. 8 (1) (2017) 573. 

- [397] X. Zeng, S. Zhu, W. Lu, Z. Liu, J. Huang, Y. Zhou, J. Fang, Y. Huang, H. Guo, L. Li, et al., Target identification among known drugs by deep learning from heterogeneous networks, Chem. Sci. 11 (7) (2020) 1775–1797. 

- [398] Y. Shang, L. Gao, Q. Zou, L. Yu, Prediction of drug-target interactions based on multi-layer network representation learning, Neurocomputing 434 (2021) 80–89. 

- [399] Q. An, L. Yu, A heterogeneous network embedding framework for predicting similarity-based drug-target interactions, Brief. Bioinform. 22 (6) (2021) bbab275. 

- [400] D. Zhou, Z. Xu, W. Li, X. Xie, S. Peng, Multidti: drug–target interaction prediction based on multi-modal representation learning to bridge the gap between new chemical entities and known heterogeneous network, Bioinformatics 37 (23) (2021) 4485–4492. 

- [401] R. Wang, Z. Zhang, Y. Zhang, Z. Jiang, S. Sun, C. Zhang, Sparse imbalanced drug-target interaction prediction via heterogeneous data augmentation and node similarity, in: Pacific-Asia Conference on Knowledge Discovery and Data Mining, Springer, 2022, pp. 548–561. 

- pp. 

- [402] L. Jiang, J. Sun, Y. Wang, Q. Ning, N. Luo, M. Yin, Heterogeneous graph convolutional network integrates multi-modal similarities for drug-target interaction prediction, in: 2021 IEEE International Conference on Bioinformatics and Biomedicine, BIBM, IEEE, 2021, pp. 137–140. 

- pp. 

- [403] F. Wan, L. Hong, A. Xiao, T. Jiang, J. Zeng, Neodti: neural integration of neighbor information from a heterogeneous network for discovering new drug–target interactions, Bioinformatics 35 (1) (2019) 104–111. 

- [404] J. Li, J. Wang, H. Lv, Z. Zhang, Z. Wang, Imchgan: inductive matrix completion with heterogeneous graph attention networks for drug-target interactions prediction, IEEE/ACM Trans. Comput. Biol. Bioinform. 19 (2) (2021) 655–665. 

- [405] Y. Li, G. Qiao, K. Wang, G. Wang, Drug–target interaction predication via multi-channel graph neural networks, Brief. Bioinform. 23 (1) (2022) bbab346. 

- [406] Y. Li, G. Qiao, X. Gao, G. Wang, Supervised graph co-contrastive learning for drug–target interaction prediction, Bioinformatics 38 (10) (2022) 2847–2854. 

- [407] X. Fu, J. Zhang, Z. Meng, I. King, Magnn: Metapath aggregated graph neural network for heterogeneous graph embedding, in: Proceedings of the Web Conference 2020, 2020, pp. 2331–2341. 

- pp. 

- [408] M. Li, X. Cai, S. Xu, H. Ji, Metapath-aggregated heterogeneous graph neural network for drug–target interaction prediction, Brief. Bioinform. 24 (1) (2023) bbac578. 

- [409] Q. Lu, Z. Zhou, Q. Wang, Multi-layer graph attention neural networks for accurate drug-target interaction mapping, Sci. Rep. 14 (1) (2024) 26119. 

- [410] H. Fu, F. Huang, X. Liu, Y. Qiu, W. Zhang, Mvgcn: data integration through multi-view graph convolutional network for predicting links in biomedical bipartite networks, Bioinformatics 38 (2) (2022) 426–434. 

- [411] Z. Tian, X. Peng, H. Fang, W. Zhang, Q. Dai, Y. Ye, Mhadti: predicting drug–target interactions via multiview heterogeneous information network embedding with hierarchical attention mechanisms, Brief. Bioinform. 23 (6) (2022) bbac434. 

- [412] Y. Su, Z. Hu, F. Wang, Y. Bin, C. Zheng, H. Li, H. Chen, X. Zeng, Amgdti: drug–target interaction prediction based on adaptive meta-graph learning in heterogeneous network, Brief. Bioinform. 25 (1) (2024) bbad474. 

- [413] D. Yu, H. Liu, S. Yao, Drug–target interaction prediction based on improved heterogeneous graph representation learning and feature projection classification, Expert Syst. Appl. 252 (2024) 124289. 

- [414] M.A. Thafar, M. Alshahrani, S. Albaradei, T. Gojobori, M. Essack, X. Gao, Affinity2vec: drug-target binding affinity prediction through representation learning, graph mining, and machine learning, Sci. Rep. 12 (1) (2022) 4751. 

- [415] W. Ma, S. Zhang, Z. Li, M. Jiang, S. Wang, N. Guo, Y. Li, X. Bi, H. Jiang, Z. Wei, Predicting drug-target affinity by learning protein knowledge from biological networks, IEEE J. Biomed. Heal. Informatics 27 (4) (2023) 2128–2137. 

- [416] J. Peng, J. Li, X. Shang, A learning-based method for drug-target interaction prediction based on feature representation learning and deep neural network, BMC Bioinformatics 21 (Suppl 13) (2020) 394. 

- [417] H. Eslami Manoochehri, M. Nourani, Drug-target interaction prediction using semi-bipartite graph model and deep learning, BMC Bioinformatics 21 (2020) 1–16. 

- [418] T. Zhao, Y. Hu, L.R. Valsdottir, T. Zang, J. Peng, Identifying drug–target interactions based on graph convolutional network and deep neural network, Brief. Bioinform. 22 (2) (2021) 2141–2150. 

- [419] J. Peng, Y. Wang, J. Guan, J. Li, R. Han, J. Hao, Z. Wei, X. Shang, An end-to-end heterogeneous graph representation learning-based framework for drug–target interaction prediction, Brief. Bioinform. 22 (5) (2021) bbaa430. 

- [420] S. Wang, Z. Du, M. Ding, A. Rodriguez-Paton, T. Song, Kg-dti: a knowledge graph based deep learning method for drug-target interaction predictions and alzheimer’s disease drug repositions, Appl. Intell. 52 (1) (2022) 846–857. 

- [421] A. Dehghan, P. Razzaghi, K. Abbasi, S. Gharaghani, Tripletmultidti: multimodal representation learning in drug-target interaction prediction with triplet loss function, Expert Syst. Appl. 232 (2023) 120754. 

- [422] F. Rafiei, H. Zeraati, K. Abbasi, J.B. Ghasemi, M. Parsaeian, A. MasoudiNejad, Deeptrasynergy: drug combinations using multimodal deep learning with transformers, Bioinformatics 39 (8) (2023) btad438. 

- [423] Y. Yuan, Y. Zhang, X. Meng, Z. Liu, B. Wang, R. Miao, R. Zhang, W. Su, L. Liu, Edc-dti: an end-to-end deep collaborative learning model based on multiple information for drug-target interactions prediction, J. Mol. Graph. Model. 122 (2023) 108498. 

- [424] Y. Zhang, Y. Wang, C. Wu, L. Zhan, A. Wang, C. Cheng, J. Zhao, W. Zhang, J. Chen, P. Li, Drug–target interaction prediction by integrating heterogeneous information with mutual attention network, BMC Bioinformatics 25 (1) (2024) 361. 

- [425] E. Zixuan, G. Qiao, G. Wang, Y. Li, Gsl-dti: Graph structure learning network for drug-target interaction prediction, Methods 223 (2024) 136–145. 

- [426] B. Zhang, D. Niu, L. Zhang, Q. Zhang, Z. Li, Msh-dti: multi-graph convolution with self-supervised embedding and heterogeneous aggregation for drug-target interaction prediction, BMC Bioinformatics 25 (1) (2024) 275. 

- [427] J. Wei, L. Lu, T. Shen, Predicting drug–protein interactions by preserving the graph information of multi source data, BMC Bioinformatics 25 (1) (2024) 10. 

- [428] A. Dehghan, K. Abbasi, P. Razzaghi, H. Banadkuki, S. Gharaghani, Ccl-dti: contributing the contrastive loss in drug–target interaction prediction, BMC Bioinformatics 25 (1) (2024) 48. 

- [429] M.I. Davis, J.P. Hunt, S. Herrgard, P. Ciceri, L.M. Wodicka, G. Pallares, M. Hocker, D.K. Treiber, P.P. Zarrinkar, Comprehensive analysis of kinase inhibitor selectivity, Nature Biotechnol. 29 (11) (2011) 1046–1051. 

- [430] J. Tang, A. Szwajda, S. Shakyawar, T. Xu, P. Hintsanen, K. Wennerberg, T. Aittokallio, Making sense of large-scale kinase inhibitor bioactivity data sets: a comparative and integrative analysis, J. Chem. Inf. Model. 54 (3) (2014) 735–743. 

- [431] R. Wang, X. Fang, Y. Lu, C.-Y. Yang, S. Wang, The pdbbind database: methodologies and updates, J. Med. Chem. 48 (12) (2005) 4111–4119. 

- [432] T. Liu, Y. Lin, X. Wen, R.N. Jorissen, M.K. Gilson, Bindingdb: a webaccessible database of experimentally determined protein-ligand binding affinities, Nucleic Acids Res. 35 (suppl_1) (2007) D198–D201. 

- [433] J.T. Metz, E.F. Johnson, N.B. Soni, P.J. Merta, L. Kifle, P.J. Hajduk, Navigating the kinome, Nat. Chem. Biol. 7 (4) (2011) 200–202. 

- [434] H. Liu, J. Sun, J. Guan, J. Zheng, S. Zhou, Improving compound–protein interaction prediction by building up highly credible negative samples, Bioinformatics 31 (12) (2015) i221–i229. 

- [435] R. Judson, Us epa–toxcast and the tox21 program: Perspectives, Toxicol. Lett. 211 (2012) S2. 

- [436] M.M. Mysinger, M. Carchia, J.J. Irwin, B.K. Shoichet, Directory of useful decoys, enhanced (dud-e): better ligands and decoys for better benchmarking, J. Med. Chem. 55 (14) (2012) 6582–6594. 

- [437] J. Tang, B. Ravikumar, Z. Alam, A. Rebane, M. Vähä-Koskela, G. Peddinti, A.J. van Adrichem, J. Wakkinen, A. Jaiswal, E. Karjalainen, et al., Drug target commons: a community effort to build a consensus knowledge base for drug-target interactions, Cell Chem. Biol. 25 (2) (2018) 224–229. 

- [438] T. Keshava Prasad, R. Goel, K. Kandasamy, S. Keerthikumar, S. Kumar, S. Mathivanan, D. Telikicherla, R. Raju, B. Shafreen, A. Venugopal, et al., Human protein reference database—2009 update, Nucleic Acids Res. 37 (suppl_1) (2009) D767–D772. 

- [439] M. Kuhn, I. Letunic, L.J. Jensen, P. Bork, The sider database of drugs and side effects, Nucleic Acids Res. 44 (D1) (2016) D1075–D1079. 

- [440] A.P. Davis, C.J. Grondin, R.J. Johnson, D. Sciaky, R. McMorran, J. Wiegers, T.C. Wiegers, C.J. Mattingly, The comparative toxicogenomics database: update 2019, Nucleic Acids Res. 47 (D1) (2019) D948–D954. 

- [441] Uniprot: the universal protein knowledgebase, Nucleic Acids Res. 45 (D1) (2017) D158–D169. 

- [442] B.E. Suzek, Y. Wang, H. Huang, P.B. McGarvey, C.H. Wu, U. Consortium, Uniref clusters: a comprehensive and scalable alternative for improving sequence similarity searches, Bioinformatics 31 (6) (2015) 926–932. 

- [443] H.M. Berman, J. Westbrook, Z. Feng, G. Gilliland, T.N. Bhat, H. Weissig, I.N. Shindyalov, P.E. Bourne, The protein data bank, Nucleic Acids Res. 28 (1) (2000) 235–242. 

- [444] M. Kuhn, C. von Mering, M. Campillos, L.J. Jensen, P. Bork, Stitch: interaction networks of chemicals and proteins, Nucleic Acids Res. 36 (suppl_1) (2007) D684–D688. 

- [445] T. Sterling, J.J. Irwin, Zinc15: A free database of commercially available compounds for virtual screening, 2015, http://zinc15.docking.org/. 

- [446] Y. Li, L. Han, Z. Liu, R. Wang, Comparative assessment of scoring functions on an updated benchmark: 2. evaluation methods and general results, J. Chem. Inf. Model. 54 (6) (2014) 1717–1736. 

## _A. Vefghi et al._ 

- [447] M. Su, Q. Yang, Y. Du, G. Feng, Z. Liu, Y. Li, R. Wang, Comparative assessment of scoring functions: the casf-2016 update, J. Chem. Inf. Model. 59 (2) (2018) 895–913. 

- [448] M. Zitnik, R. Sosic, J. Leskovec, Biosnap datasets: Stanford biomedical network dataset collection, 2018, http://snap.stanford.edu/biodata. 

- . 

- [449] W.K. Chan, H. Zhang, J. Yang, J.R. Brender, J. Hur, A. Özgür, Y. Zhang, Glass: a comprehensive database for experimentally validated gpcr-ligand associations, Bioinformatics 31 (18) (2015) 3035–3042. 

- [450] R.Z. Cer, U. Mudunuri, R. Stephens, F.J. Lebeda, Ic 50-to-k i: a web-based tool for converting ic 50 to k i values for inhibitors of enzyme activity and ligand binding, Nucleic Acids Res. 37 (suppl_2) (2009) W441–W445. 

- [451] A.L. Lehninger, D.L. Nelson, M.M. Cox, Lehninger Principles of Biochemistry, Macmillan, 2005. 

- [452] K. Roy, P. Chakraborty, I. Mitra, P.K. Ojha, S. Kar, R.N. Das, Some case studies on application of ‘‘rm2’’ metrics for judging quality of quantitative structure–activity relationship predictions: emphasis on scaling of response data, J. Comput. Chem. 34 (12) (2013) 1071–1082. 

- [453] H. Kurata, S. Tsukiyama, Ican: interpretable cross-attention network for identifying drug and target protein interactions, PLoS One 17 (10) (2022) 

   - e0276609. 

- [454] N. Yousefi, M. Yazdani-Jahromi, A. Tayebi, E. Kolanthai, C.J. Neal, T. Banerjee, A. Gosai, G. Balasubramanian, S. Seal, O.O. Garibay, Bindingsiteaugmenteddta: Enabling a next-generation pipeline for interpretable prediction models in drug-repurposing, 2022, http://dx.doi.org/10.1101/2022. 08.30.505897, bioRxiv. arXiv:https://www.biorxiv.org/content/early/2022/08/ 30/2022.08.30.505897.full.pdf, URL https://www.biorxiv.org/content/early/ 2022/08/30/2022.08.30.505897. 

- . 

- [455] X. Ru, Q. Zou, C. Lin, Optimization of drug–target affinity prediction methods through feature processing schemes, Bioinformatics 39 (11) (2023) btad615. 

- [456] C. Lin, S. Ni, Y. Liang, X. Zeng, X. Liu, Learning to predict drug target interaction from missing not at random labels, IEEE Trans. Nanobiosci. 18 (3) (2019) 353–359. 

- [457] M.M. Sharifabad, R. Sheikhpour, S. Gharaghani, Drug-target interaction prediction using reliable negative samples and effective feature selection methods, J. Pharmacol. Toxicol. Methods 116 (2022) 107191. 

- [458] J. Chen, L. Zhang, K. Cheng, B. Jin, X. Lu, C. Che, Predicting drug-target interaction via self-supervised learning, IEEE/ACM Trans. Comput. Biol. Bioinform. 20 (5) (2022) 2781–2789. 

- [459] F. Cheng, C. Liu, J. Jiang, W. Lu, W. Li, G. Liu, W. Zhou, J. Huang, Y. Tang, Prediction of drug-target interactions and drug repositioning via network-based inference, PLoS Comput. Biol. 8 (5) (2012) e1002503. 

- [460] F. Wan, J. Zeng, Deep learning with feature embedding for compound-protein interaction prediction, 2016, Biorxiv 086033. 

