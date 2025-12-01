# Predicting adverse drug reactions in oncology: A critical review of machine learning approaches and future directions

**Results in Engineering 27 (2025) 106002**
*Available online 1 July 2025*

**Authors:**
Abid Yahya $^a$, Phatsimo Lobelo $^a$, Afiya Eram $^{b,*}$, Sana Althaf Hussain $^c$, Irfan Anjum Badruddin $^d$, Lory Liza D. Bulay-og $^e$, Dionel O. Albina $^e$

*   $^a$ Department of Electrical and Communications Systems Engineering, Botswana International University of Science and Technology, Botswana
*   $^b$ Department of Conservative Dentistry Endodontics, Manipal College of Dental Sciences, Manipal Academy of Higher Education, Manipal 576104, India
*   $^c$ Department of General Surgery, Hamdard Institute of Medical Sciences and Research, New Delhi-110062, India
*   $^d$ Department of Mechanical Engineering, College of Engineering, King Khalid University, Abha 61421, Saudi Arabia
*   $^e$ Department of Electrical Engineering, University of Science & Technology of Southern Philippines, Cagayan de Oro City, 9000, Philippines

$^∗$ **Corresponding author:** afiya.eram@manipal.edu (A. Eram)

---

### Abstract

Because of polypharmacy and complicated treatment protocols, adverse drug reactions (ADRs) continue to be a major problem in oncology and frequently lead to serious clinical complications. Recent developments in the use of artificial intelligence (AI) and machine learning (ML) for ADR prediction in anticancer therapy are critically assessed in this review. We go over a variety of methods for utilizing both structured and unstructured clinical data, such as supervised, unsupervised, and deep learning models in addition to natural language processing (NLP) strategies. Strong performance has been demonstrated by ensemble techniques like Random Forest and Gradient Boosting, while deep neural networks allow for sophisticated feature extraction, albeit with interpretability issues. We highlight new integrative techniques based on current literature trends, such as integrating demographic information, treatment history, and physiological signals with CNN-based models and SHAP-based.

**Keywords:** Adverse drug reactions (ADRs), Machine learning, Cancer therapy, Pharmacovigilance, Deep learning, Supervised learning, Clinical decision support, Natural language processing (NLP), Biomedical informatics, Oncology

---

## 1. Introduction

The growing utilization of more intricate anticancer regimens has amplified the demand for strong predictive models that have the capability to foresee adverse drug reactions (ADRs) prior to their jeopardization of patient safety or treatment outcomes. This review discusses the role of machine learning (ML) in the prediction of ADRs in oncology, based on the considerable toxicities of chemotherapeutic and targeted therapies. ADRs not only disrupt treatment continuity but can also result in severe morbidity, and hence their early detection and proactive management strategies are crucial. Specifically, we discuss the current status of ML applications—ranging from supervised methods such as decision trees (DT), support vector machines (SVM), and ensemble algorithms; unsupervised techniques such as k-means clustering; deep learning models; and text-mining or natural language processing (NLP) tools—for ADR prediction.

In addition, we discuss pharmacovigilance systems for long-term safety surveillance. The review’s emphasis is on identifying methodological advancements, pragmatic limitations, and research gaps in the existing literature. We also highlight the importance of including patient-level features, such as physiological measures (e.g., SpO$_2$, heart rate) and demographic data, to enhance prediction accuracy and clinical usefulness. Comparing their workflow, effectiveness, and interpretability, we seek to lay the foundations for a more sophisticated, personalized ML platform for ADR prediction in cancer therapy, and thus improved patient outcomes and efficiency of healthcare systems.

The increased clinical complexity of oncology treatment, combined with the high incidence rate of toxicities due to treatment, stresses the urgent need for predictive models capable of predicting cancer patients’ ADRs. Because chemotherapy and targeted therapy drugs typically present low therapeutic windows, unexpected ADRs risk undermining the effectiveness of therapy, reducing patient compliance, and causing massive morbidity and health impact. Consequently, machine learning (ML) has emerged as a transformative tool, capable of finding complex, non-linear relationships in high-dimensional biomedical data [1]. Such prospects have led to the development of models that can predict ADRs from data derived from electronic health records, drug pharmacodynamics, patient-specific biomarkers, and treatment history [2–4].

Although initial studies have primarily centered on predictive performance gains—achieved through accuracy, sensitivity, and area under the curve (AUC)—most are deficient in clinical interpretability, reproducibility, and utility for real-world workstreams [5–7]. The more recent literature demonstrates the capacity of a variety of ML methods, from ensemble and semi-supervised methods, to enhance ADR detection. For example, studies by Kim et al. [8], Ho et al. [9], Xiao et al. [10], and Liu et al. [11] have determined that the utilization of real-world data and combining labeled and unlabeled sources increase robustness when dealing with predictive modeling. Data imbalance issues, sparse annotation, and external validation shortage remain ever-present and limit model generalizability across clinical settings. For example, Xiao et al. [10] showed that by learning latent clinical representations, integrating unlabeled electronic health record (EHR) data into a semi-supervised neural network improved model generalizability and captured uncommon or underreported ADR patterns. This is especially helpful in oncology, where labeled datasets are more scarce.

Notably, Ponraj and Charles [12] explored the use of artificial neural networks and random forest classifiers in drug discovery and ADR prediction with promising predictive performance from biological data. Nonetheless, the absence of external clinical validation and limited focus on model transparency lowers the generalizability of their findings to clinical translation. Likewise, Agbonkhese [13] employed classification algorithms for drug response prediction based on prescription patterns without properly addressing overfitting risk or false positives—key concerns in clinical decision support systems. At the same time, Chen [14] confirmed the predictive ability of ML approaches for ADRs but lacked comparative metrics against existing pharmacovigilance practices.

Together, the current body of work validates the promise of ML for ADR prediction enhancement but illustrates significant gaps in interpretability, validation, and integration of multi-modal patient data. The resolution of these gaps is critical to creating robust, personalized models capable of informing oncological practice and improving treatment safety.

Adverse drug reactions (ADRs) are a persistent challenge throughout the drug development pipeline. Although pre-clinical and clinical trials are designed to evaluate the safety and effectiveness of new treatments, they are inherently constrained by their reliance on relatively small, controlled patient populations and restricted follow-up periods [15,16]. These constraints guarantee that many ADRs—particularly those that are rare, delayed, or population-specific—will not be identified until after regulatory approval and broader population use.

To compensate for this limitation, the safety of approved medicines is closely monitored by post-marketing pharmacovigilance systems [17,18]. These systems are necessary for the identification of ADRs that manifest over time due to cumulative exposure, long-term treatment effects, or interactions with other medications. In some cases, these ADRs may not manifest until many years or decades after a medicine has been marketed [16]. Thus, ongoing surveillance is required both to ensure patient safety and to inform dynamic, data-driven risk mitigation strategies.

**Table 1** summarizes anticancer drugs in common use and their associated adverse drug reactions (ADRs). The drugs indicated—cyclophosphamide, oxaliplatin, paclitaxel, carboplatin, capecitabine, cisplatin, and doxorubicin—are utilized across numerous cancer types and have well-established toxicity profiles. By clustering each agent’s most commonly reported ADRs, the table emphasizes the clinical importance of proactive toxicity monitoring and depicts the variety and intensity of side effects that must be dealt with in the course of cancer treatment.

### Table 1
**Summary of Common ADRs in Frequently Used Anticancer Drugs (Adapted from Sunny et al., 2017 [19]).**

| Anticancer Drug | Common Adverse Drug Reactions (ADRs) |
| :--- | :--- |
| **Cyclophosphamide** | Fatigue, GI disturbances (nausea, vomiting, diarrhea), hematologic toxicity (neutropenia, anemia), mucositis, anorexia, fever |
| **Oxaliplatin** | Hematologic toxicity, GI symptoms, peripheral neuropathy, mucositis, anorexia, fever |
| **Paclitaxel** | Fatigue, hematologic effects, neuropathy, GI symptoms, alopecia, rash, muscle/back pain, sinus tachycardia |
| **Carboplatin** | Myelosuppression, GI disturbances, alopecia, rash, peripheral neuropathy, myalgia |
| **Capecitabine** | GI toxicity, myelosuppression, fatigue, mucositis, skin reactions, fever |
| **Cisplatin** | Nausea, vomiting, nephrotoxicity (dysuria), hematologic toxicity, hypokalemia, muscle pain, alopecia, dyspnea |
| **Doxorubicin** | Mucositis, fatigue, myelosuppression, alopecia, nausea, cardiac effects (sinus tachycardia), dermatologic changes |

*Note: This table’s adverse drug reactions (ADRs) are taken from Sunny et al. (2017) [19]. To guarantee consistency and readability within the framework of this review, the adaptation entails choosing representative medications that are frequently used in oncology as well as summarizing and rewording ADR descriptions.*

## 2. Clinical implication and predictive modeling of ADRs in oncology

Adverse drug reactions (ADRs) are a key hindrance to effective cancer therapy, particularly with the introduction of targeted therapies and immunotherapies. Even as they augment oncologic benefits, these novel regimens have been associated with an increased frequency of complex and often severe ADRs [20–22]. Effective pharmacovigilance mechanisms are therefore important to track, report, and manage these toxicities [23–27]. However, the traditional reliance on passive reporting systems will result in underreporting, particularly in patients who have undergone treatment through oral therapies with fewer clinical contact points [28]. This proves the need for active predictive models and data-driven solutions.

Recent research has indicated that predictive modeling can potentially be critical in early detection of ADRs, enhancing patients’ quality of life and clinical outcomes. Monestime et al. [28] noted that the integration of real-world evidence into risk assessment tools allowed for the early identification of patients at risk, facilitating timely therapeutic adjustment. Javaid et al. [29] also emphasize the clinical applicability of ML algorithms in tailoring treatment plans through the prediction of individualized ADR risk profiles.

Advances in molecular biology have also helped predict ADR by determining genetic and epigenetic biomarkers—like long non-coding RNAs—linked to drug resistance and toxicity [30–33]. When integrated into predictive models, these molecular factors enable more precise therapy personalization. For example, Imai et al. [34] reported that artificial neural networks (ANNs) achieved 85% accuracy in predicting chemotherapy-induced ADRs upon training on multi-omics data. Bharatiya et al. [35] and Ben Youssef et al. [36] later demonstrated that machine learning could effectively identify at-risk cohorts using complex clinical and genomic information.

Yet, while the majority of models are highly accurate, they typically operate as ‘black boxes’ with low interpretability—preventing them from being used in clinical practice. Additionally, there are extremely few studies that conduct external validation, and there are numerous of which utilize small, institution-specific datasets. Bellanca et al. [37] highlighted incidence differences by ADR type of cancer and by treatment modality but did not assess generalizability of models between settings or populations. Moreover, performance metrics such as sensitivity, specificity, and false positives are not consistently reported, such that it becomes challenging to make critical comparisons across models.

**Fig. 1.** Conceptual representation of factors influencing ADR prediction in oncology.
*(Note: Diagram illustrates interaction between Chemotherapy Drugs, Drug-Drug Interactions, and Patient-Specific Factors (Genomics, Vitals) leading to ADR Risk.)*

As the Fig. 1 shows, the ADR prediction is built upon an interplay between factors that are unique to patients, treatment protocols, and computational model approaches. Prior to classification, we employ intermediate fusion by merging latent features from CNN/LSTM, NLP, and structured data. During training, the "Optimize Loss, Sensitivity, Specificity" loop is used to match predictions with clinical priorities through threshold tuning or composite objectives.

### 2.1. Strategies for ADR prediction

#### 2.1.1. Pharmacovigilance
Pharmacovigilance (PV) is one of the pillars of monitoring drug safety post-marketing. The World Health Organization (WHO) defines PV as “the science and activities related to the collection, assessment, and prevention of adverse effects or any other undesired effect produced by a drug” [38]. PV has conventionally relied on spontaneous reporting systems, clinical case reports, and regulatory databases. While these are the foundations of PV, they are presently besieged by their inability to predict proactively ADRs.

One of the inherent limitations of traditional PV is its reactive aspect. Most of the reports come after the occurrence of the undesirable event, when opportunities for prompt intervention are being lost. Underreporting is still a ubiquitous issue—most notably in low-resource settings and among groups with poor access to healthcare or limited digital literacy. Besides, the voluntary reporting aspect introduces a large bias towards well-known or significant ADRs, leaving more subtle or emerging patterns undetected [39,40]. The data generated are generally sparse, lagged, and non-standardized, which diminishes their utility for predictive model construction.

Li et al. [39] gave a comprehensive review of PV systems across Europe, the USA, and China, mentioning lifecycle monitoring in particular, targeting special groups such as children, the elderly, and pregnant women. The authors acknowledged that the systems are generally descriptive, though, and lack predictive with analysis ability. Similarly, Baldo et al. [40] drew attention to PV’s significance in oncology but not operationalizing collected data for future risk stratification or in machine learning initiatives.

Recent discussion has begun examining how PV has evolved towards a yet smarter, adaptive system. Tadge et al. and MedText [41,42] suggest that artificial intelligence (AI) and real-world evidence (RWE) can reframe PV from historic surveillance to prospective prediction of risk. These new methods provide more sensitive signal detection and pattern recognition but introduce new challenges too. The majority of AI-assisted PV tools are black boxes (i.e., opaque), and their accuracy is sensitive to completeness and quality of data.

In the regulatory, academic, and industrial sectors, a number of AI-assisted pharmacovigilance (PV) systems are presently in pilot or limited use. To help with signal detection from claims and EHR data, for example, the U.S. FDA’s *Sentinel System* uses machine learning models within its distributed data network. Although its internal workings are still unknown, the World Health Organization’s *VigiBase* has integrated a ranking algorithm called *VigiRank* that uses artificial intelligence (AI) to prioritize case reports based on factors like report completeness and geographical distribution. NLP is used by academic projects like *MedWatcher Social*, which was created with FDA assistance, to extract ADR signals from social media data.

### 2.2. Supervised machine learning (ML) approaches to ADR prediction

The most important machine learning algorithms that shall be employed in this study for comparison are decision trees, support vector machines (SVM), ensemble methods, deep learning-convolutional neural networks and artificial neural networks along with k-means clustering for unsupervised. Additionally, text-mining and natural language processing (NLP) shall also be employed.

Supervised learning is a type of machine learning course that acquires a mapping function from input feature to predetermined output labels by learning labeled training data [43]. Supervised models rely on external supervision within annotated datasets in a bid to reduce prediction error and improve performance in an iterative process [44,45].

#### 2.2.1. Decision trees
Decision trees are intuitive and interpretable machine learning models that represent decisions as a hierarchy, where each node corresponds to some feature split [43,44,49]. The models explicitly learn decision rules from training data, such that simple classification or regression is enabled. They have also been applied effectively in the prediction of ADR; for instance, Hammann et al. developed a model based on compounds’ chemical and structural properties with precision between 78.9% and 90.2% in the prediction of potential ADRs [50–52]. Despite these advantages, decision trees are vulnerable to overfitting especially when used on small or noisy datasets and are sensitive to minor data distributional shifts.

#### 2.2.2. Support vector machines (SVMs)
SVMs are supervised machine learning algorithms that attempt to identify an optimal hyperplane in a high dimensional feature space that maximally separates data points belonging to different classes [12,44]. The learning procedure involves solving a convex optimization problem to minimize structural risk, thereby enhancing model generalizability. Through the application of kernel functions i.e., radial basis function (RBF), polynomial, or sigmoid—SVMs can effectively transform non-linearly separable data into higher-dimensional spaces for linear separation [53,54]. These attributes make SVMs ideally suited for biomedical applications involving noisy, sparse, or high-dimensional data such as gene expression matrices or ADR monitoring reports [55]. Yaseen et al. [56] employed SVMs to predict drug-target interactions (DTIs) at accuracy 93.76% and AUC of 0.753 ± 0.006.

In oncology pharmacovigilance, where both treatment complexity and patient heterogeneity are present in noisy datasets, SVMs can prove to be especially helpful in ADR prediction since SVMs are resistant to overfitting and can model interactions of high dimensionality. However, SVMs possess quadratic training complexity relative to dataset size and are therefore computationally expensive for large-scale ADR monitoring.

#### 2.2.3. Random forests
Random forests are ensemble methods that enhance prediction performance by aggregating the output of many decision trees, each learned from different bootstrap samples with randomly selected feature subsets [57]. This design reduces model variance and overfitting—common issues for single decision trees—by promoting diversity between base learners.

Random Forests have been employed in oncology pharmacovigilance to predict complicated drug-event interactions. As an example, Ietswaart et al. [58] developed a Random Forest classifier to predict ADRs in various drugs with high generalization performance on a test collection of drugs left out from the training phase. The study highlighted the algorithm’s ability to identify significant, not before interpreted drug-ADR associations.

#### 2.2.4. Gradient boosting machines (GBMs)
GBMs are ensemble learning algorithms that construct sequentially an orderly series of shallow decision trees, with each tree individually trained to predict the residuals of the preceding tree. Through gradient descent minimization of a differentiable loss function, GBMs make increasingly more accurate predictions at each step, enabling solid performance on challenging, non-linear classification tasks [59].

For instance, in Zhao et al.’s research, a GBM-based ADR predictive model from electronic health records was proposed. The model achieved an AUC of 0.89 and outperformed logistic regression as well as traditional decision tree methods. This indicates the power of the model to pick up subtle risk signals in the presence of high-dimensional clinical data.

#### 2.2.5. AdaBoost (adaptive boosting)
AdaBoost is a comparatively ancient but extremely influential boosting algorithm, designed to transform a collection of weak learners, typically shallow decision trees, into a high-performing ensemble classifier. It trains base classifiers sequentially and dynamically rescales sample weights: more weight is assigned to misclassified instances in subsequent rounds, so the model can concentrate more on harder cases to classify.

Hu et al. [60] applied AdaBoost to forecast ADR in a current investigation and achieved superior performance to other ensemble methods, including Gradient Boosting and Bagging. The model achieved area under the curve (AUC) of 0.861, F1-score of 0.837, and precision of 0.812.

**Table 2**
**Comparison of Supervised Machine Learning Models for ADR Prediction.**

| Model | Accuracy | Interpretability | Complexity | Clinical Readiness |
| :--- | :--- | :--- | :--- | :--- |
| Decision Tree | Moderate–High | High | Low | Good |
| SVM | High | Moderate | High | Moderate |
| Random Forest | High | Moderate | Moderate | Good |
| GBM | Very High | Low | High | Moderate |
| AdaBoost | High | Moderate | High | Moderate |

### 2.3. Unsupervised ADR prediction methods

Unsupervised learning involves the process of model training on unlabeled data so that the algorithm identifies patterns, groupings, or structure automatically without pre-existing output labels [44,61,62].

#### 2.3.1. K-means clustering
K-means is a well-known unsupervised method for partitioning data into $k$ non-overlapping clusters based on feature similarity. It starts by initializing cluster centroids and updating them iteratively to minimize intra-cluster variance [44,63,64].

In oncology, Ahmadian et al. [65] applied K-means to electronic health records (EHRs) for clustering patients with similar treatment response and ADR profiles. Despite its advantages, K-means has known limitations. It assumes convex, isotropic clusters and requires the number of clusters $k$ to be prespecified, neither of which may be reconcilable with the underlying structure of clinical data. One of the most important steps in using k-means, especially in pharmacovigilance settings, is estimating the ideal number of clusters ($k$). The *elbow method* is a popular heuristic technique that plots the within-cluster sum of squares (WCSS) to determine the point at which adding more clusters no longer significantly reduces variance. *Silhouette analysis* offers a more robust metric by assessing how well each point fits within its assigned cluster in comparison to others.

#### 2.3.2. Deep learning (DL) in predicting ADRs
DL is a subset of machine learning derived from neural networks that learn to operate on vast amounts of data and comprehend unstructured data as well as generate general observations without the requirement for manual feature extraction [66]. Shuang Li et al. [67] presented a deep learning framework aimed at ADR prediction in new drugs from a binary network-based message passing through the neural network integrating drug expression to all ADR and its feature representation. Jhih-Yuan Huang et al. [68] also proposed a deep learning approach using the Bidirectional Encoder Representations from Transformers (BERT) model.

#### 2.3.3. Convolutional neural networks (CNNs)
CNNs are deep learning-based neural networks that were originally developed for processing image data [69]. Li et al. [70] employed a CNN model to predict ADRs and obtained improved performance over other baseline models. The CNN attained an accuracy rate of 91.4% and AUC of 0.88, representing strong prediction capability and credibility in a well-organized drug-response dataset.

#### 2.3.4. Artificial neural networks (ANNs)
ANNs are computational models inspired by the structure and function of the biological brain [71]. Through iterative training using algorithms like backpropagation and stochastic gradient descent, ANNs adjust their internal parameters based on error feedback to minimize prediction loss and optimize performance [72]. For example, Zhang et al. [73] demonstrated the application of ANNs in automating medical image analysis.

### 2.4. Natural language processing (NLP) and text mining

#### 2.4.1. Text mining and NLP for oncology ADR prediction
Text mining and Natural Language Processing (NLP) have become vital pharmacovigilance tools with a particular application in enhancing adverse drug reaction (ADR) prediction in oncology. These technologies facilitate the extraction of clinically useful information from large amounts of unstructured data sources such as EHRs, physician notes, and patient narratives normally inaccessible to traditional structured-data models [74].

Datta et al. [75] developed a framework to extract cancer-related biomarkers and prognostic variables from free-text surgical pathology reports. Wang et al. [76] utilized an NLP system for extracting disease stage, histological subtype, and treatment modalities. Houssein et al. [77] emphasized the necessity of NLP for the extraction of pharmacological patterns and ADR events from EHRs in complex treatment regimes. Fig. 2 illustrates natural language processing that enables ADR signal extraction from unstructured sources through a pipeline that includes multiple steps of preprocessing, named entity recognition, and classification.

**Fig. 2.** Illustrative pipeline for ADR extraction from clinical notes and social media using NLP.
*(Pipeline steps: Text Data/Clinical Notes/Social Media $\to$ Preprocessing $\to$ Tokenization $\to$ Named Entity Recognition $\to$ Feature Extraction $\to$ ADR Detection / Classification)*

## 3. Limitations and challenges of contemporary approaches in ADR prediction

### 3.1. Limitations of traditional pharmacovigilance systems
Traditional PV systems are hampered by severe challenges that downplay their predictive capability. Chief among these is the long-standing issue of under-reporting—stemming from the voluntary nature of patient and healthcare professional ADR reporting [16,78]. Moreover, current PV infrastructures are resource-intensive and reactive rather than proactive.

### 3.2. Supervised machine learning model limitations
Supervised learning algorithms make predictions on new examples by relying on large quantities of labeled training data to learn useful patterns. In oncology pharmacovigilance, however, high-quality, accurately labeled ADR datasets remain in short supply [83]. Interpretability likewise seems to be a critical constraint. Decision trees are less interpretable with increased tree depth. Ensemble methods like random forests and GBMs boost predictive power at the expense of interpretability. SVMs possess quadratic training complexity relative to dataset size.

### 3.3. Challenges in unsupervised ADR modeling
Unsupervised techniques such as K-means are helpful for uncovering latent patterns when labeled data is not available. However, K-means requires the specification of the number of clusters ($k$) beforehand [86,88,89]. Correct specification is difficult when the underlying data distribution is unknown. Furthermore, K-means assumes clusters are convex and isotropic, which is rarely the case in heterogeneous biomedical data.

### 3.4. Limitations of deep learning for the prediction of oncology ADR
Deep learning (DL) models have shown immense potential but have limitations. Maybe the most critical issue is algorithmic bias and injustice. If the data are skewed, DL systems can amplify health inequities [90]. CNNs require extensive annotated datasets. ANNs are susceptible to *catastrophic forgetting*—where new data overwrite old information. Finally, interpretability of DL models remains a fundamental challenge; they function as black boxes.

### 3.5. Limitations of NLP-based ADR signal extraction
One of the key challenges is language inconsistency and ambiguity in unstructured data. Clinical notes include abbreviations, misspelling, and idiosyncratic language, while social media data include informal grammar and sarcasm [74,93–96]. Besides, NLP models trained on the data of a single institution are not generalizable.

## 4. Data infrastructure and challenges in ADR predictive modeling for oncology

Developing accurate and generalizable models for the prediction of adverse drug reactions (ADRs) in oncology depends heavily on the availability and quality of underlying data.

**Table 3**
**Summary of Limitations in ADR Prediction Approaches.**

| Category | Key Limitations | Cited Sources |
| :--- | :--- | :--- |
| Pharmacovigilance | Underreporting, voluntary bias, slow update cycles | Pilipiec et al. (2022), Costa et al. (2023) |
| Supervised ML | Dependent on large, well-labeled datasets; overfitting; limited generalization | Sarker et al. (2015), Imran et al. (2022) |
| Unsupervised ML | Difficulty defining clusters; choice of K; poor clinical interpretability | Yuan et al. (2019), Ikotun et al. (2023) |
| Deep Learning | High data requirement, risk of overfitting, black-box nature | Krichen et al. (2023), Ahmed et al. (2023) |
| NLP/Text Mining | Noisy and unstructured input, contextual ambiguity, domain adaptation issues | Kumar et al. (2016), Khan et al. (2020) |

**Fig. 3.** Data flow for ADR prediction in oncology.
*(Flow: EHR Data / Clinical Trials / PV Reports $\to$ Preprocessing & Harmonization $\to$ ML Models (Supervised, DL, NLP))*

### 4.1. Gaps in the literature
Despite growing interest in machine learning (ML) for the prediction of adverse drug reactions (ADR), certain important gaps in the literature remain to be completely addressed:

1.  **Remote Monitoring and Telemedicine:** How can ML-based ADR prediction systems be adapted to support real-time monitoring and remote delivery of healthcare services?
2.  **Enhancing Robustness of Supervised Learning:** In what ways can existing predictive models be enhanced to mitigate the vulnerabilities introduced by small, noisy, or incorrectly labeled datasets?
3.  **Multimodal Personalization:** How do ML models integrate heterogeneous, patient-specific features such as real-time physiological signals (heart rate, SpO$_2$, body temperature), demographics, and genomic profiles to offer personalized, context-aware ADR predictions?

## 5. Performance comparison of ML algorithms in oncology ADR prediction

A critical comparative evaluation of machine learning models applied in ADR prediction highlights each technique’s strengths, limitations, and performance trade-offs. Fig. 4 summarizes key performance metrics and practical attributes for commonly used models.

**Fig. 4.** Heatmap showing comparative performance and applicability of machine learning models for ADR prediction.
*(See table representation of the heatmap data below)*

**Data Representation of Figure 4 Heatmap (Score 0-1)**

| Model | Accuracy | AUC | F1-Score | Interpretability | Training Time | Clinical Applicability |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| Random Forest | 0.95 | 0.89 | 0.87 | 0.6 | 0.5 | 0.8 |
| SVM | 0.9 | 0.75 | 0.83 | 0.4 | 0.3 | 0.5 |
| CNN | 0.91 | 0.88 | 0.86 | 0.3 | 0.2 | 0.6 |
| ANN | 0.8 | 0.84 | 0.7 | 0.3 | 0.5 | 0.5 |
| GBM | 0.89 | 0.89 | 0.85 | 0.4 | 0.3 | 0.7 |
| AdaBoost | 0.86 | 0.86 | 0.83 | 0.4 | 0.3 | 0.6 |

As seen from the performance data, Random Forest and Gradient Boosting Machines have the best overall accuracy and AUC and are therefore most suitable for structured, high-dimensional ADR datasets [52,58]. Convolutional Neural Networks (CNNs) are also suitable but require a lot more training data and computational resources [70,91].

### 5.1. Integrated framework proposal
This study suggests an enhanced hybrid multimodal framework intended for reliable ADR prediction in oncology patients. The framework, depicted in Fig. 5, incorporates a variety of data sources, such as unstructured clinical notes, imaging data, physiological signals (e.g., SpO$_2$, HR, BP), and structured clinical records. Specialized modules process each data stream: CNNs process image data, transformer-based NLP models process text analytics, and LSTM-based encoders process time-series physiological signals.

**Fig. 5.** Overview of machine learning framework integrating clinical, physiological, textual, and imaging data for ADR prediction in oncology patients.

### 5.2. Chemotherapy regimens and cancer type-specific drug profiles
More insight into drug-cancer pairings is required in order to place ADR prediction into perspective in oncology. Cancers with representative chemotherapy regimens are given in Table 4 and are taken from Wahlang et al. [116].

**Table 4**
**Common Chemotherapeutic Regimens by Cancer Type [116].**

| Chemotherapeutic Agents | Associated Cancer Types |
| :--- | :--- |
| Cyclophosphamide + Doxorubicin + Vincristine + Prednisone | Non-Hodgkin’s Lymphoma (NHL) |
| Paclitaxel + Cisplatin | Cervical Cancer |
| Cisplatin + Cyclophosphamide; Liposomal Doxorubicin; Paclitaxel + Carboplatin | Ovarian Cancer |
| Capecitabine + Oxaliplatin + 5-FU + Leucovorin | Rectal Cancer |
| Oxaliplatin + 5-FU + Leucovorin | Colon Cancer |
| Etoposide + Actinomycin-D + Methotrexate; Cyclophosphamide + Vincristine | Choriocarcinoma |
| Cisplatin + 5-FU; Paclitaxel + Cisplatin | Esophageal Cancer |
| Paclitaxel + Cisplatin; Gemcitabine + Cisplatin | Lung Cancer |
| Capecitabine + Docetaxel + Cisplatin + 5-FU | Stomach Cancer |
| Docetaxel + Carboplatin; Cyclophosphamide + Adriamycin + 5-FU | Breast Cancer |
| Cyclophosphamide + Adriamycin + Vincristine | Ewing’s Sarcoma |

## 6. Discussion

This critique summarizes a decade of machine learning (ML)-based adverse drug reaction (ADR) prediction research in oncology, highlighting methodological strengths but also translational challenges. Multiple supervised models such as Random Forests and Gradient Boosting Machines have repeatedly proved to be top-performing across structured datasets [52,58]. On the other hand, advanced architectures like CNNs and ANNs have robust feature learning ability but come with poor interpretability and heavy computing costs [70,91]. Techniques like SHAP and LIME are evolving into very important tools in explaining black-box models in a more human-centered manner [72,90].

**Fig. 6.** Bar chart comparing key attributes of machine learning models for ADR prediction.

**Table 5**
**Comparison of ML Models in ADR Prediction: Accuracy, Interpretability, and Clinical Readiness.**

| Model | Accuracy Range | Interpretability (0–1) | Clinical Readiness$^\dagger$ |
| :--- | :--- | :--- | :--- |
| Decision Tree (DT) | 70–85% | 0.9 | Good |
| Random Forest (RF) | 78–92% | 0.6 | Good |
| Gradient Boosting (GBM) | 80–94% | 0.4 | Moderate |
| Support Vector Machine (SVM) | 75–90% | 0.3 | Moderate |
| Logistic Regression (LR) | 68–85% | 0.8 | Good |
| Naïve Bayes (NB) | 60–78% | 0.7 | Moderate |
| Convolutional Neural Network (CNN) | 82–95% | 0.2 | Low |
| Recurrent Neural Network (LSTM/GRU) | 80–94% | 0.3 | Low |
| Transformer-based (BERT variants) | 85–96% | 0.3 | Moderate |

## 7. Conclusion and future directions

This review has presented a comprehensive overview of machine learning (ML) techniques as they have been applied to adverse drug reaction (ADR) prediction in oncology. With the heightened use of complex chemotherapeutic regimens and targeted therapies comes the need for robust, personalized models with the ability to predict ADRs and avert harm. While classical supervised models such as decision trees and support vector machines provide interpretability and sufficient accuracy, ensemble methods and deep learning models gain more predictive power at the cost of transparency and computational effort.

We highlighted the emergence of hybrid models that leverage multimodal data sources—including patient demographics, clinical history, physiological signals, and genomic profiles—charting a course toward more dynamic and personalized ADR prediction systems. In addition, explainability tools such as SHAP and LIME are bridging the interpretability gap, making complex models more clinically implementable.

### CRediT authorship contribution statement
**Abid Yahya:** Writing – original draft, Formal analysis, Writing – review & editing, Methodology, Conceptualization, Investigation. **Phatsimo Lobelo:** Formal analysis, Writing – review & editing. **Afiya Eram:** Investigation, Funding acquisition, Writing – review & editing. **Sana Althaf Hussain:** Writing – review & editing, Methodology. **Irfan Anjum Badruddin:** Methodology, Funding acquisition, Writing – review & editing. **Lory Liza D. Bulay-og:** Project administration, Resources. **Dionel O. Albina:** Validation, Writing – review & editing, Resources.

### Declaration of competing interest
The authors declare that they have no known competing financial interests or personal relationships that could have appeared to influence the results and interpretations reported in this study.

### Acknowledgement
The authors acknowledge the support provided by Manipal Academy of Higher Education, Manipal in carrying out this work. The author I.A. Badruddin extends his appreciation to the Deanship of Research and Graduate Studies at King Khalid University for supporting through Large Research Project under RGP.2/460/46.

### Data availability
No data was used for the research described in the article.

### References

[1] L. Zhou, S. Pan, J. Wang, A.V. Vasilakos, Machine learning on big data: opportunities and challenges, Neurocomputing 237 (2017) 350–361.
[2] A. Aliper, S. Plis, A. Artemov, A. Ulloa, P. Mamoshina, A. Zhavoronkov, Deep learning applications for predicting pharmacological properties of drugs and drug repurposing using transcriptomic data, Mol. Pharm. 13 (7) (2016) 2524–2530.
[3] S. Jamal, S. Goyal, A. Shanker, A. Grover, Predicting neurological adverse drug reactions based on biological, chemical and phenotypic properties of drugs using machine learning models, Sci. Rep. 7 (1) (2017) 872.
[4] S. Jamal, W. Ali, P. Nagpal, S. Grover, A. Grover, Computational models for the prediction of adverse cardiovascular drug reactions, J. Transl. Med. 17 (2019) 1–13.
[5] I. Spasic, G. Nenadic, et al., Clinical text data in machine learning: systematic review, JMIR Med. Inform. 8 (3) (2020) e17984.
[6] A.N. Richter, T.M. Khoshgoftaar, A review of statistical and machine learning methods for modeling cancer risk using structured clinical data, Artif. Intell. Med. 90 (2018) 1–14.
[7] O.Y. Al-Jarrah, P.D. Yoo, S. Muhaidat, G.K. Karagiannidis, K. Taha, Efficient machine learning for big data: a review, Big Data Res. 2 (3) (2015) 87–93.
[8] H.R. Kim, M. Sung, J.A. Park, K. Jeong, H.H. Kim, S. Lee, Y.R. Park, Analyzing adverse drug reaction using statistical and machine learning methods: a systematic review, Medicine 101 (25) (2022) e29387.
[9] T.-B. Ho, L. Le, D.T. Thai, S. Taewijit, Data-driven approach to detect and predict adverse drug reactions, Curr. Pharm. Des. 22 (23) (2016) 3498–3526.
[10] C. Xiao, Y. Li, I.M. Baytas, J. Zhou, F. Wang, An mcem framework for drug safety signal detection and combination from heterogeneous real world evidence, Sci. Rep. 8 (1) (2018) 1806.
[11] N. Liu, C.-B. Chen, S. Kumara, Semi-supervised learning algorithm for identifying high-priority drug–drug interactions through adverse event reports, IEEE J. Biomed. Health Inform. 24 (1) (2019) 57–68.
[12] T.E. Ponraj, J. Charles, Investigation of single and multiple mutations prediction using binary classification approach, Intell. Autom. Soft Comput. 36 (1) (2023).
[13] C. Agbonkhese, H.A. Soriyan, K. Mosaku, The efficiency of machine learning algorithms in the prediction of drug reactions in clinical settings, Indian J. Comput. Sci. Eng. 14 (6) (Dec. 2023) 891–901.
[14] A.W. Chen, Predicting adverse drug reaction outcomes with machine learning, Int. J. Commun. Med. Public Health 5 (3) (2018) 901.
[15] C. Ngufor, J. Wojtusiak, J. Pathak, A systematic prediction of adverse drug reactions using pre-clinical drug characteristics and spontaneous reports, in: 2015 International Conference on Healthcare Informatics, IEEE, 2015, pp. 76–81.
[16] P. Pilipiec, M. Liwicki, A. Bota, Using machine learning for pharmacovigilance: a systematic review, Pharmaceutics 14 (2) (2022) 266.
[17] M. Alomar, A.M. Tawfiq, N. Hassan, S. Palaian, Post marketing surveillance of suspected adverse drug reactions through spontaneous reporting: current status, challenges and the future, Ther. Adv. Drug Saf. 11 (2020) 2042098620938595.
[18] G. Gonzalez-Hernandez, M. Krallinger, M. Muñoz, R. Rodriguez-Esteban, Ö. Uzuner, L. Hirschman, Challenges and opportunities for mining adverse drug reactions: perspectives from pharma, regulatory agencies, healthcare providers and consumers, Database 2022 (2022) baac071.
[19] S. Sunny, A. Thampi, N. Shetty, S.K. Babasahib, C. Chacko, et al., Assessment of adverse effects of most commonly prescribed anticancer drugs in a tertiary care teaching hospital, Indian J. Pharm. Pract. 10 (4) (2017).
[20] J.D. Martin, H. Cabral, T. Stylianopoulos, R.K. Jain, Improving cancer immunotherapy using nanomedicines: progress, opportunities and challenges, Nat. Rev., Clin. Oncol. 17 (4) (2020) 251–266.
[21] S. Zhu, T. Zhang, L. Zheng, H. Liu, W. Song, D. Liu, Z. Li, C.-x. Pan, Combination strategies to maximize the benefits of cancer immunotherapy, Int. J. Pediatr. Hematol./oncol. 14 (1) (2021) 156.
[22] T.A. Yap, E.E. Parkes, W. Peng, J.T. Moyers, M.A. Curran, H.A. Tawbi, Development of immunotherapy combination strategies in cancer, Cancer Discov. 11 (6) (2021) 1368–1397.
[23] P. Inácio, A. Cavaco, M. Airaksinen, The value of patient reporting to the pharmacovigilance system: a systematic review, Br. J. Clin. Pharmacol. 83 (2) (2017) 227–246.
[24] J. Pant, H. Marwah, R. Singh, S. Hazra, An overview of world-wide master key for drug safety monitoring (pharmacovigilance) and its role in India, J. Pharamacovigil 9 (2021) 325.
[25] V.P. Londhe, R. Chanshetti, S. Dhole, Pharmacovigilance: past, present and future, Asian J. Pharm. Clin. Res. 14 (2) (2024) 175–182.
[26] A. Santoro, G. Genov, A. Spooner, J. Raine, P. Arlett, Promoting and protecting public health: how the European Union pharmacovigilance system works, Drug Safety 40 (2017) 855–869.
[27] P. Agrawal, V. Kushwaha, S. Siddiqui, N.F. Khan, M. Tripathi, History of pharmacovigilance and drug safety, World J. Pharm. Res. 12 (2022) 575–586.
[28] S. Monestime, R. Page, W.M. Jordan, S. Aryal, Prevalence and predictors of patients reporting adverse drug reactions to health care providers during oral targeted cancer treatment, J. Am. Pharm. Assoc. 61 (1) (2021) 53–59.
[29] M. Javaid, A. Haleem, R.P. Singh, R. Suman, S. Rab, Significance of machine learning in healthcare: features, pillars and applications, Int. J. Intell. Netw. 3 (2022) 58–73.
[30] X. Zhou, X. Ao, Z. Jia, Y. Li, S. Kuang, C. Du, J. Zhang, J. Wang, Y. Liu, Non-coding rna in cancer drug resistance: underlying mechanisms and clinical applications, Front. Oncol. 12 (2022) 951864.
[31] V. Das, J. Kalita, M. Pal, Predictive and prognostic biomarkers in colorectal cancer: a systematic review of recent advances and challenges, Biomed. Pharmacother. 87 (2017) 8–19.
[32] E. Koncina, S. Haan, S. Rauh, E. Letellier, Prognostic and predictive molecular biomarkers for colorectal cancer: updates and challenges, Cancers 12 (2) (2020) 319.
[33] G. Goel, Molecular characterization and biomarker identification in colorectal cancer: toward realization of the precision medicine dream, Cancer Manag. Res. (2018) 5895–5908.
[34] S. Imai, Y. Takekuma, H. Kashiwagi, T. Miyai, M. Kobayashi, K. Iseki, M. Sugawara, Validation of the usefulness of artificial neural networks for risk prediction of adverse drug reactions used for individual patients in clinical practice, PLoS ONE 15 (7) (2020) e0236789.
[35] J.P. Bharadiya, Machine learning and ai in business intelligence: trends and opportunities, Int. J. Comput. 48 (1) (2023) 123–134.
[36] D. Ben-Israel, W.B. Jacobs, S. Casha, S. Lang, W.H.A. Ryu, M. de Lotbiniere-Bassett, D.W. Cadotte, The impact of machine learning on patient care: a systematic review, Artif. Intell. Med. 103 (2020) 101785.
[37] C.M. Bellanca, E. Augello, A.F. Cantone, R. Di Mauro, G.A. Attaguile, V. Di Giovanni, G.A. Condorelli, G. Di Benedetto, G. Cantarella, R. Bernardini, Insight into risk factors, pharmacogenetics/genomics, and management of adverse drug reactions in elderly: a narrative review, Pharmaceuticals 16 (11) (2023) 1542.
[38] W.H. Organization, Pharmacovigilance, https://www.who.int/teams/regulation-prequalification/regulation-and-safety/pharmacovigilance, 2024. (Accessed 12 October 2024).
[39] Y. Li, Y. Wu, T. Jiang, H. Xing, J. Xu, C. Li, Y. Liu, Opportunities and challenges of pharmacovigilance in special populations: a narrative review of the literature, Ther. Adv. Drug Saf. 14 (2023) 20420986231200746.
[40] P. Baldo, G. Fornasier, L. Ciolfi, I. Sartor, S. Francescon, Pharmacovigilance in oncology, Int. J. Clin. Pharm. 40 (2018) 832–841.
[41] S. Tadge, M. Gambhire, A. Kulkarni, A Narrative Review on Adverse Drug Reactions Reporting: Current Practices and Challenges, 2023.
[42] M. Publications, A Narrative Review on Adverse Drug Reactions Reporting: Current Practices and Challenges, MedText Publications, 2023.
[43] V. Nasteski, An overview of the supervised machine learning methods, Horizons B 4 (51–62) (2017) 56.
[44] B. Mahesh, Machine learning algorithms-a review, Int. J. Sci. Res. 9 (1) (2020) 381–386.
[45] M. Praveena, V. Jaiganesh, A literature review on supervised machine learning algorithms and boosting process, Int. J. Comput. Appl. 169 (8) (2017) 32–35.
[46] S. Chauhan, E. Marcharla, S. Hariharan, S. Vinayagam, T. Sundaram, S. Priya, Swamynathan, Insights into the molecular mechanisms and nanoparticle-based therapies for gastric cancer: a review, Results Eng. 25 (2025) 101324.
[47] U. Vignesh, R. Parvathi, K. Gokul Ram, Ensemble deep learning model for protein secondary structure prediction using nlp metrics and explainable ai, Results Eng. 24 (2024) 101687.
[48] S. Inayathullah, R. Buddala, Review of machine learning applications in additive manufacturing, Results Eng. 25 (2025) 103676.
[49] B. Gupta, A. Rawat, A. Jain, A. Arora, N. Dhami, Analysis of various decision tree algorithms for classification in data mining, Int. J. Comput. Appl. 163 (8) (2017) 15–19.
[50] F. Hammann, J. Drewe, Decision tree models for data mining in hit discovery, Expert Opin. Drug Discov. 7 (4) (2012) 341–352.
[51] J. Wei, L. Cheng, P. Han, Y. Zhu, W. Huang, Decision tree-based data stratification method for the minimization of the masking effect in adverse drug reaction signal detection, Appl. Sci. 11 (23) (2021) 11380.
[52] X.-W. Wu, J.-Y. Zhang, H. Chang, X.-W. Song, Y.-L. Wen, E.-W. Long, R.-S. Tong, Develop an adr prediction system of Chinese herbal injections containing panax notoginseng saponin: a nested case–control study using machine learning, BMJ Open 12 (9) (2022) e061457.
[53] L. Jia, R. Yarlagadda, C.C. Reed, Structure based thermostability prediction models for protein single point mutations with machine learning tools, PLoS ONE 10 (9) (2015) e0138022.
[54] F. Osisanwo, J. Akinsola, O. Awodele, J. Hinmikaiye, O. Olakanmi, J. Akinjobi, et al., Supervised machine learning algorithms: classification and comparison, Int. J. Comput. Trends Technol. 48 (3) (2017) 128–138.
[55] D. Pandey, K. Niwaria, B. Chourasia, Machine learning algorithms: a review, Mach. Learn. 6 (02) (2019).
[56] B.T. Yaseen, Drug target interaction prediction using support vector machine (svm), in: 2023 5th International Congress on Human-Computer Interaction, Optimization and Robotic Applications (HORA), IEEE, 2023, pp. 1–4.
[57] S.J. Rigatti, Random forest, J. Insur. Med. 47 (1) (2017) 31–39.
[58] R. Ietswaart, S. Arat, A.X. Chen, S. Farahmand, B. Kim, W. DuMouchel, D. Armstrong, A. Fekete, J.J. Sutherland, L. Urban, Machine learning guided association of adverse drug reactions with in vitro target-based pharmacology, eBioMedicine 57 (2020).
[59] A. Malik, M.K. Saggi, S. Rehman, H. Sajjad, S. Inyurt, A.S. Bhatia, A.A. Farooque, A.Y. Oudah, Z.M. Yaseen, Deep learning versus gradient boosting machine for pan evaporation prediction, Eng. Appl. Comput. Fluid Mech. 16 (1) (2022) 570–587.
[60] Q. Hu, X. Li, et al., Machine Learning to Predict Adverse Drug Reaction or Event Based on Electronic Health Records: a Systematic Review and Meta-Analysis, 2024.
[61] M. Usama, J. Qadir, A. Raza, H. Arif, K.-L.A. Yau, Y. Elkhatib, A. Hussain, A. Al-Fuqaha, Unsupervised machine learning for networking: techniques, applications and research challenges, IEEE Access 7 (2019) 65579–65615.
[62] S. Naeem, A. Ali, S. Anam, M.M. Ahmed, An unsupervised machine learning algorithms: comprehensive review, Int. J. Comput. Digit. Syst. (2023).
[63] D. Xu, Y. Tian, A comprehensive survey of clustering algorithms, Ann. Data Sci. 2 (2015) 165–193.
[64] S. Firdaus, M.A. Uddin, A survey on clustering algorithms and complexity analysis, Int. J. Comput. Sci. Issues 12 (2) (2015) 62.
[65] S. Ahmadian, A. Epasto, R. Kumar, M. Mahdian, Clustering without over-representation, in: Proceedings of the 25th ACM SIGKDD International Conference on Knowledge Discovery & Data Mining, 2019, pp. 267–275.
[66] Amazon Web Services, “What is deep learning? - deep learning explained”, https://aws.amazon.com/what-is/deep-learning/. (Accessed 3 October 2024).
[67] S. Li, L. Zhang, L. Wang, J. Ji, J. He, X. Zheng, L. Cao, K. Li, Bimpadr: a deep learning framework for predicting adverse drug reactions in new drugs, Molecules 29 (8) (2024) 1784.
[68] J.-Y. Huang, W.-P. Lee, K.-D. Lee, Predicting adverse drug reactions from social media posts: data balance, feature selection and deep learning, Healthcare 10 (4) (2022) 618, MDPI.
[69] J. Cardete, Convolutional Neural Networks: A Comprehensive Guide, Feb. 2024. (Accessed 03 October 2024).
[70] Y. Li, W. Zhao, B. Dang, X. Yan, M. Gao, W. Wang, M. Xiao, Research on adverse drug reaction prediction model combining knowledge graph embedding and deep learning, in: 2024 4th International Conference on Machine Learning and Intelligent Systems Engineering (MLISE), IEEE, 2024, pp. 322–329.
[71] V. Ventures, Artificial neural networks definition, explanation, and use cases, https://www.vationventures.com/glossary/artificial-neural-networks-definition-explanation-and-use-cases, 2024. (Accessed 3 October 2024).
[72] S. Wang, J. Di, D. Wang, X. Dai, Y. Hua, X. Gao, A. Zheng, J. Gao, State-of-the-art review of artificial neural networks to predict, characterize and optimize pharmaceutical formulation, Pharmaceutics 14 (1) (January 2022) 183.
[73] J. Zhang, C. Li, Y. Yin, J. Zhang, M. Grzegorzek, Applications of artificial neural networks in microorganism image analysis: a comprehensive review from conventional multilayer perceptron to popular convolutional neural network and potential visual transformer, Artif. Intell. Rev. 56 (2) (2023) 1013–1070.
[74] A. Akilan, Text mining: challenges and future directions, in: 2015 2nd International Conference on Electronics and Communication Systems (ICECS), IEEE, 2015, pp. 1679–1684.
[75] S. Datta, E.V. Bernstam, K. Roberts, A frame semantic overview of nlp-based information extraction for cancer-related ehr notes, J. Biomed. Inform. 100 (2019) 103301.
[76] L. Wang, L. Luo, Y. Wang, J.A. Wampfler, P. Yang, H. Liu, Information extraction for populating lung cancer clinical research data, in: 2019 IEEE International Conference on Healthcare Informatics (ICHI), IEEE, 2019, pp. 1–2.
[77] E.H. Houssein, R.E. Mohamed, A.A. Ali, Machine learning techniques for biomedical natural language processing: a comprehensive review, IEEE Access 9 (2021) 140628–140653.
[78] D. Pappa, L.K. Stergioulas, Harnessing social media data for pharmacovigilance: a review of current state of the art, challenges and future directions, Int. J. Data Sci. Anal. 8 (2) (2019) 113–135.
[79] M. Alwhaibi, N.A. Al Aloola, Healthcare students’ knowledge, attitude and perception of pharmacovigilance: a systematic review, PLoS ONE 15 (5) (2020) e0233393.
[80] M. Desai, Pharmacovigilance and spontaneous adverse drug reaction reporting: challenges and opportunities, Perspect. Clin. Res. 13 (4) (2022) 177–179.
[81] R. Adisa, T.I. Omitogun, Awareness, knowledge, attitude and practice of adverse drug reaction reporting among health workers and patients in selected primary healthcare centres in Ibadan, Southwestern Nigeria, BMC Health Serv. Res. 19 (2019) 1–14.
[82] C. Costa, P. Abeijon, D.A. Rodrigues, A. Figueiras, M.T. Herdeiro, C. Torre, Factors associated with underreporting of adverse drug reactions by patients: a systematic review, Int. J. Clin. Pharm. 45 (6) (2023) 1349–1358.
[83] A. Sarker, R. Ginn, A. Nikfarjam, K. O’Connor, K. Smith, S. Jayaraman, T. Upadhaya, G. Gonzalez, Utilizing social media data for pharmacovigilance: a review, J. Biomed. Inform. 54 (2015) 202–212.
[84] B.S. Kaas-Hansen, S. Gentile, A. Caioli, S.E. Andersen, Exploratory pharmacovigilance with machine learning in big patient data: a focused scoping review, Basic Clin. Pharmacol. Toxicol. 132 (3) (2023) 233–241.
[85] M. Imran, A. Bhatti, D.M. King, M. Lerch, J. Dietrich, G. Doron, K. Manlik, Supervised machine learning-based decision support for signal validation classification, Drug Safety 45 (5) (2022) 583–596.
[86] A.A. Pandit, S.A. Dubey, A comprehensive review on adverse drug reactions (adrs) detection and prediction models, in: 2021 13th International Conference on Computational Intelligence and Communication Networks (CICN), 2021, pp. 123–127.
[87] A.A. Khan, O. Chaudhari, R. Chandra, A review of ensemble learning and data augmentation models for class imbalanced problems: combination, implementation and evaluation, Expert Syst. Appl. (2023) 122778.
[88] C. Yuan, H. Yang, Research on k-value selection method of k-means clustering algorithm, J - Multidiscipl. Sci. J. 2 (2) (2019) 226–235.
[89] A.M. Ikotun, A.E. Ezugwu, L. Abualigah, B. Abuhaija, J. Heming, K-means clustering algorithms: a comprehensive review, variants analysis, and advances in the era of big data, Inf. Sci. 622 (2023) 178–210.
[90] K. Sharifani, M. Amini, Machine learning and deep learning: a review of methods and applications, World Inf. Technol. Eng. J. 10 (07) (2023) 3897–3904.
[91] M. Krichen, Convolutional neural networks: a survey, Computers 12 (8) (2023) 151.
[92] S.F. Ahmed, M.S.B. Alam, M. Hassan, M.R. Rozbu, T. Ishtiak, N. Rafa, M. Mofijur, A. Shawkat Ali, A.H. Gandomi, Deep learning modelling techniques: current progress, applications, advantages, and challenges, Artif. Intell. Rev. 56 (11) (2023) 13521–13617.
[93] B.S. Kumar, V. Ravi, A survey of the applications of text mining in financial domain, Knowl.-Based Syst. 114 (2016) 128–147.
[94] A. O’Mara-Eves, J. Thomas, J. McNaught, M. Miwa, S. Ananiadou, Using text mining for study identification in systematic reviews: a systematic review of current approaches, Syst. Rev. 4 (2015) 1–22.
[95] D. Khurana, A. Koli, K. Khatter, S. Singh, Natural language processing: state of the art, current trends and challenges, Multimed. Tools Appl. 82 (3) (2023) 3713–3744.
[96] M. Khan, M.S. Khan, Y. Alharbi, Text mining challenges and applications—a comprehensive review, Int. J. Comput. Sci. Netw. Secur. 20 (12) (2020) 138.
[97] N. Niu, L. Wang, In vitro human cell line models to predict clinical response to anticancer drugs, Pharmacogenomics J. 16 (3) (2015) 273–285.
[98] L. Pompili, M. Porru, C. Caruso, A. Biroccio, C. Leonetti, Patient-derived xenografts: a relevant preclinical model for drug development, J. Exp. Clin. Cancer Res. 35 (2016) 1–8.
[99] A. Kalamara, L. Tobalina, J. Saez-Rodriguez, How to find the right drug for each patient? Advances and challenges in pharmacogenomics, Curr. Opin. Syst. Biol. 10 (2018) 53–62.
[100] C.L. Bennett, B. Schooley, M.A. Taylor, B.J. Witherspoon, A. Godwin, J. Vemula, H.C. Ausdenmoore, O. Sartor, Y.T. Yang, J.O. Armitage, et al., Caveat medicus: clinician experiences in publishing reports of serious oncology-associated adverse drug reactions, PLoS ONE 14 (7) (2019) e0219521.
[101] F.C. Barcelos, G.C.d. Matos, M.J.S.d. Silva, F.A.B.d. Silva, E.d.C. Lima, Suspected adverse drug reactions related to breast cancer chemotherapy: disproportionality analysis of the Brazilian spontaneous reporting system, Front. Pharmacol. 10 (2019) 498.
[102] A. Mueller-Schoell, S.L. Groenland, O. Scherf-Clavel, M. van Dyk, W. Huisinga, R. Michelet, U. Jaehde, N. Steeghs, A.D. Huitema, C. Kloft, Therapeutic drug monitoring of oral targeted antineoplastic drugs, Eur. J. Clin. Pharmacol. 77 (2021) 441–464.
[103] M. Barillet, V. Prevost, F. Joly, B. Clarisse, Oral antineoplastic agents: how do we care about adherence?, Br. J. Clin. Pharmacol. 80 (6) (2015) 1289–1302.
[104] D. Chopra, H. Rehan, V. Sharma, R. Mishra, Chemotherapy-induced adverse drug reactions in oncology patients: a prospective observational survey, Indian J. Med. Paediatr. Oncol. 37 (01) (2016) 42–46.
[105] A.H. Lavan, P. Gallagher, Predicting risk of adverse drug reactions in older adults, Ther. Adv. Drug Saf. 7 (1) (2016) 11–22.
[106] R. Osanlou, L. Walker, D.A. Hughes, G. Burnside, M. Pirmohamed, Adverse drug reactions, multimorbidity and polypharmacy: a prospective analysis of 1 month of medical admissions, BMJ Open 12 (7) (2022) e055551.
[107] R. Masumshah, R. Aghdam, C. Eslahchi, A neural network-based method for polypharmacy side effects prediction, BMC Bioinform. 22 (2021) 1–17.
[108] N. Parameswaran Nair, L. Chalmers, G.M. Peterson, B.J. Bereznicki, R.L. Castelino, L.R. Bereznicki, Hospitalization in older patients due to adverse drug reactions–the need for a prediction tool, in: Clinical Interventions in Aging, 2016, pp. 497–505.
[109] A.J. Steele, S.C. Denaxas, A.D. Shah, H. Hemingway, N.M. Luscombe, Machine learning models in electronic health records can outperform conventional survival models for predicting patient mortality in coronary artery disease, PLoS ONE 13 (8) (2018) e0202344.
[110] C. Xiao, E. Choi, J. Sun, Opportunities and challenges in developing deep learning models using electronic health records data: a systematic review, J. Am. Med. Inform. Assoc. 25 (10) (2018) 1419–1428.
[111] M. Wang, X. Ma, J. Si, H. Tang, H. Wang, T. Li, W. Ouyang, L. Gong, Y. Tang, X. He, et al., Adverse drug reaction discovery using a tumor-biomarker knowledge graph, Front. Genet. 11 (2021) 625659.
[112] H.-Y. Wang, C.-H. Chen, S. Shi, C.-R. Chung, Y.-H. Wen, M.-H. Wu, M.S. Lebowitz, J. Zhou, J.-J. Lu, Improving multi-tumor biomarker health check-up tests with machine learning algorithms, Cancers 12 (6) (2020) 1442.
[113] Y. Tan, Y. Hu, X. Liu, Z. Yin, X.-w. Chen, M. Liu, Improving drug safety: from adverse drug reaction knowledge discovery to clinical implementation, Methods 110 (2016) 14–25.
[114] D.M. Bean, H. Wu, E. Iqbal, O. Dzahini, Z.M. Ibrahim, M. Broadbent, R. Stewart, R.J. Dobson, Knowledge graph prediction of unknown adverse drug reactions and validation in electronic health records, Sci. Rep. 7 (1) (2017) 16416.
[115] J.H. Scholl, F.P. van Hunsel, E. Hak, E.P. van Puijenbroek, A prediction model-based algorithm for computer-assisted database screening of adverse drug reactions in the Netherlands, Pharmacoepidemiol. Drug Saf. 27 (2) (2018) 199–205.
[116] J.B. Wahlang, P.D. Laishram, D.K. Brahma, C. Sarkar, J. Lahon, B.S. Nongkynrih, Adverse drug reactions due to cancer chemotherapy in a tertiary care teaching hospital, Ther. Adv. Drug Saf. 8 (2) (2017) 61–66.