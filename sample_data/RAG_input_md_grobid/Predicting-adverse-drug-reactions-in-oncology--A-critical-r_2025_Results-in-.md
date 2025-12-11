# Predicting adverse drug reactions in oncology: A critical review of machine learning approaches and future directions
Abid Yahya
Phatsimo Lobelo
Afiya Eram
Sana Hussain
Irfan Badruddin
Lory Bulay-Og
Dionel Albina

Department of Electrical and Communications Systems Engineering
Botswana International University of Science and Technology

Botswana, Department of Electrical and Communications Systems Engineering
Botswana International University of Science and Technology

Botswana, Department of Conservative Dentistry Endodontics
Manipal College of Dental Sciences
Manipal Academy of Higher Education

576104
Manipal
India, Department of General Surgery
Hamdard Institute of Medical Sciences and Research

New Delhi-110062
India, Department of Electrical Engineering
University of Science & Technology of Southern Philippines

9000
Cagayan de Oro City
Philippines

Publishd on July 01, 2025

Because of polypharmacy and complicated treatment protocols, adverse drug reactions (ADRs) continue to be a major problem in oncology and frequently lead to serious clinical complications.Recent developments in the use of artificial intelligence (AI) and machine learning (ML) for ADR prediction in anticancer therapy are critically assessed in this review.We go over a variety of methods for utilizing both structured and unstructured clinical data, such as supervised, unsupervised, and deep learning models in addition to natural language processing (NLP) strategies.Strong performance has been demonstrated by ensemble techniques like Random Forest and Gradient Boosting, while deep neural networks allow for sophisticated feature extraction, albeit with interpretability issues.We highlight new integrative techniques based on current literature trends, such as integrating demographic information, treatment history, and physiological signals with CNN-based models and SHAP-based.

### Introduction
The growing utilization of more intricate anticancer regimens has amplified the demand for strong predictive models that have the capability to foresee adverse drug reactions (ADRs) prior to their jeopardization of patient safety or treatment outcomes.This review discusses the role of machine learning (ML) in the prediction of ADRs in oncology, based on the considerable toxicities of chemotherapeutic and targeted therapies.ADRs not only disrupt treatment continuity but can also result in severe morbidity, and hence their early detection and proactive management strategies are crucial.Specifically, we discuss the current status of ML applications-ranging from supervised methods such as decision trees (DT), support vector machines (SVM), and ensemble algorithms; unsupervised techniques such as k-means clustering; deep learning models; and text-mining or natural language processing (NLP) tools-for ADR prediction.

In addition, we discuss pharmacovigilance systems for long-term safety surveillance.The review's emphasis is on identifying methodological advancements, pragmatic limitations, and research gaps in the existing literature.We also highlight the importance of including patientlevel features, such as physiological measures (e.g., SpO 2 , heart rate) and demographic data, to enhance prediction accuracy and clinical usefulness.Comparing their workflow, effectiveness, and interpretability, we seek to lay the foundations for a more sophisticated, personalized ML platform for ADR prediction in cancer therapy, and thus improved patient outcomes and efficiency of healthcare systems.

The increased clinical complexity of oncology treatment, combined with the high incidence rate of toxicities due to treatment, stresses the urgent need for predictive models capable of predicting cancer patients' ADRs.Because chemotherapy and targeted therapy drugs typically present low therapeutic windows, unexpected ADRs risk undermining the effectiveness of therapy, reducing patient compliance, and causing massive morbidity and health impact.Consequently, machine learning (ML) has emerged as a transformative tool, capable of finding complex, non-linear relationships in high-dimensional biomedical data [1].Such prospects have led to the development of models that can predict ADRs from data derived from electronic health records, drug pharmacodynamics, patient-specific biomarkers, and treatment history [2][3][4].

Although initial studies have primarily centered on predictive performance gains-achieved through accuracy, sensitivity, and area under the curve (AUC)-most are deficient in clinical interpretability, reproducibility, and utility for real-world workstreams [5][6][7].The more recent literature demonstrates the capacity of a variety of ML methods, from ensemble and semi-supervised methods, to enhance ADR detection.For example, studies by Kim et al. [8], Ho et al. [9], Xiao et al. [10], and Liu et al. [11] have determined that the utilization of real-world data and combining labeled and unlabeled sources increase robustness when dealing with predictive modeling.Data imbalance issues, sparse annotation, and external validation shortage remain ever-present and limit model generalizability across clinical settings.For example, Xiao et al. [10] showed that by learning latent clinical representations, integrating unlabeled electronic health record (EHR) data into a semi-supervised neural network improved model generalizability and captured uncommon or underreported ADR patterns.This is especially helpful in oncology, where labeled datasets are more scarce.

Notably, Ponraj and Charles [12] explored the use of artificial neural networks and random forest classifiers in drug discovery and ADR prediction with promising predictive performance from biological data.Nonetheless, the absence of external clinical validation and limited focus on model transparency lowers the generalizability of their findings to clinical translation.Likewise, Agbonkhese [13] employed classification algorithms for drug response prediction based on prescription patterns without properly addressing overfitting risk or false positives-key concerns in clinical decision support systems.At the same time, Chen [14] confirmed the predictive ability of ML approaches for ADRs but lacked comparative metrics against existing pharmacovigilance practices.

Together, the current body of work validates the promise of ML for ADR prediction enhancement but illustrates significant gaps in interpretability, validation, and integration of multi-modal patient data.The resolution of these gaps is critical to creating robust, personalized models capable of informing oncological practice and improving treatment safety.

Adverse drug reactions (ADRs) are a persistent challenge throughout the drug development pipeline.Although pre-clinical and clinical trials are designed to evaluate the safety and effectiveness of new treatments, they are inherently constrained by their reliance on relatively small, controlled patient populations and restricted follow-up periods [15,16].These constraints guarantee that many ADRs-particularly those that are rare, delayed, or population-specific-will not be identified until after regulatory approval and broader population use.

To compensate for this limitation, the safety of approved medicines is closely monitored by post-marketing pharmacovigilance systems [17,18].These systems are necessary for the identification of ADRs that manifest over time due to cumulative exposure, long-term treatment effects, or interactions with other medications.In some cases, these ADRs may not manifest until many years or decades after a medicine has been marketed [16].Thus, ongoing surveillance is required both to ensure patient safety and to inform dynamic, data-driven risk mitigation strategies.

Table 1 summarizes anticancer drugs in common use and their associated adverse drug reactions (ADRs).The drugs indicated-cyclophosphamide, oxaliplatin, paclitaxel, carboplatin, capecitabine, cisplatin, and doxorubicin-are utilized across numerous cancer types and have well-established toxicity profiles.By clustering each agent's most commonly reported ADRs, the table emphasizes the clinical importance  [19].To guarantee consistency and readability within the framework of this review, the adaptation entails choosing representative medications that are frequently used in oncology as well as summarizing and rewording ADR descriptions.

of proactive toxicity monitoring and depicts the variety and intensity of side effects that must be dealt with in the course of cancer treatment.

### Clinical implication and predictive modeling of ADRs in oncology
Adverse drug reactions (ADRs) are a key hindrance to effective cancer therapy, particularly with the introduction of targeted therapies and immunotherapies.Even as they augment oncologic benefits, these novel regimens have been associated with an increased frequency of complex and often severe ADRs [20][21][22].Effective pharmacovigilance mechanisms are therefore important to track, report, and manage these toxicities [23][24][25][26][27].However, the traditional reliance on passive reporting systems will result in underreporting, particularly in patients who have undergone treatment through oral therapies with fewer clinical contact points [28].This proves the need for active predictive models and data-driven solutions.

Recent research has indicated that predictive modeling can potentially be critical in early detection of ADRs, enhancing patients' quality of life and clinical outcomes.Monestime et al. [28] noted that the integration of real-world evidence into risk assessment tools allowed for the early identification of patients at risk, facilitating timely therapeutic adjustment.Javaid et al. [29] also emphasize the clinical applicability of ML algorithms in tailoring treatment plans through the prediction of individualized ADR risk profiles.

Advances in molecular biology have also helped predict ADR by determining genetic and epigenetic biomarkers-like long non-coding RNAs-linked to drug resistance and toxicity [30][31][32][33].When integrated into predictive models, these molecular factors enable more precise therapy personalization.For example, Imai et al. [34] reported that artificial neural networks (ANNs) achieved 85% accuracy in predicting chemotherapy-induced ADRs upon training on multi-omics data.Bharatiya et al. [35] and Ben Youssef et al. [36] later demonstrated that machine learning could effectively identify at-risk cohorts using complex clinical and genomic information.

Yet, while the majority of models are highly accurate, they typically operate as 'black boxes' with low interpretability-preventing them from being used in clinical practice.Additionally, there are extremely few studies that conduct external validation, and there are numerous of which utilize small, institution-specific datasets.Bellanca et al. [37] highlighted incidence differences by ADR type of cancer and by treatment modality but did not assess generalizability of models between settings or populations.Moreover, performance metrics such as sensitivity, specificity, and false positives are not consistently reported, such that it becomes challenging to make critical comparisons across models.

ADR prediction in oncology has been positively impacted by machine learning and integrating molecular data, there are considerable challenges still present.These range from the importance of transparent and interpretable models to having available diverse and high-quality training sets and stringent external validation.Insights from oncology can provide invaluable lessons for other predictive frameworks across infectious disease, including tuberculosis (TB).Prolonged multidrug treatment-induced ADRs also present a major roadblock to achieving treatment success.As the Fig. 1 shows, the ADR prediction is built upon an interplay between factors that are unique to patients, treatment protocols, and computational model approaches.

Prior to classification, we employ intermediate fusion by merging latent features from CNN/LSTM, NLP, and structured data.During training, the "Optimize Loss, Sensitivity, Specificity" loop is used to match predictions with clinical priorities through threshold tuning or composite objectives.

### Strategies for ADR prediction
### Pharmacovigilance
Pharmacovigilance (PV) is one of the pillars of monitoring drug safety post-marketing.The World Health Organization (WHO) defines PV as "the science and activities related to the collection, assessment, and prevention of adverse effects or any other undesired effect produced by a drug" [38].PV has conventionally relied on spontaneous reporting systems, clinical case reports, and regulatory databases.While these are the foundations of PV, they are presently besieged by their inability to predict proactively ADRs.

One of the inherent limitations of traditional PV is its reactive aspect.Most of the reports come after the occurrence of the undesirable event, when opportunities for prompt intervention are being lost.Underreporting is still a ubiquitous issue-most notably in low-resource settings and among groups with poor access to healthcare or limited digital literacy.Besides, the voluntary reporting aspect introduces a large bias towards well-known or significant ADRs, leaving more subtle or emerging patterns undetected [39,40].The data generated are generally sparse, lagged, and non-standardized, which diminishes their utility for predictive model construction.

Li et al. [39] gave a comprehensive review of PV systems across Europe, the USA, and China, mentioning lifecycle monitoring in particular, targeting special groups such as children, the elderly, and pregnant women.The authors acknowledged that the systems are generally descriptive, though, and lack predictive with analysis ability.Similarly, Baldo et al. [40] drew attention to PV's significance in oncology but not operationalizing collected data for future risk stratification or in machine learning initiatives.

Recent discussion has begun examining how PV has evolved towards a yet smarter, adaptive system.Tadge et al. and MedText [41,42] suggest that artificial intelligence (AI) and real-world evidence (RWE) can reframe PV from historic surveillance to prospective prediction of risk.These new methods provide more sensitive signal detection and pattern recognition but introduce new challenges too.The majority of AI-assisted PV tools are black boxes (i.e., opaque), and their accuracy is sensitive to completeness and quality of data.Moreover, privacy regulations, interoperability issues, and the absence of standard model validation frameworks prevent extensive application in clinical settings.In the regulatory, academic, and industrial sectors, a number of AI-assisted pharmacovigilance (PV) systems are presently in pilot or limited use.To help with signal detection from claims and EHR data, for example, the U.S. FDA's Sentinel System uses machine learning models within its distributed data network.Although its internal workings are still unknown, the World Health Organization's VigiBase has integrated a ranking algorithm called VigiRank that uses artificial intelligence (AI) to prioritize case reports based on factors like report completeness and geographical distribution.NLP is used by academic projects like MedWatcher Social, which was created with FDA assistance, to extract ADR signals from social media data; however, this is difficult because of noise and ambiguity.

Although they are theoretically attractive, few AI-supported PV models have comprehensively improved ADR detection sensitivity and specificity in more than one therapeutic area and population.For instance, while pilot studies using machine learning for PV have been described with increased signal detection rates, these are frequently lacking in proper benchmarking against conventional methods.Therefore, the clinical usefulness of such tools is as much theoretical as real.

Pharmacovigilance systems establish a necessary but inadequate foundation for ADR monitoring.Their future research should aim for model interpretability, cross-institutional data harmonization, and stringent external validation to enhance their predictive capacity.Without these advances, PV will lag behind addressing the complex, multifaceted nature of ADRs particularly in rapidly evolving fields such as oncology and infectious diseases.

### Supervised machine learning (ML) approaches to ADR prediction
The most important machine learning algorithms that shall be employed in this study for comparison are decision trees, support vector machines (SVM), ensemble methods, deep learning-convolutional neural networks and artificial neural networks along with k-means clustering for unsupervised.Additionally, text-mining and natural language processing (NLP) shall also be employed.

Supervised learning is a type of machine learning course that acquires a mapping function from input feature to predetermined output labels by learning labeled training data [43].Supervised models rely on external supervision within annotated datasets in a bid to reduce prediction error and improve performance in an iterative process [44,45].For pharmacovigilance purposes, controlled methods are best suited to forecast ADRs because they can leverage structured data sources e.g., patient demographics, treatment history, and clinical laboratory findings to model risk profiles.

Popular supervised methods applied to ADR modeling include decision trees, support vector machines (SVMs), and ensemble models like Random Forests and Gradient Boosting.Such methodologies have shown robust performance in a variety of biomedical applications, especially when dealing with large, high-featured data sets.SVMs, for example, are particularly adept at recognizing non-linear decision boundaries, whereas ensemble models improve generalizability and reduce overfitting by combining multiple weak learners.Their success in oncology and more generic pharmacovigilance investigations suggests potential application in TB treatment contexts, where ADRs due to multidrug regimens remain a significant clinical headache.There have been several recent studies on the convergence of machine learning and biomedical application.Specifically, recent advancements in nanoparticle-based cancer therapy [46], deep learning for protein structure prediction [47], and machine learning techniques in additive manufacturing [48] highlight the diverse biomedical and healthcare applications of AI.

However, supervised approaches are based on high-quality, labeled data-something that is often not found in many real-world healthcare environments.In addition, model performance generally rests on domain-specific feature design, hyperparameter optimization, and external validation across diverse patient populations.In this way, while the robust methodology of supervised prediction for ADR is considerable, its use in clinical practice rests on rigorous methodological design and verification.

### Decision trees
Decision trees are intuitive and interpretable machine learning models that represent decisions as a hierarchy, where each node corresponds to some feature split [43,44,49].The models explicitly learn decision rules from training data, such that simple classification or regression is enabled.They have also been applied effectively in the prediction of ADR; for instance, Hammann et al. developed a model based on compounds' chemical and structural properties with precision between 78.9% and 90.2% in the prediction of potential ADRs [50][51][52].Despite these advantages, decision trees are vulnerable to overfitting especially when used on small or noisy datasets and are sensitive to minor data distributional shifts.These limitations undermine their generalizability in real-world clinical practice.Moreover, while decision trees have demonstrated potential in oncology and general pharmacovigilance, their use in the specific scenario of tuberculosis-related ADR prediction is less researched, representing an avenue of potential future study.There are several reasons for this gap in the literature.First, the majority of TB cases are treated in low-and middle-income countries (LMICs), where there are frequently few digitized clinical datasets and ADR annotations.This restricts the use of machine learning methods that need labeled data.Second, computational ADR modeling has historically received less attention in TB research than infection control, medication resistance, and treatment adherence.Third, multifactorial etiologies involving genetic, immunological, and pharmacokinetic interactions are frequently responsible for TB-related adverse drug reactions (ADRs), including hepatotoxicity, rash, and peripheral neuropathy.This has led to the use of more complex models at the expense of interpretability.However, because of their high transparency and low computational overhead features that are particularly appealing in healthcare settings with limited resources decision trees continue to be a promising but underutilized method.

### Support vector machines (SVMs)
SVMs are supervised machine learning algorithms that attempt to identify an optimal hyperplane in a high dimensional feature space that maximally separates data points belonging to different classes [12,44].The learning procedure involves solving a convex optimization problem to minimize structural risk, thereby enhancing model generalizability.Through the application of kernel functions i.e., radial basis function (RBF), polynomial, or sigmoid-SVMs can effectively transform nonlinearly separable data into higher-dimensional spaces for linear separation [53,54].These attributes make SVMs ideally suited for biomedical applications involving noisy, sparse, or high-dimensional data such as gene expression matrices or ADR monitoring reports [55].Yaseen et al. [56] employed SVMs to predict drug-target interactions (DTIs) at accuracy 93.76% and AUC of 0.753 ± 0.006.While this performance was slightly lower than more complex network-based approaches (AUC = 0.886±0.010),the SVM model was a solid and computationally lighter option.While not designed with ADR modeling in mind, this study illustrates the broader relevance of SVMs to pharmacological data analysis.

A. Yahya, P. Lobelo, A. Eram et al.

In oncology pharmacovigilance, where both treatment complexity and patient heterogeneity are present in noisy datasets, SVMs can prove to be especially helpful in ADR prediction since SVMs are resistant to overfitting and can model interactions of high dimensionality.

Having said that, the approach is not without limitations.SVMs possess quadratic training complexity relative to dataset size and are therefore computationally expensive for large-scale ADR monitoring.They also behave reasonably to kernel and hyperparameter tuning (i.e., cost , kernel parameter ), and the resulting decision boundaries are often difficult to interpret clinically.To increase clinical usability, ADRpredicting SVMs need to be paired with interpretability enhancing techniques such as SHAP or LIME.With careful tuning and validation, they can offer a compelling balance between accuracy and generalizabilityparticularly for detecting less frequent but clinically relevant ADRs in cancer treatment datasets.SVMs are classified as "Moderate" in terms of clinical readiness, despite their strong classification accuracy, especially in high-dimensional biomedical datasets.This rating takes into account real-world restrictions on deployment, scalability, and interpretability.To establish trust and guarantee alignment with medical reasoning, clinicians frequently demand models with transparent decision paths; however, SVMs employ high-dimensional hyperplanes and intricate kernel functions that are not naturally explicable.Furthermore, SVM training complexity increases quadratically with dataset size, which can be problematic in clinical settings where large amounts of EHR data are handled.Finally, integration into clinical decision support systems is less intuitive due to their decision logic, which is based on margin maximization rather than interpretable rules.Even though they perform well on benchmark tasks, these factors taken together limit their transfer from research to clinical settings.

### Random forests
Random forests are ensemble methods that enhance prediction performance by aggregating the output of many decision trees, each learned from different bootstrap samples with randomly selected feature subsets [57].This design reduces model variance and overfitting-common issues for single decision trees-by promoting diversity between base learners.The final prediction is realized by majority voting (classification) or averaging (regression), making Random Forests suitable for handling high-dimensional, non-linear biomedical data.

Random Forests have been employed in oncology pharmacovigilance to predict complicated drug-event interactions.As an example, Ietswaart et al. [58] developed a Random Forest classifier to predict ADRs in various drugs with high generalization performance on a test collection of drugs left out from the training phase.While specific metrics were not entirely described, the study highlighted the algorithm's ability to identify significant, not before interpreted drug-ADR associations-strongly indirectly suggesting great potential for applied usage in pharmacovigilance.

In spite of these benefits, Random Forests have their drawbacks.As the trees grow in number, the model becomes computationally demanding, especially at inference-challenging integration into real-time clinical pipelines.Also, interpretability is still limited: while feature importance scores may provide some insight, the underlying decision paths are challenging to follow through, and thus clinical trust and transparency are impacted.

In general, Random Forests tightly balance predictive accuracy against stability, particularly in the case of high-dimensional biomedical data.Their ability to detect complex drug-ADR interactions renders them a likely choice for pharmacovigilance platforms in oncology, provided concerns regarding computational cost and interpretability are dealt with effectively.

### Gradient boosting machines (GBMs)
GBMs are ensemble learning algorithms that construct sequentially an orderly series of shallow decision trees, with each tree individually trained to predict the residuals of the preceding tree.Through gradi-ent descent minimization of a differentiable loss function, GBMs make increasingly more accurate predictions at each step, enabling solid performance on challenging, non-linear classification tasks [59].Compared to variance-reducing bagging methods like Random Forests, GBMs are optimized for model bias in a sequential manner and generally yield improved accuracy at the cost of increased computational effort and parameter tuning.

Although Malik et al. [59] applied GBM to predict pan evaporation in environmental science, the underlying architecture is highly adaptable for biomedical applications.In pharmacovigilance oncology, GBMs have shown promise in ADR prediction by being able to manage heterogeneous, feature-rich data such as drug dosing patterns, treatment regimens, and lab results without sacrificing robustness to missing values and nonlinear interactions.

For instance, in Zhao et al.'s research, a GBM-based ADR predictive model from electronic health records was proposed.The model achieved an AUC of 0.89 and outperformed logistic regression as well as traditional decision tree methods.This indicates the power of the model to pick up subtle risk signals in the presence of high-dimensional clinical data.

While strong predictors, GBMs are not without flaws.With ease, it will overfit if allowed to execute in its native, unregularized state, so it needs to be seriously regularized and optimized regarding the learning rate, tree depth, and estimators' hyperparameters.And, as with most ensemble learners, GBMs are not interpretable, at least not directly, a significant hurdle to clinical deployment.

In cancer, GBMs are best suited to mimic multifactorial ADR risks, particularly when integrated with patient-specific and treatment-related variables.However, for clinical usefulness, their performance must be validated across different patient cohorts, and efforts must be made to enhance model explainability through techniques such as SHAP or feature attribution frameworks.

### AdaBoost (adaptive boosting)
AdaBoost is a comparatively ancient but extremely influential boosting algorithm, designed to transform a collection of weak learners, typically shallow decision trees, into a high-performing ensemble classifier.It trains base classifiers sequentially and dynamically rescales sample weights: more weight is assigned to misclassified instances in subsequent rounds, so the model can concentrate more on harder cases to classify.

Hu et al. [60] applied AdaBoost to forecast ADR in a current investigation and achieved superior performance to other ensemble methods, including Gradient Boosting and Bagging.The model achieved area under the curve (AUC) of 0.861, F1-score of 0.837, and precision of 0.812, indicating the capacity of AdaBoost to handle imbalanced pharmacovigilance datasets with high predictive accuracy.

While robust, AdaBoost is noisy data-and outlier-sensitive due to the algorithm's strong dependence on challenging-to-classify instances, potentially mislabeled or irrelevant samples.Additionally, the iterative process of training increases computational expenses, especially for high-volume biomedical datasets such as electronic health records (EHRs) or omics-based drug response data.Interpretability is also a problem since the final ensemble can conceal the contribution of an individual feature, where relevant features may not have their effect transparent.

AdaBoost holds potential for the optimization of risk stratification models of oncology pharmacovigilance, in which ADRs are infrequent and heterogeneous.Its ability to emphasize under-represented ADR patterns can be particularly valuable for early detection and intervention.However, model calibration and the selection of domain-specific features must be accomplished with caution to avoid overfitting and guarantee clinical applicability.Attempts to integrate AdaBoost into explainability pipelines and external validation procedures will be crucial for translating it to practical cancer care settings.Table 2 enumerates key characteristics of well-known supervised machine learning models applied for ADR prediction, compared with respect to accuracy, Both dataset-specific limitations and the intrinsic characteristics of the models themselves are to blame for the generalization limitations seen with supervised machine learning models.When it comes to data, a lot of supervised models are trained on limited cohorts that are unique to particular cancer types, organizations, or geographic populations.This results in overfitting and decreased external validity when used in different contexts.

### Unsupervised ADR prediction methods
Unsupervised learning involves the process of model training on unlabeled data so that the algorithm identifies patterns, groupings, or structure automatically without pre-existing output labels [44,61,62].In the case of predicting adverse drug reactions (ADRs), unsupervised methods are highly beneficial for exploratory data analysis along with hypothesis generation.Such techniques are able to reveal latent structures in clinical datasets-e.g., clustering patients by ADR profiles, grouping drugs by similar toxicity profiles, or discovering subgroups likely to exhibit differential responses to treatment regimens.Unlike supervised techniques, they are applicable where data are scarce and do not rely on expert-labeled outcomes.This makes them especially valuable for early-stage oncology pharmacovigilance research or underreported ADR cases.

### K-means clustering
K-means is a well-known unsupervised method for partitioning data into  non-overlapping clusters based on feature similarity.It starts by initializing cluster centroids and updating them iteratively to minimize intra-cluster variance [44,63,64].K-means clusters patients or drugs with similar profiles effectively by assigning all data points to the nearest centroid.

In oncology, Ahmadian et al. [65] applied K-means to electronic health records (EHRs) for clustering patients with similar treatment response and ADR profiles.Their work demonstrated the potential for clustering to identify abnormal patterns of adverse events that would be worthy of further investigation, e.g., in situations involving off-label drug use or multi-agent chemotherapy regimens.

Despite its advantages, K-means has known limitations.It assumes convex, isotropic clusters and requires the number of clusters  to be prespecified, neither of which may be reconcilable with the underlying structure of clinical data.One of the most important steps in using kmeans, especially in pharmacovigilance settings, is estimating the ideal number of clusters ().The elbow method is a popular heuristic technique that plots the within-cluster sum of squares (WCSS) to determine the point at which adding more clusters no longer significantly reduces variance.Despite its widespread use, this approach may be arbitrary.Higher average silhouette scores indicate better cluster cohesion and separation.Silhouette analysis offers a more robust metric by assessing how well each point fits within its assigned cluster in comparison to others.Applications like text-derived feature space clustering and ADR signal grouping have shown success with this.The algorithm is also sensitive to the initialization of centroids and can converge on local minima, giving non-reproducible results between runs.Nonetheless, K-means remains useful for hypothesis generation and exploratory data analysis in ADR research.In cancer pharmacovigilance, it can be utilized to define subpopulations at risk for delayed-onset or rare toxicities as a precursor to more complex modeling.Its usefulness can be enhanced by pairing dimensionality reduction techniques such as Principal Component Analysis (PCA) or t-SNE to enable cluster separation in high-dimensional space.

### Deep learning (DL) in predicting ADRs
DL is a subset of machine learning derived from neural networks that learn to operate on vast amounts of data and comprehend unstructured data as well as generate general observations without the requirement for manual feature extraction [66].DL finds extensive use in object and speech recognition.DL is replicating the human brain's learning process.Shuang Li et al. [67] presented a deep learning framework aimed at ADR prediction in new drugs from a binary network-based message passing through the neural network integrating drug expression to all ADR and its feature representation.It was found to assist pharmacists and HCPs to comprehend potential dangers of drug reaction and to correct underreporting issues.Jhih-Yuan Huang et al. [68] also proposed a deep learning approach using the Bidirectional Encoder Representations from Transformers (BERT) model with a new batch-wise adaptive approach to enhance the predictive ability, which was pre-trained on a big corpus.They used the BERT-design for language encoding to tackle the diversity of ADRs-related terms and used the pre-trained model to tackle the imbalanced dataset.

### Convolutional neural networks (CNNs)
CNNs are deep learning-based neural networks that were originally developed for processing image data [69].The general structure of a CNN includes three major layers: convolutional layers to detect local patterns, pooling layers to reduce dimensionality, and fully connected layers to produce the output.Although CNNs have historically been image-focused, some recent variants have used them with structured biomedical information by converting electronic health records (EHRs), drug-target interaction matrices, or genomic sequences into grid-structured representations suitable for convolutional operations.

Li et al. [70] employed a CNN model to predict ADRs and obtained improved performance over other baseline models.The CNN attained an accuracy rate of 91.4% and AUC of 0.88, representing strong prediction capability and credibility in a well-organized drug-response dataset.

In oncology, CNNs are applicable to high-throughput molecular data (e.g., proteomics, gene expression) or structured EHR embeddings to find subtle patterns for drug toxicity.Their spatial hierarchy-learning ability and capacity to represent complex, non-linear interactions place CNNs at the forefront as a technology to detect ADR in multidimensional cancer data sets.

However, CNNs are not limitation-proof.They tend to require enormous amounts of tagged training data in order to not overfit and are computationally costly to train.Additionally, their black-box nature limits interpretability-a highly desirable aspect when it comes to clinical decision-making.Efforts to improve transparency using saliency maps or gradient-based interpretation methods are on-going but have not yet reached the stage of being routinized in ADR modeling workflows.

Despite such challenges, CNNs have tremendous potential when applied to structured clinical and omics data, especially in the field of oncology, where the unification of multi-modal information becomes crucial for personalized therapy and minimization of drug-induced injury.

A. Yahya, P. Lobelo, A. Eram et al.

### Artificial neural networks (ANNs)
ANNs are computational models inspired by the structure and function of the biological brain.They consist of layers of interconnected nodes-or "neurons"-that encode input data as weighted summations and non-linear activation functions to generate output predictions [71].ANNs are particularly good at modeling complex, non-linear relationships in high-dimensional data and have been widely applied in biomedical applications for classification, regression, and pattern recognition problems.

Through iterative training using algorithms like backpropagation and stochastic gradient descent, ANNs adjust their internal parameters based on error feedback to minimize prediction loss and optimize performance [72].This ability to learn enables them to generalize from historical data, making them susceptible to adverse drug reaction (ADR) prediction after training on large-scale electronic health records (EHRs), pharmacogenomic profiles, or drug usage trajectories.

For example, Zhang et al. [73] demonstrated the application of ANNs in automating medical image analysis, significantly reducing the time and subjectivity of traditional evaluation protocols.Although the study was imaging-based, the principles highlight the ANN's proficiency in feature extraction and pattern recognition-capabilities that can be extended to ADR prediction in oncology or tuberculosis, where clinical information can be framed and coded for supervised learning.

However, ANNs also suffer from significant drawbacks.ANNs require enormous quantities of labeled training data to avoid overfitting and may be susceptible to hyperparameter sensitivity, such as learning rate, network depth, and regularization.In addition, their decisions are generally not interpretable, which is challenging for clinical interpretability and trust.Hence, it is extremely crucial to couple ANN predictions with explainability techniques (e.g., LIME, SHAP) for real-world deployment in the context of pharmacovigilance.

Despite these challenges, ANNs are a highly successful modeling approach to ADR detection when combined with domain-specific feature engineering and adequate validation practices.

### Natural language processing (NLP) and text mining 2.4.1. Text mining and NLP for oncology ADR prediction
Text mining and Natural Language Processing (NLP) have become vital pharmacovigilance tools with a particular application in enhancing adverse drug reaction (ADR) prediction in oncology.These technologies facilitate the extraction of clinically useful information from large amounts of unstructured data sources such as EHRs, physician notes, and patient narratives normally inaccessible to traditional structureddata models [74].Non-image inputs, like genomic sequences or EHRs, are usually converted into grid-structured representations so that CNNs can process them.Building a temporal matrix with rows representing clinical features (such as diagnoses, prescriptions, and lab results) and columns denoting discretized time intervals is a popular method for working with EHR data.A numerical value, an embedding vector, or a binary presence indicator could be present in every cell.Multivariate pattern learning can be facilitated by grouping feature types into distinct channels, similar to the RGB channels in images.By converting free-text data to structured formats, NLP allows the systematic extraction of drug-event relationships, comorbidities, treatment regimens, and temporal relationships that are crucial for ADR risk assessment.

NLP has been especially useful in oncology, where critical diagnostic and prognostic data is often locked in narrative reports.For instance, Datta et al. [75] developed a framework to extract cancer-related biomarkers and prognostic variables from free-text surgical pathology reports, allowing for more personalized treatment stratification.Similarly, Wang et al. [76] utilized an NLP system for extracting disease stage, histological subtype, and treatment modalities from clinical notes of patients with lung cancer with high precision and recall rates increasing the granularity of patient phenotyping downstream for ADR modeling.Moreover, Houssein et al. [77] emphasized the necessity of NLP for the extraction of pharmacological patterns and ADR events from EHRs in complex treatment regimes like chemotherapy, where drug effects and patient responses are extremely heterogeneous.This capability is essential for populating machine learning models with dense, real-world clinical features that would otherwise not be reflected in structured databases.

Yet, text mining approaches are not without limitations.NLP models must contend with ambiguous language, non-standardized clinical terms, and errors introduced during the documentation process.Additionally, generalizability to other institutions is typically limited due to variations in EHR system architectures and reporting conventions.Model robustness is therefore assured only by large annotated corpora and regular retraining on in-domain texts.

Despite these challenges, the integration of NLP and ADR prediction models holds great promise especially in oncology, where the richness of clinical narratives offers untapped potential for early risk detection and personalized pharmacovigilance.Fig. 2 illustrates natural language processing that enables ADR signal extraction from unstructured sources through a pipeline that includes multiple steps of preprocessing, named entity recognition, and classification.

### Limitations and challenges of contemporary approaches in ADR prediction
### Limitations of traditional pharmacovigilance systems
Traditional PV systems, while necessary for post-marketing drug safety surveillance, are hampered by severe challenges that downplay their predictive capability.Chief among these is the long-standing issue of under-reporting-stemming from the voluntary nature of patient and healthcare professional ADR reporting-that leads to biased and incomplete data [16,78].The absence of obligatory reporting procedures contributes to delayed signal detection and truncates the external validity of risk assessment.

Moreover, current PV infrastructures are resource-intensive and reactive rather than proactive.Reporting, validating, and analyzing cases are associated with high administrative expenses, yet these activities barely result in timely ADR risk reduction.This inefficiency points to the inadequacy of conventional surveillance models under dynamic clinical settings, particularly in oncology, where treatment complexity demands faster, more precise information.

Another significant limitation is pharmacovigilance databases' heterogeneity and fragmentation.Unstandardized terminologies, reporting standards, and data formats are barriers to platform integration and constrained the scalability of machine learning application.Moreover, A. Yahya, P. Lobelo, A. Eram et al.

traditional PV systems lack capabilities for the identification of rare, delayed, or polypharmacy-related ADRs-events commonly encountered in oncology due to multidrug regimens and lengthy treatment durations [79][80][81][82].

These limitations highlight the need to augment pharmacovigilance with predictive analytics that have the capability to leverage large, heterogeneous data.The latter must integrate structured clinical data with real-world evidence in order to evolve from passive monitoring to proactive risk stratification.

### Supervised machine learning model limitations
Decision trees, random forests, support vector machines (SVMs), Ad-aBoost, and gradient boosting machines (GBMs) supervised learning algorithms are the foundation of the majority of adverse drug reaction (ADR) prediction models.Supervised learning algorithms make predictions on new examples by relying on large quantities of labeled training data to learn useful patterns.In oncology pharmacovigilance, however, high-quality, accurately labeled ADR datasets remain in short supply [83].This dearth of data is a powerful barrier to model validity and leads to overfitting, where models perform outstandingly well on training data but cannot generalize to novel clinical settings [84,85].

Interpretability likewise seems to be a critical constraint.Decision trees, though usually interpretable, are less so with increased tree depth-particularly where complicated treatment regimens, drug-drug interactions, or dynamic clinical statuses are involved [52].Ensemble methods like random forests and GBMs boost predictive power at the expense of interpretability, limiting their utility where interpretable decisions must be made in order to enable clinical adoption.

Support vector machines (SVMs), although well suited to highdimensional feature spaces, are very sensitive to the presence and distribution of labeled data.They are also influenced by kernel selection and hyperparameter tuning, and their decision-making processes are mostly transparent [86].

Boosting algorithms such as AdaBoost enhance classification accuracy, particularly for imbalanced data.Nevertheless, their sensitivity to noisy and misclassified instances can warp decision boundaries, especially when outliers overwhelm the training set [87].Likewise, GBMs, although robust, are computationally intensive and need careful parameter tuning (e.g., learning rate, tree depth) to prevent overfitting and instability [87].

In combination, these limitations highlight the challenge of model complexity vs. interpretability, data dependence vs. generalizabilityquestions that must be seriously balanced in using supervised models to forecast ADR in oncology.

### Challenges in unsupervised ADR modeling
Unsupervised learning techniques, including clustering algorithms such as K-means, offer an alternative approach to exploring adverse drug reaction (ADR) patterns when labeled data is not available.These techniques are helpful for uncovering latent patterns, patient subgroups, or novel drug-event associations in large clinical datasets.Their application in oncology pharmacovigilance, however, presents considerable challenges.

K-means clustering, although widely used due to its simplicity and scalability, requires the specification of the number of clusters () beforehand-a serious limitation when the underlying data distribution is unknown or highly heterogeneous [86,88,89].Specification of an incorrect value of  can result in underfitting (too few clusters) or overfitting (too many clusters), distorting the interpretation of ADR patterns and potentially misleading downstream clinical conclusions.

Furthermore, K-means assumes that the clusters are convex, isotropic, and homogeneous, which is rarely the case in heterogeneous biomedical data.In cancer, patient therapeutic responses are determined by many overlapping variables such as genetics, comorbidities, and drug combinations-attributes that tend to defy the assumptions of standard clustering models.

In addition, K-means is also initial position sensitive in terms of centroid and can get trapped in local optima in the case of high-dimensional or sparse data.This kind of instability makes outcomes less reproducible, particularly where clustering is being used for patient stratification or risk characterization.

Unsupervised approaches need to be blended with dimension reduction approaches (e.g., PCA, t-SNE) and measures of cluster validity to improve robustness.While these enhancements notwithstanding, because of the lack of any explicit labeling and limited clinical interpretability, they are most suitable for exploratory and not confirmatory ADR prediction.

### Limitations of deep learning for the prediction of oncology ADR
Deep learning (DL) models, e.g., convolutional neural networks (CNNs) and artificial neural networks (ANNs), have shown immense potential to handle complex, non-linear relationships among biomedical data.However, there are a few major limitations of their application for predicting adverse drug reaction (ADR) in the context of oncology.

Maybe the most critical issue is algorithmic bias and injustice.Such systems are extremely sensitive to the composition of their training set.If the data are skewed or homogeneous-i.e., capture some groups over-representatively and underrepresent or omit others-DL systems can amplify or even exacerbate health inequities in ADR risk prediction [90].This is especially an issue in cancer treatment, where heterogeneity among patients in genetics and comorbidities is a big player in drug response.

CNNs, which are used in imaging and structured data transformation, require extensive annotated datasets in order to learn generalizable features.Their reliance on extensive, diverse input data increases data preprocessing and annotation time and resource usage.Overfitting remains a threat despite the use of regularization methods [91].

Artificial Neural Networks (ANNs), while more tolerant of input structure, suffer from limitations in continuous learning.ANNs are susceptible to catastrophic forgetting-where new data overwrite old information-so it is challenging to add new pharmacovigilance signals over time.ANNs also offer no guaranteed convergence to an optimal solution and can become stuck in local minima, especially when trained on noisy or high-dimensional ADR datasets [92].

Finally, interpretability of DL models remains a fundamental challenge.Unlike decision trees or linear models, DL architectures are black boxes, offering limited transparency into feature contributions or decision logic.This transparency limitation restricts their uptake in clinical workflows where explainability is critical.

DL models must be paired with robust data governance, fairness audits, and explainable AI techniques (e.g., SHAP, attention mechanisms) in order to enhance their usability in the prediction of oncology ADRs.Without these practices, scalability and credibility in pharmacovigilance are constrained.

### Limitations of NLP-based ADR signal extraction
Text mining and Natural Language Processing (NLP) hold promising potential for identifying adverse drug reactions (ADRs) in unstructured sources such as electronic health records (EHRs), clinical narratives, and social media.The two methods are valuable in unearthing signals, which structured sets are prone to overlook.Their value is, however, restricted in the use in oncology pharmacovigilance by several critical limitations.

One of the key challenges is language inconsistency and ambiguity in unstructured data.Clinical notes include abbreviations, misspelling, and idiosyncratic language, while social media data include informal grammar, sarcasm, and noise.Such linguistic heterogeneity makes it difficult to accurately extract ADR-related information [74,[93][94][95][96]. NLP methods can read the context incorrectly-e.g., confusing negated statements ("no signs of nausea") with positive ADR events-or unable to distinguish between hypothetical, past, and present references to adverse events.

In addition, jargon specific to oncology in the field makes it more challenging.Identification of ADRs for targeted agents or immunotherapies requires awareness of clinical subtleties and drug-specific lexicons, for which general-purpose NLP tools are poorly trained.Errors in named entity recognition, relation extraction, and sentiment analysis can lead to false positives or missed ADR signals.

Besides, NLP models trained on the data of a single institution are not generalizable.Variations in documentation practices, EHR formats, and local medical vocabularies limit model portability across healthcare systems, inhibit large-scale deployment, and erode model stability.

Effective NLP-based ADR discovery systems must utilize state-ofthe-art techniques such as contextual embeddings (e.g., BERT), domain ontologies, and error correction based on rules for overcoming these drawbacks.External validation against multi-institutional corpora and harmonization against expert-curated dictionaries are equally important to ensure trust in clinical use.In NLP pipeline, domain adaptation is essential, especially when transferring ADR prediction models between healthcare institutions or between oncology sub-specialties (e.g., hematologic vs. solid tumors).Variability in terminology, abbreviations, coding conventions, and clinical note structure can cause distributional shifts that impair model performance.Table 3 summarizes key limitations concerning various ADR prediction approaches, tagging methodological and practical issues identified in the literature.

### Data infrastructure and challenges in ADR predictive modeling for oncology
Developing accurate and generalizable models for the prediction of adverse drug reactions (ADRs) in oncology depends heavily on the availability and quality of underlying data.Among the most prominent challenges is the small size, completeness, and standardization of datasets that are used to train artificial intelligence (AI) and machine learning (ML) models.As the complexity of models increases-especially with the application of deep learning-does the demand for large, diverse, and well-annotated data.However, the majority of existing ADR datasets are small-scale, domain-specific, or lack standard data formats because of their heterogeneous nature.

Preclinical cancer models, in vitro and in vivo, have emerged as valuable sources of data for pharmacogenomic insights [58,[97][98][99].While these models can be complementary to clinical datasets, they generally possess limited translational fidelity and need to be meticulously harmonized when combined with real-world patient data.Combination of preclinical findings with real-world evidence (RWE) data i.e., electronic health records (EHRs), cancer registries, and pharmacovigilance databases-has been shown to improve ADR signal detection [100,101].

The complexity of cancer treatment itself presents another daunting challenge.Polypharmacy, regimen switching, and comorbidities generate multidimensional noise that obscures clean signal detection [102][103][104].As a result, ML model performance in real-world deployment often lags despite promising results in controlled experimental settings [105,106].This divide underscores the necessity of developing robust data pipelines that can handle missing values, temporal incoherence, and heterogeneous outcome definitions [107,108].Recent developments have embraced large-scale AI-driven systems capable of mining EHRs and clinical trial data for ADR associations [52,109,110].More significantly, graph-based architectures like the Tumor-Biomarker Knowledge Graph have been demonstrated to infer implicit relations between toxicity profiles, patients, and drugs [111,112].These approaches herald a promising future for multimodal, multi-source data integration for ADR prediction.

Nonetheless, underlying data challenges persist.Many datasets remain incomplete, sparsely annotated, or biased towards ADRs of severe nature due to underreporting [113,114].Additionally, ADR association records are often noisy, inconsistently coded, or lack precise temporal resolution-causal inference being difficult with these [115].To overcome these challenges, future endeavors must invest in data standardization efforts, incentivized reporting mechanisms, and federated learning methods enabling cross-institutional model training without patient privacy trade-offs.

### Gaps in the literature
Despite growing interest in machine learning (ML) for the prediction of adverse drug reactions (ADR), certain important gaps in the literature remain to be completely addressed:

1. Remote Monitoring and Telemedicine: How can ML-based ADR prediction systems be adapted to support real-time monitoring and remote delivery of healthcare services-particularly in resourcescarce settings such as rural areas or developing countries, where access to trained healthcare providers is limited?2. Enhancing Robustness of Supervised Learning: In what ways can existing predictive models-particularly those based on supervised learning methods like decision trees and support vector machinesbe enhanced to mitigate the vulnerabilities introduced by small, noisy, or incorrectly labeled datasets?3. Multimodal Personalization: How do ML models integrate heterogeneous, patient-specific features such as real-time physiological signals (heart rate, SpO 2 , body temperature), demographics, and genomic profiles to offer personalized, context-aware ADR predictions that evolve dynamically with differing health states?

Addressing these gaps is the path toward moving from static ADR models to adaptive, patient-tailored prediction systems.This study con-

### Performance comparison of ML algorithms in oncology ADR prediction
A critical comparative evaluation of machine learning models applied in ADR prediction highlights each technique's strengths, limitations, and performance trade-offs.Fig. 4 summarizes key performance metrics and practical attributes for commonly used models, derived from experimental studies and literature benchmarks.

As seen from the table, Random Forest and Gradient Boosting Machines have the best overall accuracy and AUC and are therefore most suitable for structured, high-dimensional ADR datasets [52,58].Convolutional Neural Networks (CNNs) are also suitable but require a lot more training data and computational resources [70,91].Support Vector Machines (SVMs) have moderate accuracy but have high training times and lower interpretability [44,56].Because of its clearer feature importance and simpler structure, RF has a higher interpretability score than GBM.Workflow compatibility, robustness, efficiency, and interpretability are all combined to create the Clinical Applicability score.

Notably, simpler models such as AdaBoost may be comparable in imbalanced data but are prone to noise and very sensitive to parameter tuning [60,87].The lack of transparency of most models (excluding decision trees) hinders their straightforward clinical application, and thus explainability tools become critical [72,90].

### Integrated framework proposal
This study suggests an enhanced hybrid multimodal framework intended for reliable ADR prediction in oncology patients in response to reviewer comments and limitations noted in the literature.The framework, depicted in Fig. 5, incorporates a variety of data sources, such as unstructured clinical notes, imaging data, physiological signals (e.g., SpO 2 , HR, BP), and structured clinical records.Specialized modules process each data stream: CNNs process image data, transformer-based NLP models process text analytics, and LSTM-based encoders process timeseries physiological signals.Early feature-level fusion is used in the core hybridization strategy, which is followed by a deep ensemble predictor that combines the advantages of model-agnostic interpretability (e.g., SHAP or attention weights) with data-driven deep learning.

The architecture begins by ingesting multimodal patient data, including structured clinical features (e.g., age, weight, treatment history) and real-time physiological signals (e.g., SpO 2 , heart rate, temperature).Preprocessing and normalization of the data streams are performed by feature engineering modules to be input into a Convolutional Neural Network (CNN) that learns hierarchical representations of the patient profile.The embeddings are then input into a Random Forest (RF) classifier that has been trained on known ADR outcomes.

This architecture combines the strength of CNNs in identifying complex patterns and RF's resistance to noise and overfitting.In order to address the unavoidable interpretability challenge, the model consists of post-hoc explainability layers with SHAP values, allowing clinicians to view which features have the strongest contribution to each ADR prediction.

Besides, the system can support deployment in telemedicine environments.Its modularity allows for the incorporation of remote monitoring instruments for real-time ADR risk scoring even in low-resource settings.Incorporating deep learning, ensemble modeling, and explainable AI,   the framework aims to provide a clinically meaningful and scalable solution to ADR prediction in oncology.

In order to complement the model-comparative analysis, Fig. 6 presents a graphical summary of the primary dimensions that have been compared between the machine learning models.They are accuracy, interpretability, training time, real-time applicability, and clinical application-each measured on a 0 to 1 scale for comparison.Fig. 6 suggests Random Forest and Gradient Boosting Machines take the middle path of being highly precise with moderate explainability, so they are strong contenders for structured ADR datasets.CNNs are very precise but have heavy computational loads and low transparency.Support Vector Machines (SVMs) and AdaBoost are stable across moderate datasets but lack scalability and deployment in real-time.This comparative narrative emphasizes the importance of aligning model selection with clinical objectives.

### Chemotherapy regimens and cancer type-specific drug profiles
More insight into drug-cancer pairings is required in order to place ADR prediction into perspective in oncology.Cancers with representative chemotherapy regimens are given in Table 4 and are taken from Wahlang et al. [116].Key adverse drug reactions (ADRs) by regimen are summarized in Table 4; however, [116] also discusses aggregated data on frequency and severity (e.g., CTCAE grading).Only high-level observations are made here to prevent overgeneralization because these trends differ depending on the patient population, dosage, and clinical setting.

Abbreviations: Ca = Cancer, NHL = Non-Hodgkin's Lymphoma.These regimens are frequently implicated in severe ADRs, as reflected in Table 4, and highlight the importance of integrating regimenspecific features into machine learning frameworks.Mapping specific drug combinations to ADR incidence can enhance feature representation in supervised learning models and inform clinical risk stratification.

Along with systemic cancers, patients receiving therapies for oral cancers, most notably squamous cell carcinoma, also have severe adverse drug reactions (ADRs) with chemoradiotherapy.Among the most common ADRs dental in nature are mucositis, xerostomia, osteoradionecrosis, and increased risk of infection, which all significantly affect quality of life and therapy compliance.ML can be used in dental oncology to forecast oral adverse drug reactions (ADRs) like osteonecrosis, xerostomia, and mucositis.In order to facilitate early detection and individualized care, these models may incorporate oral imaging, dental records, and systemic treatment data.A summary of the ML models used in ADR prediction based on important deployment-relevant parameters is given in Table 5.

### Discussion
This critique summarizes a decade of machine learning (ML)-based adverse drug reaction (ADR) prediction research in oncology, highlighting methodological strengths but also translational challenges.Multiple supervised models such as Random Forests and Gradient Boosting Machines have repeatedly proved to be top-performing across structured datasets [52,58].On the other hand, advanced architectures like CNNs and ANNs have robust feature learning ability but come with poor interpretability and heavy computing costs [70,91].Techniques like SHAP and LIME are evolving into very important tools in explaining black-box models in a more human-centered manner [72,90].Although attributing predictions to input features improves interpretability, SHAP's clinical usefulness in ADR contexts is still restricted.Although it offers local (perpatient) explanations, clinicians may find it cognitively complex and lack temporal awareness.Additionally, it makes the assumption that features are independent, which might not be true in clinical settings that are correlated.Therefore, without integration into more intuitive or domain-aware interpretability frameworks, SHAP by itself might not provide fully actionable insights, even though it is helpful.

While good at prediction, one too frequent limitation throughout literature has been a lack of high-quality, multi-institutional, large-sized datasets with structured clinical data, physiological vital sign information, and pharmacogenomic biomarkers.Flaws of prevailing practices on annotated data cause external model generalizability as well as cross-validation challenges as well [113,115].Throughout real fielddeployment scenarios, ML algorithms fail in performing equally as good because alterations take place within data distributions and lacking due to their not exhaustive recording of related health records [109,110].

Furthermore, regulatory and ethical barriers are in the way of easy clinical integration.ADR prediction tools must be compliant with data privacy (e.g., GDPR, HIPAA), equitable across all demographic subgroups, and rigorously audited post-deployment.All of these points are overlooked in technical reports and must be urgently given priority so as not to deploy ADR prediction tools that are merely precise but also dangerous and unfair to use.The optimal way forward is hybrid architectures that fuse real-time physiologic information with multimodal static inputs (e.g., treatment history, demographics).These models can adaptively personalize risk assessments and support applications like remote monitoring, especially in telemedicine or resource-poor settings.Their embedding in clinical workflows and scalability, however, remains an open research area.

In conclusion, while the ML context for ADR prediction is rich in algorithmic innovation, transforming these successes into clinical utility rests on prioritizing data quality, interpretability, regulatory consistency, and integration with infrastructure.Next-generation research must focus on federated learning, multimodal data harmonization, and co-design of tools with clinicians to span the gap between model development and bedside use.Federated learning makes it possible to model ADR across institutions without sharing data, but it has drawbacks such as heterogeneous data, unbalanced infrastructure, privacy risks from gradient leakage, and regulatory obstacles.Oncology settings require customized FL strategies.

### Conclusion and future directions
This review has presented a comprehensive overview of machine learning (ML) techniques as they have been applied to adverse drug reaction (ADR) prediction in oncology.With the heightened use of complex chemotherapeutic regimens and targeted therapies comes the need for robust, personalized models with the ability to predict ADRs and avert harm.While classical supervised models such as decision trees and support vector machines provide interpretability and sufficient accuracy, ensemble methods and deep learning models gain more predictive power at the cost of transparency and computational effort.

We highlighted the emergence of hybrid models that leverage multimodal data sources-including patient demographics, clinical history, physiological signals, and genomic profiles-charting a course toward more dynamic and personalized ADR prediction systems.In addition, explainability tools such as SHAP and LIME are bridging the interpretability gap, making complex models more clinically implementable.

Despite these advances, several challenges persist.Data fragmentation, class imbalance, and lack of standardized annotations continue to limit generalizability and reproducibility.Furthermore, the absence of real-world validation and disregard for regulatory, ethical, and infrastructural constraints are barriers to deployment in clinical practice.

Looking forward, future research must prioritize the development of large, heterogeneous, and multimodal datasets, the implementation of federated and privacy-preserving learning pipelines, and the development of clinician-in-the-loop systems to translate predictive outputs into real-world decision-making.Continued focus on explainability, fairness, and cross-institutional validation will be paramount to translate these models from experimental studies to bedside applications.Expanding predictive models to other similar fields, i.e., dental oncology, may have the added benefits in integrated care pathways In this way, machine learning can be extended beyond prediction to proactive and equitable clinical risk management in oncology.Ongoing efforts are starting to address the lack of data in oncology ADR prediction.Data standardization and federated analytics are encouraged by platforms such as OHDSI (through OMOP CDM) and EU consortia (like IMI-PREFER).These initiatives set the foundation for interoperable, machine learningready datasets, even though no single resource is specifically focused on oncology-ADR.

### CRediT authorship contribution statement
Fig. 1.Conceptual representation of factors influencing ADR prediction in oncology.

Fig. 2. Illustrative pipeline for ADR extraction from clinical notes and social media using NLP.

Fig. 3. Data flow for ADR prediction in oncology.

Fig. 4. Heatmap showing comparative performance and applicability of machine learning models for ADR prediction.

tributes to the literature by preprocessing a multimodal patient dataset comprising physiological indicators (heart rate, SpO 2 , body temperature) and demographic factors (age, gender, height, weight).The proposed framework applies ensemble learning and deep neural networks to mitigate challenges posed by sparsely labeled data.The model aims to make very personalized Androgen Deprivation Therapy (ADT) risk predictions and enhance safety across many oncology treatment scenarios through the integration of real-time signals and individual-level characteristics.As Fig.3illustrates, ADR prediction models rely on harmonized data from EHRs, clinical trials, and pharmacovigilance sources pooled across preprocessing pipelines.Particularly important for ADR prediction in oncology are physiological indicators like heart rate variability (HRV), peripheral oxygen saturation (SpO 2 ), body temperature, blood pressure, respiratory rate, and electrocardiogram (ECG) readings.Particularly in reaction to medications like doxorubicin, bleomycin, or VEGF inhibitors, these metrics can act as early markers for common adverse drug reactions (ADRs) like cardiotoxicity, respiratory distress, infectioninduced fever, and hypertensive episodes.Wearable biosensors, such as fingertip pulse oximeters, adhesive patches, and smartwatches, are making it more and more feasible to collect these signals practically.Such signals can be temporally aligned with structured clinical records from electronic health records (EHRs) and streamed to cloud-based platforms when they are continuously monitored.This integration improves the model's sensitivity to acute or subtle ADR patterns and supports realtime risk stratification.

.Yahya, P. Lobelo, A. Eram et al.

Fig. 5. Overview of machine learning framework integrating clinical, physiological, textual, and imaging data for ADR prediction in oncology patients.

Fig. 6.Bar chart comparing key attributes of machine learning models for ADR prediction.

Writing -original draft, Formal analysis, Writingreview & editing, Methodology, Conceptualization, Investigation.Phatsimo Lobelo: Formal analysis, Writing -review & editing.Afiya Eram: Investigation, Funding acquisition, Writing -review & editing.Sana Al-

Summary of Common ADRs in Frequently Used Anticancer Drugs (Adapted fromSunny et al., 2017 [19]).

Comparison of Supervised Machine Learning Models for ADR Prediction.

[116]n Chemotherapeutic Regimens by Cancer Type[116].

Comparison of ML Models in ADR Prediction: Accuracy, Interpretability, and Clinical Readiness.


### Acknowledgement

The authors acknowledge the support provided by Manipal Academy of Higher Education, Manipal in carrying out this work.The author I.A. Badruddin extends his appreciation to the Deanship of Research and Graduate Studies at King Khalid University for supporting through Large Research Project under RGP.2/460/46.

RGP.2/460/46

### Data availability

No data was used for the research described in the article.

### Declaration of competing interest

A. Yahya

The authors declare that they have no known competing financial interests or personal relationships that could have appeared to influence the results and interpretations reported in this study.


## References
**[1]** Introduction . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 2.
**[2]** pp. 3.
**[3]** Supervised machine learning pp. 4.
**[4]** pp. 4.
**[5]** 2.3. Random forests . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 5.
**[6]** Gradient boosting machines.
**[7]** 2.5. AdaBoost (adaptive boosting) . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 5.
**[8]** 2.3. Unsupervised ADR prediction methods . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 6 2.3.1. K-means clustering . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 6.
**[9]** Deep learning.
**[10]** Convolutional neural networks.
**[11]** pp. 7.
**[12]** Natural language processing pp. 7.
**[13]** pp. 7.
**[14]** Machine learning on big data: opportunities and challenges *L Zhou et al.* *Neurocomputing*.
**[15]** Deep learning applications for predicting pharmacological properties of drugs and drug repurposing using transcriptomic data *A Aliper et al.* *Mol. Pharm* (7).
**[16]** Predicting neurological adverse drug reactions based on biological, chemical and phenotypic properties of drugs using machine learning models *S Jamal et al.* *Sci. Rep* (1) pp. 872.
**[17]** Computational models for the prediction of adverse cardiovascular drug reactions *S Jamal et al.* *J. Transl. Med*.
**[18]** Clinical text data in machine learning: systematic review *I Spasic and G Nenadic* *JMIR Med. Inform* (3) pp. 17984.
**[19]** A review of statistical and machine learning methods for modeling cancer risk using structured clinical data *A Richter and T Khoshgoftaar* *Artif. Intell. Med*.
**[20]** Efficient machine learning for big data: a review *O Al-Jarrah et al.* *Big Data Res* (3).
**[21]** Analyzing adverse drug reaction using statistical and machine learning methods: a systematic review *H Kim et al.* *Medicine* (25) pp. 29387.
**[22]** Data-driven approach to detect and predict adverse drug reactions *T.-B Ho et al.* *Curr. Pharm. Des* (23).
**[23]** An mcem framework for drug safety signal detection and combination from heterogeneous real world evidence *C Xiao et al.* *Sci. Rep* (1) pp. 1806.
**[24]** Semi-supervised learning algorithm for identifying high-priority drug-drug interactions through adverse event reports *N Liu et al.* *IEEE J. Biomed. Health Inform* (1).
**[25]** Investigation of single and multiple mutations prediction using binary classification approach *T Ponraj and J Charles* *Intell. Autom. Soft Comput* (1).
**[26]** The efficiency of machine learning algorithms in the prediction of drug reactions in clinical settings *C Agbonkhese et al.* *Indian J. Comput. Sci. Eng* (6).
**[27]** Predicting adverse drug reaction outcomes with machine learning *A Chen* *Int. J. Commun. Med. Public Health* (3) pp. 901.
**[28]** A systematic prediction of adverse drug reactions using pre-clinical drug characteristics and spontaneous reports *C Ngufor et al.*.
**[29]** Using machine learning for pharmacovigilance: a systematic review *P Pilipiec et al.* *Pharmaceutics* (2) pp. 266.
**[30]** Post marketing surveillance of suspected adverse drug reactions through spontaneous reporting: current status, challenges and the future *M Alomar et al.* *Ther. Adv. Drug Saf* pp. 2042098620938595.
**[31]** Challenges and opportunities for mining adverse drug reactions: perspectives from pharma, regulatory agencies, healthcare providers and consumers *G Gonzalez-Hernandez et al.* *Database* pp. 71.
**[32]** Assessment of adverse effects of most commonly prescribed anticancer drugs in a tertiary care teaching hospital *S Sunny et al.* *Indian J. Pharm. Pract* (4).
**[33]** Improving cancer immunotherapy using nanomedicines: progress, opportunities and challenges *J Martin et al.* *Nat. Rev., Clin. Oncol* (4).
**[34]** Pan, Combination strategies to maximize the benefits of cancer immunotherapy *S Zhu et al.* *Int. J. Pediatr. Hematol./oncol* (1) pp. 156.
**[35]** Development of immunotherapy combination strategies in cancer *T Yap et al.* *Cancer Discov* (6).
**[36]** The value of patient reporting to the pharmacovigilance system: a systematic review *P Inácio et al.* *Br. J. Clin. Pharmacol* (2).
**[37]** An overview of world-wide master key for drug safety monitoring (pharmacovigilance) and its role in India *J Pant et al.* *J. Pharamacovigil* pp. 325.
**[38]** Pharmacovigilance: past, present and future *V Londhe et al.* *Asian J. Pharm. Clin. Res* (2).
**[39]** Promoting and protecting public health: how the European Union pharmacovigilance system works *A Santoro et al.* *Drug Safety*.
**[40]** History of pharmacovigilance and drug safety *P Agrawal et al.* *World J. Pharm. Res*.
**[41]** Prevalence and predictors of patients reporting adverse drug reactions to health care providers during oral targeted cancer treatment *S Monestime et al.* *J. Am. Pharm. Assoc* (1).
**[42]** Significance of machine learning in healthcare: features, pillars and applications *M Javaid et al.* *Int. J. Intell. Netw*.
**[43]** Non-coding rna in cancer drug resistance: underlying mechanisms and clinical applications *X Zhou et al.* *Front. Oncol* pp. 951864.
**[44]** Predictive and prognostic biomarkers in colorectal cancer: a systematic review of recent advances and challenges *V Das et al.* *Biomed. Pharmacother*.
**[45]** Prognostic and predictive molecular biomarkers for colorectal cancer: updates and challenges *E Koncina et al.* *Cancers* (2) pp. 319.
**[46]** Molecular characterization and biomarker identification in colorectal cancer: toward realization of the precision medicine dream *G Goel* *Cancer Manag. Res*.
**[47]** Validation of the usefulness of artificial neural networks for risk prediction of adverse drug reactions used for individual patients in clinical practice *S Imai et al.* *PLoS ONE* (7) pp. 236789.
**[48]** Machine learning and ai in business intelligence: trends and opportunities *J Bharadiya* *Int. J. Comput* (1).
**[49]** The impact of machine learning on patient care: a systematic review *D Ben-Israel et al.* *Artif. Intell. Med* pp. 101785.
**[50]** Insight into risk factors, pharmacogenetics/genomics, and management of adverse drug reactions in elderly: a narrative review *C Bellanca et al.* *Pharmaceuticals* (11) pp. 1542.
**[51]** Pharmacovigilance *W Organization* [www.who.int](https://www.who.int/teams/regulation-prequalification/regulation-and-safety/pharmacovigilance) [www.who.int](https://www.who.int/teams/regulation-prequalification/regulation-and-safety/pharmacovigilance).
**[52]** Opportunities and challenges of pharmacovigilance in special populations: a narrative review of the literature *Y Li et al.* *Ther. Adv. Drug Saf* pp. 20420986231200746.
**[53]** Pharmacovigilance in oncology *P Baldo et al.* *Int. J. Clin. Pharm*.
**[54]** A Narrative Review on Adverse Drug Reactions Reporting: Current Practices and Challenges *S Tadge et al.*.
**[55]** A Narrative Review on Adverse Drug Reactions Reporting: Current Practices and Challenges *M Publications*.
**[56]** An overview of the supervised machine learning methods *V Nasteski* *Horizons B* (51-62) pp. 56.
**[57]** Machine learning algorithms-a review *B Mahesh* *Int. J. Sci. Res* (1).
**[58]** A literature review on supervised machine learning algorithms and boosting process *M Praveena and V Jaiganesh* *Int. J. Comput. Appl* (8).
**[59]** Insights into the molecular mechanisms and nanoparticle-based therapies for gastric cancer: a review *S Chauhan et al.* *Results Eng* pp. 101324.
**[60]** Ensemble deep learning model for protein secondary structure prediction using nlp metrics and explainable ai, Results Eng *U Vignesh et al.* pp. 101687.
**[61]** Review of machine learning applications in additive manufacturing *S Inayathullah and R Buddala* *Results Eng* pp. 103676.
**[62]** *A Yahya et al.*.
**[63]** Analysis of various decision tree algorithms for classification in data mining *B Gupta et al.* *Int. J. Comput. Appl* (8).
**[64]** Decision tree models for data mining in hit discovery *F Hammann and J Drewe* *Expert Opin. Drug Discov* (4).
**[65]** Decision tree-based data stratification method for the minimization of the masking effect in adverse drug reaction signal detection *J Wei et al.* *Appl. Sci* (23) pp. 11380.
**[66]** Develop an adr prediction system of Chinese herbal injections containing panax notoginseng saponin: a nested case-control study using machine learning *X.-W Wu et al.* *BMJ Open* (9) pp. 61457.
**[67]** Structure based thermostability prediction models for protein single point mutations with machine learning tools *L Jia et al.* *PLoS ONE* (9) pp. 138022.
**[68]** Supervised machine learning algorithms: classification and comparison *F Osisanwo et al.* *Int. J. Comput. Trends Technol* (3).
**[69]** Machine learning algorithms: a review *D Pandey et al.* *Mach. Learn* (02).
**[70]** Drug target interaction prediction using support vector machine (svm) *B Yaseen*.
**[71]** Random forest *S Rigatti* *J. Insur. Med* (1).
**[72]** Machine learning guided association of adverse drug reactions with in vitro target-based pharmacology *R Ietswaart et al.* pp. 57.
**[73]** Deep learning versus gradient boosting machine for pan evaporation prediction *A Malik et al.* *Eng. Appl. Comput. Fluid Mech* (1).
**[74]** Machine Learning to Predict Adverse Drug Reaction or Event Based on Electronic Health Records: a Systematic Review and Meta-Analysis *Q Hu and X Li*.
**[75]** Unsupervised machine learning for networking: techniques, applications and research challenges *M Usama et al.* *IEEE Access*.
**[76]** An unsupervised machine learning algorithms: comprehensive review *S Naeem et al.* *Int. J. Comput. Digit. Syst*.
**[77]** A comprehensive survey of clustering algorithms *D Xu and Y Tian* *Ann. Data Sci*.
**[78]** A survey on clustering algorithms and complexity analysis *S Firdaus and M Uddin* *Int. J. Comput. Sci. Issues* (2) pp. 62.
**[79]** Clustering without overrepresentation *S Ahmadian et al.*.
**[80]** What is deep learning? -deep learning explained *Web Amazon and Services* [aws.amazon.com](https://aws.amazon.com/what-is/deep-learning/) [aws.amazon.com](https://aws.amazon.com/what-is/deep-learning/).
**[81]** Bimpadr: a deep learning framework for predicting adverse drug reactions in new drugs *S Li et al.* *Molecules* (8) pp. 1784.
**[82]** Predicting adverse drug reactions from social media posts: data balance, feature selection and deep learning *J.-Y Huang et al.* *Healthcare* (4) pp. 618.
**[83]** Convolutional Neural Networks: A Comprehensive Guide *J Cardete*.
**[84]** Research on adverse drug reaction prediction model combining knowledge graph embedding and deep learning *Y Li et al.*.
**[85]** Artificial neural networks definition, explanation, and use cases *V Ventures* [www.vationventures.com](https://www.vationventures.com/glossary/artificial-neural-networks-definition-explanation-and-use-cases) [www.vationventures.com](https://www.vationventures.com/glossary/artificial-neural-networks-definition-explanation-and-use-cases).
**[86]** State-of-the-art review of artificial neural networks to predict, characterize and optimize pharmaceutical formulation *S Wang et al.* *Pharmaceutics* (1) pp. 183.
**[87]** Applications of artificial neural networks in microorganism image analysis: a comprehensive review from conventional multilayer perceptron to popular convolutional neural network and potential visual transformer *J Zhang et al.* *Artif. Intell. Rev* (2).
**[88]** Text mining: challenges and future directions, in: 2015 2nd International Conference on Electronics and Communication Systems (ICECS) *A Akilan*.
**[89]** A frame semantic overview of nlp-based information extraction for cancer-related ehr notes *S Datta et al.* *J. Biomed. Inform* pp. 103301.
**[90]** Information extraction for populating lung cancer clinical research data *L Wang et al.*.
**[91]** Machine learning techniques for biomedical natural language processing: a comprehensive review *E Houssein et al.* *IEEE Access*.
**[92]** Harnessing social media data for pharmacovigilance: a review of current state of the art, challenges and future directions *D Pappa and L Stergioulas* *Int. J. Data Sci. Anal* (2).
**[93]** Healthcare students' knowledge, attitude and perception of pharmacovigilance: a systematic review *M Alwhaibi and N Al Aloola* *PLoS ONE* (5) pp. 233393.
**[94]** Pharmacovigilance and spontaneous adverse drug reaction reporting: challenges and opportunities *M Desai* *Perspect. Clin. Res* (4).
**[95]** Awareness, knowledge, attitude and practice of adverse drug reaction reporting among health workers and patients in selected primary healthcare centres in Ibadan, Southwestern Nigeria *R Adisa and T Omitogun* *BMC Health Serv. Res*.
**[96]** Factors associated with underreporting of adverse drug reactions by patients: a systematic review *C Costa et al.* *Int. J. Clin. Pharm* (6).
**[97]** Utilizing social media data for pharmacovigilance: a review *A Sarker et al.* *J. Biomed. Inform*.
**[98]** Exploratory pharmacovigilance with machine learning in big patient data: a focused scoping review *B Kaas-Hansen et al.* *Basic Clin. Pharmacol. Toxicol* (3).
**[99]** Supervised machine learning-based decision support for signal validation classification *M Imran et al.* *Drug Safety* (5).
**[100]** A comprehensive review on adverse drug reactions (adrs) detection and prediction models *A Pandit and S Dubey*.
**[101]** A review of ensemble learning and data augmentation models for class imbalanced problems: combination, implementation and evaluation *A Khan et al.* *Expert Syst. Appl* pp. 122778.
**[102]** Research on k-value selection method of k-means clustering algorithm *C Yuan and H Yang* *J -Multidiscipl. Sci. J* (2).
**[103]** K-means clustering algorithms: a comprehensive review, variants analysis, and advances in the era of big data *A Ikotun et al.* *Inf. Sci*.
**[104]** Machine learning and deep learning: a review of methods and applications *K Sharifani and M Amini* *World Inf. Technol. Eng. J* (07).
**[105]** Convolutional neural networks: a survey *M Krichen* *Computers* (8) pp. 151.
**[106]** Deep learning modelling techniques: current progress, applications, advantages, and challenges *S Ahmed et al.* *Artif. Intell. Rev* (11).
**[107]** A survey of the applications of text mining in financial domain *B Kumar and V Ravi* *Knowl.-Based Syst*.
**[108]** Using text mining for study identification in systematic reviews: a systematic review of current approaches *A O'mara-Eves et al.* *Syst. Rev*.
**[109]** Natural language processing: state of the art, current trends and challenges *D Khurana et al.* *Multimed. Tools Appl* (3).
**[110]** Text mining challenges and applications-a comprehensive review *M Khan et al.* *Int. J. Comput. Sci. Netw. Secur* (12) pp. 138.
**[111]** In vitro human cell line models to predict clinical response to anticancer drugs *N Niu and L Wang* *Pharmacogenomics J* (3).
**[112]** Patient-derived xenografts: a relevant preclinical model for drug development *L Pompili et al.* *J. Exp. Clin. Cancer Res*.
**[113]** How to find the right drug for each patient? Advances and challenges in pharmacogenomics *A Kalamara et al.* *Curr. Opin. Syst. Biol*.
**[114]** Caveat medicus: clinician experiences in publishing reports of serious oncology-associated adverse drug reactions *C Bennett et al.* *PLoS ONE* (7) pp. 219521.
**[115]** Suspected adverse drug reactions related to breast cancer chemotherapy: disproportionality analysis of the Brazilian spontaneous reporting system *F Barcelos et al.* *Front. Pharmacol* pp. 498.
**[116]** Therapeutic drug monitoring of oral targeted antineoplastic drugs *A Mueller-Schoell et al.* *Eur. J. Clin. Pharmacol*.
**[117]** Oral antineoplastic agents: how do we care about adherence? *M Barillet et al.* *Br. J. Clin. Pharmacol* (6).
**[118]** Chemotherapy-induced adverse drug reactions in oncology patients: a prospective observational survey *D Chopra et al.* *Indian J. Med. Paediatr. Oncol* (01).
**[119]** Predicting risk of adverse drug reactions in older adults *A Lavan and P Gallagher* *Ther. Adv. Drug Saf* (1).
**[120]** Adverse drug reactions, multimorbidity and polypharmacy: a prospective analysis of 1 month of medical admissions *R Osanlou et al.* *BMJ Open* (7) pp. 55551.
**[121]** *A Yahya et al.*.
**[122]** A neural network-based method for polypharmacy side effects prediction *R Masumshah et al.* *BMC Bioinform*.
**[123]** Hospitalization in older patients due to adverse drug reactions-the need for a prediction tool *N Nair et al.* *Clinical Interventions in Aging*.
**[124]** Machine learning models in electronic health records can outperform conventional survival models for predicting patient mortality in coronary artery disease *A Steele et al.* *PLoS ONE* (8) pp. 202344.
**[125]** Opportunities and challenges in developing deep learning models using electronic health records data: a systematic review *C Xiao et al.* *J. Am. Med. Inform. Assoc* (10).
**[126]** Adverse drug reaction discovery using a tumor-biomarker knowledge graph *M Wang et al.* *Front. Genet* pp. 625659.
**[127]** Improving multi-tumor biomarker health check-up tests with machine learning algorithms *H.-Y Wang et al.* *Cancers* (6) pp. 1442.
**[128]** Improving drug safety: from adverse drug reaction knowledge discovery to clinical implementation *Y Tan et al.* *Methods*.
**[129]** Knowledge graph prediction of unknown adverse drug reactions and validation in electronic health records *D Bean et al.* *Sci. Rep* (1) pp. 16416.
**[130]** A prediction model-based algorithm for computer-assisted database screening of adverse drug reactions in the Netherlands *J Scholl et al.* *Pharmacoepidemiol. Drug Saf* (2).
**[131]** Adverse drug reactions due to cancer chemotherapy in a tertiary care teaching hospital *J Wahlang et al.* *Ther. Adv. Drug Saf* (2).
