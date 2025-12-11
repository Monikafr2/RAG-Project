# A web-based tool utilizing machine learning algorithms for predicting illicit drug use in emergency departments
Tsung-Chien Lu
Chih-Chuan Lin
Null- Weng
Fan-Ya Chou
Cheng- Chung Fang

Department of Emergency Medicine
National Taiwan University Hospital

Taipei City
Taiwan, Department of Emergency Medicine
College of Medicine
National Taiwan University

Taipei City
Taiwan, Department of Emergency Medicine
Linkou Chang Gung Memorial Hospital and College of Medicine
Chang Gung University

Taoyuan City
Taiwan, School of Medicine
Chang-Gung University

Taoyuan City
Taiwan, Department of Emergency Medicine
National Taiwan University Hospital

Taipei City
Taiwan, Department of Emergency Medicine
College of Medicine
National Taiwan University

Taipei City
Taiwan, Department of Emergency Medicine
National Taiwan University Hospital

7 Chung Shan S. Rd., Zhongzheng Dist

100225
Taipei City
Taiwan

Publishd on June 30, 2025

Background: Identifying illicit drug use through urine testing is time-consuming in the era of new psychoactive substances.This study aimed to develop a machine learning (ML) prediction model for early identification of illicit drug use in suspected emergency department (ED) patients.Methods: Data from the Taiwan Emergency Department Drug Abuse Surveillance (TEDAS) database (2020-2023) was used.Six feature categories-demographics, triage data, referral source, symptoms, physical findings, and clinical characteristics-were included.The primary outcome was positive urine results for illicit drugs, confirmed by liquid chromatography-tandem mass spectrometry.Data were divided chronologically into training/validation and testing sets.Three supervised ML algorithms, including random forest, CatBoost, and light gradient boosting machine, were tested using K-fold cross-validation, and performance was evaluated by the area under the receiver operating characteristic curve (AUC) in the test set.Results: The analysis included 13,615 urine test results from ED cases, identifying 3,185 positive cases (23.4%).A total of 9,529 cases (2020-2022) formed the training/validation cohort, and 4,086 (2023) were used for testing.Twenty features were used to construct the prediction model.The CatBoost classifier performed best, achieving an AUC of 0.846 (95% confidence interval [CI]: 0.831-0.859) in the testing cohort.A web-based tool and mobile apps were implemented to assist emergency physicians in predicting illicit drug use.Conclusions: The machine learning model effectively predicts illicit drug use in ED patients and has been successfully implemented for free access.Further analysis is needed to assess post-implementation performance and its potential for use in other countries.

### Introduction
The global surge of novel psychoactive substances (NPS), including synthetic cathinones, synthetic cannabinoids, phenethylamines, piperazines, and tryptamines, poses a significant challenge to public health and substance abuse management [1,2,3].Marketed as "research chemicals," "bath salts," or "plant foods", NPS serve as legal alternatives to traditional illicit drugs like methamphetamine, cocaine, and 3,4methylenedioxymethamphetamine (MDMA), contributing to their widespread use [4].Polysubstance use, where patients consume multiple drugs simultaneously, has become increasingly prevalent, with study like Sweden's STRIDA project reporting that approximately 50 % of illicit drug cases involve multiple substances [5].In Europe, NPS products may contain mixtures of up to seven compounds, with synthetic cathinones detected in over 25 % of these blends [6].This complexity blurs traditional toxidrome patterns, which emergency physicians rely on to identify drugs like amphetamines or opioids, thus complicating accurate diagnosis in emergency departments (EDs).

Current state-of-the-art (SOTA) approaches for detecting NPS include advanced analytical techniques and computational methods.Liquid chromatography-tandem mass spectrometry (LC-MS/MS) is the gold standard of analytical technique for detecting illicit drugs including NPS [7,8].It combines liquid chromatography, which separates complex mixtures based on chemical properties, with tandem mass spectrometry, which identifies compounds by their mass-to-charge ratios, enabling precise identification (high sensitivity) of diverse substances in biological samples like urine [8].Recent advancements, such as highresolution mass spectrometry (HRMS) and quadrupole time-of-flight (Q-TOF) systems, have further enhanced the detection of unknown NPS compounds [9].However, these methods are costly, require specialized equipment and expertise, and have turnaround times of hours to days, rendering them impractical for real-time ED diagnostics [10].Traditional urine drug screen immunoassays, while rapid and costeffective, suffer from high false positive or false negative rates for NPS due to their structural diversity and limited cross-reactivity [11,12,13].Efforts to develop NPS-specific immunoassays are underway but remain limited in scope and validation for polysubstance use [14].Machine learning (ML) has emerged as a SOTA tool for medical diagnostics, with applications in predicting drug toxicity or classifying substance use based on clinical or chemical data [15,16].However, ML models for NPS detection in ED settings are scarce and often rely on retrospective data, limiting their real-time utility [17].

In Taiwan, NPS use has surged since the early 2000s [18], with the Taiwan Emergency Department Drug Abuse Surveillance (TEDAS) project, established in 2019, revealing that over 50 % of recreational drugs detected in ED cases are NPS, often in polysubstance combinations [7].While TEDAS employs LC-MS/MS for comprehensive testing, results take several days, underscoring the need for rapid diagnostic tools.Although self-reported surveys from 2014 indicate a stable lifetime drug use prevalence of 1.4 %, the consumption of "club drugs," particularly NPS, has risen significantly [19,20].The unpredictable and severe effects of NPS place a substantial burden on EDs [21], necessitating tools for early identification and management of illicit drug use.

This study leverages the TEDAS nationwide registry, which systematically collects clinical data and urine samples from suspected ED cases, to develop an ML-based prediction tool for identifying illicit drug use among ED patients in Taiwan.Unlike LC-MS/MS, our tool provides realtime diagnostic support, and unlike immunoassays, it accounts for the complexity of NPS and polysubstance use.By integrating ML algorithms with clinical data, we aim to create a decision support tool that enhances emergency physicians' ability to predict illicit drug use effectively, addressing the limitations of current SOTA approaches.

### Materials and methods
### Study design, setting, and population
To develop an ML-based prediction tool for identifying illicit drug use among ED patients in Taiwan, this retrospective cohort study leveraged data from the TEDAS database, which is a nationwide deidentified repository that systematically collects clinical manifestations and urine sample analyses from ED patients suspected of illicit drug use.The study included all patients presenting to the EDs of participating hospitals from 2020 to 2023 who underwent urine drug screening due to suspected illicit drug use.Suspicion was based on at least one of 14 standardized clinical criteria, established through expert consensus [7], including bizarre behavior, first-time seizure, abnormal gaze, sympathomimetic toxidrome, altered mental status, out-ofhospital cardiac arrest (OHCA) with no clear cause, suicide, self-harm, violent behavior, jumping from height, motor vehicle accident, self-reported drug use, suspected drug use, or drug use history.The methodological framework consisted of four key steps: (1) defining the study cohort using clinical suspicion criteria, (2) extracting relevant clinical and demographic features from the TEDAS database, (3) preprocessing data for ML model training, and (4) validating model performance against LC-MS/MS-confirmed outcomes.This study was approved by the Institutional Review Board of Chang Gung Memorial Hospital (No. 202300050B0), with a waiver of informed consent due to the retrospective, de-identified nature of the data.The study protocol adhered to the "Minimum Information about Clinical Artificial Intelligence Modeling: MI-CLAIM checklist" guidelines to ensure transparency and reproducibility [22].

### Collection of features
The TEDAS database provided 41 input features, organized into six clinically relevant feature categories-( 1) demographics (age, sex), (2) triage data (temperature, heart rate, respiratory rate, systolic and diastolic blood pressure, oxygen saturation, level of consciousness, injury status, transfer, and alcohol use), (3) source of referral (patient, friend, family, emergency medical technician [EMT], police, others), ( 4) symptoms (seizure, urinary incontinence, facial flushing, sweating, delusion), (5) physical findings (breathing sounds, bowel sounds, myoclonus, pupil response), and (6) the 14 clinical criteria for suspected illicit drug use.These features were chosen for their relevance to ED drug-related presentations.

### Outcome Measures
Urine samples from patients were collected and tested for illicit drug use using electrospray ionization LC-MS/MS [7].The primary outcome of this study was a positive result for at least one illicit drug detected in the urine sample, which served as the classification label for our binary classification task.

### Data analysis and feature selection
Data entry and processing were performed using Microsoft Excel 2016, with further analysis conducted in IBM SPSS Statistics for Windows (Version 24.0, Armonk, NY, USA).Starting with 41 features, we employed backward sequential feature selection (SFS) to iteratively remove the least impactful features while evaluating metrics such as accuracy, sensitivity, and specificity.This process reduced the feature set to the most predictive variables, enhancing model interpretability and computational efficiency.Features underwent preprocessing, including normalization of continuous variables, encoding of categorical variables, and handling of missing values, to prepare the dataset for ML training.For variables with missing values, we imputed missing data by replacing values with the mean, median, or mode of each respective class, provided the missing rate was below 20 % for that variable.Results are presented as percentages for categorical variables, standard deviations (SD) for continuous variables, and medians with interquartile ranges (IQR) for time variables.Univariate analyses were conducted to assess outcome differences between groups using appropriate statistical tests, including Student's t-test, chi-squared test, Fisher's exact test, or Mann-Whitney U test, based on data distribution.

### Machine learning model construction
Three supervised ML algorithms-random forest (RF), CatBoost (CB), and light gradient boosting machine (LGBM)-were used to construct prediction models.The dataset was chronologically split into training/validation (2020-2022) and testing cohorts (2023) based on patient presentation time.K-fold cross-validation was applied, with K ranging from 7 to 10, and the model with the highest AUC was selected.For each model, recursive feature elimination with K-fold cross-  validation within the training set identified key features, iteratively removing features until AUC declined.The features selected by the topperforming model were then applied to the other models, and performance was evaluated.

Alongside AUC, we reported classification performance on the testing cohort, including accuracy, F1-score, precision (positive predictive value [PPV]), recall (sensitivity), specificity, negative predictive value (NPV), and area under the precision-recall curve (AUPRC) for each model.To enhance interpretability, SHapley Additive exPlanations (SHAP) analysis and feature importance were incorporated [23].All ML analyses were conducted in Python 3.8 (Python Software Foundation, Wilmington, DE) with the scikit-learn 0.23.1 package.Additionally, a web-based decision support tool and mobile apps were developed using the ML model, providing free nationwide access for emergency physicians to early identify illicit drug use in emergency settings.

### Results
### Characteristics of study subjects
From 2020 to 2023, the TEDAS project recorded 13,615 ED visits with suspected drug use, identifying 3,185 positive cases (23.4 %).The dataset was split into a training/validation cohort (9,529 cases, 2020-2022; 2,371 positive, 24.9 %) and a testing cohort (4,086 cases, 2023; 814 positive, 19.9 %).Table 1 summarizes the demographic and clinical characteristics of both cohorts, while Table 2 presents the univariate analyses of features for patients with and without illicit drug use.

### Main results
Using 20 features selected via backward SFS and 7-fold crossvalidation, three ML models-RF, CB, and LGBM-were developed to predict illicit drug use.the LGBM model initially achieved the best AUC performance.These same features were then applied to the other two models (CB and RF).The selected 20 features included demographics (age, sex); triage data (temperature, heart rate, respiratory rate, systolic   The models demonstrated strong discrimination in the training/validation cohort and maintained robust AUC performance in the testing cohort (Fig. 1).The models were trained and validated using 7-fold cross-validation on the training/validation cohort (9,529 cases, 2020-2022) and evaluated on a separate testing cohort (4,086 cases, 2023), with illicit drug use outcomes confirmed by LC-MS/MS, the gold standard for drug detection.Of them, the CB model achieved the highest AUC of 0.846 (95 % CI: 0.831-0.859) in the testing cohort, followed by LGBM at 0.843 (95 % CI: 0.829-0.857)and RF at 0.828 (95 % CI: 0.813-0.843).For precision-recall balance, CB and LGBM both scored an AUPRC of 0.663 (95 % CI: 0.634-0.692),with RF at 0.622 (95 % CI: 0.591-0.652).No significant differences in AUC or AUPRC were observed across the models.Additional metrics (accuracy, sensitivity, specificity, NPV, and PPV) are detailed in Table 3. Hyperparameters tuned for each model are detailed in Supplementary Table 1

### (20 features) and Supplementary Table 2 (41 features).
Fig. 2 presents a heat map of the computed 20 features, ordered by their median normalized importance across all three constructed ML models.Fig. 3 illustrates feature importance using SHAP values, with outcomes analyzed through 7-fold cross-validation, visually highlighting the impact of each feature on prediction accuracy within the models.A web-based decision support tool (https://www.toxconsult.  org.tw/calculator, in both Chinese and English) and mobile apps (Android: https://reurl.cc/x11OxE;iOS: https://reurl.cc/nZZEVv, in Chinese) were developed to provide free access to the prediction algorithms.

### Discussion
Our ML models-RF, CB, and LGBM-demonstrated robust performance in predicting illicit drug use among ED patients, with CB achieving the highest AUC of 0.846 (95 % CI: 0.831-0.859)and a PPV of 78.5 % in the testing cohort.This represents a significant improvement over clinical suspicion, highlighting the models' ability to enhance diagnostic accuracy.The use of LC-MS/MS as the ground truth and temporal cohort separation confirms the models' effectiveness for ED diagnostics.By integrating routinely collected ED clinical data from patient history and physical exams, our models enhance their applicability for real-time diagnostics and enable physicians to initiate treatments.

Instead of using a traditional ML model, all three models were designed with ensemble methods, which combine multiple predictive models to create a single, unified prediction, thereby enhancing accuracy [24].RF was chosen for its robustness and interpretability, capturing non-linear feature interactions in the TEDAS data and reducing overfitting [25].CB was selected for its superior handling of categorical features minimizing preprocessing and overfitting through ordered boosting [26], and LGBM was included for its computational efficiency and scalability, enabling rapid predictions critical for ED use [27].Our models showed excellent discriminatory performance, particularly in terms of AUC on the testing cohort.All model achieved high specificity and NPV, supporting their utility in reliably identifying ED patients unlikely to have used illicit drug use -potentially reducing the need for costly confirmatory laboratory tests.The PPV and sensitivity were also satisfactory, indicating that the models can both rule out non-drug-using patients and assist in guiding early clinical decisionmaking for suspected users.Among4,086 cases in the testing cohort (814 positives for drug), the pre-test probability of drug use based on physician judgment was approximately 20 %.In comparison, the CB classifier, the best-performing model, achieved an AUC of 0.887 (95 % CI: 0.879-0.894) in the training set and 0.846 (95 % CI: 0.831-0.859) in the testing set, with a PPV of 78.5 %.This represents a marked improvement over baseline clinical estimates, reinforcing the model's potential to enhance early risk stratification and clinical decisionmaking in the ED setting [28,29].

The rising prevalence of polysubstance use-evident in Taiwan (e.g., cathinones with ketamine, methamphetamine, opioids) and globally (e. g., opioid-methamphetamine combinations in the U.S.)-complicates diagnosis by obscuring traditional toxidrome patterns [30][31][32][33][34][35][36].Our models, trained on TEDAS data validated by LC-MS/MS, effectively predict complex drug use patterns, offering a robust tool for EDs where polysubstance use is increasingly common.In our ML model, demographic factors like age and sex are key features, while vital signs-including GCS and oxygen saturation-play a critical role, especially during ED triage.Patient history elements, such as self-reported illicit drug use, also strongly predict drug use, whereas combined alcohol use   Abbreviations:

LGBT, light gradient boosting machine; AUC, area under the receiver operating characteristic curve; AUPRC, area under the precision recall curve; PPV, positive predictive value; NPV, negative predictive value.

from inaccuracy for NPS, reducing their reliability [11][12][13].Our models, leveraging routine clinical data, enable rapid, accurate predictions, addressing the limitations of these methods and supporting ED decisionmaking in the NPS era.

### Limitations
This study faces several limitations.First, there is a potential for selection bias, as the analysis included only TEDAS cases with urine drug samples meeting specific criteria, potentially missing some illicit drug users and underestimate prevalence, which may limit model applicability to all ED cases.Second, manual data entry into the TEDAS registry risks errors, incomplete records, or inconsistencies potentially affecting model's accuracy and generalizability.Third, the Taiwan-centric dataset may limit the findings' applicability to regions with different drug use patterns, healthcare systems, or demographics.Future validation across diverse populations is needed.

### Conclusions
This study demonstrates the efficacy of ML model in predicting illicit drug use among ED patients, achieving a robust AUC of 0.846 and a PPV of 78.5 % with CB classifier, significantly outperforming clinical suspicion.By leveraging routine clinical data, these models address the diagnostic challenges posed by NPS and polysubstance use, which obscure traditional toxidrome patterns.The models' high specificity and negative predictive value enable reliable identification of non-drugusing patients, reducing unnecessary laboratory tests, while their sensitivity supports early intervention for drug-related conditions.Freely accessible via a web-based tool and mobile apps, the models offer a cost-effective, real-time diagnostic solution for ED physicians worldwide.Their potential to lower healthcare costs and improve patient outcomes is particularly significant in resource-constrained settings.However, further validation across diverse international populations and prospective studies are essential to ensure adaptability to varying drug use patterns and healthcare systems.These steps will solidify the   What this study added to our knowledge?

• This study developed a machine learning prediction model using data from the Taiwan Emergency Department Drug Abuse Surveillance (TEDAS) database, incorporating six categories of clinical features for early identification of illicit drug use.• The CatBoost classifier demonstrated robust predictive performance with an AUC of 0.846, outperforming other ML algorithms in the testing cohort.• A practical application of the ML model was achieved through the development of a web-based tool and mobile apps, offering free and accessible decision support for emergency physicians.

• The study provides a foundation for broader implementation and further validation in international settings, highlighting the potential for ML to streamline and enhance clinical workflows in detecting drug abuse.

Fig. 1. Results and the comparisons of the three ML models based on the performances of area under the receiver operating characteristic curves (AUC) on the Training/Validation (A), and Testing (B) cohorts; and area under the precision-recall curve (AUPRC) on the Training/Validation (C), and Testing (D) cohorts.(Abbreviations: RF, random forest; CB, CatBoost; LGBM, light gradient boosting machine).

Figure-2-_7fold_Heatmap_Feature_importance_.tiff

Fig. 2.A heat map of the selected 20 features ordered by computed median normalized importance across all models of the constructed five different ML models.

T.-C.Lu et al.International Journal of Medical Informatics 203 (2025) 106031 models' role in transforming ED diagnostics in the era of complex illicit drug use.Summary points What was already known on the topic?•Identifying illicit drug use through urine testing in emergency departments (EDs) is time-consuming and often challenging, particularly with the emergence of new psychoactive substances.• Conventional methods for detecting illicit drug use rely heavily on laboratory testing, which may delay clinical decision-making.• Machine learning (ML) models have been explored for various clinical applications, but their utility in predicting illicit drug use in ED patients has not been extensively studied.

Figure-3A-_7fold_CatBoost_shap_.tiff Figure-3B-_7fold_LGBM_shap_.tiff

Fig. 3.The SHapley Additive exPlanations (SHAP) values of the 20 important features as a way to explain the output of the constructed machine learning models by selecting 7-fold cross-validation using CB classifiers (A), LGBM (B), and RF (C).(Abbreviations: RF, random forest; CB, CatBoost; LGBM, light gradient boosting machine).

Figure-3C-_7fold_RandomForest_shap_.tiff

Fig. 3. (continued).

.-C.Lu et al.International Journal of Medical Informatics 203 (2025) 106031

The characteristics of the study population of the training/validation and testing cohorts.

(continued )

(continued )

(continued )

Characteristics and univariate analyses of features between patients with or without illicit drugs use on the training and testing cohorts.

(continued )

(continued )

Comparison between model performances on the training/validation and testing cohorts under 7-fold cross validation.


### Acknowledgements

None.

### Funding

This work was supported by a grant from the Taiwan Food and Drug Administration (grant 108TFDA-N-003).

### CRediT authorship contribution statement

Tsung-Chien Lu: Writingoriginal draft, Methodology, Investigation, Formal analysis, Data curation, Conceptualization.Chih-Chuan Lin: Writingoriginal draft, Methodology, Data curation,

108TFDA-N-003

### Author statement

This study was approved by the Institutional Review Board of Chang Gung Memorial Hospital (No. 202300050B0) with a waiver of informed consent since this is a retrospective study without any identifiable patient information.The authors also declare that the work described has not been published previously (except in the form of an abstract), that it is not under consideration for publication elsewhere, that its publication is approved by all authors and tacitly or explicitly by the responsible authorities where the work was carried out, and that, if accepted, it will not be published elsewhere in the same form, in English or in any other language, including electronically without the written consent of the copy right holder.

### Declaration of competing interest

The authors declare that they have no known competing financial interests or personal relationships that could have appeared to influence the work reported in this paper.

### Appendix A. Supplementary material

Supplementary data to this article can be found online at https://doi.  org/10.1016/j.ijmedinf.2025.106031.


## References
**[1]** European Monitoring Centre for Drugs and Drug Addiction [www.emcdda.europa.eu](https://www.emcdda.europa.eu/publications/european-drug-report/2023_en) [www.emcdda.europa.eu](https://www.emcdda.europa.eu/publications/european-drug-report/2023_en).
**[2]** Prevalence of new psychoactive substances in Northeast Asia from 2007 to 2015 *J Lee et al.* *Forensic Sci. Int* https://doi.org/10.1016/j.forsciint.2016.10.010 [doi.org](https://doi.org/10.1016/j.forsciint.2016.10.010) [doi.org](https://doi.org/10.1016/j.forsciint.2016.10.010).
**[3]** Trends of novel psychoactive substances (NPSs) and their fatal cases, Forensic Toxicol *H Chung et al.* https://doi.org/10.1007/s11419-015-0286-5 [doi.org](https://doi.org/10.1007/s11419-015-0286-5) [doi.org](https://doi.org/10.1007/s11419-015-0286-5).
**[4]** Detection of new psychoactive substance use among emergency room patients: results from the Swedish STRIDA project *A Helander et al.* *Forensic Sci. Int* https://doi.org/10.1016/j.forsciint.2014.02.022 [doi.org](https://doi.org/10.1016/j.forsciint.2014.02.022) [doi.org](https://doi.org/10.1016/j.forsciint.2014.02.022).
**[5]** Synthetic cathinones related fatalities: an update *S Zaami et al.* *Eur. Rev. Med. Pharmacol. Sci* (1) https://doi.org/10.26355/eurrev_201801_14129 [doi.org](https://doi.org/10.26355/eurrev_201801_14129) [doi.org](https://doi.org/10.26355/eurrev_201801_14129).
**[6]** Emergency department visits due to new psychoactive substances and other illicit drugs in Taiwan: preliminary results of the Taiwan Emergency Department Drug Abuse Surveillance (TEDAS) project *C Lin et al.* *Clin. Toxicol. (Phila.)* (6) https://doi.org/10.1080/15563650.2022.2038793 [doi.org](https://doi.org/10.1080/15563650.2022.2038793) [doi.org](https://doi.org/10.1080/15563650.2022.2038793).
**[7]** Current applications of high-resolution mass spectrometry in drug metabolism studies *M Meyer and H Maurer* *Anal. Bioanal. Chem* (5) https://doi.org/10.1007/s00216-012-5824-2 [doi.org](https://doi.org/10.1007/s00216-012-5824-2) [doi.org](https://doi.org/10.1007/s00216-012-5824-2).
**[8]** Broad screening and identification of novel psychoactive substances in plasma by high-performance liquid chromatography-high-resolution mass spectrometry and post-run library matching *C Montesano et al.* *J. Chromatogr. B* https://doi.org/10.1016/j.jchromb.2017.04.037 [doi.org](https://doi.org/10.1016/j.jchromb.2017.04.037) [doi.org](https://doi.org/10.1016/j.jchromb.2017.04.037).
**[9]** Metabolomics of drugs of abuse: a more realistic view of the toxicological complexity *R Dinis-Oliveira* *Bioanalysis* (22) https://doi.org/10.4155/bio.14.260 [doi.org](https://doi.org/10.4155/bio.14.260) [doi.org](https://doi.org/10.4155/bio.14.260).
**[10]** False-positive interferences of common urine drug screen immunoassays: a review *A Saitman et al.* *J. Anal. Toxicol* (7) https://doi.org/10.1093/jat/bku075 [doi.org](https://doi.org/10.1093/jat/bku075) [doi.org](https://doi.org/10.1093/jat/bku075).
**[11]** Lack of detection of new amphetamine-like drugs using conventional urinary immunoassays *A Begeman and E Franssen* *Ther. Drug Monit* (1) https://doi.org/10.1097/FTD.0000000000000475 [doi.org](https://doi.org/10.1097/FTD.0000000000000475) [doi.org](https://doi.org/10.1097/FTD.0000000000000475).
**[12]** Determination of designer drug cross-reactivity on five commercial immunoassay screening kits *L Regester et al.* *J. Anal. Toxicol* (2) https://doi.org/10.1093/jat/bku133 [doi.org](https://doi.org/10.1093/jat/bku133) [doi.org](https://doi.org/10.1093/jat/bku133).
**[13]** Using cheminformatics to predict cross-reactivity of "designer drugs" to their currently available immunoassays *M Krasowski and S Ekins* *J Cheminform* pp. 22 https://doi.org/10.1186/1758-2946-6-22 [doi.org](https://doi.org/10.1186/1758-2946-6-22) [doi.org](https://doi.org/10.1186/1758-2946-6-22).
**[14]** Machine learning for medical diagnosis: history, state of the art and perspective *I Kononenko* *Artif. Intell. Med* (1) pp. 77 https://doi.org/10.1016/s0933-3657(01)00077-x [doi.org](https://doi.org/10.1016/s0933-3657) [doi.org](https://doi.org/10.1016/s0933-3657).
**[15]** Applications of machine learning methods in drug toxicity prediction *L Zhang et al.* *Curr. Top. Med. Chem* (12) https://doi.org/10.2174/1568026618666180723141939 [doi.org](https://doi.org/10.2174/1568026618666180723141939) [doi.org](https://doi.org/10.2174/1568026618666180723141939).
**[16]** Machine learning applications for predicting substance use disorders: a systematic review *Y Hu et al.* *J. Subst. Abuse Treat* pp. 108058 https://doi.org/10.1016/j.jsat.2020.108058 [doi.org](https://doi.org/10.1016/j.jsat.2020.108058) [doi.org](https://doi.org/10.1016/j.jsat.2020.108058).
**[17]** New psychoactive substances in Taiwan: challenges and strategies *L Feng and J Li* *Curr. Opin. Psychiatry* (4) https://doi.org/10.1097/YCO.0000000000000604 [doi.org](https://doi.org/10.1097/YCO.0000000000000604) [doi.org](https://doi.org/10.1097/YCO.0000000000000604).
**[18]** Characteristics of analytically confirmed illicit substance-using patients in the Emergency Department *T Weng et al.* *J. Formos. Med. Assoc* (12) https://doi.org/10.1016/j.jfma.2020.01.005 [doi.org](https://doi.org/10.1016/j.jfma.2020.01.005) [doi.org](https://doi.org/10.1016/j.jfma.2020.01.005).
**[19]** Differences in prevalence, socio-behavioral correlates, and psychosocial distress between club drug and hard drug use in Taiwan: results from the 2014 National Survey of Substance Use *W Chen et al.* *Int. J. Drug Policy* https://doi.org/10.1016/j.drugpo.2017.07.003 [doi.org](https://doi.org/10.1016/j.drugpo.2017.07.003) [doi.org](https://doi.org/10.1016/j.drugpo.2017.07.003).
**[20]** The European Drug Emergencies Network (Euro-DEN) *D Wood et al.* https://doi.org/10.3109/15563650.2014.898771 [doi.org](https://doi.org/10.3109/15563650.2014.898771) [doi.org](https://doi.org/10.3109/15563650.2014.898771).
**[21]** Minimum information about clinical artificial intelligence modeling: the MI-CLAIM checklist *B Norgeot et al.* *Nat. Med* (9) https://doi.org/10.1038/s41591-020-1041-y [doi.org](https://doi.org/10.1038/s41591-020-1041-y) [doi.org](https://doi.org/10.1038/s41591-020-1041-y).
**[22]** A unified approach to interpreting model predictions. Neural Information Processing Systems (NIPS) *M Scott et al.*.
**[23]** Ensemble methods in machine learning *S Džeroski et al.*.
**[24]** Statistics versus machine learning *D Bzdok et al.* *Nat. Methods* (4) https://doi.org/10.1038/nmeth.4642 [doi.org](https://doi.org/10.1038/nmeth.4642) [doi.org](https://doi.org/10.1038/nmeth.4642).
**[25]** CatBoost: unbiased boosting with categorical features *L Prokhorenkova et al.* *Adv. Neural Inf. Process Syst*.
**[26]** LightGBM: a highly efficient gradient boosting decision tree *G Ke et al.* *Adv. Neural Inf. Process Syst*.
**[27]** Sensitivity, specificity, and predictive values: foundations, pliabilities, and pitfalls in research and practice *R Trevethan* pp. 307 https://doi.org/10.3389/fpubh.2017.00307 [doi.org](https://doi.org/10.3389/fpubh.2017.00307) [doi.org](https://doi.org/10.3389/fpubh.2017.00307).
**[28]** Common pitfalls in statistical analysis: understanding the properties of diagnostic tests -Part 1 *P Ranganathan and R Aggarwal* *Perspect. Clin. Res* (1) https://doi.org/10.4103/picr.PICR_170_17 [doi.org](https://doi.org/10.4103/picr.PICR_170_17) [doi.org](https://doi.org/10.4103/picr.PICR_170_17).
**[29]** Prevalence, correlates and patterns of heroin use among young adults in the United States *T Ihongbe and S Masho* *Addict. Behav* https://doi.org/10.1016/j.addbeh.2016.07.003 [doi.org](https://doi.org/10.1016/j.addbeh.2016.07.003) [doi.org](https://doi.org/10.1016/j.addbeh.2016.07.003).
**[30]** Drug overdose deaths involving cocaine and psychostimulants with abuse potential -United States *M Kariisa et al.* *MMWR Morb. Mortal. Wkly Rep* (17) https://doi.org/10.15585/mmwr.mm6817a3 [doi.org](https://doi.org/10.15585/mmwr.mm6817a3) [doi.org](https://doi.org/10.15585/mmwr.mm6817a3).
**[31]** Changes in opioid-involved overdose deaths by opioid type and presence of benzodiazepines, cocaine, and methamphetamine -25 States *R Gladden et al.* *MMWR Morb. Mortal. Wkly Rep* (34) https://doi.org/10.15585/mmwr.mm6834a2 [doi.org](https://doi.org/10.15585/mmwr.mm) [doi.org](https://doi.org/10.15585/mmwr.mm).
**[32]** Not just heroin: extensive polysubstance use among US high school seniors who currently use heroin *J Palamar et al.* *Drug Alcohol Depend* https://doi.org/10.1016/j.drugalcdep.2018.05.001 [doi.org](https://doi.org/10.1016/j.drugalcdep.2018.05.001) [doi.org](https://doi.org/10.1016/j.drugalcdep.2018.05.001).
**[33]** Mol. Psychiatry *W Compton et al.* *Mol. Psychiatry* (1) https://doi.org/10.1038/s41380-020-00949-3 [doi.org](https://doi.org/10.1038/s41380-020-00949-3) [doi.org](https://doi.org/10.1038/s41380-020-00949-3).
**[34]** Recreational drug use, polydrug use and sexual behaviors among men who have sex with men in southwestern china: a cross-sectional study *Y Dai et al.* *Behav. Med* (4) https://doi.org/10.1080/08964289.2018.1538099 [doi.org](https://doi.org/10.1080/08964289.2018.1538099) [doi.org](https://doi.org/10.1080/08964289.2018.1538099).
**[35]** Patterns of substance use among adolescents: a systematic review *J Halladay et al.* *Drug Alcohol Depend* pp. 108222 https://doi.org/10.1016/j.drugalcdep.2020.108222 [doi.org](https://doi.org/10.1016/j.drugalcdep.2020.108222) [doi.org](https://doi.org/10.1016/j.drugalcdep.2020.108222).
