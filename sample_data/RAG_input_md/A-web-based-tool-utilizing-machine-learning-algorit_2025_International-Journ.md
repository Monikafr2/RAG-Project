**==> picture [61 x 67] intentionally omitted <==**

journal homepage: www.elsevier.com/locate/ijmedinf 

**==> picture [57 x 72] intentionally omitted <==**

## A web-based tool utilizing machine learning algorithms for predicting illicit drug use in emergency departments 

Tsung-Chien Lu[a][,][b][,][1] , Chih-Chuan Lin[c][,][d][,][1] , Te-I Weng[a][,][e][,][f] , Fan-Ya Chou[a][,][b] Cheng- Chung Fang[a][,][b][,][e][,][*] , TEDAS Research Group[2] 

, 

**==> picture [9 x 9] intentionally omitted <==**

a _Department of Emergency Medicine, National Taiwan University Hospital, Taipei City, Taiwan_ 

b _Department of Emergency Medicine, College of Medicine, National Taiwan University, Taipei City, Taiwan_ 

c _Department of Emergency Medicine, Linkou Chang Gung Memorial Hospital and College of Medicine, Chang Gung University, Taoyuan City, Taiwan_ 

d _School of Medicine, Chang-Gung University, Taoyuan City, Taiwan_ 

e _Forensic and Clinical Toxicology Center, College of Medicine and National Taiwan University Hospital, National Taiwan University, Taipei City, Taiwan_ 

f _Department of Forensic Medicine, College of Medicine, National Taiwan University, Taipei City, Taiwan_ 

**==> picture [30 x 29] intentionally omitted <==**

|A R T I C L E  I N F O<br>_Keywords:_<br>Machine learning<br>Emergency department<br>Illicit drug use<br>Novel psychoactive substances|A B S T R A C T|
|---|---|
||_Background:_Identifying illicit drug use through urine testing is time-consuming in the era of new psychoactive<br>substances. This study aimed to develop a machine learning (ML) prediction model for early identifcation of<br>illicit drug use in suspected emergency department (ED) patients.<br>_Methods:_Data from the Taiwan Emergency Department Drug Abuse Surveillance (TEDAS) database (2020–2023)<br>was used. Six feature categories—demographics, triage data, referral source, symptoms, physical fndings, and<br>clinical characteristics—were included. The primary outcome was positive urine results for illicit drugs,<br>confrmed by liquid chromatography-tandem mass spectrometry. Data were divided chronologically into<br>training/validation and testing sets. Three supervised ML algorithms, including random forest, CatBoost, and<br>light gradient boosting machine, were tested using K-fold cross-validation, and performance was evaluated by<br>the area under the receiver operating characteristic curve (AUC) in the test set.<br>_Results:_The analysis included 13,615 urine test results from ED cases, identifying 3,185 positive cases (23.4%). A<br>total of 9,529 cases (2020–2022) formed the training/validation cohort, and 4,086 (2023) were used for testing.<br>Twenty features were used to construct the prediction model. The CatBoost classifer performed best, achieving<br>an AUC of 0.846 (95% confdence interval [CI]: 0.831–0.859) in the testing cohort. A web-based tool and mobile<br>apps were implemented to assist emergency physicians in predicting illicit drug use.<br>_Conclusions:_The machine learning model effectively predicts illicit drug use in ED patients and has been suc­<br>cessfully implemented for free access. Further analysis is needed to assess post-implementation performance and<br>its potential for use in other countries.|



## **1. Introduction** 

The global surge of novel psychoactive substances (NPS), including synthetic cathinones, synthetic cannabinoids, phenethylamines, piper­ azines, and tryptamines, poses a significant challenge to public health and substance abuse management [1,2,3]. Marketed as “research chemicals,” “bath salts,” or “plant foods”, NPS serve as legal alternatives 

to traditional illicit drugs like methamphetamine, cocaine, and 3,4methylenedioxymethamphetamine (MDMA), contributing to their widespread use [4]. Polysubstance use, where patients consume multi­ ple drugs simultaneously, has become increasingly prevalent, with study like Sweden’s STRIDA project reporting that approximately 50 % of illicit drug cases involve multiple substances [5]. In Europe, NPS prod­ ucts may contain mixtures of up to seven compounds, with synthetic 

* Corresponding author at: Department of Emergency Medicine, National Taiwan University Hospital, 7 Chung Shan S. Rd., Zhongzheng Dist., Taipei City 100225, Taiwan. 

_E-mail address:_ conrad@ntu.edu.tw (C.C. Fang). 

1 These authors contributed equally to this study. 

2 TEDAS Research Group also includes the following people: Fang-Cherng Chang, Yen-Chia Chen, Hsien-Yi Chen, Ming-Tai Cheng, Wen-Chih Fann, Sung-Yuan Hu, Chung-Hsun Lee, Sung-Wei Liu, Shu-Yu Shih, Tsung-Hsien Tsai, Cheng-Han Tsai, Ming-Jen Tsai, Te-Hao Wang, I-Jeng Yeh, and Jiun-Hao Yu. 

https://doi.org/10.1016/j.ijmedinf.2025.106031 

Received 22 January 2025; Received in revised form 11 May 2025; Accepted 28 June 2025 Available online 30 June 2025 

1386-5056/© 2025 Elsevier B.V. All rights are reserved, including those for text and data mining, AI training, and similar technologies. 

> _T.-C. Lu et al.                                                                                                                                                                                                                                    International Journal of Medical Informatics_ 

cathinones detected in over 25 % of these blends [6]. This complexity blurs traditional toxidrome patterns, which emergency physicians rely on to identify drugs like amphetamines or opioids, thus complicating accurate diagnosis in emergency departments (EDs). 

reported drug use, suspected drug use, or drug use history. The meth­ odological framework consisted of four key steps: (1) defining the study cohort using clinical suspicion criteria, (2) extracting relevant clinical and demographic features from the TEDAS database, (3) preprocessing data for ML model training, and (4) validating model performance against LC-MS/MS-confirmed outcomes. This study was approved by the Institutional Review Board of Chang Gung Memorial Hospital (No. 202300050B0), with a waiver of informed consent due to the retro­ spective, de-identified nature of the data. The study protocol adhered to the “ Minimum Information about Clinical Artificial Intelligence Modeling: MI-CLAIM checklist” guidelines to ensure transparency and reproducibility [22]. 

Current state-of-the-art (SOTA) approaches for detecting NPS include advanced analytical techniques and computational methods. Liquid chromatography-tandem mass spectrometry (LC-MS/MS) is the gold standard of analytical technique for detecting illicit drugs including NPS [7,8]. It combines liquid chromatography, which separates complex mixtures based on chemical properties, with tandem mass spectrometry, which identifies compounds by their mass-to-charge ratios, enabling precise identification (high sensitivity) of diverse substances in biolog­ ical samples like urine [8]. Recent advancements, such as highresolution mass spectrometry (HRMS) and quadrupole time-of-flight (Q-TOF) systems, have further enhanced the detection of unknown NPS compounds [9]. However, these methods are costly, require specialized equipment and expertise, and have turnaround times of hours to days, rendering them impractical for real-time ED diagnostics [10]. Traditional urine drug screen immunoassays, while rapid and costeffective, suffer from high false positive or false negative rates for NPS due to their structural diversity and limited cross-reactivity [11,12,13]. Efforts to develop NPS-specific immunoassays are underway but remain limited in scope and validation for polysubstance use [14]. Machine learning (ML) has emerged as a SOTA tool for medical diagnostics, with applications in predicting drug toxicity or classifying substance use based on clinical or chemical data [15,16]. However, ML models for NPS detection in ED settings are scarce and often rely on retrospective data, limiting their real-time utility [17]. 

## _2.2. Collection of features_ 

The TEDAS database provided 41 input features, organized into six — clinically relevant feature categories (1) demographics (age, sex), (2) triage data (temperature, heart rate, respiratory rate, systolic and dia­ stolic blood pressure, oxygen saturation, level of consciousness, injury status, transfer, and alcohol use), (3) source of referral (patient, friend, family, emergency medical technician [EMT], police, others), (4) symptoms (seizure, urinary incontinence, facial flushing, sweating, delusion), (5) physical findings (breathing sounds, bowel sounds, myoclonus, pupil response), and (6) the 14 clinical criteria for suspected illicit drug use. These features were chosen for their relevance to ED drug-related presentations. 

## _2.3. Outcome Measures_ 

In Taiwan, NPS use has surged since the early 2000s [18], with the Taiwan Emergency Department Drug Abuse Surveillance (TEDAS) project, established in 2019, revealing that over 50 % of recreational drugs detected in ED cases are NPS, often in polysubstance combinations [7]. While TEDAS employs LC-MS/MS for comprehensive testing, results take several days, underscoring the need for rapid diagnostic tools. Although self-reported surveys from 2014 indicate a stable lifetime drug use prevalence of 1.4 %, the consumption of “club drugs,” particularly NPS, has risen significantly [19,20]. The unpredictable and severe ef­ fects of NPS place a substantial burden on EDs [21], necessitating tools for early identification and management of illicit drug use. 

Urine samples from patients were collected and tested for illicit drug use using electrospray ionization LC-MS/MS [7]. The primary outcome of this study was a positive result for at least one illicit drug detected in the urine sample, which served as the classification label for our binary classification task. 

## _2.4. Data analysis and feature selection_ 

Data entry and processing were performed using Microsoft Excel 2016, with further analysis conducted in IBM SPSS Statistics for Win­ dows (Version 24.0, Armonk, NY, USA). Starting with 41 features, we employed backward sequential feature selection (SFS) to iteratively remove the least impactful features while evaluating metrics such as accuracy, sensitivity, and specificity. This process reduced the feature set to the most predictive variables, enhancing model interpretability and computational efficiency. Features underwent preprocessing, including normalization of continuous variables, encoding of categorical variables, and handling of missing values, to prepare the dataset for ML training. For variables with missing values, we imputed missing data by replacing values with the mean, median, or mode of each respective class, provided the missing rate was below 20 % for that variable. Re­ sults are presented as percentages for categorical variables, standard deviations (SD) for continuous variables, and medians with interquartile ranges (IQR) for time variables. Univariate analyses were conducted to assess outcome differences between groups using appropriate statistical tests, including Student’s _t_ -test, chi-squared test, Fisher’s exact test, or Mann–Whitney _U_ test, based on data distribution. 

This study leverages the TEDAS nationwide registry, which system­ atically collects clinical data and urine samples from suspected ED cases, to develop an ML-based prediction tool for identifying illicit drug use among ED patients in Taiwan. Unlike LC-MS/MS, our tool provides realtime diagnostic support, and unlike immunoassays, it accounts for the complexity of NPS and polysubstance use. By integrating ML algorithms with clinical data, we aim to create a decision support tool that enhances emergency physicians’ ability to predict illicit drug use effectively, addressing the limitations of current SOTA approaches. 

## **2. Materials and methods** 

## _2.1. Study design, setting, and population_ 

To develop an ML-based prediction tool for identifying illicit drug use among ED patients in Taiwan, this retrospective cohort study leveraged data from the TEDAS database, which is a nationwide deidentified repository that systematically collects clinical manifesta­ tions and urine sample analyses from ED patients suspected of illicit drug use. The study included all patients presenting to the EDs of participating hospitals from 2020 to 2023 who underwent urine drug screening due to suspected illicit drug use. Suspicion was based on at least one of 14 standardized clinical criteria, established through expert consensus [7], including bizarre behavior, first-time seizure, abnormal gaze, sympathomimetic toxidrome, altered mental status, out-ofhospital cardiac arrest (OHCA) with no clear cause, suicide, self-harm, violent behavior, jumping from height, motor vehicle accident, self- 

## _2.5. Machine learning model construction_ 

Three supervised ML algorithms—random forest (RF), CatBoost (CB), and light gradient boosting machine (LGBM)—were used to construct prediction models. The dataset was chronologically split into – training/validation (2020 2022) and testing cohorts (2023) based on patient presentation time. K-fold cross-validation was applied, with K ranging from 7 to 10, and the model with the highest AUC was selected. For each model, recursive feature elimination with K-fold cross- 

> _T.-C. Lu et al.                                                                                                                                                                                                                                    International Journal of Medical Informatics_ 

**Table 1** 

**Table 1** ( _continued_ ) 

The characteristics of the study population of the training/validation and testing cohorts. 

|The characteristics of the study population of the training/validation and testing<br>cohorts.<br>**Features**<br>Total<br>(n=<br>13615)<br>Training<br>cohort<br>(n= 9529)<br>Testing<br>cohort<br>(n=<br>4086)<br>P value<br>**Demographics**<br>**Age**<br>38.9±<br>16.3<br>38.7±<br>16.4<br>39.3±<br>16.1<br>0.06<br>**Sex**<br>0.02*<br>Male<br>8046<br>(59.1)<br>5565<br>(58.4)<br>2481<br>(60.7)<br>Female<br>5453<br>(40.1)<br>3874<br>(40.7)<br>1579<br>(38.6)<br>NA<br>116 (0.9)<br>90 (0.9)<br>26 (0.6)<br>**Triage data**<br>**Temperature (**℃**)**<br>36.7±<br>1.1<br>36.7± 1.2<br>36.7±<br>0.9<br>0.03*<br>**Heart rate**<br>99.0±<br>23.4<br>99.0±<br>23.6<br>98.9±<br>23.0<br>0.81<br>**Respiratory rate**<br>19.4±<br>4.7<br>19.4± 4.8<br>19.4±<br>4.4<br>0.48<br>**Systolic blood**<br>**pressure**<br>129.9±<br>26.3<br>129.9±<br>26.6<br>130.0±<br>25.6<br>0.92<br>**Diastolic blood**<br>**pressure**<br>80.0±<br>18.2<br>79.9±<br>18.5<br>80.3±<br>17.7<br>0.28<br>**Oxygen saturation**<br>**(%)**<br>97.1±<br>5.5<br>97.1± 5.7<br>97.2±<br>5.0<br>0.25<br>**Level of**<br>**consciousness**<br>_<_0.001*<br>Clear<br>8324<br>(61.1)<br>5542<br>(58.2)<br>2782<br>(68.1)<br>Drowsy or comatose<br>3164<br>(23.2)<br>2322<br>(24.4)<br>842<br>(20.6)<br>Delirium<br>1239<br>(9.1)<br>943 (9.9)<br>296 (7.2)<br>NA<br>888 (6.5)<br>722 (7.6)<br>166 (4.1)<br>**Injury**<br>_<_0.001*<br>No<br>10,404<br>(76.4)<br>7316<br>(76.8)<br>3088<br>(75.6)<br>Yes<br>2702<br>(19.8)<br>1793<br>(18.8)<br>909<br>(22.2)<br>NA<br>509 (3.7)<br>420 (4.4)<br>89 (2.2)<br>**Transfer**<br>0.5<br>No<br>11,949<br>(87.8)<br>8302<br>(87.1)<br>3647<br>(89.3)<br>Yes<br>753 (5.5)<br>532 (5.6)<br>221 (5.4)<br>NA<br>913 (6.7)<br>695 (7.3)<br>218 (5.3)<br>**Alcohol use**<br>0.02*<br>No<br>10,429<br>(76.6)<br>7224<br>(75.8)<br>3205<br>(78.4)<br>Yes<br>2135<br>(15.7)<br>1534<br>(16.1)<br>601<br>(14.7)<br>NA<br>1051<br>(7.7)<br>771 (8.1)<br>280 (6.9)<br>**Source of referral**<br>**Patient**<br>_<_0.001*<br>No<br>6746<br>(49.5)<br>4963<br>(52.1)<br>1783<br>(43.6)<br>Yes<br>6792<br>(49.9)<br>4514<br>(47.4)<br>2278<br>(55.8)<br>NA<br>77 (0.6)<br>52 (0.5)<br>25 (0.6)<br>**Friend**<br>0.01*<br>No<br>12,166<br>(89.4)<br>8476<br>(88.9)<br>3690<br>(90.3)<br>Yes<br>1372<br>(10.1)<br>1001<br>(10.5)<br>371 (9.1)<br>NA<br>77 (0.6)<br>52 (0.5)<br>25 (0.6)<br>**Family**<br>_<_0.001*<br>No<br>7826<br>(57.5)<br>5373<br>(56.4)<br>2453<br>(60.0)|**Features**<br>Total<br>(n=<br>13615)<br>Training<br>cohort<br>(n= 9529)<br>Testing<br>cohort<br>(n=<br>4086)<br>P value|
|---|---|
||Yes<br>5712<br>(42.0)<br>4104<br>(43.1)<br>1608<br>(39.4)<br>NA<br>77 (0.6)<br>52 (0.5)<br>25 (0.6)<br>**EMT**<br>0.87<br>No<br>10,320<br>(75.8)<br>7228<br>(75.9)<br>3092<br>(75.7)<br>Yes<br>3218<br>(23.6)<br>2249<br>(23.6)<br>969<br>(23.7)<br>NA<br>77 (0.6)<br>52 (0.5)<br>25 (0.6)<br>**Police**<br>_<_0.001*<br>No<br>12,097<br>(88.9)<br>8579<br>(90.0)<br>3518<br>(86.1)<br>Yes<br>1441<br>(10.6)<br>898 (9.4)<br>543<br>(13.3)<br>NA<br>77 (0.6)<br>52 (0.5)<br>25 (0.6)<br>**Others**<br>0.51<br>No<br>12,877<br>(94.6)<br>9003<br>(94.5)<br>3874<br>(94.8)<br>Yes<br>648 (4.8)<br>461 (4.8)<br>187 (4.6)<br>NA<br>90 (0.7)<br>65 (0.7)<br>25 (0.6)<br>**Symptoms**<br>**Seizure**<br>_<_0.001*<br>No<br>11,870<br>(87.2)<br>8279<br>(86.9)<br>3591<br>(87.9)<br>Yes<br>599 (4.4)<br>458 (4.8)<br>141 (3.5)<br>NA<br>1146<br>(8.4)<br>792 (8.3)<br>354 (8.7)<br>**Urine incontinence**<br>0.03*<br>No<br>11,542<br>(84.8)<br>7995<br>(83.9)<br>3547<br>(86.8)<br>Yes<br>831 (6.1)<br>605 (6.3)<br>226 (5.5)<br>NA<br>1242<br>(9.1)<br>929 (9.7)<br>313 (7.7)<br>**Facial fushing**<br>_<_0.001*<br>No<br>10,770<br>(79.1)<br>7654<br>(80.3)<br>3116<br>(76.3)<br>Yes<br>1849<br>(13.6)<br>1189<br>(12.5)<br>660<br>(16.2)<br>NA<br>996 (7.3)<br>686 (7.2)<br>310 (7.6)<br>**Sweating**<br>0.02*<br>No<br>11,472<br>(84.3)<br>8014<br>(84.1)<br>3458<br>(84.6)<br>Yes<br>1641<br>(12.1)<br>1099<br>(11.5)<br>542<br>(13.3)<br>NA<br>502 (3.7)<br>416 (4.4)<br>86 (2.1)<br>**Delusion**<br>_<_0.001*<br>No<br>10,403<br>(76.4)<br>7392<br>(77.6)<br>3011<br>(73.7)<br>Yes<br>2011<br>(14.8)<br>1285<br>(13.5)<br>726<br>(17.8)<br>NA<br>1201<br>(8.8)<br>852 (8.9)<br>349 (8.5)<br>**Physical fndings**<br>**Breathing sound**<br>_<_0.001*<br>Normal<br>12,612<br>(92.6)<br>8853<br>(92.9)<br>3759<br>(92.0)<br>Abnormal<br>634 (4.7)<br>419 (4.4)<br>215 (5.3)<br>Absent<br>112 (0.8)<br>62 (0.7)<br>50 (1.2)<br>NA<br>257 (1.9)<br>195 (2.0)<br>62 (1.5)<br>**Bowel sound**<br>_<_0.001*<br>Normal<br>11,556<br>(84.9)<br>7951<br>(83.4)<br>3605<br>(88.2)<br>Slow<br>691 (5.1)<br>540 (5.7)<br>151 (3.7)<br>Rapid<br>387 (2.8)<br>291 (3.1)<br>96 (2.3)<br>NA<br>981 (7.2)<br>747 (7.8)<br>234 (5.7)<br>**Myoclonus**<br>_<_0.001*<br>No<br>10,965<br>(80.5)<br>7782<br>(81.7)<br>3183<br>(77.9)<br>(_continued on next page_)|



> _T.-C. Lu et al.                                                                                                                                                                                                                                    International Journal of Medical Informatics_ 

**Table 1** ( _continued_ ) 

**Table 1** ( _continued_ ) 

|**Features**|Total|Training|Testing|P value|
|---|---|---|---|---|
||(n=|cohort|cohort||
||13615)|(n= 9529)|(n=||
||||4086)||
|Yes|1060|564 (5.9)|496||
||(7.8)||(12.1)||
|NA|1590|1183|407||
|**Pupils**<br>Normal|(11.7)<br>(12.4)<br>(10.0)<br>_<_0.001*<br>11,478<br>7934<br>3544||||
||(84.3)|(83.3)|(86.7)||
|Mydriasis<br>504 (3.7)<br>343 (3.6)<br>161 (3.9)<br>Miosis<br>692 (5.1)<br>533 (5.6)<br>159 (3.9)<br>Anisocoric<br>80 (0.6)<br>54 (0.6)<br>26 (0.6)<br>NA<br>861 (6.3)<br>665 (7.0)<br>196 (4.8)|||||
|**Clinical characteristics**<br>**Bizarre behavior**<br>No|**  suspected of illicit drug use**<br>0.72<br>9905<br>6916<br>2989||||
|Yes|(72.8)<br>3551|(72.6)<br>2468|(73.2)<br>1083||
|(26.1)<br>(25.9)<br>(26.5)<br>NA<br>159 (1.2)<br>145 (1.5)<br>14 (0.3)<br>**First-time seizure**<br>_<_0.001*<br>No<br>13,002<br>9034<br>3968|||||
|(95.5)<br>(94.8)<br>(97.1)<br>Yes<br>454 (3.3)<br>350 (3.7)<br>104 (2.5)<br>NA<br>159 (1.2)<br>145 (1.5)<br>14 (0.3)<br>**Abnormal gaze**<br>0.46|||||
|**pattern**|||||
|No|10,910|7593|3317||
||(80.1)|(79.7)|(81.2)||
|Yes|2546<br>(18.7)|1791<br>(18.8)|755<br>(18.5)||
|NA<br>159 (1.2)<br>145 (1.5)<br>14 (0.3)<br>**Sympathomimetic**<br>**toxidrome**<br>_<_0.001*<br>No<br>12,720<br>(93.4)<br>9029<br>(94.8)<br>3691<br>(90.3)|||||
|Yes<br>736 (5.4)<br>355 (3.7)<br>381 (9.3)<br>NA<br>159 (1.2)<br>145 (1.5)<br>14 (0.3)<br>**Altered mental status**<br>_<_0.001*<br>No<br>10,167<br>(74.7)<br>6903<br>(72.4)<br>3264<br>(79.9)|||||
|Yes|3289|2481|808||
|(24.2)<br>(26.0)<br>(19.8)<br>NA<br>159 (1.2)<br>145 (1.5)<br>14 (0.3)<br>**OHCA without clue**<br>0.007*<br>No<br>13,302<br>(97.7)<br>9292<br>(97.5)<br>4010<br>(98.1)|||||
|Yes<br>154 (1.1)<br>92 (1.0)<br>62 (1.5)<br>NA<br>159 (1.2)<br>145 (1.5)<br>14 (0.3)<br>**Suicide**<br>0.01*<br>No<br>11,359<br>7872<br>3487|||||
||(83.4)|(82.6)|(85.3)||
|Yes|2097|1512|585||
|(15.4)<br>(15.9)<br>(14.3)<br>NA<br>159 (1.2)<br>145 (1.5)<br>14 (0.3)<br>**Self-harm**<br>0.05<br>No<br>12,289<br>8599<br>3690|||||
||(90.3)|(90.2)|(90.3)||
|Yes<br>1167<br>(8.6)<br>785 (8.2)<br>382 (9.3)<br>NA<br>159 (1.2)<br>145 (1.5)<br>14 (0.3)<br>**Violent behavior**<br>_<_0.001*<br>No<br>10,827<br>7290<br>3537|||||
||(79.5)|(76.5)|(86.6)||
|Yes|2699|2164|535||
|(19.8)<br>(22.7)<br>(13.1)<br>NA<br>89 (0.7)<br>75 (0.8)<br>14 (0.3)<br>**Jumping from height**<br>0.24<br>No<br>13,306<br>(97.7)<br>9286<br>(97.4)<br>4020<br>(98.4)|||||
|Yes<br>150 (1.1)<br>98 (1.0)<br>52 (1.3)<br>NA<br>159 (1.2)<br>145 (1.5)<br>14 (0.3)|||||



|**Features**|Total|Training|Testing|P value|
|---|---|---|---|---|
||(n=|cohort|cohort||
||13615)|(n= 9529)|(n=||
||||4086)||
|**Motor vehicle**<br>**accident**<br>No|_<_0.001*<br>12,717<br>8930<br>3787||||
|(93.4)<br>(93.7)<br>(92.7)<br>Yes<br>739 (5.4)<br>454 (4.8)<br>285 (7.0)<br>NA<br>159 (1.2)<br>145 (1.5)<br>14 (0.3)<br>**Self-reported drug use**<br>_<_0.001*<br>No<br>12,166<br>8350<br>3816|||||
||(89.4)|(87.6)|(93.4)||
|Yes|1290|1034|256 (6.3)||
|(9.5)<br>(10.9)<br>NA<br>159 (1.2)<br>145 (1.5)<br>14 (0.3)<br>**Suspicion of drug use**<br>_<_0.001*<br>No<br>8965<br>6530<br>2435|||||
||(65.8)|(68.5)|(59.6)||
|Yes|4491|2854|1637||
|(33.0)<br>(30.0)<br>(40.1)<br>NA<br>159 (1.2)<br>145 (1.5)<br>14 (0.3)<br>**History of drug use**<br>_<_0.001*<br>No<br>4236<br>2811<br>1425|||||
||(31.1)|(29.5)|(34.9)||
|Yes|8916|6375|2541||
|NA|(65.5)<br>463 (3.4)|(66.9)<br>343 (3.6)|(62.2)<br>120 (2.9)||



Abbreviations: OHCA, out-of-hospital cardiac arrest; EMT, emergency medical technician; NA, not available. Note: * P _<_ 0.05. 

validation within the training set identified key features, iteratively removing features until AUC declined. The features selected by the topperforming model were then applied to the other models, and perfor­ mance was evaluated. 

Alongside AUC, we reported classification performance on the testing cohort, including accuracy, F1-score, precision (positive predic­ tive value [PPV]), recall (sensitivity), specificity, negative predictive value (NPV), and area under the precision-recall curve (AUPRC) for each model. To enhance interpretability, SHapley Additive exPlanations (SHAP) analysis and feature importance were incorporated [23]. All ML analyses were conducted in Python 3.8 (Python Software Foundation, Wilmington, DE) with the scikit-learn 0.23.1 package. Additionally, a web-based decision support tool and mobile apps were developed using the ML model, providing free nationwide access for emergency physi­ cians to early identify illicit drug use in emergency settings. 

## **3. Results** 

## _3.1. Characteristics of study subjects_ 

From 2020 to 2023, the TEDAS project recorded 13,615 ED visits with suspected drug use, identifying 3,185 positive cases (23.4 %). The dataset was split into a training/validation cohort (9,529 cases, 2020–2022; 2,371 positive, 24.9 %) and a testing cohort (4,086 cases, 2023; 814 positive, 19.9 %). Table 1 summarizes the demographic and clinical characteristics of both cohorts, while Table 2 presents the uni­ variate analyses of features for patients with and without illicit drug use. 

## _3.2. Main results_ 

Using 20 features selected via backward SFS and 7-fold crossvalidation, three ML models—RF, CB, and LGBM—were developed to predict illicit drug use. the LGBM model initially achieved the best AUC performance. These same features were then applied to the other two models (CB and RF). The selected 20 features included demographics (age, sex); triage data (temperature, heart rate, respiratory rate, systolic 

> _T.-C. Lu et al.                                                                                                                                                                                                                                    International Journal of Medical Informatics_ 

**Table 2** 

Characteristics and univariate analyses of features between patients with or without illicit drugs use on the training and testing cohorts. 

|**Features**|Training cohort<br>(n= 9529)<br>P value<br>Urine test (−) <br>(n= 7158)<br>Urine test (+) (n= 2371)|Testing cohort<br>(n= 4086)<br>P value<br>Urine test (−) (n= 3272)<br>Urine test (+) (n= 814)|
|---|---|---|
|**Demographics**<br>**Age**<br>39.6± 17.4<br>36.0± 12.2<br>_<_0.001*<br>39.6± 17.0<br>38.0± 12.1<br>0.01*|||
|**Sex**<br>_<_0.001*<br>_<_0.001*<br>Male<br>3882 (54.2)<br>1683 (71.0)<br>1873 (57.2)<br>608 (74.7)<br>Female<br>3219 (45.0)<br>655 (27.6)<br>1377 (42.1)<br>202 (24.8)<br>NA<br>57 (0.8)<br>33 (1.4)<br>22 (0.7)<br>4 (0.5)<br>**Triage data**<br>**Temperature (**℃**)**<br>36.7± 1.2<br>36.8± 1.2<br>0.001*<br>36.7± 0.9<br>36.7± 1.1<br>0.72<br>**Heart rate**<br>97.2± 22.7<br>104.6± 25.6<br>_<_0.001*<br>97.5± 22.6<br>104.6± 23.5<br>_<_0.001*<br>**Respiratory rate**<br>19.4± 4.8<br>19.6± 4.6<br>0.1<br>19.4± 4.5<br>19.4± 3.9<br>0.69<br>**Systolic blood pressure**<br>129.8± 26.6<br>130.4± 26.4<br>0.36<br>129.3± 25.4<br>132.4± 26.4<br>0.003*<br>**Diastolic blood pressure**<br>79.5± 18.0<br>81.4± 19.7<br>_<_0.001*<br>79.4± 17.1<br>84.1± 19.4<br>_<_0.001*<br>**Oxygen saturation (%)**<br>97.1± 6.0<br>97.1± 4.4<br>0.95<br>97.4± 4.4<br>96.3± 6.7<br>_<_0.001*<br>**Level of consciousness**<br>_<_0.001*<br>_<_0.001*<br>Clear<br>4167 (58.2)<br>1375 (58.0)<br>2297 (70.2)<br>485 (59.6)<br>Drowsy or comatose<br>1816 (25.4)<br>506 (21.3)<br>653 (20.0)<br>189 (23.2)<br>Delirium<br>657 (9.2)<br>286 (12.1)<br>206 (6.3)<br>90 (11.1)<br>NA<br>518 (7.2)<br>204 (8.6)<br>116 (3.5)<br>50 (6.1)<br>**Injury**<br>0.001*<br>0.05<br>No<br>5578 (77.9)<br>1738 (73.3)<br>2456 (75.1)<br>632 (77.6)<br>Yes<br>1302 (18.2)<br>491 (20.7)<br>750 (22.9)<br>159 (19.5)<br>NA<br>278 (3.9)<br>142 (6.0)<br>66 (2.0)<br>23 (2.8)<br>**Transfer**<br>0.02*<br>0.79<br>No<br>6313 (88.2)<br>1989 (83.9)<br>2931 (89.6)<br>716 (88.0)<br>Yes<br>380 (5.3)<br>152 (6.4)<br>176 (5.4)<br>45 (5.5)<br>NA<br>465 (6.5)<br>230 (9.7)<br>165 (5.0)<br>53 (6.5)<br>**Alcohol use**<br>0.04*<br>0.12<br>No<br>5458 (76.3)<br>1766 (74.5)<br>2569 (78.5)<br>636 (78.1)<br>Yes<br>1196 (16.7)<br>338 (14.3)<br>498 (15.2)<br>103 (12.7)<br>NA<br>504 (7.0)<br>267 (11.3)<br>205 (6.3)<br>75 (9.2)<br>**Source of referral**<br>**Patient**<br>0.5<br>0.26<br>No<br>3743 (52.3)<br>1220 (51.5)<br>1414 (43.2)<br>369 (45.3)<br>Yes<br>3377 (47.2)<br>1137 (48.0)<br>1839 (56.2)<br>439 (53.9)<br>NA<br>38 (0.5)<br>14 (0.6)<br>19 (0.6)<br>6 (0.7)<br>**Friend**<br>0.09<br>0.21<br>No<br>6390 (89.3)<br>2086 (88.0)<br>2965 (90.6)<br>725 (89.1)<br>Yes<br>730 (10.2)<br>271 (11.4)<br>288 (8.8)<br>83 (10.2)<br>NA<br>38 (0.5)<br>14 (0.6)<br>19 (0.6)<br>6 (0.7)<br>**Family**<br>_<_0.001*<br>_<_0.001*<br>No<br>3897 (54.4)<br>1476 (62.3)<br>1913 (58.5)<br>540 (66.3)<br>Yes<br>3223 (45.0)<br>881 (37.2)<br>1340 (41.0)<br>268 (32.9)<br>NA<br>38 (0.5)<br>14 (0.6)<br>19 (0.6)<br>6 (0.7)<br>**EMT**<br>_<_0.001*<br>0.11<br>No<br>5498 (76.8)<br>1730 (73.0)<br>2494 (76.2)<br>598 (73.5)<br>Yes<br>1622 (22.7)<br>627 (26.4)<br>759 (23.2)<br>210 (25.8)<br>NA<br>38 (0.5)<br>14 (0.6)<br>19 (0.6)<br>6 (0.7)<br>**Police**<br>_<_0.001*<br>_<_0.001*<br>No<br>6586 (92.0)<br>1993 (84.1)<br>2861 (87.4)<br>657 (80.7)<br>Yes<br>534 (7.5)<br>364 (15.4)<br>392 (12.0)<br>151 (18.6)<br>NA<br>38 (0.5)<br>14 (0.6)<br>19 (0.6)<br>6 (0.7)<br>**Others**<br>0.04*<br>0.004*<br>No<br>6749 (94.3)<br>2254 (95.1)<br>3088 (94.4)<br>786 (96.6)<br>Yes<br>365 (5.1)<br>96 (4.0)<br>165 (5.0)<br>22 (2.7)<br>NA<br>44 (0.6)<br>21 (0.9)<br>19 (0.6)<br>6 (0.7)<br>**Symptoms**<br>**Seizure**<br>0.02*<br>0.89<br>No<br>6230 (87.0)<br>2049 (86.4)<br>2887 (88.2)<br>704 (86.5)<br>Yes<br>366 (5.1)<br>92 (3.9)<br>114 (3.5)<br>27 (3.3)<br>NA<br>562 (7.9)<br>230 (9.7)<br>271 (8.3)<br>83 (10.2)<br>**Urine incontinence**<br>0.51<br>0.24<br>No<br>6036 (84.3)<br>1959 (82.6)<br>2859 (87.4)<br>688 (84.5)<br>Yes<br>464 (6.5)<br>141 (5.9)<br>175 (5.3)<br>51 (6.3)<br>NA<br>658 (9.2)<br>271 (11.4)<br>238 (7.3)<br>75 (9.2)<br>**Facial fushing**<br>0.009*<br>0.58<br>No<br>5824 (81.4)<br>1830 (77.2)<br>2508 (76.7)<br>608 (74.7)<br>(_continued on next page_)|||



> _T.-C. Lu et al.                                                                                                                                                                                                                                    International Journal of Medical Informatics_ 

**Table 2** ( _continued_ ) 

|**Table 2**(_continued_)|||
|---|---|---|
|**Features**|Training cohort<br>(n= 9529)<br>P value<br>Urine test (−) <br>(n= 7158)<br>Urine test (+) (n= 2371)|Testing cohort<br>(n= 4086)<br>P value<br>Urine test (−) (n= 3272)<br>Urine test (+) (n= 814)|
|Yes<br>863 (12.1)<br>326 (13.7)<br>525 (16.0)<br>135 (16.6)<br>NA<br>471 (6.6)<br>215 (9.1)<br>239 (7.3)<br>71 (8.7)<br>**Sweating**<br>_<_0.001*<br>_<_0.001*<br>No<br>6181 (86.4)<br>1833 (77.3)<br>2818 (86.1)<br>640 (78.6)<br>Yes<br>688 (9.6)<br>411 (17.3)<br>395 (12.1)<br>147 (18.1)<br>NA<br>289 (4.0)<br>127 (5.4)<br>59 (1.8)<br>27 (3.3)<br>**Delusion**<br>_<_0.001*<br>0.01*<br>No<br>5677 (79.3)<br>1715 (72.3)<br>2443 (74.7)<br>568 (69.8)<br>Yes<br>863 (12.1)<br>422 (17.8)<br>560 (17.1)<br>166 (20.4)<br>NA<br>618 (8.6)<br>234 (9.9)<br>269 (8.2)<br>80 (9.8)<br>**Physical fndings**<br>**Breathing sound**<br>0.01*<br>0.004*<br>Normal<br>6670 (93.2)<br>2183 (92.1)<br>3033 (92.7)<br>726 (89.2)<br>Abnormal<br>302 (4.2)<br>117 (4.9)<br>154 (4.7)<br>61 (7.5)<br>Absent<br>38 (0.5)<br>24 (1.0)<br>38 (1.2)<br>12 (1.5)<br>NA<br>148 (2.1)<br>47 (2.0)<br>47 (1.4)<br>15 (1.8)<br>**Bowel sound**<br>0.003*<br>0.01*<br>Normal<br>6031 (84.3)<br>1920 (81.0)<br>2907 (88.8)<br>698 (85.7)<br>Slow<br>410 (5.7)<br>130 (5.5)<br>126 (3.9)<br>25 (3.1)<br>Rapid<br>195 (2.7)<br>96 (4.0)<br>66 (2.0)<br>30 (3.7)<br>NA<br>522 (7.3)<br>225 (9.5)<br>173 (5.3)<br>61 (7.5)<br>**Myoclonus**<br>_<_0.001*<br>0.66<br>No<br>5965 (83.3)<br>1817 (76.6)<br>2562 (78.3)<br>621 (76.3)<br>Yes<br>365 (5.1)<br>199 (8.4)<br>395 (12.1)<br>101 (12.4)<br>NA<br>828 (11.6)<br>355 (15.0)<br>315 (9.6)<br>92 (11.3)<br>**Pupils**<br>_<_0.001*<br>_<_0.001*<br>Normal<br>6128 (85.6)<br>1806 (76.2)<br>2891 (88.4)<br>653 (80.2)<br>Mydriasis<br>201 (2.8)<br>142 (6.0)<br>118 (3.6)<br>43 (5.3)<br>Miosis<br>304 (4.2)<br>229 (9.7)<br>91 (2.8)<br>68 (8.4)<br>Anisocoric<br>39 (0.5)<br>15 (0.6)<br>24 (0.7)<br>2 (0.2)<br>NA<br>486 (6.8)<br>179 (7.5)<br>148 (4.5)<br>48 (5.9)<br>**Clinical characteristics suspected of illicit drug use**<br>**Bizarre behavior**<br>0.03*<br>0.88<br>No<br>5241 (73.2)<br>1675 (70.6)<br>2392 (73.1)<br>597 (73.3)<br>Yes<br>1815 (25.4)<br>653 (27.5)<br>869 (26.6)<br>214 (26.3)<br>NA<br>102 (1.4)<br>43 (1.8)<br>11 (0.3)<br>3 (0.4)<br>**First-time seizure**<br>0.01*<br>0.75<br>No<br>6773 (94.6)<br>2261 (95.4)<br>3179 (97.2)<br>789 (96.9)<br>Yes<br>283 (4.0)<br>67 (2.8)<br>82 (2.5)<br>22 (2.7)<br>NA<br>102 (1.4)<br>43 (1.8)<br>11 (0.3)<br>3 (0.4)<br>**Abnormal gaze pattern**<br>0.05<br>0.64<br>No<br>5741 (80.2)<br>1852 (78.1)<br>2661 (81.3)<br>656 (80.6)<br>Yes<br>1315 (18.4)<br>476 (20.1)<br>600 (18.3)<br>155 (19.0)<br>NA<br>102 (1.4)<br>43 (1.8)<br>11 (0.3)<br>3 (0.4)<br>**Sympathomimetic toxidrome**<br>_<_0.001*<br>_<_0.001*<br>No<br>6850 (95.7)<br>2179 (91.9)<br>2997 (91.6)<br>694 (85.3)<br>Yes<br>206 (2.9)<br>149 (6.3)<br>264 (8.1)<br>117 (14.4)<br>NA<br>102 (1.4)<br>43 (1.8)<br>11 (0.3)<br>3 (0.4)<br>**Altered mental status**<br>0.09<br>0.02*<br>No<br>5159 (72.1)<br>1744 (73.6)<br>2637 (80.6)<br>627 (77.0)<br>Yes<br>1897 (26.5)<br>584 (24.6)<br>624 (19.1)<br>184 (22.6)<br>NA<br>102 (1.4)<br>43 (1.8)<br>11 (0.3)<br>3 (0.4)<br>**OHCA without clue**<br>0.21<br>0.03*<br>No<br>6992 (97.7)<br>2300 (97.0)<br>3218 (98.3)<br>792 (97.3)<br>Yes<br>64 (0.9)<br>28 (1.2)<br>43 (1.3)<br>19 (2.3)<br>NA<br>102 (1.4)<br>43 (1.8)<br>11 (0.3)<br>3 (0.4)<br>**Suicide**<br>_<_0.001*<br>_<_0.001*<br>No<br>5828 (81.4)<br>2044 (86.2)<br>2746 (83.9)<br>741 (91.0)<br>Yes<br>1228 (17.2)<br>284 (12.0)<br>515 (15.7)<br>70 (8.6)<br>NA<br>102 (1.4)<br>43 (1.8)<br>11 (0.3)<br>3 (0.4)<br>**Self-harm**<br>0.59<br>_<_0.001*<br>No<br>6472 (90.4)<br>2127 (89.7)<br>2929 (89.5)<br>761 (93.5)<br>Yes<br>584 (8.2)<br>201 (8.5)<br>332 (10.1)<br>50 (6.1)<br>NA<br>102 (1.4)<br>43 (1.8)<br>11 (0.3)<br>3 (0.4)<br>**Violent behavior**<br>_<_0.001*<br>0.45<br>No<br>5544 (77.5)<br>1746 (73.6)<br>2826 (86.4)<br>711 (87.3)<br>Yes<br>1560 (21.8)<br>604 (25.5)<br>435 (13.3)<br>100 (12.3)<br>NA<br>54 (0.8)<br>21 (0.9)<br>11 (0.3)<br>3 (0.4)<br>**Jumping from height**<br>0.01*<br>0.64<br>(_continued on next page_)|||



> _T.-C. Lu et al.                                                                                                                                                                                                                                    International Journal of Medical Informatics_ 

**Table 2** ( _continued_ ) 

|**Table 2**(_continued_)|||
|---|---|---|
|**Features**|Training cohort<br>(n= 9529)<br>P value<br>Urine test (−) <br>(n= 7158)<br>Urine test (+) (n= 2371)|Testing cohort<br>(n= 4086)<br>P value<br>Urine test (−) (n= 3272)<br>Urine test (+) (n= 814)|
|No<br>6993 (97.7)<br>2293 (96.7)<br>3218 (98.3)<br>802 (98.5)<br>Yes<br>63 (0.9)<br>35 (1.5)<br>43 (1.3)<br>9 (1.1)<br>NA<br>102 (1.4)<br>43 (1.8)<br>11 (0.3)<br>3 (0.4)<br>**Motor vehicle accident**<br>0.08<br>0.006*<br>No<br>6699 (93.6)<br>2231 (94.1)<br>3015 (92.1)<br>772 (94.8)<br>Yes<br>357 (5.0)<br>97 (4.1)<br>246 (7.5)<br>39 (4.8)<br>NA<br>102 (1.4)<br>43 (1.8)<br>11 (0.3)<br>3 (0.4)<br>**Self-reported drug use**<br>_<_0.001*<br>_<_0.001*<br>No<br>6450 (90.1)<br>1900 (80.1)<br>3153 (96.4)<br>663 (81.4)<br>Yes<br>606 (8.5)<br>428 (18.1)<br>108 (3.3)<br>148 (18.2)<br>NA<br>102 (1.4)<br>43 (1.8)<br>11 (0.3)<br>3 (0.4)<br>**Suspicion of drug use**<br>_<_0.001*<br>0.2<br>No<br>5051 (70.6)<br>1479 (62.4)<br>1966 (60.1)<br>469 (57.6)<br>Yes<br>2005 (28.0)<br>849 (35.8)<br>1295 (39.6)<br>342 (42.0)<br>NA<br>102 (1.4)<br>43 (1.8)<br>11 (0.3)<br>3 (0.4)<br>**History of drug use**<br>_<_0.001*<br>_<_0.001*<br>No<br>2329 (32.5)<br>482 (20.3)<br>1250 (38.2)<br>175 (21.5)<br>Yes<br>4573 (63.9)<br>1802 (76.0)<br>1923 (58.8)<br>618 (75.9)<br>NA<br>256 (3.6)<br>87 (3.7)<br>99 (3.0)<br>21 (2.6)|||



Abbreviations: OHCA, out-of-hospital cardiac arrest; EMT, emergency medical technician; NA, not available. Note: * P _<_ 0.05. 

and diastolic blood pressure, oxygen saturation, level of consciousness [clear, delirium, drowsy, comatose], transfer status, and alcohol use); source of referral (patient, EMT); physical findings (pupil status [normal, miosis, mydriasis, anisocoria]); and clinical characteristics (bizarre behavior, sympathomimetic toxidrome, suicide, self-reported drug use, suspected drug use, and history of drug use). The models demonstrated strong discrimination in the training/validation cohort and maintained robust AUC performance in the testing cohort (Fig. 1). 

’ effectiveness for ED temporal cohort separation confirms the models diagnostics. By integrating routinely collected ED clinical data from patient history and physical exams, our models enhance their applica­ bility for real-time diagnostics and enable physicians to initiate treatments. 

Instead of using a traditional ML model, all three models were designed with ensemble methods, which combine multiple predictive models to create a single, unified prediction, thereby enhancing accu­ racy [24]. RF was chosen for its robustness and interpretability, capturing non-linear feature interactions in the TEDAS data and reducing overfitting [25]. CB was selected for its superior handling of categorical features minimizing preprocessing and overfitting through ordered boosting [26], and LGBM was included for its computational efficiency and scalability, enabling rapid predictions critical for ED use [27]. Our models showed excellent discriminatory performance, particularly in terms of AUC on the testing cohort. All model achieved high specificity and NPV, supporting their utility in reliably identifying — ED patients unlikely to have used illicit drug use potentially reducing the need for costly confirmatory laboratory tests. The PPV and sensi­ tivity were also satisfactory, indicating that the models can both rule out non-drug-using patients and assist in guiding early clinical decisionmaking for suspected users. Among4,086 cases in the testing cohort (814 positives for drug), the pre-test probability of drug use based on physician judgment was approximately 20 %. In comparison, the CB classifier, the best-performing model, achieved an AUC of 0.887 (95 % CI: 0.879–0.894) in the training set and 0.846 (95 % CI: 0.831–0.859) in the testing set, with a PPV of 78.5 %. This represents a marked improvement over baseline clinical estimates, reinforcing the model’s potential to enhance early risk stratification and clinical decisionmaking in the ED setting [28,29]. 

The models were trained and validated using 7-fold cross-validation on the training/validation cohort (9,529 cases, 2020–2022) and evalu­ ated on a separate testing cohort (4,086 cases, 2023), with illicit drug use outcomes confirmed by LC-MS/MS, the gold standard for drug detection. Of them, the CB model achieved the highest AUC of 0.846 (95 % CI: 0.831–0.859) in the testing cohort, followed by LGBM at 0.843 (95 % CI: 0.829–0.857) and RF at 0.828 (95 % CI: 0.813–0.843). For precision-recall balance, CB and LGBM both scored an AUPRC of 0.663 (95 % CI: 0.634–0.692), with RF at 0.622 (95 % CI: 0.591–0.652). No significant differences in AUC or AUPRC were observed across the models. Additional metrics (accuracy, sensitivity, specificity, NPV, and PPV) are detailed in Table 3. Hyperparameters tuned for each model are detailed in Supplementary Table 1 (20 features) and Supplementary Table 2 (41 features). 

Fig. 2 presents a heat map of the computed 20 features, ordered by their median normalized importance across all three constructed ML models. Fig. 3 illustrates feature importance using SHAP values, with outcomes analyzed through 7-fold cross-validation, visually high­ lighting the impact of each feature on prediction accuracy within the models. A web-based decision support tool (https://www.toxconsult. org.tw/calculator, in both Chinese and English) and mobile apps (Android: https://reurl.cc/x11OxE; iOS: https://reurl.cc/nZZEVv, in Chinese) were developed to provide free access to the prediction algorithms. 

— The rising prevalence of polysubstance use evident in Taiwan (e.g., cathinones with ketamine, methamphetamine, opioids) and globally (e. — g., opioid-methamphetamine combinations in the U.S.) complicates diagnosis by obscuring traditional toxidrome patterns [30–36]. Our models, trained on TEDAS data validated by LC-MS/MS, effectively predict complex drug use patterns, offering a robust tool for EDs where polysubstance use is increasingly common. In our ML model, de­ mographic factors like age and sex are key features, while vital sign­ s—including GCS and oxygen saturation—play a critical role, especially during ED triage. Patient history elements, such as self-reported illicit drug use, also strongly predict drug use, whereas combined alcohol use 

## **4. Discussion** 

Our ML models—RF, CB, and LGBM—demonstrated robust perfor­ mance in predicting illicit drug use among ED patients, with CB achieving the highest AUC of 0.846 (95 % CI: 0.831–0.859) and a PPV of 78.5 % in the testing cohort. This represents a significant improvement over clinical suspicion, highlighting the models’ ability to enhance diagnostic accuracy. The use of LC-MS/MS as the ground truth and 

> _T.-C. Lu et al.                                                                                                                                                                                                                                    International Journal of Medical Informatics_ 

**==> picture [179 x 12] intentionally omitted <==**

**----- Start of picture text -----**<br>
International Journal of Medical Informatics 203 (2025) 106031<br>**----- End of picture text -----**<br>


**==> picture [509 x 396] intentionally omitted <==**

**Fig. 1.** Results and the comparisons of the three ML models based on the performances of area under the receiver operating characteristic curves (AUC) on the Training/Validation (A), and Testing (B) cohorts; and area under the precision-recall curve (AUPRC) on the Training/Validation (C), and Testing (D) cohorts. (Abbreviations: RF, random forest; CB, CatBoost; LGBM, light gradient boosting machine). 

**Table 3** 

Comparison between model performances on the training/validation and testing cohorts under 7-fold cross validation. 

|**Model**|**AUC (95 % CI)**|**AUPRC (95 % CI)**|**Accuracy**|**F1**|**Kappa**|**Sensitivity**|**Specifcity**|**PPV**|**NPV**|
|---|---|---|---|---|---|---|---|---|---|
|||||||**(Recall)**||**(Precision)**||
|**Training/Validation cohort**||||||||||
|CatBoost|0.887 (0.879–0.894)|0.79 (0.776–0.804)|0.855|0.612|0.534|0.460|0.986|0.914|0.846|
|LGBT|0.896 (0.889–0.903)|0.803 (0.79–0.816)|0.858|0.626|0.549|0.477|0.985|0.913|0.85|
|Random forest|0.908 (0.901–0.914)|0.805 (0.79–0.818)|0.834|0.700|0.587|0.776|0.854|0.637|0.920|
|**Testing cohort**||||||||||
|CatBoost|0.846 (0.831–0.859)|0.663 (0.634–0.692)|0.852|0.489|0.417|0.355|0.976|0.785|0.859|
|LGBT|0.843 (0.829–0.857)|0.664 (0.635–0.693)|0.856|0.519|0.445|0.391|0.972|0.774|0.865|
|Random forest|0.828 (0.813–0.843)|0.622 (0.591–0.652)|0.777|0.535|0.394|0.645|0.810|0.457|0.902|



Abbreviations: LGBT, light gradient boosting machine; AUC, area under the receiver operating characteristic curve; AUPRC, area under the precision recall curve; PPV, positive predictive value; NPV, negative predictive value. 

and presentations for suicide act as negative indicators. Among clinical signs, miosis, mydriasis, delirium, and sympathetic toxidromes are strong indicators of illicit drug use. A notable advantage of our ML models is their reliance on routinely collected clinical data, making them highly applicable for ED physicians to support initial diagnosis and treatment decisions. 

rapid, cost-effective predictions of illicit drug use, generating results in seconds by processing routine clinical data via a web-based tool or mobile app, making them ideal for real-time ED diagnostics. In contrast, LC-MS/MS, the gold standard for detecting NPS, requires hours to days for sample preparation and analysis, limiting its practicality due to high costs and specialized equipment needs [8]. Urine drug screen immu­ noassays, another SOTA method, offer results in 30–60 min but suffer 

Compared to the current SOTA methods, our ML models provide 

> _T.-C. Lu et al.                                                                                                                                                                                                                                    International Journal of Medical Informatics_ 

**==> picture [481 x 461] intentionally omitted <==**

**Fig. 2.** A heat map of the selected 20 features ordered by computed median normalized importance across all models of the constructed five different ML models. 

from inaccuracy for NPS, reducing their reliability [11–13]. Our models, leveraging routine clinical data, enable rapid, accurate predictions, addressing the limitations of these methods and supporting ED decisionmaking in the NPS era. 

## **6. Conclusions** 

This study demonstrates the efficacy of ML model in predicting illicit drug use among ED patients, achieving a robust AUC of 0.846 and a PPV of 78.5 % with CB classifier, significantly outperforming clinical suspi­ cion. By leveraging routine clinical data, these models address the diagnostic challenges posed by NPS and polysubstance use, which obscure traditional toxidrome patterns. The models’ high specificity and negative predictive value enable reliable identification of non-drugusing patients, reducing unnecessary laboratory tests, while their sensitivity supports early intervention for drug-related conditions. Freely accessible via a web-based tool and mobile apps, the models offer a cost-effective, real-time diagnostic solution for ED physicians world­ wide. Their potential to lower healthcare costs and improve patient outcomes is particularly significant in resource-constrained settings. However, further validation across diverse international populations and prospective studies are essential to ensure adaptability to varying drug use patterns and healthcare systems. These steps will solidify the 

## **5. Limitations** 

This study faces several limitations. First, there is a potential for selection bias, as the analysis included only TEDAS cases with urine drug samples meeting specific criteria, potentially missing some illicit drug users and underestimate prevalence, which may limit model applica­ bility to all ED cases. Second, manual data entry into the TEDAS registry risks errors, incomplete records, or inconsistencies potentially affecting model’s accuracy and generalizability. Third, the Taiwan-centric dataset may limit the findings’ applicability to regions with different drug use patterns, healthcare systems, or demographics. Future validation across diverse populations is needed. 

> _T.-C. Lu et al.                                                                                                                                                                                                                                    International Journal of Medical Informatics_ 

**==> picture [246 x 355] intentionally omitted <==**

**==> picture [246 x 355] intentionally omitted <==**

**Fig. 3.** The SHapley Additive exPlanations (SHAP) values of the 20 important features as a way to explain the output of the constructed machine learning models by selecting 7-fold cross-validation using CB classifiers (A), LGBM (B), and RF (C). (Abbreviations: RF, random forest; CB, CatBoost; LGBM, light gradient boost­ ing machine). 

models’ role in transforming ED diagnostics in the era of complex illicit drug use. Summary points 

What was already known on the topic? 

- • Identifying illicit drug use through urine testing in emergency de­ partments (EDs) is time-consuming and often challenging, particu­ larly with the emergence of new psychoactive substances. 

- • Conventional methods for detecting illicit drug use rely heavily on laboratory testing, which may delay clinical decision-making. 

- • Machine learning (ML) models have been explored for various clin­ ical applications, but their utility in predicting illicit drug use in ED patients has not been extensively studied. 

## What this study added to our knowledge? 

- • This study developed a machine learning prediction model using data from the Taiwan Emergency Department Drug Abuse Surveil­ lance (TEDAS) database, incorporating six categories of clinical features for early identification of illicit drug use. 

- • The CatBoost classifier demonstrated robust predictive performance with an AUC of 0.846, outperforming other ML algorithms in the testing cohort. 

- • A practical application of the ML model was achieved through the development of a web-based tool and mobile apps, offering free and accessible decision support for emergency physicians. 

- • The study provides a foundation for broader implementation and further validation in international settings, highlighting the potential for ML to streamline and enhance clinical workflows in detecting drug abuse. 

Author statement 

This study was approved by the Institutional Review Board of Chang Gung Memorial Hospital (No. 202300050B0) with a waiver of informed consent since this is a retrospective study without any identifiable pa­ tient information. The authors also declare that the work described has not been published previously (except in the form of an abstract), that it is not under consideration for publication elsewhere, that its publication is approved by all authors and tacitly or explicitly by the responsible authorities where the work was carried out, and that, if accepted, it will not be published elsewhere in the same form, in English or in any other language, including electronically without the written consent of the copy right holder. 

Funding This work was supported by a grant from the Taiwan Food and Drug Administration (grant 108TFDA-N-003). 

## **CRediT authorship contribution statement** 

**Tsung-Chien Lu:** Writing – original draft, Methodology, Investiga­ tion, Formal analysis, Data curation, Conceptualization. **Chih-Chuan Lin:** Writing – original draft, Methodology, Data curation, 

> _T.-C. Lu et al.                                                                                                                                                                                                                                    International Journal of Medical Informatics_ 

**==> picture [245 x 356] intentionally omitted <==**

**Fig. 3.** ( _continued_ ). 

Conceptualization. **Te-I Weng** : Writing – review & editing, Data cura­ tion. **Fan-Ya Chou:** Validation, Software, Methodology, Investigation, Formal analysis. **Cheng-Chung Fang:** Writing – review & editing, Project administration, Methodology, Funding acquisition, Conceptualization. 

- [3] J. Lee, S. Yang, Y. Kang, E. Han, L.Y. Feng, J.H. Li, et al., Prevalence of new psychoactive substances in Northeast Asia from 2007 to 2015, Forensic Sci. Int. 272 (2017) 1–9, https://doi.org/10.1016/j.forsciint.2016.10.010. 

- [4] H. Chung, J. Lee, E. Kim, Trends of novel psychoactive substances (NPSs) and their fatal cases, Forensic Toxicol. 34 (2016) 1–11, https://doi.org/10.1007/s11419015-0286-5. 

- [5] A. Helander, M. B¨ackberg, P. Hult´en, Y. Al-Saffar, O. Beck, Detection of new psychoactive substance use among emergency room patients: results from the Swedish STRIDA project, Forensic Sci. Int. 243 (2014) 23–29, https://doi.org/ 10.1016/j.forsciint.2014.02.022. 

## **Declaration of competing interest** 

- [6] S. Zaami, R. Giorgetti, S. Pichini, F. Pantano, E. Marinelli, F.P. Busardo, Synthetic ` cathinones related fatalities: an update, Eur. Rev. Med. Pharmacol. Sci. 22 (1) (2018) 268–274, https://doi.org/10.26355/eurrev_201801_14129. 

The authors declare that they have no known competing financial interests or personal relationships that could have appeared to influence the work reported in this paper. 

- [7] C.C. Lin, T.I. Weng, C.J. Ng, C.P. Shih, J. Hsu, Y.C. Liao, et al., Emergency department visits due to new psychoactive substances and other illicit drugs in Taiwan: preliminary results of the Taiwan Emergency Department Drug Abuse Surveillance (TEDAS) project, Clin. Toxicol. (Phila.) 60 (6) (2022) 708–715, 

   - https://doi.org/10.1080/15563650.2022.2038793. 

## **Acknowledgements** 

- [8] M.R. Meyer, H.H. Maurer, Current applications of high-resolution mass spectrometry in drug metabolism studies, Anal. Bioanal. Chem. 403 (5) (2012) 1221–1231, https://doi.org/10.1007/s00216-012-5824-2. 

None. 

- [9] C. Montesano, G. Vannutelli, A. Gregori, et al., Broad screening and identification of novel psychoactive substances in plasma by high-performance liquid chromatography-high-resolution mass spectrometry and post-run library matching, J. Chromatogr. B 1057 (2017) 88–95, https://doi.org/10.1016/j. 

## **Appendix A. Supplementary material** 

- jchromb.2017.04.037. 

Supplementary data to this article can be found online at https://doi. org/10.1016/j.ijmedinf.2025.106031. 

- [10] R.J. Dinis-Oliveira, Metabolomics of drugs of abuse: a more realistic view of the toxicological complexity, Bioanalysis 6 (22) (2014) 3155–3159, https://doi.org/ 10.4155/bio.14.260. 

- [11] A. Saitman, H.D. Park, R.L. Fitzgerald, False-positive interferences of common urine drug screen immunoassays: a review, J. Anal. Toxicol. 38 (7) (2014) 387–396, https://doi.org/10.1093/jat/bku075. 

## **References** 

> [1] European Monitoring Centre for Drugs and Drug Addiction. European Drug Report 2023: Trends and Developments. Accessed October 16, 2024. https://www. emcdda.europa.eu/publications/european-drug-report/2023_en. [2] United Nations Office on Drugs and Crime. World drug report 2021. Accessed October 16, 2024. https://www.unodc.org/unodc/en/data-and-analysis/wdr2021. html. 

- [12] A. Begeman, E.J.F. Franssen, Lack of detection of new amphetamine-like drugs using conventional urinary immunoassays, Ther. Drug Monit. 40 (1) (2018) 135–139, https://doi.org/10.1097/FTD.0000000000000475. 

- [13] L.E. Regester, J.D. Chmiel, J.M. Holler, S.P. Vorce, B. Levine, T.Z. Bosy, Determination of designer drug cross-reactivity on five commercial immunoassay 

> _T.-C. Lu et al.                                                                                                                                                                                                                                    International Journal of Medical Informatics_ 

_International Journal of Medical Informatics 203 (2025) 106031_ 

screening kits, J. Anal. Toxicol. 39 (2) (2015) 144–151, https://doi.org/10.1093/ jat/bku133. 

   - [25] D. Bzdok, N. Altman, M. Krzywinski, Statistics versus machine learning, Nat. Methods 15 (4) (2018) 233–234, https://doi.org/10.1038/nmeth.4642. 

   - [26] L. Prokhorenkova, G. Gusev, A. Vorobev, A.V. Dorogush, A. Gulin, CatBoost: unbiased boosting with categorical features, Adv. Neural Inf. Process Syst. 31 (2018) 6638–6648. 

   - [27] G. Ke, Q. Meng, T. Finley, et al., LightGBM: a highly efficient gradient boosting decision tree, Adv. Neural Inf. Process Syst. 30 (2017) 3146–3154. 

- [14] M.D. Krasowski, S. Ekins, Using cheminformatics to predict cross-reactivity of “designer drugs” to their currently available immunoassays, J Cheminform. 6 (2014) 22, https://doi.org/10.1186/1758-2946-6-22. 

- [15] I. Kononenko, Machine learning for medical diagnosis: history, state of the art and perspective, Artif. Intell. Med. 23 (1) (2001) 89–109, https://doi.org/10.1016/ s0933-3657(01)00077-x. 

   - [28] R. Trevethan, Sensitivity, specificity, and predictive values: foundations, pliabilities, and pitfalls in research and practice, Front. Public Health 5 (2017) 307, https://doi.org/10.3389/fpubh.2017.00307. 

- [16] L. Zhang, H. Zhang, H. Ai, et al., Applications of machine learning methods in drug toxicity prediction, Curr. Top. Med. Chem. 18 (12) (2018) 987–997, https://doi. org/10.2174/1568026618666180723141939. 

   - [29] P. Ranganathan, R. Aggarwal, Common pitfalls in statistical analysis: understanding the properties of diagnostic tests - Part 1, Perspect. Clin. Res. 9 (1) (2018) 40–43, https://doi.org/10.4103/picr.PICR_170_17. 

   - [30] T.O. Ihongbe, S.W. Masho, Prevalence, correlates and patterns of heroin use among young adults in the United States, Addict. Behav. 63 (2016) 74–81, https://doi. org/10.1016/j.addbeh.2016.07.003. 

- [17] Y.H. Hu, S.S. Wu, C.T. Tai, et al., Machine learning applications for predicting substance use disorders: a systematic review, J. Subst. Abuse Treat. 116 (2020) 108058, https://doi.org/10.1016/j.jsat.2020.108058. 

- [18] L.Y. Feng, J.H. Li, New psychoactive substances in Taiwan: challenges and strategies, Curr. Opin. Psychiatry 33 (4) (2020) 306–311, https://doi.org/ 10.1097/YCO.0000000000000604. 

   - [31] M. Kariisa, L. Scholl, N. Wilson, P. Seth, B. Hoots, Drug overdose deaths involving cocaine and psychostimulants with abuse potential - United States, 2003-2017, MMWR Morb. Mortal. Wkly Rep. 68 (17) (2019) 388–395, https://doi.org/ 10.15585/mmwr.mm6817a3. 

- [19] T.I. Weng, L.Y. Chen, J.Y. Chen, P.S. Chen, H.L. Hwa, C.C. Fang, Characteristics of analytically confirmed illicit substance-using patients in the Emergency Department, J. Formos. Med. Assoc. 119 (12) (2020) 1827–1834, https://doi.org/ 10.1016/j.jfma.2020.01.005. 

   - [32] R.M. Gladden, J. O’Donnell, C.L. Mattson, P. Seth, Changes in opioid-involved overdose deaths by opioid type and presence of benzodiazepines, cocaine, and methamphetamine - 25 States, July-December 2017 to January-June 2018, MMWR Morb. Mortal. Wkly Rep. 68 (34) (2019) 737–744, https://doi.org/10.15585/ mmwr.mm6834a2. 

- [20] W.J. Chen, S.C. Wu, W.I. Tsay, Y.T. Chen, P.C. Hsiao, Y.H. Yu, et al., Differences in prevalence, socio-behavioral correlates, and psychosocial distress between club drug and hard drug use in Taiwan: results from the 2014 National Survey of Substance Use, Int. J. Drug Policy 48 (2017) 99–107, https://doi.org/10.1016/j. drugpo.2017.07.003. 

   - [33] J.J. Palamar, A. Le, P. Mateu-Gelabert, Not just heroin: extensive polysubstance use among US high school seniors who currently use heroin, Drug Alcohol Depend. 188 (2018) 377–384, https://doi.org/10.1016/j.drugalcdep.2018.05.001. 

   - [34] W.M. Compton, R.J. Valentino, R.L. DuPont, Polysubstance use in the U.S. opioid crisis, Mol. Psychiatry 26 (1) (2021) 41–50, https://doi.org/10.1038/s41380-02000949-3. 

- [21] D.M. Wood, F. Heyerdahl, C.B. Yates, A.M. Dines, I. Giraudon, K.E. Hovda, et al., The European Drug Emergencies Network (Euro-DEN), Clin. Toxicol. (Phila.) 52 (4) (2014) 239–241, https://doi.org/10.3109/15563650.2014.898771. 

- [22] B. Norgeot, G. Quer, B.K. Beaulieu-Jones, A. Torkamani, R. Dias, M. Gianfrancesco, et al., Minimum information about clinical artificial intelligence modeling: the MICLAIM checklist, Nat. Med. 26 (9) (2020) 1320–1324, https://doi.org/10.1038/ s41591-020-1041-y. 

   - [35] Y. Dai, P.M. Musumari, H. Chen, Y. Huang, T. Techasrivichien, S.P. Suguimoto, et al., Recreational drug use, polydrug use and sexual behaviors among men who have sex with men in southwestern china: a cross-sectional study, Behav. Med. 45 (4) (2019) 314–322, https://doi.org/10.1080/08964289.2018.1538099. 

   - [36] J. Halladay, R. Woock, H. El-Khechen, C. Munn, J. MacKillop, M. Amlung, et al., Patterns of substance use among adolescents: a systematic review, Drug Alcohol Depend. 216 (2020) 108222, https://doi.org/10.1016/j.drugalcdep.2020.108222. 

- [23] Scott M. Lundberg, Su-In Lee, A unified approach to interpreting model predictions. Neural Information Processing Systems (NIPS). Oral Presentation, 2017. 

- [24] S. Dˇzeroski, P. Panov, B. Zenko, Ensemble methods in machine learning. In: Meyer[ˇ] T (ed) Encyclopedia of Complexity and Systems Science. Springer, New York, 2009, pp 5317–5325. 

