# Deep learning-driven morphological analysis for assessing EMT state and drug sensitivity of single tumor cell
Yiyao Yang
Yuxin Guo
Zhaoliang Wang
Yifan Weng
Tingting Hao
Qingqing Zhang
Shuihua Wang
Zhiyong Guo

School of Materials Science and Chemical Engineering
State Key Laboratory for Quality and Safety of Agro-Products
Ningbo University

315211
Ningbo
PR China, Department of Biological Sciences
Xi'an Jiaotong-Liverpool University

215123
Suzhou
PR China, Ningbo University of Technology

315211
Library Ningbo
PR China, Xiangya School of Medicine
Central South University

410013
Changsha
PR China, School of Materials Science and Chemical Engineering
State Key Laboratory for Quality and Safety of Agro-Products
Ningbo University

315211
Ningbo
PR China, School of Materials Science and Chemical Engineering
State Key Laboratory for Quality and Safety of Agro-Products
Ningbo University

315211
Ningbo
PR China, Department of Biological Sciences
Xi'an Jiaotong-Liverpool University

215123
Suzhou
PR China, School of Materials Science and Chemical Engineering
State Key Laboratory for Quality and Safety of Agro-Products
Ningbo University

315211
Ningbo
PR China

Publishd on September 29, 2025

Metastasis driven by the epithelial-mesenchymal transition (EMT) in circulating tumor cells (CTCs) is a major challenge in cancer treatment.Current EMT assessment methods rely on invasive detection of protein or genetic markers, lack single-cell resolution, and fail to provide real-time dynamic insights, especially for rare CTCs.Here, we developed a convolutional neural network (CNN)-based deep learning model that quantifies EMT states in single or scarce CTCs through non-invasive, label-free morphological profiling.First, TGF-β-stimulated EMT induction in MCF-7 cells was monitored through quantitative assessment of EMT-related protein expression, identifying key transitional timepoints.Then, five distinct morphological states representing EMT progression were selected via combined morphological observation.Finally, cellular images from these states were processed by the developed convolutional neural network (CNN) model, which performs label-free morphological profiling at single-cell resolution.This approach enables real-time, individualized evaluation of metastatic potential, advancing precision diagnostics and therapeutic strategies for cancer management.

### Introduction
Metastasis remains a major obstacle to successful cancer treatment and the leading cause of cancer-related mortality (Kiri and Ryba, 2024;Castaneda et al., 2022;Ganesh and Massague, 2021;Mani et al., 2024;Qian et al., 2017).The epithelial-mesenchymal transition (EMT) in tumor cells significantly enhances their invasive and metastatic potential by suppressing epithelial phenotypic markers while activating mesenchymal characteristic genes.Therefore, the EMT-associated state alteration demonstrates substantial clinical relevance in cancer management (Christiansen and Rajasekaran, 2006;Gerashchenko et al., 2016;Jinesh and Brohl, 2022;Khanbabaei et al., 2022;Lo and Zhang, 2018;Pang et al., 2018;Pastushenko and Blanpain, 2019;Saitoh, 2023;Simeonov et al., 2021;Singh et al., 2018).

Current mainstream approaches for assessing EMT state primarily rely on detection of EMT-related proteins (e.g., N-cadherin, E-cadherin, Vimentin, Occludin) and transcription factors (e.g., Snail, Twist, Zeb 1).

However, these methods typically require cell lysis, labeling, or staining procedures, which inevitably result in cellular damage and make it difficult to obtain real-time, dynamic information on EMT state (Erin et al., 2020;Fang and Kang, 2021;Li et al. 2017Li et al. , 2021;;Puchinskaya, 2019;Puchinskaya and Prokopenia, 2020;Serrano-Gomez et al., 2016;Ulianova et al., 2021;Yang et al., 2016;Zhang and Stuelten, 2024).Furthermore, population-level detection strategies obscure the critical impact of single-cell heterogeneity on metastatic processes (Diamantopoulou et al., 2020;Kitz et al., 2021).Additionally, the technical challenge is compounded by the extreme scarcity of circulating tumor cells (CTCs), which are the actual metastatic precursors in clinical specimens, making their EMT state particularly difficult to characterize.Consequently, developing methodologies for individualized assessment of EMT state in single or rare CTCs holds significant implications for analyzing anticancer drug sensitivity, monitoring metastatic progression, and formulating personalized therapeutic strategies.

Although morphological alterations during EMT enable preliminary assessment of cellular states, conventional evaluations suffer from substantial subjective variability and lack standardized quantitative metrics (Ida et al., 2025;Nakaya and Sheng, 2013;Nurmagambetova et al., 2023;Quinsgaard et al., 2024;Savagner, 2010;Zhao et al., 2021).Deep learning techniques, leveraging their powerful image feature extraction capabilities, have demonstrated remarkable advantages in overcoming human interpretation biases and have been widely implemented in tumor cell classification (Calderaro et al., 2023;Courtiol et al., 2019;Gao et al., 2022;Li, 2023;Moen et al., 2019;Vermeulen et al., 2023;Whitney et al., 2020), recognition, segmentation, prediction and screening (Balagopal et al., 2021;Ertl-Wagner and Khalvati, 2021;Gagnon et al., 2023;Jiang et al., 2023;Lee and Jang, 2022;Sandino et al., 2021;Tian et al., 2024;Wu et al., 2020;Zeune et al., 2020).However, no existing deep learning-based methodology has been reported for individualized EMT state evaluation in single or limited CTCs.This study innovatively developed a convolutional neural networkbased deep learning model that enables real-time dynamic quantification of EMT state in CTCs through single-cell morphological profiling, thereby advancing precision oncology applications.

### Materials and methods
Materials and reagents, instruments and cell culture are shown in Supporting Information.

### Image data collection and preprocessing
Epithelial-mesenchymal transition (EMT) of MCF-7 cells was induced by transforming growth factor-β1 (TGF-β1) as follows: (1) The above culture dishes were maintained in 5 % CO 2 at 37 • C for 12 h to ensure well adhesion.The spent medium was discarded, and adherent cells were gently rinsed with 1 mL of 1 × PBS, followed by replenishment with 1 mL of fresh culture medium.(2) After 1 min, 250 μL 5 ng/ mL TGF-β1 solution was added and then 50 μL of 5 ng/mL TGF-β1 was added at 1, 2, 3, and 4 h.Images of cells in states i, ii, iii, iv, and v were taken at 0, 1.5, 2.5, 3.5, and 4.5 h, respectively, with cells maintained under standard culture conditions except during imaging sessions.(3) A total of 1516 cell images across five EMT states were obtained.Individual cell morphologies were delineated using the Cellpose segmentation tool, followed by label-specific processing for single-cell analysis.

### Construction of the deep learning model
The preprocessed images were organized into a state-labeled dataset, which was randomly partitioned into training, validation, and test sets at a ratio of 6 : 3: 1.

To enhance model generalizability, multimodal data augmentation strategies was implemented to strengthen feature recognition capabilities.The following methods are included: (1) Illumination augmentation: RandomBrightnessContrast and HueSaturationValue were applied to compensate for microscope light source fluctuations and imaging variability, improving robustness against illumination changes.(2) Channel randomization: Channel shuffling disrupted model dependency on fixed RGB channel orders, reinforcing spatial feature learning.(3) Geometric transformations: Horizontal/vertical flipping and random rotation simulated stochastic cellular growth orientations in culture systems while preserving morphological topology.(4) Deformation modeling: Thin Plate Spline interpolation emulated nonlinear optical distortions in microscope imaging, enhancing adaptability to elastic cellular deformations.(5) Affine transformation: Linear spatial variations (translation, scaling, shear) generated via affine operations mimicked stage displacement artifacts while maintaining structural consistency.

The augmented images were fed into the YOLOv11 architecture for training cellular invasion capability assessment.The model workflow comprised three stages: (1) Feature extraction: Multi-scale semantic features were hierarchically extracted from input images.(2) Feature fusion: Cross-scale information flow was optimized through integration of heterogeneous feature layers.(3) Classification detection: Parallel predictions on multi-scale feature maps yielded target localization, class probabilities, and confidence scores, ultimately outputting single-celllevel invasion capability assessments.

### ELISA assay
The steps were as follows: (1) The cell suspension was transferred to 2 mL centrifuge tubes and centrifuged at 1000×g for 10 min to collect the supernatant.(2) Standard wells: 50 μL of serially diluted standards (S0-S5: 0, 0.5, 1, 2, 4, 8 ng/mL) was added to designated wells.Sample wells: 10 μL of supernatant mixed with 40 μL of sample dilution buffer was loaded.Blank wells: No reagents were added.(3) Horseradish peroxidase (HRP)-conjugated detection antibody (100 μL/well) was added to all wells except blank wells.Plates were sealed with adhesive film and incubated at 37 • C for 60 min (4) Liquid was discarded, and wells were blotted dry on absorbent paper.Each well was filled with diluted wash buffer, incubated for 1 min, then emptied.This washing cycle was repeated five times.( 5) 50 μL of substrate A and B was added to each well, respectively, followed by 15 min dark incubation at 37 • C.

(6) 50 μL of stop solution was added per well.The absorbance at 450 nm was measured within 15 min by Infinite M200 PRO, and a standard curve was constructed for quantitative analysis.

### Collection of clinical samples
Peripheral blood samples were collected from healthy adult volunteers using EDTA vacuum tubes.Collected blood samples were processed within 2 h of collection.All experiments involving spiked-in MCF-7 cells were performed on the same day the blood was drawn.Cellular images were acquired under standardized conditions and analyzed using the developed deep learning model to assess invasive capability.This study was approved by the Ethics Committee of Ningbo University (Approval No.: NBU-W-2022-001), and all experiments were conducted with full informed consent from participants.

### Protocol of assessing drug sensitivity
(1) Cell preparation: MCF-7 cells at state V were selected, and residual TGF-β1 growth factor was aspirated from culture dishes.A matrix replacement was performed using DMEM basal medium, with 1 mL of fresh DMEM added per dish to establish a standardized drug-response microenvironment.( 2 This experimental protocol ensures comparability across drug treatment groups through standardized drug concentrations, controlled incubation durations, and normalized imaging parameters.The 10 mM drug concentration was established based on preliminary dose-response optimization studies, which demonstrated its capacity to reliably induce observable morphological alterations in cells while maintaining experimental reproducibility under defined operational conditions.

### Results and discussion
### Principle of deep learning-based EMT state and drug sensitivity profiling in CTCs
Scheme 1 illustrates a deep learning-driven morphological analysis framework for evaluating epithelial-mesenchymal transition (EMT) states and drug sensitivity in single circulating tumor cells (CTCs).Initially, TGF-β-stimulated EMT induction in MCF-7 cells was monitored through quantitative assessment of EMT-related protein expression, identifying key transitional timepoints.Five distinct morphological states representing EMT progression were selected via combined morphological observation.Cellular images from these states were processed by a convolutional neural network (CNN) model, which performs label-free morphological profiling at single-cell resolution.The model dynamically classifies EMT states and quantifies metastatic potential (invasion capacity), thereby enabling individualized drug sensitivity analysis for precision oncology applications.

### Feasibility of assessing EMT state via cellular morphology
Expression of key proteins during TGF-β1-induced epithelialmesenchymal transition (EMT), enzyme-linked immunosorbent assay (ELISA) was performed to quantify changes in N-cadherin, E-cadherin, Vimentin, and Occludin levels in MCF-7 cells exposed to TGF-β1 for varying durations (0, 1.5, 2.5, 3.5, and 4.5 h), as shown in Fig. 1A-D.During the initial four time points (0-3.5 h), E-cadherin expression was progressively downregulated, while N-cadherin exhibited significant upregulation, demonstrating the characteristic "E/N-cadherin switch" that reflects core molecular events of EMT progression.Specifically, the replacement of E-cadherin by N-cadherin in epithelial cells reduces intercellular adhesion strength and enhances migratory and invasive capabilities.Concurrently, Vimentin levels continuously increased during this phase.As an intermediate filament protein, Vimentin facilitates cytoskeletal remodeling, endowing cells with enhanced mechanical stability and motility.In contrast, Occludin expression declined, leading to loosened intercellular tight junctions and further promoting the transition toward a mesenchymal phenotype.However, at 4.5 h post-treatment, partial recovery of expression levels was observed for all four proteins.This phenomenon may stem from negative feedback regulation triggered by sustained TGF-β1 stimulation through activation of non-canonical signaling pathways, or partial reversion to epithelial characteristics mediated by synergistic microenvironmental factors.Notably, given the irreversible nature of epigenetic reprogramming during EMT, complete restoration of the original epithelial phenotype remains unlikely.Complementary morphological observations (Fig. 1E-I) revealed state-dependent phenotypic transitions: State i: displayed typical epithelial morphology with regular polygonal shapes and dense intercellular junctions (Fig. 1E); State ii: exhibited cytoskeletal remodeling with spindle-like protrusions while maintaining cellular connections (Fig. 1F); State iii: demonstrated elongated cell bodies, reduced contact areas, and enhanced filopodia formation (Fig. 1G); State iv: showed free-floating cells with rounded morphology and diminished polarity, indicative of advanced mesenchymal transition (Fig. 1H); State v: presented a metastable epithelial-like morphology with blurred organelle contours and reduced metabolic activity (Fig. 1I).These morphological alterations align temporally with the protein expression patterns, establishing cell shape characteristics as reliable indicators for EMT status assessment and potential invasiveness prediction, thereby providing morphological criteria for phenotypic evaluation during EMT processes.

### Performance of deep learning model for morphological analysis
The effects of data augmentation applied to training set images are illustrated in Supplementary Fig. S1.Enhanced statistical analysis in Fig. S2 demonstrates a balanced data distribution across categories with minimal inter-state dataset disparities and appropriate bounding box dimensions, indicating robust generalization capability and stability of the model.Upon feeding cell images of distinct phenotypic states into the constructed deep learning model, the output results (Fig. 2A-E Y. Yang et al. Biosensors and Bioelectronics 291 (2026) 118051 between individual cells and state i reference features, while states ii-v are differentiated through cyan, white, green, and navy-blue identifiers.This dual-output architecture enables simultaneous EMT state classification and parametric invasion capability analysis.The confusion matrix (Fig. 2F) confirms high prediction accuracy across all five cellular states.Subsequent evaluation using standard YOLO model metrics (Fig. 2G) demonstrates superior performance under biologically challenging conditions.Despite significant morphological heterogeneity and classification complexity, the model achieves mAP 50 values exceeding 95 % after 60 epochs, reflecting robust performance across varying IoU thresholds.The precision and recall metrics gradually stabilized during later training phases, indicating that the model achieved a correct prediction and classification rate exceeding 96 % for cellular states, with high coincidence rate between the actual bounding boxes and the predicted bounding boxes indicates favorable prediction accuracy.

Comparative analysis with classical YOLO architectures (YOLOv5, YOLOv6, and YOLOv8) highlights the superiority of our model's optimized feature extraction mechanism in capturing critical cellular state information, delivering state-of-the-art object detection accuracy (Fig. S3, Table S1).Moreover, model validation results (Fig. S4) demonstrate that all performance metrics reach advanced levels, with the F1 score approaching the theoretical maximum, indicating an optimal balance between precision and recall.Confidence threshold analysis reveals positive correlation between precision and threshold elevation, achieving 100 % accuracy at a threshold of 0.897.In multiclass detection tasks, precision curves for all five target categories maintain stable upward trajectories, while recall curves exhibit expected inverse relationships with threshold increments, aligning with fundamental target detection principles.PR curve analysis further validates model robustness, showing minimal precision fluctuations during recall enhancement while maintaining high-level stability.These characteristics confirm the classifier's exceptional discriminative capacity across samples of varying detection complexities, substantiating its practical value in sophisticated biomedical image analysis.Collectively, the YOLOv11 model demonstrates superior performance in single-CTC EMT state analysis and invasion potential quantification, outperforming comparable architectures in cellular feature interpretation and imagebased predictive analytics.

### Assessing EMT state of CTC in whole blood
Cellular images from whole blood samples were processed through the constructed deep learning model for invasive capacity analysis of CTCs, with results displayed in Fig. 3A-F.The model demonstrated efficient and accurate identification of CTCs within complex hematological backgrounds, while simultaneously determining their EMT states and invasive capacities based on cellular morphological characteristics.

### Assessing drug sensitivity of CTC
MCF-7 cells stimulated to state v by TGF-β1 were treated with four drugs, and the acquired cellular images were processed through the constructed deep learning model.Drug efficacy results for cisplatin (Fig. 4A), paclitaxel (Fig. 4B), doxorubicin (Fig. 4C), and rapamycin (Fig. 4D) are illustrated.Paclitaxel (Fig. 4B) demonstrated the highest efficacy in reversing EMT, with treated cells predominantly exhibiting EMT-reversed phenotypes (states i, ii, and iii) and the highest proportion of epithelial-state cells, characterized by reconstructed polarity and regenerated intercellular junctions.In contrast, rapamycin (Fig. 4D) shows minimal EMT reversal, as most cells remain in state iv with sustained mesenchymal characteristics.These findings validate the validity and applicability of the deep learning model for multi-drug screening and cellular drug sensitivity evaluation.

### Comprehensive discussion
In this study, we established a deep learning-driven framework for non-invasive, label-free morphological profiling to quantify EMT states and predict drug sensitivity at single-cell resolution.The principal innovation of our work lies in its capacity to dynamically assess EMT progression without the need for biomarkers and to successfully analyze rare CTCs within the complex background of whole blood.

Traditional techniques for evaluating EMT, such as immunofluorescence, Western blot, and qPCR, rely on the detection of biomolecular markers.Although these methods provide molecular-level information, they require cell fixation, lysis, or labeling, which prevent real-time dynamic monitoring and non-invasive analysis.In contrast, our approach enables continuous monitoring of the EMT process while preserving cell viability, offering a novel technical platform for investigating dynamic EMT transitions.

Existing morphological analysis based on computer vision often relied on hand-crafted features, which were limited in expressiveness and generalizability.Although deep learning has been increasingly applied to cell classification and segmentation, most studies have focused on cell type identification or basic morphological parameter measurement.To our knowledge, this is the first study to employ the YOLOv11 architecture for simultaneous EMT state classification and invasion capability assessment, providing interpretable outputs with high accuracy at single-cell resolution.In addition, compared with cell segmentation methods based on U-Net or Mask R-CNN, our approach not only achieves cell segmentation but also accomplishes EMT state classification and quantitative invasion assessment, delivering more comprehensive functionality.Furthermore, relative to traditional classification networks such as ResNet or Vision Transformer, YOLOv11 maintains high accuracy while offering superior real-time performance and multi-scale detection capabilities, making it more suitable for clinical translation.

The core advantages of our method are threefold: First, it enables truly label-free, non-invasive EMT state evaluation, avoiding the biases and cellular damage associated with labeling.Second, it pioneers the application of an object detection architecture to EMT state analysis, providing simultaneous cell localization, state classification, and invasion capability assessment.Finally, the method maintains high detection sensitivity even within whole blood environments, offering a novel solution for clinical CTC analysis.Nevertheless, several limitations should be noted.The current model was validated only on the MCF-7 cell line; future studies should include more cell types and primary patient samples.Although we included five EMT states, the process in patient-derived tumors may exhibit greater heterogeneity.Incorporating additional morphological features and temporal information could improve the model's generalizability.Moreover, the current model does not integrate multi-modal data (e.g., gene expression or proteomics), which represents a promising future direction.Despite these limitations, our method provides a novel label-free analytical tool for cancer metastasis research, demonstrating significant potential for deciphering EMT states in rare CTCs and predicting drug response.Further validation in clinical samples and exploration of its integration with existing molecular biology techniques will be valuable next steps.

### Conclusion
In this work, we established a deep learning-driven platform for noninvasive, real-time EMT state evaluation in single or rare CTCs using morphological profiling.This method overcomes the limitations of conventional biomarker-dependent techniques by eliminating labeling, minimizing subjectivity, and resolving single-cell heterogeneity.As a universal analytical tool, it holds promise for clinical applications in metastasis prediction, drug sensitivity testing, and adaptive treatment optimization across diverse cancer types.

### CRediT authorship contribution statement
Yiyao Yang: Writingoriginal draft, Formal analysis, Data curation.Yuxin Guo: Writingoriginal draft, Investigation, Data curation.Zhaoliang Wang: Supervision, Software, Resources.Yifan Weng: Validation.Tingting Hao: Project administration.Qingqing Zhang: Funding acquisition, Conceptualization.Shuihua Wang: Methodology, Funding acquisition, Conceptualization.Zhiyong Guo: Writingreview & editing, Supervision, Resources, Funding acquisition, Conceptualization.

) Drug intervention: Four chemotherapeutic agents were prepared as working solutions (calibrated to 10 mM): Platinum-based agent: Cisplatin; Microtubule stabilizer: Paclitaxel; Topoisomerase inhibitor: Doxorubicin; mTOR inhibitor: Rapamycin.Equal volumes (50 μL) of drug solutions were added to designated culture dishes via parallel pipetting to achieve target final concentrations, respectively.Post-administration, dishes were incubated at room temperature for 10 min to ensure complete drug diffusion across the cellular monolayer.(3) Microscopic imaging: Time-lapse imaging was conducted by CKX53 inverted microscope to capture earlystage morphological alterations induced by drug exposure.

Scheme 1. Schematic diagram of deep learning-driven morphological analysis for assessing EMT state and drug sensitivity of single tumor cell.

Fig. 1.Changes in protein expression levels of E-cadherin, N-cadherin, Vimentin, and Occludin during EMT: (A) E-cadherin, (B) N-cadherin, (C) Vimentin, and (D) Occludin.Cell images of five states: (E) state i, (F) state ii, (G) state iii, (H) state iv, and (I) state v. Scale bar, 10 μm.

Fig. 2. Deep learning model analysis of EMT states in five states: (A) state i, (B) state ii, (C) state iii, (D) state iv, and (E) state v. (F) Confusion matrix.(G) Model performance metrics: Training-phase bounding box, classification, and dynamic feature losses; precision; recall; validation-phase bounding box, classification, and dynamic feature losses; average precision; mean average precision.Scale bar: 10 μm.

Fig. 3. Deep learning model for invasive capacity quantification of CTC in whole blood samples.Scale bar: 10 μm.

Fig. 4. Deep learning model for drug sensitivity assessment: (A) Cisplatin, (B) Paclitaxel, (C) Doxorubicin, (D) Rapamycin.Scale bar: 10 μm.


### Acknowledgements

This work was financially supported by National Natural Science Foundation of China (82273681), Basic Research Program of Jiangsu (BK20241815) and Ningbo Natural Science Foundation (2024J476).

82273681
Basic Research Program of Jiangsu


BK20241815


2024J476

### Data and code availability

Data are available on request.Code and raw data relevant to data analysis in this study is available at GitHub (https://github.com/NBUGuozy/EMT)and Zenodo (https://doi.org/10.5281/zenodo.17047914).

### Declaration of competing interest

The authors declare that they have no known competing financial interests or personal relationships that could have appeared to influence the work reported in this paper.

### Appendix A. Supplementary data

Supplementary data to this article can be found online at https://doi.  org/10.1016/j.bios.2025.118051.


## References
**[1]** Med. Image Anal *A Balagopal et al.* *Med. Image Anal* pp. 102101 https://doi.org/10.1016/j.media.2021.102101 [doi.org](https://doi.org/10.1016/j.media.2021.102101) [doi.org](https://doi.org/10.1016/j.media.2021.102101).
**[2]** Nat. Commun *J Calderaro et al.* *Nat. Commun* (1) pp. 8290 https://doi.org/10.1038/s41467-023-43749-3 [doi.org](https://doi.org/10.1038/s41467-023-43749-3) [doi.org](https://doi.org/10.1038/s41467-023-43749-3).
**[3]** Semin. Cancer Biol *M Castaneda et al.* *Semin. Cancer Biol* https://doi.org/10.1016/j.semcancer.2022.10.006 [doi.org](https://doi.org/10.1016/j.semcancer.2022.10.006) [doi.org](https://doi.org/10.1016/j.semcancer.2022.10.006).
**[4]** Cancer Res *J Christiansen and A Rajasekaran* *Cancer Res* (17) https://doi.org/10.1158/0008-5472.Can-06-0410 [doi.org](https://doi.org/10.1158/0008-5472.Can-06-0410) [doi.org](https://doi.org/10.1158/0008-5472.Can-06-0410).
**[5]** Nat. Med *P Courtiol et al.* *Nat. Med* (10) https://doi.org/10.1038/s41591-019-0583-3 [doi.org](https://doi.org/10.1038/s41591-019-0583-3) [doi.org](https://doi.org/10.1038/s41591-019-0583-3).
**[6]** J. Exp. Med *Z Diamantopoulou et al.* *J. Exp. Med* (8) https://doi.org/10.1084/jem.20200356 [doi.org](https://doi.org/10.1084/jem.20200356) [doi.org](https://doi.org/10.1084/jem.20200356).
**[7]** Drug resist *N Erin et al.* *Update* pp. 100715 https://doi.org/10.1016/j.drup.2020.100715 [doi.org](https://doi.org/10.1016/j.drup.2020.100715) [doi.org](https://doi.org/10.1016/j.drup.2020.100715).
**[8]** Neuro Oncol *B Ertl-Wagner and F Khalvati* *Neuro Oncol* (2) https://doi.org/10.1093/neuonc/noab249 [doi.org](https://doi.org/10.1093/neuonc/noab249) [doi.org](https://doi.org/10.1093/neuonc/noab249).
**[9]** Cancer Res *C Fang and Y Kang* *Cancer Res* (23) https://doi.org/10.1158/0008-5472.Can-21-3302 [doi.org](https://doi.org/10.1158/0008-5472.Can-21-3302) [doi.org](https://doi.org/10.1158/0008-5472.Can-21-3302).
**[10]** Neuro Oncol *L Gagnon et al.* *Neuro Oncol* https://doi.org/10.1093/neuonc/noad179.0726 [doi.org](https://doi.org/10.1093/neuonc/noad179.0726) [doi.org](https://doi.org/10.1093/neuonc/noad179.0726).
**[11]** Nat. Med *K Ganesh and J Massague* *Nat. Med* (1) https://doi.org/10.1038/s41591-020-01195-4 [doi.org](https://doi.org/10.1038/s) [doi.org](https://doi.org/10.1038/s).
**[12]** JAMA Netw. Open *P Gao et al.* *JAMA Netw. Open* (8) pp. 2225608 https://doi.org/10.1001/jamanetworkopen.2022.25608 [doi.org](https://doi.org/10.1001/jamanetworkopen.2022.25608) [doi.org](https://doi.org/10.1001/jamanetworkopen.2022.25608).
**[13]** Ann. Oncol *T Gerashchenko et al.* *Ann. Oncol* https://doi.org/10.1093/annonc/mdw393.06 [doi.org](https://doi.org/10.1093/annonc/mdw393.06) [doi.org](https://doi.org/10.1093/annonc/mdw393.06).
**[14]** Anal. Chem *H Ida et al.* *Anal. Chem* (1) https://doi.org/10.1021/acs.analchem.4c04204 [doi.org](https://doi.org/10.1021/acs.analchem.4c04204) [doi.org](https://doi.org/10.1021/acs.analchem.4c04204).
**[15]** Cell Rep. Med *Y Jiang et al.* *Cell Rep. Med* (8) pp. 101146 https://doi.org/10.1016/j.xcrm.2023.101146 [doi.org](https://doi.org/10.1016/j.xcrm.2023.101146) [doi.org](https://doi.org/10.1016/j.xcrm.2023.101146).
**[16]** Signal Transduct. Targeted Ther *G Jinesh and A Brohl* *Signal Transduct. Targeted Ther* (1) pp. 296 https://doi.org/10.1038/s41392-022-01132-6 [doi.org](https://doi.org/10.1038/s) [doi.org](https://doi.org/10.1038/s).
**[17]** J. Exp. Clin. Cancer Res *H Khanbabaei et al.* *J. Exp. Clin. Cancer Res* (1) pp. 278 https://doi.org/10.1186/s13046-022-02488-x [doi.org](https://doi.org/10.1186/s13046-022-02488-x) [doi.org](https://doi.org/10.1186/s13046-022-02488-x).
**[18]** Mol. Cancer *S Kiri and T Ryba* *Mol. Cancer* (1) pp. 154 https://doi.org/10.1186/s12943-024-02069-w [doi.org](https://doi.org/10.1186/s12943-024-02069-w) [doi.org](https://doi.org/10.1186/s12943-024-02069-w).
**[19]** Clin. Exp. Metastasis *J Kitz et al.* *Clin. Exp. Metastasis* (1) https://doi.org/10.1007/s10585-020-10070-y [doi.org](https://doi.org/10.1007/s10585-020-10070-y) [doi.org](https://doi.org/10.1007/s10585-020-10070-y).
**[20]** Clin. Mol. Hepatol *S Lee and H Jang* *Clin. Mol. Hepatol* (4) https://doi.org/10.3350/cmh.2021.0394 [doi.org](https://doi.org/10.3350/cmh.2021.0394) [doi.org](https://doi.org/10.3350/cmh.2021.0394).
**[21]** Blood *J Li et al.* *Blood* (4) https://doi.org/10.1182/blood-2016-05-714659 [doi.org](https://doi.org/10.1182/blood-2016-05-714659) [doi.org](https://doi.org/10.1182/blood-2016-05-714659).
**[22]** J. Exp. Clin. Cancer Res *Q Li et al.* *J. Exp. Clin. Cancer Res* (1) pp. 220 https://doi.org/10.1186/s13046-021-02006-5 [doi.org](https://doi.org/10.1186/s13046-021-02006-5) [doi.org](https://doi.org/10.1186/s13046-021-02006-5).
**[23]** Nat. Biotechnol *R Li* *Nat. Biotechnol* pp. 1521 https://doi.org/10.1038/s41587-023-02038-6 [doi.org](https://doi.org/10.1038/s41587-023-02038-6) [doi.org](https://doi.org/10.1038/s41587-023-02038-6).
**[24]** Dev. Cell *H Lo and X Zhang* *Dev. Cell* (6) https://doi.org/10.1016/j.devcel.2018.05.033 [doi.org](https://doi.org/10.1016/j.devcel.2018.05.033) [doi.org](https://doi.org/10.1016/j.devcel.2018.05.033).
**[25]** Nat. Commun *K Mani et al.* *Nat. Commun* (1) pp. 1519 https://doi.org/10.1038/s41467-024-45307-x [doi.org](https://doi.org/10.1038/s41467-024-45307-x) [doi.org](https://doi.org/10.1038/s41467-024-45307-x).
**[26]** Nat. Methods *E Moen et al.* *Nat. Methods* (12) https://doi.org/10.1038/s41592-019-0403-1 [doi.org](https://doi.org/10.1038/s41592-019-0403-1) [doi.org](https://doi.org/10.1038/s41592-019-0403-1).
**[27]** Cancer Lett *Y Nakaya and G Sheng* *Cancer Lett* (1) https://doi.org/10.1016/j.canlet.2013.02.037 [doi.org](https://doi.org/10.1016/j.canlet.2013.02.037) [doi.org](https://doi.org/10.1016/j.canlet.2013.02.037).
**[28]** Sci. Rep *A Nurmagambetova et al.* *Sci. Rep* pp. 22164 https://doi.org/10.1038/s41598-023-48279-y [doi.org](https://doi.org/10.1038/s41598-023-48279-y) [doi.org](https://doi.org/10.1038/s41598-023-48279-y).
**[29]** J. Clin. Oncol *A Pang et al.* *J. Clin. Oncol* (2) https://doi.org/10.1200/jco.2017.74.9523 [doi.org](https://doi.org/10.1200/jco.2017.74.9523) [doi.org](https://doi.org/10.1200/jco.2017.74.9523).
**[30]** Trends Cell Biol *I Pastushenko and C Blanpain* *Trends Cell Biol* (3) https://doi.org/10.1016/j.tcb.2018.12.001 [doi.org](https://doi.org/10.1016/j.tcb.2018.12.001) [doi.org](https://doi.org/10.1016/j.tcb.2018.12.001).
**[31]** Ann. Oncol *M Puchinskaya* *Ann. Oncol* https://doi.org/10.1093/annonc/mdz413.040 [doi.org](https://doi.org/10.1093/annonc/mdz413.040) [doi.org](https://doi.org/10.1093/annonc/mdz413.040).
**[32]** Ann. Oncol *M Puchinskaya and D Prokopenia* *Ann. Oncol* https://doi.org/10.1016/j.annonc.2020.08.178 [doi.org](https://doi.org/10.1016/j.annonc.2020.08.178) [doi.org](https://doi.org/10.1016/j.annonc.2020.08.178).
**[33]** Chin. J. Cancer *C Qian et al.* *Chin. J. Cancer* pp. 38 https://doi.org/10.1186/s40880-017-0206-7 [doi.org](https://doi.org/10.1186/s40880-017-0206-7) [doi.org](https://doi.org/10.1186/s40880-017-0206-7).
**[34]** Exp. Cell Res *E Quinsgaard et al.* *Exp. Cell Res* (1) pp. 113993 https://doi.org/10.1016/j.yexcr.2024.113993 [doi.org](https://doi.org/10.1016/j.yexcr.2024.113993) [doi.org](https://doi.org/10.1016/j.yexcr.2024.113993).
**[35]** Semin *M Saitoh* *Cancer Biol* https://doi.org/10.1016/j.semcancer.2023.10.001 [doi.org](https://doi.org/10.1016/j.semcancer.2023.10.001) [doi.org](https://doi.org/10.1016/j.semcancer.2023.10.001).
**[36]** Neuro Oncol *A Sandino et al.* *Neuro Oncol* https://doi.org/10.1093/neuonc/noab196.806 [doi.org](https://doi.org/10.1093/neuonc/noab196.806) [doi.org](https://doi.org/10.1093/neuonc/noab196.806).
**[37]** Ann. Oncol *P Savagner* *Ann. Oncol* https://doi.org/10.1093/annonc/mdq292 [doi.org](https://doi.org/10.1093/annonc/mdq292) [doi.org](https://doi.org/10.1093/annonc/mdq292).
**[38]** Mol. Cancer *S Serrano-Gomez et al.* *Mol. Cancer* https://doi.org/10.1186/s12943-016-0502-x [doi.org](https://doi.org/10.1186/s12943-016-0502-x) [doi.org](https://doi.org/10.1186/s12943-016-0502-x).
**[39]** Cancer Cell *K Simeonov et al.* *Cancer Cell* (8) https://doi.org/10.1016/j.ccell.2021.05.005 [doi.org](https://doi.org/10.1016/j.ccell.2021.05.005) [doi.org](https://doi.org/10.1016/j.ccell.2021.05.005).
**[40]** Pharmacol. Ther *M Singh et al.* *Pharmacol. Ther* https://doi.org/10.1016/j.pharmthera.2017.08.009 [doi.org](https://doi.org/10.1016/j.pharmthera.2017.08.009) [doi.org](https://doi.org/10.1016/j.pharmthera.2017.08.009).
**[41]** Nat. Med *F Tian et al.* *Nat. Med* (5) https://doi.org/10.1038/s41591-024-02915-w [doi.org](https://doi.org/10.1038/s41591-024-02915-w) [doi.org](https://doi.org/10.1038/s41591-024-02915-w).
**[42]** J. Clin. Oncol *E Ulianova et al.* *J. Clin. Oncol* (15) pp. 16028 https://doi.org/10.1200/JCO.2021.39.15_suppl.e16028 [doi.org](https://doi.org/10.1200/JCO.2021.39.15_suppl.e16028) [doi.org](https://doi.org/10.1200/JCO.2021.39.15_suppl.e16028).
**[43]** Nature *C Vermeulen et al.* *Nature* (7984) https://doi.org/10.1038/s41586-023-06615-2 [doi.org](https://doi.org/10.1038/s41586-023-06615-2) [doi.org](https://doi.org/10.1038/s41586-023-06615-2).
**[44]** Proc. IEEE *H Whitney et al.* https://doi.org/10.1109/JPROC.2019.2950187 [doi.org](https://doi.org/10.1109/JPROC.2019.2950187) [doi.org](https://doi.org/10.1109/JPROC.2019.2950187).
**[45]** Trends Pharmacol. Sci *Z Wu et al.* *Trends Pharmacol. Sci* (12) https://doi.org/10.1016/j.tips.2020.10.004 [doi.org](https://doi.org/10.1016/j.tips.2020.10.004) [doi.org](https://doi.org/10.1016/j.tips.2020.10.004).
**[46]** J. Exp. Clin. Cancer Res *J Yang et al.* *J. Exp. Clin. Cancer Res* pp. 26 https://doi.org/10.1186/s13046-016-0298-y [doi.org](https://doi.org/10.1186/s13046-016-0298-y) [doi.org](https://doi.org/10.1186/s13046-016-0298-y).
**[47]** Nat. Mach. Intell *L Zeune et al.* *Nat. Mach. Intell* https://doi.org/10.1038/s42256-020-0153-x [doi.org](https://doi.org/10.1038/s42256-020-0153-x) [doi.org](https://doi.org/10.1038/s42256-020-0153-x).
**[48]** Semin. Cancer Biol *Y Zhang and C Stuelten* *Semin. Cancer Biol* https://doi.org/10.1016/j.semcancer.2024.04.001 [doi.org](https://doi.org/10.1016/j.semcancer.2024.04.001) [doi.org](https://doi.org/10.1016/j.semcancer.2024.04.001).
**[49]** Nat. Commun *N Zhao et al.* *Nat. Commun* pp. 4262 https://doi.org/10.1038/s41467-021-24545-3 [doi.org](https://doi.org/10.1038/s41467-021-24545-3) [doi.org](https://doi.org/10.1038/s41467-021-24545-3).
