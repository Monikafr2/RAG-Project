# Comprehensive theoretical analysis of the solubility of two benzodiazepine drugs in supercritical solvent; thermodynamic and advanced machine learning approaches
Enwa Oghenemaro
Tawfeeq Alghazali
Subasini Uthirapathy
Hardik Doshi
Irfan Ahmad
K Raja Praveen
Anirudh Gupta
Deeksha Verma
Abhinav Kumar
Ahmed Hjazi

Department of Pharmaceutical Microbiology
Faculty of Pharmacy
Delta State University

PMB 1 Abraka Delta State
Nigeria, The Islamic University in Najaf

Iraq, Pharmacy Department
Tishk International University

Erbil, Department of Computer Engineering
Faculty of Engineering & Technology
Marwadi University Research Center
Marwadi University

Rajkot
Gujarat
India, Central Labs
King Khalid University

AlQura'a
P.O. Box 960
Abha
Saudi Arabia, Department of Clinical Laboratory Sciences
College of Applied Medical Sciences
King Khalid University

Abha
Saudi Arabia, Department of Computer Science and Engineering
School of Engineering and Technology
JAIN (Deemed to be University

Bangalore
Karnataka
India, NIMS School of Allied Sciences and Technology
NIMS University Rajasthan

303121
Jaipur
India, Department of Computer Science and Engineering
Chandigarh Engineering College
Chandigarh Group of Colleges-Jhanjeri

140307
Mohali Punjab
India, Department of Nuclear and Renewable Energy
Ural Federal University Named after the First President of Russia Boris Yeltsin

620002
Ekaterinburg
Russia, Centre for Research Impact & Outcome
Chitkara University Institute of Engineering and Technology
Chitkara University

140401
Rajpura
Punjab
India, Department of Medical Laboratory
College of Applied Medical Sciences
Princse Sattam bin Abdulaziz University

11942
Al-Kharj
Saudi Arabia, Kurdistan Region

Iraq

Publishd on June 26, 2025

The pharmaceutical industry is showing growing interest in exploring supercritical CO₂ techniques to develop advanced drug delivery systems.In this regard, assessing the solubility of drugs in supercritical CO₂ under different conditions is a vital parameter.In this study, the solubility of two benzodiazepine family drugs, diazepam and alprazolam, in supercritical CO₂ was theoretically assessed using two distinct thermodynamic approaches; the SRK model, which treats supercritical CO₂ as a gas, and the regular solution model, which considers supercritical CO₂ as a liquid and incorporates various expressions for the solubility parameter.Furthermore, machine learning models, including MLP with various training algorithm, GPR and KNN, were employed to predict the solubility of these drugs.The accuracy of the models for each medicine is validated by comparing their results with previously published experimental solubility data.It was demonstrated that both thermodynamic models successfully model the solubility of these drugs in supercritical CO₂.The SRK model yielded mean AARD values of 10.36 for diazepam and 3.15 for alprazolam, while the regular solution model, using a specific expression for the solubility parameter, provided the best fit to the experimental results, with mean AARD values of 4.69 for diazepam and 6.97 for alprazolam.Also, it was demonstrated that all intelligent models achieved the highest performance in predicting the solubility of diazepam and alprazolam in supercritical CO₂.

### Introduction
Numerous studies have confirmed the significant role of pharmaceutical solubility in the body's aqueous environment on the drug therapeutic effectiveness, influencing its absorption, distribution, and overall efficacy [1].Enhancing a drug solubility can improve its effectiveness and safety by making it easier for the body to absorb.This often allows for lower doses to achieve the same therapeutic effect, thereby reducing the risk of side effects and toxicity.Solubility enhancement is crucial in drug formulation and development.Reducing pharmaceutical particle size to the micro or nano scale is particularly noteworthy among the proposed methods, with support from the Noyes [2] and Ostwald [3] theories.Traditional methods for particle size reduction, such as freeze-drying, milling, and anti-solvent precipitation, face several drawbacks, including high costs, large quantities of organic solvents, high energy consumption, alterations to the original compound properties, inconsistent particle size distribution, and potential mechanical and thermal degradation.These limitations constrain their application in the pharmaceutical industry, highlighting the need for cleaner and more efficient alternatives.

Supercritical methods provide key advantages such as precise solubility control through temperature and pressure adjustments, mild operating conditions essential for temperature-sensitive compounds, and the production of high-purity medicinal compounds with consistent morphology [4][5][6].These benefits are driving the growing use of these methods in diverse areas of the medicinal industry.Supercritical CO 2 is widely regarded as the most popular supercritical fluid due to its advantageous properties, such as safety, affordability, non-toxicity, accessibility, environmental friendliness, and relatively mild critical conditions [7][8][9].

In most supercritical processes, supercritical CO 2 can fulfill two key roles; acting as a solvent for soluble solutes and functioning as an antisolvent for poorly soluble solutes [10][11][12].Consequently, the solubility of the desired pharmaceutical ingredient in supercritical CO 2 is a crucial parameter that must be determined to effectively design a supercritical method [13,14].However, determining this factor in the laboratory, especially at different temperatures and pressures, is a challenging, time-consuming, and expensive task, which can constrain the practical application of supercritical methods.

To address this challenge, a variety of theoretical approaches have been developed to assess and predict the supercritical solubility of different materials under various operating conditions.These include, (1) Density-based semi-empirical models establish a relationship between solubility and temperature, pressure, and the density of the supercritical solvent, with the density being influenced by the temperature and pressure conditions.These models, available in various forms with different numbers of fitting parameters, are among the most widely used and versatile methods successfully used to correlate the supercritical solubility of different substances [14][15][16][17].(2) Depending on the equilibrium established between the solute and supercritical CO 2 , a range of thermodynamic approaches can be applied to investigate and analyze this equilibrium process, providing insights into solubility and system behavior.For this purpose, two different perspectives have been proposed [18][19][20].(2a) Some researchers treat supercritical CO 2 as a gas and develop fugacity coefficient-based models, where the solute fugacity coefficient is determined using various equations of state (EoSs), which are categorized into cubic and non-cubic types.Cubic EoSs, such as the Soave-Redlich-Kwong (SRK) and Peng-Robinson (PR) models, are represented as cubic functions of molar volume, while non-cubic EoSs are based on the statistical associating fluid theory (SAFT), including models like perturbed chain SAFT (PC-SAFT) and perturbed chain polar SAFT (PCP-SAFT).(2b) Alternatively, some researchers consider supercritical CO 2 as a liquid and develop activity coefficient-based models, determining the solute activity coefficient using different thermodynamic approaches, such as UNIQUAC and Wilson.(3) Intelligent predictive models and machine learning techniques, which are generally more advanced and efficient than earlier models, have been used to predict the solubility of various pharmaceuticals in supercritical CO 2 , considering pressure and temperature inputs.There is no established guideline for pinpointing the most accurate model.To identify the best model, it is essential to perform a detailed comparison between the model results and experimental data [21][22][23].

The main objective of this study is to conduct a comprehensive theoretical assessment of drug solubility in supercritical CO 2 using various thermodynamic and machine learning methods.Two medications, diazepam and alprazolam, from the benzodiazepine family, were selected for this study.They are commonly administered orally and are used to manage panic attacks, generalized anxiety, and depression.

Both the mentioned drugs fall under BCS (Biopharmaceutical Classification System) Class II, where they experience problems with poor solubility and low bioavailability.The physical properties and chemical structure of these drugs are presented in Table 1.The solubility of diazepam in supercritical CO 2 has already been measured under 45 conditions (308 K -348 K, 122 bar -355 bar) [24], while that of alprazolam has been measured under 28 conditions (308 K -338 K, 120 bar -300 bar) [25].However, a thorough theoretical analysis has not yet been conducted, and existing theoretical studies are typically limited to a few basic semi-empirical models.

This study aims to perform a comprehensive theoretical analysis of the solubility of these drugs in supercritical CO₂.This study utilizes two thermodynamic models, including the SRK equation of state (EoS) for gas-solid equilibrium and the regular solution model for liquid-solid equilibrium.Additionally, it incorporates predictive machine learning techniques, including feed-forward multilayer perceptron (MLP), gaussian process regression (GPR), and k-nearest neighbors (KNN) with political optimizer (PO).The accuracy of the models was assessed by comparing their outputs to previously published experimental data.

### Thermodynamic methods
### Solid -gas equilibrium thermodynamic model (SRK-EoS)
Determining solute solubility in supercritical CO₂ using different EoSs is based on the equilibrium condition that the fugacity of the solute in the solvent phase must equal its fugacity in the solid phase.Thus, the equilibrium solubility (y s ) was derived using Eq. 1, based on assumptions such as incompressibility, pressure-independent molar volume, purity, low vapor pressure of the solute, and the insolubility of supercritical CO₂ in the solute.

Using this relationship, the solubility can be computed at the desired pressure (P) and temperature (T), where v s is the solute molar volume, ϕ sat s is the solute saturation fugacity coefficient (assumed to be unity due to the low sublimation pressure of the solute), and ϕ s is the solute fugacity coefficient in the supercritical CO₂ phase, which is calculated using the following relationship based on the SRK-EoS.

The complete form of the SRK-EoS formula is [26]:

### Solid-liquid equilibrium thermodynamic model (Regular solution model)
The equilibrium solubility of a solute (y s ), where the supercritical CO 2 behaves as a liquid and solubility is extremely low, can be determined using the activity coefficient of the solute at infinite dilution ( γ ∞ s ) , as expressed by the following eq.[28]:

The ratio of solute fugacity in the solid phase to that in the supercritical CO₂ phase

) is described as a function of the solute enthalpy of melting (ΔH m ), melting point (T m ), and the heat capacity difference between the supercritical and solid phases ( ΔC p ) .Assuming a constant ΔC p , the relationship becomes: ln

By neglecting ΔC p , y s can be obtained through the following simplified relationship:

) )

In this case, the regular solution model, in conjunction with the Flory-Huggins theory, is utilized to determine γ ∞ s , which can be defined as a function of the molar volume (ν) and the solubility parameter (δ) of both the supercritical CO 2 and the solute, as follows [27]:

Combining Eq. 6 and Eq.7:

The parameter δ supercritical CO2 is obtained through the following relationship using reference parameters, including δ dref = 15.6 MPa 0.5 , v ref = 39.13 cm 3 .mol - , δ pref = 5.2 MPa 0.5 , δ href = 5.8 MPa 0.5 , and T ref = 298.15K [28].

Various formulations based on the reduced density of CO₂ (ρ r,supercritical CO2 ) have been proposed to determine δ s , as follows [29]:

(3)

here, A, B, and C are the fitting parameters.

### Estimating the physicochemical properties of diazepam and alprazolam
As outlined in the relationships presented in Sections 2.1 and 2.2, certain properties of the solute must be known to determine its solubility in supercritical CO 2 .These properties include the acentric factor (ω), critical temperature (T c ), critical pressure (P c ), sublimation pressure (P sub ), molar volume (v s ), and heat of fusion (H f ), which must be determined using different group contribution methods.

The Marrero -Gani method [30] was chosen to determine T c , P c , and H f for diazepam and alprazolam, as it has been successfully applied to estimate these properties for various drugs, such as azathioprine [31], imatinib mesylate [32], minoxidil [33], febuxostat and chlorpromazine [34], repaglinide [35], gemifloxacin [36], metformin [23], levetiracetam [37], montelukast [38], zolpidem [39], among others.The Immirzi-Perini procedure [40], recognized as one of the most reliable methods for estimation of v s [13,17,18,41], was chosen to determine this parameter for the selected drugs.The Edmister's method [42] was chosen to determine the ω factor for the desired drugs, as it has already been used effectively to estimate this property for substances such as sodium valproate [43], minoxidil [33], yellow 2G [11], and gemifloxacin [36].Additionally, for the estimation of P sub , the Mackay et al. [44] approach was chosen due to its reliability and ease of use, as outlined below:

In this relationship, T b and T m are the boiling and melting points of the desired substance.The properties estimated for diazepam and alprazolam are listed in Table 2.

### Machine learning methods
### MLP model
The artificial neural network (ANN) is a well-known machine learning method that effectively models nonlinear relationships by emulating the structure and function of biological neural networks.It comprises multiple neurons acting as computational units, organized into three layers: an input layer, with neurons corresponding to the independent variables; an output layer, where the number of neurons matches the dependent variables; and at least one hidden layer in between, with an adjustable number of neurons that must be optimized.The feed-forward multilayer perceptron (MLP) is one of the most established and widely recognized ANN architectures, frequently chosen for its reliability in accurately predicting the solubility of various medicines in supercritical solvent [47].In this network, the output of each neuron serves as the input for the next layer, processed through a nonlinear transfer function (f) applied to the sum of its bias (β j ) and weighted inputs, as expressed by [47]:

here, γ j denotes the result of the j th neuron from the input or hidden layer, w jr is the randomly assigned weight for the connection between neuron r and neuron j, and x r corresponds to the input data.

In this work, an MLP network was employed with several training algorithms, such as Levenberg-Marquardt backpropagation, Bayesian regularization, and Broyden-Fletcher-Goldfarb-Shanno (BFGS) quasi-Newton, along with the gradient descent method to minimize the sum of squared errors, to predict the solubility of diazepam and alprazolam in supercritical CO 2 .Also, among the various transfer functions proposed, the tansig function (Eq.16) was selected for the input/hidden layer, and the purelin function (Eq.17) was used for the hidden/output layer [47].

### GPR model
The GPR model is a valuable machine learning technique for regression analysis, representing the relationship between input and output data using a Gaussian process, and modeling non-parametric regression conditions without relying on a predefined functional form.This model consists of two main components, including an average function, which predicts the expected output from the system based on the relationship between the input and output sets, and a covariance function, commonly known as the kernel function, which measures the similarities between the input data.The kernel function impacts the model data fitting ability, the smoothness of the function, and the level of correlation among the inputs [48].This model is characterized by a mean and covariance function, where the distribution of f(x*) based on the training data follows a Gaussian distribution, as defined by these functions, with the relevant equation provided below [34]:

The response (y) for a new input (x) is calculated by averaging the posterior distribution, as shown in the following equation: y * = μ * .

### KNN model
KNN regression begins learning by comparing the given data points with the training set.To describe this method, it is assumed that T = {(x 1 , y 1 ), …,(x N , y N )} is the training dataset, where x i = (x i1 , x i2 , …, x im ) represents the i th data point with its m input features, and y i is the corresponding output, and N is the total number of data points.It needs to compute the value d i between the test instance x and each sample x i in T, then sort the values of d i in increasing order based on the test sample x.If d i ranks in the i th position, the sample corresponding to d i is referred to as the i th closest neighbor to N(x), and the target is represented as y i (x).Finally, the prediction y * for x is obtained by averaging the regression outputs of the k-nearest neighbors to x.The KNN regression algorithm proceeds with the following steps [49]:

• Calculate the distance D(x, x i ) between the test point x and each training sample x i .• Select the k-nearest neighbors x i1 , x i2 , …, x ik and their corresponding outputs y i1 , y i2 , …, y ik .• The predicted output is then computed as the average of the outputs of the k-nearest neighbors [50]:

### Political optimizer (PO)
Recently, the political optimizer (PO), a global optimization technique inspired entirely by the multi-stage process of parliamentary elections, has gained significant attention.In this optimization algorithm, party members are treated as candidate solutions, their electoral behavior acts as an evaluation function, and various political processes -such as party selection, electoral districts, and parliamentary activitiesare represented through mathematical functions.The PO algorithm structures the population into political parties and electoral districts, assigning dual roles to each function and enabling updates in two strategic contexts, making it a learning-driven mathematical model.Studies indicate that PO algorithms deliver strong performance, maintaining consistent efficiency across different test functions, showcasing their versatility.In this study, the PO algorithm was utilized as a hyperparameter optimizer for the GPR and KNN models to achieve optimal solutions with enhanced accuracy and generalization [51,52].

### Theoretical background of proposed new model
In this study, we propose a new empirical thermodynamic model, referred to as the Dynamic Hybrid Correlation (DHC), for accurately predicting the solubility of solid compounds in supercritical carbon dioxide (SC-CO₂).This model is designed to address the limitations of existing semi-empirical models by capturing both basic thermodynamic trends and complex interaction behaviors that arise under high-pressure and high-temperature conditions.The DHC model incorporates classical terms such as inverse temperature dependence and logarithmic response to solvent density, and extends them through the inclusion of nonlinear correction factors that account for coupled temperature-density interactions.

The general form of the model is given as follows:

In this equation, y represents the solubility (in mole fraction), T is the absolute temperature (K), and ρ is the density of supercritical CO₂ (kg/ m 3 ).The parameters A, B, C, D, E and F are empirical coefficients obtained through nonlinear regression using experimental solubility data.

The term ∅(T, ρ)is a dynamic correction function that captures higherorder effects and allows the model to adapt to complex and nonlinear trends in the solubility data.The parameter A serves as the baseline intercept and reflects the inherent solubility characteristics of the solute-solvent system under standard conditions.The term B T accounts for the classical inverse relationship between temperature and solubility, associated with energy barriers or endothermic/exothermic dissolution behavior.The ln(ρ).C term is adapted from models such as Chrastil's, representing the enhancement of solvent power as density increases.To account for deviations from ideality at higher densities, especially when steric hindrance or solute clustering may occur, the inverse density term D ρ is included.Additionally, the cross-term E T.ρ introduces coupling between temperature and density, which is important when the solubility is sensitive to both parameters simultaneously.

The most innovative part of the DHC model lies in the dynamic interaction term ∅(T, ρ).F which allows for a flexible correction based on system-specific behavior.For instance, = ∅(T, ρ) may be modeled as a second-order polynomial such as ∅(T, ρ) = a 2 1 T + a 2 2 ρ + a 3 Tρ or even as an exponential decay function

. The flexibility in defining this term gives the model its "dynamic" character and enables it to fit a wider variety of solubility profiles compared to traditional models.Empirical testing of the DHC model has shown that it can outperform existing models in terms of accuracy and versatility.

### Results and discussion
The experimental solubility of diazepam and alprazolam, as previously measured by Yamini [24] and Sajadian [25], is presented in Table 3 and Table 4, respectively.

As outlined, the solubility of these drugs in supercritical CO₂ was evaluated using two distinct thermodynamic models and machine learning approaches.The accuracy of the models was validated by comparing their predictions with experimental data.Two statistical criteria, the average absolute relative deviation (AARD) and the adjusted correlation coefficient (R adj ), were utilized for this purpose.

The AARD measures the discrepancy between the predicted solubility values (y i,cal ) and the experimental data (y i,exp ), defined as follows:

where, N represents the number of experimental points, which is 45 for diazepam and 28 for alprazolam.The adjusted R 2 (R adj ) is calculated to assess the goodness of fit between the model results and the experimental data, using the following formula:

Here, Q is the independent variables number and R 2 is calculated based on the sum of squared errors (SSE) and the total sum of squares (SST):

### SRK-EoS
The Van der Waals (vdW) mixing rule is widely regarded as one of the most commonly applied methods for determining the a(T) and b parameters in the SRK-EoS for mixtures of supercritical CO 2 and solutes.Using the vdW rule [53], these parameters are obtained as follows:

### Table 6
Parameters of the regular solution model obtained using Eq. 10 (δ s = A + Bρ r,supercritical CO2 ) for the desired drugs.

.36 -13.77 -2.17 9.43 21.03 B -10.59 1.011 12.61 24.21 35.81 AARD 6.20 5.22 8.74 8.13 5.57 R adj 0.988 0.990 0.981 0.983 0.990 Alprazolam A 9219.03 8700.53 8031.038052.13 -B -792.29 -470.36 -30.87 19.55 -AARD 11.25 7.27 8.14 12.54 -R adj 0.986 0.98 0.981 0.985 -Table 7 Parameters of the regular solution model obtained using Eq.11 (δ s = A + Bρ C r,supercritical CO2 ) for the desired drugs.Drug Model parameters T = 308 K T = 318 K T = 328 K T = 338 K T = 348 K Diazepam A -258.75 221.81 33.41 245.00 9.65 B 14.99 136.59 148.19 49.78 61.38 C 413.59 22.87 117.32 161.33 22.37 AARD 8.36 7.19 6.88 5.86 6.50 R adj 0.984 0.989 0.989 0.990 0.985 Alprazolam A -23,485.9 -19,851 -17,856.8-18,793.2-B -4616.27-8150.7 -10,218.4-8770.5 -C -11,229.3-10,406.5 -9911.4-10,481.4-AARD 7.56 7.95 7.81 8.52 -R adj 0.986 0.980 0.981 0.985 -

where a i and a j represent the van der Waals parameters for the individual components, b i and b j correspond to the co-volume of these components, and k ij and l ij are the binary interaction parameters, whose optimal values are typically determined through optimization methods like particle swarm optimization to achieve the best fit for the system.The optimum values for k 12 and l 12 , determined by minimizing the AARD value, together with the associated AARD and R adj results for the SRK-EoS applied to diazepam and alprazolam, are presented in Table 5.As demonstrated, this model, with a mean AARD of 10.36 and R adj of 0.991 for diazepam and a mean AARD of 3.15 and R adj of 0.994 for alprazolam, can satisfactorily model the solubility of these drugs in supercritical CO 2 .The close agreement between the model predictions and experimental data is illustrated in Fig. 1.

Additionally, as previously reported in experimental studies, the crossover points for the alprazolam-supercritical CO 2 and diazepam-supercritical CO 2 systems have occurred at 210 bar and 150 bar, respectively.This phenomenon arises from the interplay between solute vapor pressure and supercritical CO 2 density as temperature varies.Below the crossover pressure, the reduction in CO 2 density with increasing temperature dominates, leading to decreased solubility.However, above this pressure, the rise in solute vapor pressure offsets the lower CO 2 density, resulting in enhanced solubility [16,22,[54][55][56][57].

As previously reported [35,[58][59][60], both l ij and k ij display a decreasing linear relationship with temperature, with their specific relationships for diazepam and alprazolam given in Eq. 27 and Eq. 28, respectively.

### Table 9
Parameters of the regular solution model obtained using Eq. 13 (δ s = A + Bρ r,supercritical CO2 + C T) for the desired drugs.

Drug Model parameters T = 308 K T = 318 K T = 328 K T = 338 K T = 348 K Diazepam A -10,762.4 -22,281.9-12,570.3-12,358.7 -10,034 B -443.66 -124,382.0-124,370.0-542.86 -531.27C 244.94 -145.78 -51.325 -7.32 -146.28AARD 6.29 7.02 7.30 8.23 5.93 R adj 0.990 0.986 0.982 0.985 0.990 Alprazolam A 384.82 203.32 -1537.82-1069.52 -B 818.87 496.5 56.413 5.26 -C -20.57-17.38 -9.18 -10.04 -AARD 6.29 7.55 8.41 8.87 -R adj 0.995 0.992 0.975 0.981 -  k ij = -0.002T+ 0.696

### Regular solution model
The adjustable parameters of the regular solution model (A, B, and C), appearing in the equations for the solute solubility parameter (δ s ), along with the AARD and R adj , values, are listed in Tables 6-9 for diazepam and alprazolam.Additionally, Figs.2345provide a comparison between the solubility values predicted by this model and the experimental data for the desired drugs.This model, incorporating various expressions for δ s , effectively correlates the solubility of both drugs in supercritical CO₂, showing strong agreement between the predicted and experimental data.the δ s expression from Eq. 12 provides the best fit to the experimental results, as demonstrated by the mean AARD values of 4.69 for diazepam and 6.97 for alprazolam, along with the mean R adj values of 0.991 and 0.996 for diazepam and alprazolam, respectively.

### Machine learning 5.3.1. GPR and KNN
The results derived from the hybrid machine learning models, specifically GPR and KNN, demonstrate their effectiveness in predicting the solubility of diazepam and alprazolam in supercritical CO₂, as outlined in Table 10.Notably, the GPR model for diazepam exhibits remarkable predictive capabilities, achieving an R 2 value of 0.9998, which indicates a very high correlation, alongside a minimal root mean square error (RMSE) of 0.20364.The KNN model also shows strong performance, with an R 2 value of 0.9991 and an RMSE of 0.14563, indicating its reliability in solubility prediction.When examining alprazolam, both models again display exceptional predictive power regarding drug solubility in supercritical CO₂.The GPR model recorded an R 2 value of 0.9981 and an RMSE of 0.31580, while the KNN model achieved an R 2 of 0.99982 and an RMSE of 0.12390.These findings underscore the efficacy of machine learning approaches in accurately anticipating the solubility of pharmaceutical compounds in supercritical CO₂, an important factor in various applications within drug delivery and formulation development.

Figs. 6 (a-d) illustrate a comparison between the actual and estimated solubility values for the drugs Febuxostat and Chlorpromazine, as derived from the GPR and KNN models.In these visual representations, the complete dataset is plotted against the line Y = X, which serves as a reference point; deviations from this line signify discrepancies in the   model's accuracy.The analysis of Figs. 6 (a-d) reveals that the errors associated with the solubility data for both diazepam and alprazolam are minimal, indicating a reliable performance of the models.It is noteworthy that the solubility data for these two compounds were utilized as test data within the GPR and KNN frameworks.The regression models were developed based on a training dataset consisting of 350 solubility data points for solid solutes in supercritical CO₂.The solubility estimates generated by both models exhibited a high degree of alignment with the experimental data, further emphasizing their validity and effectiveness in predicting solubility under the specified conditions.The solubility predictions (in mole fraction) derived from the optimized GPR and KNN machine learning models were graphically represented in relation to the density of supercritical CO₂ under specific temperature and pressure conditions for the desired drugs, as illustrated in Fig. 7.

### MLP model
In this research, a multilayer perceptron-based neural network approach has been employed to estimate the solubility functions (in terms of mole fraction) of pharmaceuticals (diazepam and alprazolam) in supercritical carbon dioxide, alongside the correlation between independent and dependent variables.The architecture of the network is composed of three distinct layers: the input layer, the hidden layer, and the output layer, where the independent variables include temperature, pressure, eccentricity coefficient, and melting temperature are fed into the input layer.Given that there is no established experimental or theoretical relationship between the network's inputs and outputs within the framework of MLP functions, and even the complex nonlinear functions are not directly represented as inputs, the network develops a relationship between input and output through the adjustment of weight factors and biases, as well as varying number of neurons in the hidden layer, utilizing activation or transfer functions in a non-linear format.Consequently, the precise estimation of weights and biases in the network, which is influenced by the type of supervised training through specific training algorithms, enhances the prediction accuracy of the model outcomes.The network has undergone training with various algorithms and an extensive array of experimental datasets to establish a more robust correlation between independent and dependent variables, leading to improved prediction accuracy.The training algorithms utilized and the corresponding matrices of weights and biases are presented in Tables 11 and 12.It is important to note that the discrepancy between the computed values and the experimental values of the dependent variable serves as the benchmark for fine-tuning the weights and biases of the MLP network.Training continues until the observed error between the experimental dataset and the predicted data diminishes to a satisfactory level, thus enabling the network to converge on the desired outcome.Additionally, the configuration concerning the number of neurons in the hidden layer is also a critical factor in this modeling process.

The performance of the MLP with its optimal structure and two suitable training algorithms was evaluated using an experimental dataset.Scatter plots in Fig. 8   (Levenberg-Marquardt backpropagation).Additionally, Fig. 9 presents multiple epochs and highlights the training process at epochs 51 for the training algorithms.The MLP model demonstrated an excellent fit across all steps of the dataset evaluation.The correlation coefficients (R 2 ) achieved were 0.99991, 0.99966, 0.99808 and 0.99954 for the Levenberg-Marquardt algorithm (Fig. 8).These values correspond to the training, validation, testing, and all dataset results, respectively.The results are highly acceptable and reflect strong model performance.

### Feature importance analysis*
To address the need for feature importance analysis, we conducted a comprehensive evaluation of the input features' contributions to the solubility predictions using the MLP, GPR, and KNN models.The input variables included temperature (T), pressure (P), acentric factor (ω), and melting temperature (Tm).The following methods were employed for MLP, GPR and KNN Models.

Feature importance in MLP model was analyzed using connection weight analysis (CWA), which calculates the product of weights between input and hidden layers and hidden and output layers.The squared exponential kernel coefficients for GPR Model were examined to determine the relative influence of each feature.As well as, Permutation importance for KNN Model was used, where each feature's values were randomly shuffled, and the increase in prediction error (RMSE) was   measured.According to obtained results, temperature and pressure were the most influential parameters across all models, contributing 45 % and 35 % to predictions, respectively.Also, the acentric factor (ω) and melting temperature (Tm) had smaller but significant impacts (12 % and 8 %, respectively).The results summarized in Table 13.Also, Table 14 presents the model performance metrics across different parameter ranges.

This analysis confirms that T and P dominate solubility predictions, aligning with the thermodynamic dependence of solubility on these variables.The ω and Tm provide additional molecular insights, particularly for differentiating between structurally similar drugs like diazepam and alprazolam.

### Comparison of the models
This section compares the accuracy of different models used to correlate and predict the solubility of diazepam and alprazolam in supercritical CO₂.Fig. 10 illustrates the AARD for both thermodynamic and machine learning models used in this research.As there is no established guideline for determining the most accurate model, identifying the best one requires a detailed comparison between model results and experimental data.As shown in Fig. 10, among the thermodynamic approaches (SRK and the regular solution model with different δ s expressions (Eq.10-13)), the SRK model exhibits the highest correlative accuracy for alprazolam, while the regular solution model with Eq. 12 for δ s performs best for diazepam.

Furthermore, it is noteworthy that the machine learning models, specifically MLP, GPR and KNN, exhibited remarkable predictive capabilities for the solubility of both drugs.These models achieved a predictive accuracy exceeding 99.9 % for the solubility of diazepam and alprazolam in supercritical CO 2 , highlighting their robustness and effectiveness in this context.The findings suggest that integrating thermodynamic principles with advanced machine learning techniques can significantly enhance the accuracy of solubility predictions in supercritical fluid systems.

The impact of key parameters on prediction accuracy and also, how variations in temperature, pressure, and molecular descriptors affect model performance was analyzed.Higher temperatures reduce CO₂ density, lowering solubility.Models accurately captured this inverse relationship.For diazepam, a temperature increases from 308 K to 348 K decreased solubility by 40 % at 300 bar.Increased pressure enhances CO₂ density, improving solubility.The models reflected this trend, with R 2 > 0.99 for pressure-solubility correlations.In additional, Higher ω values (e.g., alprazolam: ω = 0.98 vs. diazepam: ω = 0.96) correlate with lower solubility due to reduced molecular interactions with CO₂.Drugs with higher Tm (alprazolam: 501.8K vs. diazepam: 403.6 K) exhibit lower solubility, as cohesive energy in the solid phase opposes dissolution.

MLP showed higher sensitivity to Tm due to its nonlinear activation functions, while GPR excelled in capturing T and P effects through kernel smoothness.KNN's performance relied heavily on local data density, making it less robust to outliers in molecular descriptors.

The models' accuracy is closely tied to the interplay between T, P, and molecular properties.For instance, at high pressures, the regular solution model (Eq.12) outperformed SRK for diazepam due to better accounting for liquid-like CO₂ behavior.Machine learning models, particularly GPR, demonstrated superior generalization by leveraging kernel flexibility to model non-linear relationships.

### Proposed new mode
To assess the proposed new model, an analysis of variance (ANOVA) was conducted on the experimental solubility data of 15 different drugs, as reported in the literature (Table.15),using 427 data points.The ANOVA results for the new model, presented in Table .15, confirm its superiority and demonstrate that the model can correlate the experimental solubility data with satisfactory accuracy.

### Conclusion
Determining the solubility of pharmaceutical compounds in supercritical CO₂ is essential for designing supercritical processes in the pharmaceutical industry.However, experimental solubility measurements under supercritical conditions can be complex and difficult to perform.As a result, several theoretical approaches have been developed to estimate and correlate this parameter.This study focuses on the theoretical evaluation of the solubility of two benzodiazepine family drugs, diazepam and alprazolam, in supercritical CO₂.This study focuses on the theoretical analysis of the solubility of two benzodiazepine family drugs, diazepam and alprazolam, in supercritical CO₂.Experimental solubility data have recently been obtained for diazepam across 45 conditions (308 K -348 K, 122 bar -355 bar) and for alprazolam across

### Table 15
The ANOVA results of proposed model.

Name of drugs AARD% R adj F value Erlotinib Hydrochloride [55] 6.1 0.9998 1776.74Chloroquine [20] 6.7 0.9989 6544.74Pazopanib hydrochloride [29] 28.9 0.2922 263.74 Palbociclib [61] 17.7 0.6898 632.74 Sitagliptin [57] 16.2 0.952 104.74 Exemestane [62] 16.3 0.9847 232.74 Rivaroxaban [54] 23.5 0.8428 44.14 carvedilol [63] 5 0.9967 1075.74Sodium Valproate [43] 12.7 0.9803 209.74 Mebeverine hydrochloride [5] 19.3 0.9327 112.74 Amantadine [9] 9.7 0.9943 1594.74Gemifloxacin [36] 13.7 0.9568 99.54 Flufenamic acid 5.7 0.9859 398.74 Famotidine [13] 5.2 0.997 1545.74Levetiracetam [64] 5.8 0.9904 568.74 zolpidem [39] 7.6 0.9762 97.74 Aspirin [65] 6.1 0.9998 1776.74

28 conditions (308 K -338 K, 120 bar -300 bar).Additionally, these experimental data have been correlated using several density-based models.

This study provides a theoretical evaluation of the solubility of these drugs in supercritical CO₂ using two distinct thermodynamic approaches; the SRK model, which models supercritical CO₂ as a gas, and the regular solution model, which treats it as a liquid and incorporates different formulations for the solubility parameter.Additionally, hybrid machine learning models, such as PO-GPR and PO-KNN, were applied to predict the solubility of these drugs.

A comparison of the obtained results with previously published experimental solubility data confirms that all the models are suitable for evaluating the solubility of these drugs in supercritical CO₂.The SRK model yielded mean AARD values of 10.36 (R adj 0.991) for diazepam and 3.15 (R adj 0.994) for alprazolam.Similarly, the regular solution model, employing a specific expression for the solubility parameter, closely matched the experimental data, with mean AARD values of 4.69 (R adj 0.991) for diazepam and 6.97 (R adj 0.996) for alprazolam.Both models exhibited a strong agreement with the experimental results.

The construction of the MLP neural network involved a unique topology featuring four independent variables, eighteen hidden nodes, and a single output neuron.This network was specifically developed to concurrently estimate the solubility of diazepam and alprazolam in supercritical CO 2 systems.This intelligent model demonstrated its capability to predict experimental solubility measurements of the both drugs in pure supercritical CO 2 , achieving an AARD of 3.55 and an R adj of 0.99954, indicative of optimal number of neuron and effective training algorithms.Moreover, both hybrid machine learning approaches (GPR and KNN) showed satisfactory performance in forecasting the supercritical solubility of diazepam and alprazolam, reinforcing the models reliability and accuracy in this domain.

Fig. 1.Comparison of experimental data with SRK model results.

Fig. 2. Comparison of experimental data with the regular solution model results obtained using Eq. 10 (δ s = A + Bρ r,supercritical CO2 ) for the desired drugs.

Fig. 3. Comparison of experimental data with the regular solution model results obtained using Eq.11 (δ s = A + Bρ C r,supercritical CO2 ) for the desired drugs.

Fig. 4. Comparison of experimental data with the regular solution model results obtained using Eq. 12 (δ s = A + Bρ r,supercritical CO2 + Cρ 2 r,supercritical CO2 ) for the desired drugs.

Fig. 5. Comparison of experimental data with the regular solution model results obtained using Eq. 13 (δ s = A + Bρ r,supercritical CO2 + C T) for the desired drugs.

illustrate the comparison between the experimental data and the results produced by the MLP model during training, validation, testing and all steps for each training algorithm

Fig. 6.Comparison of actual vs. predicted values using the GPR and KNN models for diazepam (a and b) and alprazolam (c and d).

Fig. 7. Experimental data of diazepam (a-b) and alprazolam (c-d) solubility in supercritical CO₂ compared to data calculated with the GPR and KNN models-based machine learning.

Fig. 8.The scatter plots for comparative analysis between the experimental data and the data generated by the MLP neural network at various stages.

Fig. 9. MSE of MLP model at different epochs for the optimal network.

Fig. 10.Comparison between thermodynamic models and machine learning approaches in the context of correlating the solubility of diazepam and alprazolam in supercritical fluids.

Specifications of the pharmaceutical ingredients.

Properties of the desired medicinal substances.

Experimental solubility data of diazepam (equilibrium mole fraction) in supercritical CO 2 .

Experimental solubility data of alprazolam (equilibrium mole fraction) in supercritical CO 2 .

Parameters of the SRK model.

Parameters of the regular solution model obtained using Eq. 12 (δ s = A + Bρ r,supercritical CO2 + Cρ 2 r,supercritical CO2 ) for the desired drugs.

Results of two drugs solubility prediction using GPR and KNN models.

The different training algorithm for MLP network in term of AARD for diazepam and alprazolam.

The matrices of weights and biases within the context of a MLP network in relation to diazepam and alprazolam.

Feature importance analysis for solubility prediction.

Model performance metrics across parameter ranges.


### Acknowledgments

The authors extend their appreciation to University Higher Education Fund for funding this research workunder Research Support Program for Central labs at King Khalid University through the project number CL/PAT/10.

CL/PAT/10

### Data availability

Data will be made available on request.

### CRediT authorship contribution statement

### Author statement

All authors have contributed significantly to the work and approved the final version of the manuscript.All authors reviewed, discussed, and approved the final version of the manuscript.

• Enwa Felix Oghenemaro: Conceptualization, supervision, thermodynamic model design, manuscript drafting, project coordination.

### Declaration of competing interest

The authors declare that they have no known competing financial interests or personal relationships that could have appeared to influence the work reported in this paper.


## References
**[1]** Drug solubility: importance and enhancement techniques *K Savjani et al.* pp. 195727.
**[2]** The rate of solution of solid substances in their own solutions *A Noyes and W Whitney* *J. Am. Chem. Soc* (12).
**[3]** Ostwald ripening theory *W Ostwald* *Chem. Phys*.
**[4]** A numerical approach to determine the optimal condition of the gas anti-solvent supercritical process for nanoparticles production *N Saadati Ardestani and M Amani* *Sci. Rep* (1) pp. 11652.
**[5]** Measurement and Modeling of the solubility of Mebeverine hydrochloride in supercritical carbon dioxide *S Sajadian* *Chem. Eng. Technol* (5).
**[6]** Solubility measurement of verapamil for the preparation of developed nanomedicines using supercritical fluid *N Esfandiari* *Sci. Rep* (1) pp. 17089.
**[7]** Phenomenological modeling of supercritical fluid extraction of oil from Elaeagnus angustifolia seeds *N Saadati Ardestani et al.* *J. Appl. Res. Med. Aromatic Plants* pp. 100468.
**[8]** Co-doped triel-pnicogen graphene as metal-free catalyst for CO oxidation: role of multi-center covalency *S Sadeghi and M Amani* *J. Mol. Model* (3) pp. 77.
**[9]** Nanomedicine formulation using green supercritical processing: experimental solubility measurement and theoretical investigation *F Arabgol* *Chem. Eng. Technol*.
**[10]** Micro and nanosizing of tamsulosin drug via supercritical CO2 antisolvent (SAS) process *S Hazaveie et al.* *Utilization* pp. 102847.
**[11]** Experimental measurement and thermodynamic/intelligent modeling of yellow 2 G solubility in supercritical carbon dioxide with/without cosolvent *M Mirzaie* *Chem. Eng. Res. Des*.
**[12]** Production of dye nanoparticles via a supercritical gas anti-solvent process and optimisation of the process conditions *M Amani et al.* *Color. Technol* (6).
**[13]** Solubility of famotidine in supercritical carbon dioxide: experimental measurement and thermodynamic modeling *N Ardestani* *J. Supercrit. Fluids* pp. 106031.
**[14]** Determination of gefitinib hydrochloride anti-cancer drug solubility in supercritical CO2: evaluation of sPC-SAFT EoS and semi-empirical models *G Sodeifian* *J. Taiwan Inst. Chem. Eng* pp. 105569.
**[15]** Experimental analysis and thermodynamic modelling of lenalidomide solubility in supercritical carbon dioxide, Arab *S Ali Sajadian* *J. Chem* pp. 103821.
**[16]** Experimental study and thermodynamic modeling of clonazepam solubility in supercritical carbon dioxide *R Alwi* *Fluid Phase Equilib* pp. 113880.
**[17]** Solubility measurement of the fludrocortisone acetate in supercritical carbon dioxide: experimental and modeling assessments *M Amani* *J. Supercrit. Fluids* pp. 105752.
**[18]** Laboratory determination and thermodynamic analysis of alendronate solubility in supercritical carbon dioxide *M Abourehab* *J. Mol. Liq* pp. 120242.
**[19]** Investigation of the solubility of anticancer drugs in the supercritical solvent for development of innovative drug delivery systems; artificial intelligence paradigms (MLP-ANN) and thermodynamic correlations *M Amani et al.* *J. Mol. Liq* pp. 123701.
**[20]** Theoretical and experimental study on chloroquine drug solubility in supercritical carbon dioxide via the thermodynamic, multi-layer perceptron neural network (MLPNN), and molecular modeling, Arab *N Ardestani* *J. Chem* (12) pp. 104371.
**[21]** Determination of regorafenib monohydrate (colorectal anticancer drug) solubility in supercritical CO2: experimental and thermodynamic modeling *G Sodeifian* *Heliyon* (8) pp. 29049.
**[22]** Solubility of oxazepam in supercritical carbon dioxide: experimental and modeling *A Rojas* *Fluid Phase Equilib* pp. 114165.
**[23]** Experimental -theoretical approach for determination of metformin solubility in supercritical carbon dioxide: thermodynamic modeling, Case Stud *K Venkatesan* *Therm. Eng* pp. 102649.
**[24]** Solubilities of some nitrogen-containing drugs in supercritical carbon dioxide *Y Yamini et al.* *J. Chem. Eng. Data* (2).
**[25]** Solubility measurement and correlation of alprazolam in carbon dioxide with/without ethanol at temperatures from 308 to 338 K and pressures from 120 to 300 bar *S Sajadian* *J. Chem. Eng. Data* (4).
**[26]** Equilibrium constants from a modified Redlich-Kwong equation of state *G Soave* *Chem. Eng. Sci* (6).
**[27]** Correlation of solid solubility for biological compounds in supercritical carbon dioxide: comparative study using solution model and other approaches *J.-S Cheng et al.* *Fluid Phase Equilib*.
**[28]** Calculation of Hansen solubility parameter values for a range of pressure and temperature conditions, including the supercritical fluid region *L Williams et al.* *Ind. Eng. Chem. Res* (16).
**[29]** Solubility of pazopanib hydrochloride (PZH, anticancer drug) in supercritical CO2: experimental and thermodynamic modeling *G Sodeifian* *J. Supercrit. Fluids* pp. 105759.
**[30]** Group-contribution based estimation of pure component properties *J Marrero and R Gani* *Fluid Phase Equilib*.
**[31]** Experimental data and thermodynamic modeling of solubility of azathioprine, as an immunosuppressive and anti-cancer drug, in supercritical carbon dioxide *G Sodeifian* *J. Mol. Liq* pp. 112179.
**[32]** Solubility measurement of a chemotherapeutic agent (imatinib mesylate) in supercritical carbon dioxide: assessment of new empirical model *G Sodeifian et al.* *J. Supercrit. Fluids*.
**[33]** Experimental and thermodynamic analyses of supercritical CO2-solubility of minoxidil as an antihypertensive drug *G Sodeifian* *Fluid Phase Equilib* pp. 112745.
**[34]** A comprehensive study of pharmaceutics solubility in supercritical solvent through diverse thermodynamic and hybrid machine learning approaches *Y Yu et al.* *Int. J. Pharm* pp. 124579.
**[35]** Determination of the solubility of the repaglinide drug in supercritical carbon dioxide: experimental data and thermodynamic Modeling *G Sodeifian* *J. Chem. Eng. Data* (12).
**[36]** Experimental and thermodynamic investigation of gemifloxacin solubility in supercritical CO2 for the production of nanoparticles *F Arabgol* *J. Supercrit. Fluids* pp. 106165.
**[37]** Analysis experimental and modeling of the solubility of an antiepileptic drug, levetiracetam, in supercritical solvent *A Obaidullah and A Almehizia* *J. Mol. Liq* pp. 123065.
**[38]** Solubility of montelukast (as a potential treatment of COVID -19) in supercritical carbon dioxide: experimental data and modelling *S Sajadian et al.* *J. Mol. Liq* pp. 118219.
**[39]** Measurement and Modeling of zolpidem solubility in supercritical carbon dioxide: effect of two cosolvents *Z Alhuwaymil* *J. Chem. Eng. Data* (5).
**[40]** Prediction of density in organic crystals *A Immirzi and B Perini* *Acta Crystallogr. A* (1).
**[41]** Comprehensive study of medications solubility in supercritical CO2 with and without CO-solvent; laboratory, theoretical, and intelligent approaches *C.-Y Hsu* *J. Mol. Liq* pp. 125765.
**[42]** Applied Hydrocarbon Thermodynamics, Part 4: Compressibility Factors and Equations of State *W Edmister*.
**[43]** Prediction of solubility of sodium valproate in supercritical carbon dioxide: experimental study and thermodynamic Modeling *G Sodeifian* *J. Chem. Eng. Data* (4).
**[44]** Vapor-pressure correlations for low-volatility environmental chemicals *D Mackay* *Environ. Sci. Technol* (10).
**[45]** Determination of partial solubility parameters of five benzodiazepines in individual solvents *S Verheyen* *Int. J. Pharm* (1).
**[46]** Molecular characteristics for solid-state limited solubility *C Wassvik* *J. Med. Chem* (10).
**[47]** Study of baclofen solubility in supercritical CO 2 with and without cosolvents: experimental analysis, thermodynamic evaluation, and machine learning methods *M Khan* *J. Chem. Eng. Data* (2).
**[48]** Machine learning bioactive compound solubilities in supercritical carbon dioxide *Y Zhang and X Xu* *Chem. Phys* pp. 111299.
**[49]** Application of KNN and semi-empirical models for prediction of polycyclic aromatic hydrocarbons solubility in supercritical carbon dioxide *M Soleimani Lashkenari and A Khazaiepoul* *Polycycl. Aromat. Compd* (5).
**[50]** Application of CO2 supercritical fluid to optimize the solubility of Oxaprozin: development of novel machine learning predictive models *S Alshahrani* *Molecules* pp. 27 https://doi.org/10.3390/molecules27185762 [doi.org](https://doi.org/10.3390/molecules27185762) [doi.org](https://doi.org/10.3390/molecules27185762).
**[51]** Political optimizer with interpolation strategy for global optimization *A Zhu* *PLoS One* pp. 251204.
**[52]** A hybrid greedy political optimizer with fireworks algorithm for numerical and engineering optimization problems *J Dong* *Sci. Rep* (1) pp. 13243.
**[53]** Over de Continuiteit Van Den Gas-en Vloeistoftoestand (On the Continuity of the Gas and Liquid State) *J Van Der Waals*.
**[54]** Binary and ternary approach of solubility of rivaroxaban for preparation of developed nano drug using supercritical fluid, Arab *M Askarizadeh* *J. Chem* (4) pp. 105707.
**[55]** Measurement and thermodynamic modeling of solubility of erlotinib hydrochloride, as an anti-cancer drug, in supercritical carbon dioxide *M Bazaei* *Fluid Phase Equilib* pp. 113877.
**[56]** Solubility of Lacosamide in supercritical carbon dioxide: an experimental analysis and thermodynamic modeling *N Esfandiari and S Ali Sajadian* *J. Mol. Liq* pp. 119467.
**[57]** Experimental and modeling of solubility of sitagliptin phosphate, in supercritical carbon dioxide: proposing a new association model *N Ardestani* *Sci. Rep* (1) pp. 17506.
**[58]** Experimental measurement and thermodynamic Modeling of capecitabine (an anticancer drug) solubility in supercritical carbon dioxide in a ternary system: effect of different cosolvents *N Ardestani et al.* *J. Chem. Eng. Data* (10).
**[59]** Determination of anthraquinone violet 3RN solubility in supercritical carbon dioxide with/without co-solvent: experimental data and modeling (empirical and thermodynamic models) *N Saadati Ardestani et al.* *Chem. Eng. Res. Des*.
**[60]** Experimental investigation and modeling of the solubility of oxcarbazepine (an anticonvulsant agent) in supercritical carbon dioxide *G Sodeifian* *Fluid Phase Equilib*.
**[61]** Solubility of palbociclib in supercritical carbon dioxide from experimental measurement and Peng-Robinson equation of state *G Sodeifian* *Sci. Rep* (1) pp. 2172.
**[62]** Experimental validation and modeling study on the drug solubility in supercritical solvent: case study on exemestane drug *B Luo* *J. Mol. Liq* pp. 121517.
**[63]** Experimental investigation and modeling of the solubility of carvedilol in supercritical carbon dioxide *S Shojaee* *J. Supercrit. Fluids*.
**[64]** Investigating the thermal enhancement of levetiracetam solubility in the ternary system of supercritical carbon dioxide and ethanol *Y Alghazwani* *J. Mol. Liq* pp. 125692.
**[65]** Solubility of aspirin in supercritical carbon dioxide with and without acetone *Z Huang* *J. Chem. Eng. Data* (5).
