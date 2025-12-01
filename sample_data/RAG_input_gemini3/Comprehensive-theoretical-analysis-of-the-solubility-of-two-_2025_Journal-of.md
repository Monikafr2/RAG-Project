Here is the Markdown conversion of the PDF document.

***

# Comprehensive theoretical analysis of the solubility of two benzodiazepine drugs in supercritical solvent; thermodynamic and advanced machine learning approaches

**Journal of Molecular Liquids** 434 (2025) 128000  
**Contents lists available at:** [ScienceDirect](https://www.sciencedirect.com)  
**Journal homepage:** [www.elsevier.com/locate/molliq](http://www.elsevier.com/locate/molliq)

**Authors:**
Enwa Felix Oghenemaro $^{a,*}$, Tawfeeq Alghazali $^{b}$, Subasini Uthirapathy $^{c,*}$, Hardik Doshi $^{d}$, Irfan Ahmad $^{e,f}$, K.N. Raja Praveen $^{g}$, Anirudh Gupta $^{h}$, Deeksha Verma $^{i}$, Abhinav Kumar $^{j,k}$, Ahmed Hjazi $^{l}$

**Affiliations:**
*   $^a$ Delta State University Department of Pharmaceutical Microbiology, Faculty of Pharmacy. PMB 1 Abraka, Delta State, Nigeria
*   $^b$ The Islamic University in Najaf, Iraq
*   $^c$ Pharmacy Department, Tishk International University, Erbil, Kurdistan Region, Iraq
*   $^d$ Marwadi University Research Center, Department of Computer Engineering, Faculty of Engineering & Technology, Marwadi University, Rajkot, Gujarat, India
*   $^e$ Central Labs, King Khalid University, AlQura’a, Abha, P.O. Box 960, Saudi Arabia
*   $^f$ Department of Clinical Laboratory Sciences, College of Applied Medical Sciences, King Khalid University, Abha, Saudi Arabia
*   $^g$ Department of Computer Science and Engineering, School of Engineering and Technology, JAIN (Deemed to be University), Bangalore, Karnataka, India
*   $^h$ NIMS School of Allied Sciences and Technology, NIMS University Rajasthan, Jaipur 303121, India
*   $^i$ Department of Computer Science and Engineering, Chandigarh Engineering College, Chandigarh Group of Colleges-Jhanjeri, Mohali 140307, Punjab, India
*   $^j$ Department of Nuclear and Renewable Energy, Ural Federal University Named after the First President of Russia Boris Yeltsin, Ekaterinburg 620002, Russia
*   $^k$ Centre for Research Impact & Outcome, Chitkara University Institute of Engineering and Technology, Chitkara University, Rajpura, 140401, Punjab, India
*   $^l$ Department of Medical Laboratory, College of Applied Medical Sciences, Prince Sattam bin Abdulaziz University, Al-Kharj 11942, Saudi Arabia

***

## ARTICLE INFO
**Keywords:**
*   Solubility
*   Supercritical CO$_2$
*   Benzodiazepine
*   Thermodynamic models
*   Machine learning

## ABSTRACT
The pharmaceutical industry is showing growing interest in exploring supercritical CO$_2$ techniques to develop advanced drug delivery systems. In this regard, assessing the solubility of drugs in supercritical CO$_2$ under different conditions is a vital parameter. In this study, the solubility of two benzodiazepine family drugs, diazepam and alprazolam, in supercritical CO$_2$ was theoretically assessed using two distinct thermodynamic approaches; the SRK model, which treats supercritical CO$_2$ as a gas, and the regular solution model, which considers supercritical CO$_2$ as a liquid and incorporates various expressions for the solubility parameter. Furthermore, machine learning models, including MLP with various training algorithm, GPR and KNN, were employed to predict the solubility of these drugs. The accuracy of the models for each medicine is validated by comparing their results with previously published experimental solubility data. It was demonstrated that both thermodynamic models successfully model the solubility of these drugs in supercritical CO$_2$. The SRK model yielded mean *AARD* values of 10.36 for diazepam and 3.15 for alprazolam, while the regular solution model, using a specific expression for the solubility parameter, provided the best fit to the experimental results, with mean *AARD* values of 4.69 for diazepam and 6.97 for alprazolam. Also, it was demonstrated that all intelligent models achieved the highest performance in predicting the solubility of diazepam and alprazolam in supercritical CO$_2$.

***

## 1. Introduction

Numerous studies have confirmed the significant role of pharmaceutical solubility in the body’s aqueous environment on the drug therapeutic effectiveness, influencing its absorption, distribution, and overall efficacy [1]. Enhancing a drug solubility can improve its effectiveness and safety by making it easier for the body to absorb. This often allows for lower doses to achieve the same therapeutic effect, thereby reducing the risk of side effects and toxicity. Solubility enhancement is crucial in drug formulation and development. Reducing pharmaceutical particle size to the micro or nano scale is particularly noteworthy among the proposed methods, with support from the Noyes [2] and Ostwald [3] theories. Traditional methods for particle size reduction, such as freeze-drying, milling, and anti-solvent precipitation, face several drawbacks, including high costs, large quantities of organic solvents, high energy consumption, alterations to the original compound properties, inconsistent particle size distribution, and potential mechanical and thermal degradation. These limitations constrain their application in the pharmaceutical industry, highlighting the need for cleaner and more efficient alternatives.

Supercritical methods provide key advantages such as precise solubility control through temperature and pressure adjustments, mild operating conditions essential for temperature-sensitive compounds, and the production of high-purity medicinal compounds with consistent morphology [4–6]. These benefits are driving the growing use of these methods in diverse areas of the medicinal industry. Supercritical CO$_2$ is widely regarded as the most popular supercritical fluid due to its advantageous properties, such as safety, affordability, non-toxicity, accessibility, environmental friendliness, and relatively mild critical conditions [7–9].

In most supercritical processes, supercritical CO$_2$ can fulfill two key roles; acting as a solvent for soluble solutes and functioning as an anti-solvent for poorly soluble solutes [10–12]. Consequently, the solubility of the desired pharmaceutical ingredient in supercritical CO$_2$ is a crucial parameter that must be determined to effectively design a supercritical method [13,14]. However, determining this factor in the laboratory, especially at different temperatures and pressures, is a challenging, time-consuming, and expensive task, which can constrain the practical application of supercritical methods.

To address this challenge, a variety of theoretical approaches have been developed to assess and predict the supercritical solubility of different materials under various operating conditions. These include:
1.  **Density-based semi-empirical models:** Establish a relationship between solubility and temperature, pressure, and the density of the supercritical solvent, with the density being influenced by the temperature and pressure conditions. These models, available in various forms with different numbers of fitting parameters, are among the most widely used and versatile methods successfully used to correlate the supercritical solubility of different substances [14–17].
2.  **Thermodynamic approaches:** Depending on the equilibrium established between the solute and supercritical CO$_2$, a range of thermodynamic approaches can be applied to investigate and analyze this equilibrium process [18–20].
    *   (2a) Some researchers treat supercritical CO$_2$ as a gas and develop fugacity coefficient-based models, where the solute fugacity coefficient is determined using various equations of state (EoSs), which are categorized into cubic and non-cubic types. Cubic EoSs, such as the Soave-Redlich-Kwong (SRK) and Peng-Robinson (PR) models, are represented as cubic functions of molar volume, while non-cubic EoSs are based on the statistical associating fluid theory (SAFT), including models like perturbed chain SAFT (PC-SAFT) and perturbed chain polar SAFT (PCP-SAFT).
    *   (2b) Alternatively, some researchers consider supercritical CO$_2$ as a liquid and develop activity coefficient-based models, determining the solute activity coefficient using different thermodynamic approaches, such as UNIQUAC and Wilson.
3.  **Intelligent predictive models:** Machine learning techniques, which are generally more advanced and efficient than earlier models, have been used to predict the solubility of various pharmaceuticals in supercritical CO$_2$, considering pressure and temperature inputs.

There is no established guideline for pinpointing the most accurate model. To identify the best model, it is essential to perform a detailed comparison between the model results and experimental data [21–23].

The main objective of this study is to conduct a comprehensive theoretical assessment of drug solubility in supercritical CO$_2$ using various thermodynamic and machine learning methods. Two medications, diazepam and alprazolam, from the benzodiazepine family, were selected for this study. They are commonly administered orally and are used to manage panic attacks, generalized anxiety, and depression.

Both the mentioned drugs fall under BCS (Biopharmaceutical Classification System) Class II, where they experience problems with poor solubility and low bioavailability. The physical properties and chemical structure of these drugs are presented in **Table 1**. The solubility of diazepam in supercritical CO$_2$ has already been measured under 45 conditions (308 K - 348 K, 122 bar − 355 bar) [24], while that of alprazolam has been measured under 28 conditions (308 K - 338 K, 120 bar − 300 bar) [25]. However, a thorough theoretical analysis has not yet been conducted, and existing theoretical studies are typically limited to a few basic semi-empirical models.

This study aims to perform a comprehensive theoretical analysis of the solubility of these drugs in supercritical CO$_2$. This study utilizes two thermodynamic models, including the SRK equation of state (EoS) for gas-solid equilibrium and the regular solution model for liquid-solid equilibrium. Additionally, it incorporates predictive machine learning techniques, including feed-forward multilayer perceptron (MLP), gaussian process regression (GPR), and k-nearest neighbors (KNN) with political optimizer (PO). The accuracy of the models was assessed by comparing their outputs to previously published experimental data.

**Table 1**
Specifications of the pharmaceutical ingredients.

| Specifications | Diazepam | Alprazolam |
| :--- | :--- | :--- |
| **Formula** | C$_{16}$H$_{13}$ClN$_2$O | C$_{17}$H$_{13}$ClN$_4$ |
| **Molecular mass (g.mol$^{-1}$)** | 284.74 | 308.8 |
| **IUPAC name** | 7-chloro-1,3-dihydro-1-methyl-5-phenyl-2H-1,4-benzodiazepin-2-one | 8-chloro-1-methyl-6-phenyl-4H-triazolo[4,3-a] [1,4] benzodiazepine |
| **Structure** | *[Chemical Structure Diagram]* | *[Chemical Structure Diagram]* |

## 2. Thermodynamic methods

### 2.1. Solid - gas equilibrium thermodynamic model (SRK-EoS)

Determining solute solubility in supercritical CO$_2$ using different EoSs is based on the equilibrium condition that the fugacity of the solute in the solvent phase must equal its fugacity in the solid phase. Thus, the equilibrium solubility ($y_s$) was derived using Eq. 1, based on assumptions such as incompressibility, pressure-independent molar volume, purity, low vapor pressure of the solute, and the insolubility of supercritical CO$_2$ in the solute.

$$ y_s = \frac{P^{sub}_s \phi^{sat}_s}{P\phi_s} \exp \left( \frac{v_s(P - P^{sub}_s)}{RT} \right) \tag{1} $$

Using this relationship, the solubility can be computed at the desired pressure ($P$) and temperature ($T$), where $v_s$ is the solute molar volume, $\phi^{sat}_s$ is the solute saturation fugacity coefficient (assumed to be unity due to the low sublimation pressure of the solute), and $\phi_s$ is the solute fugacity coefficient in the supercritical CO$_2$ phase, which is calculated using the following relationship based on the SRK-EoS.

$$ RT\ln\phi_i = - RT\ln\frac{PV}{RT} + \int_{V}^{\infty} \left[ \left(\frac{\partial P}{\partial n_i}\right)_{T,V, n_j \neq n_i} - \frac{RT}{V} \right] dV \tag{2} $$

The complete form of the SRK-EoS formula is [26]:

$$ P = \frac{RT}{\nu - b} - \frac{a(T)}{\nu(\nu + b)} $$ 

where:
$$ a(T) = \frac{0.42747R^2T_c^2}{P_c} [1 + (0.480 + 1.574\omega - 0.176\omega^2)(1 - T_r^{0.5})]^2 $$
$$ b = \frac{0.08664RT_c}{P_c} \tag{3} $$

### 2.2. Solid–liquid equilibrium thermodynamic model (Regular solution model)

The equilibrium solubility of a solute ($y_s$), where the supercritical CO$_2$ behaves as a liquid and solubility is extremely low, can be determined using the activity coefficient of the solute at infinite dilution ($\gamma^\infty_s$), as expressed by the following eq. [28]:

$$ y_s = \frac{f^{Solid}_s}{\gamma^\infty_s f^{Supercritical \ CO_2}_s} \tag{4} $$

The ratio of solute fugacity in the solid phase to that in the supercritical CO$_2$ phase $(\frac{f^{Solid}_s}{f^{Supercritical \ CO_2}_s})$ is described as a function of the solute enthalpy of melting ($\Delta H_m$), melting point ($T_m$), and the heat capacity difference between the supercritical and solid phases ($\Delta C_p$). Assuming a constant $\Delta C_p$, the relationship becomes:

$$ \ln \left(\frac{f^{Solid}_s}{f^{Supercritical \ CO_2}_s}\right) = \frac{-\Delta H_m}{R} \left(\frac{1}{T} - \frac{1}{T_m}\right) + \frac{\Delta C_p}{R} \ln\left(\frac{T}{T_m}\right) - \frac{\Delta C_p}{RT} \left(\frac{T - T_m}{T}\right) \tag{5} $$

By neglecting $\Delta C_p$, $y_s$ can be obtained through the following simplified relationship:

$$ y_s = \frac{1}{\gamma^\infty_s} \exp \left( \frac{\Delta H_m}{R} \left( \frac{1}{T_m} - \frac{1}{T} \right) \right) \tag{6} $$

In this case, the regular solution model, in conjunction with the Flory–Huggins theory, is utilized to determine $\gamma^\infty_s$, which can be defined as a function of the molar volume ($\nu$) and the solubility parameter ($\delta$) of both the supercritical CO$_2$ and the solute, as follows [27]:

$$ \ln\gamma^\infty_s = \frac{\nu_s}{RT} (\delta_{supercritical \ CO_2} - \delta_s)^2 + 1 - \frac{\nu_s}{\nu_{supercritical \ CO_2}} + \ln\left( \frac{\nu_s}{\nu_{supercritical \ CO_2}} \right) \tag{7} $$

Combining Eq. 6 and Eq. 7:

$$ \ln y_s = \frac{\Delta H_m}{R} \left( \frac{1}{T_m} - \frac{1}{T} \right) - \frac{\nu_s}{RT} (\delta_{supercritical \ CO_2} - \delta_s)^2 - 1 + \left( \frac{\nu_s}{\nu_{supercritical \ CO_2}} \right) - \ln\left( \frac{\nu_s}{\nu_{supercritical \ CO_2}} \right) \tag{8} $$

The parameter $\delta_{supercritical \ CO_2}$ is obtained through the following relationship using reference parameters, including $\delta_{dref} = 15.6$ MPa$^{0.5}$, $v_{ref} = 39.13$ cm$^3$.mol$^{-1}$, $\delta_{pref} = 5.2$ MPa$^{0.5}$, $\delta_{href} = 5.8$ MPa$^{0.5}$, and $T_{ref} = 298.15$ K [28].

$$ \delta^2_{supercritical \ CO_2} = \left[ \delta_{dref} \left( \frac{\nu_{ref}}{\nu_{supercritical \ CO_2}} \right)^{-1.25} \right]^2 + \left[ \delta_{pref} \left( \frac{\nu_{ref}}{\nu_{supercritical \ CO_2}} \right)^{-0.5} \right]^2 + \left[ \frac{\delta_{href}}{\exp\left( -1.32 \times 10^{-3} (T_{ref} - T) - \ln\left(\frac{\nu_{ref}}{\nu_{supercritical \ CO_2}}\right)^{0.5} \right)} \right]^2 \tag{9} $$

Various formulations based on the reduced density of CO$_2$ ($\rho_{r,supercritical \ CO_2}$) have been proposed to determine $\delta_s$, as follows [29]:

$$ \delta_s = A + B \rho_{r,supercritical \ CO_2} \tag{10} $$
$$ \delta_s = A + B \rho^C_{r,supercritical \ CO_2} \tag{11} $$
$$ \delta_s = A + B \rho_{r,supercritical \ CO_2} + C \rho^2_{r,supercritical \ CO_2} \tag{12} $$
$$ \delta_s = A + B \rho_{r,supercritical \ CO_2} + C T \tag{13} $$

here, $A$, $B$, and $C$ are the fitting parameters.

**Table 2**
Properties of the desired medicinal substances.

| Property | Diazepam | Alprazolam |
| :--- | :--- | :--- |
| **T$_m$ (K)** | 403.6 [45] | 501.8 [46] |
| **T$_b$ (K)** | 770.4^* | 782^* |
| **T$_c$ (K)** | 939.4 | 1015.5 |
| **P$_c$ (bar)** | 23.91 | 23.88 |
| **H$^f$ (kJ.mol$^{-1}$)** | 28.0 | 21.8 |
| **$\omega$** | 0.96 | 0.98 |
| **$\nu^s \times 10^6$ (m$^3$.mol$^{-1}$)** | 309.52 | 321.63 |
| **P$^{sub}$ (Pa)** | T = 308 K &nbsp;&nbsp; 4.3$\times$10$^{-6}$<br>T = 318 K &nbsp;&nbsp; 2.1$\times$10$^{-5}$<br>T = 328 K &nbsp;&nbsp; 8.9$\times$10$^{-5}$<br>T = 338 K &nbsp;&nbsp; 3.5$\times$10$^{-4}$<br>T = 348 K &nbsp;&nbsp; 1.3$\times$10$^{-3}$ | 2.6$\times$10$^{-7}$<br>1.35$\times$10$^{-6}$<br>6.4$\times$10$^{-6}$<br>2.7$\times$10$^{-5}$<br>1.1$\times$10$^{-4}$ |

*http://www.chemspider.com

### 2.3. Estimating the physicochemical properties of diazepam and alprazolam

As outlined in the relationships presented in Sections 2.1 and 2.2, certain properties of the solute must be known to determine its solubility in supercritical CO$_2$. These properties include the acentric factor ($\omega$), critical temperature ($T_c$), critical pressure ($P_c$), sublimation pressure ($P^{sub}$), molar volume ($v^s$), and heat of fusion ($H^f$), which must be determined using different group contribution methods.

The Marrero - Gani method [30] was chosen to determine $T_c$, $P_c$, and $H^f$ for diazepam and alprazolam. The Immirzi–Perini procedure [40], recognized as one of the most reliable methods for estimation of $v^s$, was chosen to determine this parameter. The Edmister’s method [42] was chosen to determine the $\omega$ factor for the desired drugs. Additionally, for the estimation of $P^{sub}$, the Mackay et al. [44] approach was chosen due to its reliability and ease of use, as outlined below:

$$ \ln P^{sub} = -(4.4 + \ln T_b) \left[ 1.803\left(\frac{T_b}{T}-1\right) - 0.803\ln\left(\frac{T_b}{T}\right) \right] - 6.8\left(\frac{T_m}{T}-1\right) \tag{14} $$

In this relationship, $T_b$ and $T_m$ are the boiling and melting points of the desired substance. The properties estimated for diazepam and alprazolam are listed in Table 2.

## 3. Machine learning methods

### 3.1. MLP model

The artificial neural network (ANN) is a well-known machine learning method that effectively models nonlinear relationships by emulating the structure and function of biological neural networks. The feed-forward multilayer perceptron (MLP) is one of the most established and widely recognized ANN architectures, frequently chosen for its reliability in accurately predicting the solubility of various medicines in supercritical solvent [47]. In this network, the output of each neuron serves as the input for the next layer, processed through a nonlinear transfer function ($f$) applied to the sum of its bias ($\beta_j$) and weighted inputs, as expressed by [47]:

$$ \gamma_j = f \left( \sum_{r=1}^{N} w_{jr}x_r + \beta_j \right) \tag{15} $$

here, $\gamma_j$ denotes the result of the $j^{th}$ neuron from the input or hidden layer, $w_{jr}$ is the randomly assigned weight for the connection between neuron $r$ and neuron $j$, and $x_r$ corresponds to the input data.

In this work, an MLP network was employed with several training algorithms, such as Levenberg-Marquardt backpropagation, Bayesian regularization, and Broyden-Fletcher-Goldfarb-Shanno (BFGS) quasi-Newton, along with the gradient descent method to minimize the sum of squared errors. Also, among the various transfer functions proposed, the tansig function (Eq. 16) was selected for the input/hidden layer, and the purelin function (Eq. 17) was used for the hidden/output layer [47].

$$ f(x) = \frac{e^x - e^{-x}}{e^x + e^{-x}} \quad -1 \leq f(x) \leq 1 \tag{16} $$
$$ f(x) = x \quad -\infty \leq f(x) \leq +\infty \tag{17} $$

### 3.2. GPR model

The GPR model is a valuable machine learning technique for regression analysis. This model consists of two main components, including an average function and a covariance function, commonly known as the kernel function. This model is characterized by a mean and covariance function, where the distribution of $f(x^*)$ based on the training data follows a Gaussian distribution, as defined by these functions, with the relevant equation provided below [34]:

$$ \mu^* = k^{*T}(k + \sigma_n^2I)^{-1} \tag{18} $$
$$ \Sigma^* = k(x^*, x) - k^T(K + \sigma_n^2I)^{-1} k^* \tag{19} $$

The response ($y$) for a new input ($x$) is calculated by averaging the posterior distribution, as shown in the following equation: $y^* = \mu^*$.

### 3.3. KNN model

KNN regression begins learning by comparing the given data points with the training set. It needs to compute the value $d_i$ between the test instance $x$ and each sample $x_i$ in training set $T$, then sort the values of $d_i$ in increasing order. The prediction $y^*$ for $x$ is obtained by averaging the regression outputs of the $k$-nearest neighbors to $x$. The KNN regression algorithm proceeds with the following steps [49]:
*   Calculate the distance $D(x, x_i)$ between the test point $x$ and each training sample $x_i$.
*   Select the $k$-nearest neighbors $x_{i1}, x_{i2}, ..., x_{ik}$ and their corresponding outputs $y_{i1}, y_{i2}, ..., y_{ik}$.
*   The predicted output is then computed as the average of the outputs of the $k$-nearest neighbors [50]:

$$ y^* = f(x) = \frac{1}{k} \sum_{i=1}^{k} y(i) \tag{20} $$

### 3.4. Political optimizer (PO)
In this study, the PO algorithm was utilized as a hyper-parameter optimizer for the GPR and KNN models to achieve optimal solutions with enhanced accuracy and generalization [51,52].

## 4. Theoretical background of proposed new model

In this study, we propose a new empirical thermodynamic model, referred to as the **Dynamic Hybrid Correlation (DHC)**. The DHC model incorporates classical terms such as inverse temperature dependence and logarithmic response to solvent density, and extends them through the inclusion of nonlinear correction factors that account for coupled temperature-density interactions.
The general form of the model is given as follows:

$$ \ln y = A + \frac{B}{T} + \ln(\rho).C + \frac{D}{\rho} + \frac{E}{T.\rho} + \emptyset(T, \rho).F \tag{21} $$

The most innovative part of the DHC model lies in the dynamic interaction term $\emptyset(T, \rho).F$ which allows for a flexible correction based on system-specific behavior. For instance, $\emptyset(T, \rho)$ may be modeled as a second-order polynomial such as $\emptyset(T, \rho) = a_1^2T + a_2^2\rho + a_3T\rho$ or even as an exponential decay function $\emptyset(T, \rho) = \exp(-\alpha \frac{\rho}{T})$.

## 5. Results and discussion

The experimental solubility of diazepam and alprazolam, as previously measured by Yamini [24] and Sajadian [25], is presented in **Table 3** and **Table 4**, respectively.

The accuracy of the models was validated by comparing their predictions with experimental data. Two statistical criteria, the average absolute relative deviation (*AARD*) and the adjusted correlation coefficient (*Radj*), were utilized for this purpose.

$$ AARD\% = \frac{100}{N} \sum_{i=1}^{N} \left| \frac{y_{i,cal} - y_{i,exp}}{y_{i,exp}} \right| \tag{22} $$

where, $N$ represents the number of experimental points, which is 45 for diazepam and 28 for alprazolam. The adjusted $R^2$ (*Radj*) is calculated to assess the goodness of fit:

$$ Radj = \sqrt{R^2 - (Q(1 - R^2)/(N - Q - 1))} \tag{23} $$

Where $Q$ is the independent variables number and $R^2$ is calculated as:
$$ R^2 = 1 - \frac{SSE}{SST} \tag{24} $$

**Table 3**
Experimental solubility data of diazepam (equilibrium mole fraction) in supercritical CO$_2$.

| Pressure (bar) | T = 308 K | T = 318 K | T = 328 K | T = 338 K | T = 348 K |
| :--- | :--- | :--- | :--- | :--- | :--- |
| 122 | 1.8$\times$10$^{-4}$ | 1.6$\times$10$^{-4}$ | 1.6$\times$10$^{-4}$ | 1.6$\times$10$^{-4}$ | 1.8$\times$10$^{-4}$ |
| 152 | 2$\times$10$^{-4}$ | 2.2$\times$10$^{-4}$ | 2$\times$10$^{-4}$ | 2.1$\times$10$^{-4}$ | 2$\times$10$^{-4}$ |
| 182 | 2.4$\times$10$^{-4}$ | 2.6$\times$10$^{-4}$ | 2.7$\times$10$^{-4}$ | 2.7$\times$10$^{-4}$ | 2.9$\times$10$^{-4}$ |
| 213 | 2.5$\times$10$^{-4}$ | 3.1$\times$10$^{-4}$ | 3.2$\times$10$^{-4}$ | 3.8$\times$10$^{-4}$ | 3.9$\times$10$^{-4}$ |
| 243 | 3.1$\times$10$^{-4}$ | 3.4$\times$10$^{-4}$ | 4.1$\times$10$^{-4}$ | 4.7$\times$10$^{-4}$ | 5.2$\times$10$^{-4}$ |
| 274 | 3.1$\times$10$^{-4}$ | 4.1$\times$10$^{-4}$ | 4.9$\times$10$^{-4}$ | 6$\times$10$^{-4}$ | 6.7$\times$10$^{-4}$ |
| 304 | 3.3$\times$10$^{-4}$ | 4.7$\times$10$^{-4}$ | 5.3$\times$10$^{-4}$ | 7.2$\times$10$^{-4}$ | 8.1$\times$10$^{-4}$ |
| 334 | 3.8$\times$10$^{-4}$ | 5.4$\times$10$^{-4}$ | 6.7$\times$10$^{-4}$ | 8.3$\times$10$^{-4}$ | 9.7$\times$10$^{-4}$ |
| 355 | 3.9$\times$10$^{-4}$ | 5.6$\times$10$^{-4}$ | 7.1$\times$10$^{-4}$ | 9$\times$10$^{-4}$ | 11.1$\times$10$^{-4}$ |

**Table 4**
Experimental solubility data of alprazolam (equilibrium mole fraction) in supercritical CO$_2$.

| Pressure (bar) | T = 308 K | T = 318 K | T = 328 K | T = 338 K |
| :--- | :--- | :--- | :--- | :--- |
| 120 | 0.163$\times$10$^{-4}$ | 0.123$\times$10$^{-4}$ | 0.051$\times$10$^{-4}$ | 0.027$\times$10$^{-4}$ |
| 150 | 0.204$\times$10$^{-4}$ | 0.178$\times$10$^{-4}$ | 0.150$\times$10$^{-4}$ | 0.130$\times$10$^{-4}$ |
| 180 | 0.231$\times$10$^{-4}$ | 0.231$\times$10$^{-4}$ | 0.230$\times$10$^{-4}$ | 0.218$\times$10$^{-4}$ |
| 210 | 0.275$\times$10$^{-4}$ | 0.281$\times$10$^{-4}$ | 0.298$\times$10$^{-4}$ | 0.319$\times$10$^{-4}$ |
| 240 | 0.313$\times$10$^{-4}$ | 0.335$\times$10$^{-4}$ | 0.375$\times$10$^{-4}$ | 0.433$\times$10$^{-4}$ |
| 270 | 0.357$\times$10$^{-4}$ | 0.402$\times$10$^{-4}$ | 0.503$\times$10$^{-4}$ | 0.538$\times$10$^{-4}$ |
| 300 | 0.394$\times$10$^{-4}$ | 0.495$\times$10$^{-4}$ | 0.575$\times$10$^{-4}$ | 0.632$\times$10$^{-4}$ |

**Table 5**
Parameters of the SRK model.

| Drug | Model parameters | T = 308 K | T = 318 K | T = 328 K | T = 338 K | T = 348 K |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| Diazepam | k | 9.11e-2 | 6.21e-2 | 4.36e-2 | 2.65e-2 | 9.97e-3 |
| | l$_{12}$ | 3.64e-2 | 1.92e-2 | 2.47e-3 | -3.68e-2 | -5.44e-2 |
| | *AARD* | 4.22 | 7.60 | 18.85 | 11.96 | 9.19 |
| | *R$_{adj}$* | 0.999 | 0.996 | 0.980 | 0.988 | 0.991 |
| Alprazolam | k$_{12}$ | 0.573 | 0.474 | 0.428 | 0.361 | – |
| | l$_{12}$ | 0.377 | 0.27 | 0.21 | 0.157 | – |
| | *AARD* | 1.48 | 4.30 | 3.38 | 3.45 | – |
| | *R$_{adj}$* | 0.997 | 0.987 | 0.995 | 0.999 | – |

### 5.1. SRK-EoS

The Van der Waals (vdW) mixing rule method uses the following parameters (using the vdW rule [53]):

$$ a_m = \sum_j \sum_i y_i y_j \sqrt{a_i a_j} (1 - k_{ij}) \tag{25} $$
$$ b_m = \sum_j \sum_i y_i y_j \frac{(b_i + b_j)}{2} (1 - l_{ij}) \tag{26} $$

*Fig. 1. Comparison of experimental data with SRK model results.*

The optimum values for $k_{12}$ and $l_{12}$, determined by minimizing the *AARD* value, are presented in **Table 5**. As demonstrated, this model, with a mean *AARD* of 10.36 and *Radj* of 0.991 for diazepam and a mean *AARD* of 3.15 and *Radj* of 0.994 for alprazolam, can satisfactorily model the solubility of these drugs in supercritical CO$_2$.

Additionally, as previously reported in experimental studies, the crossover points for the alprazolam–supercritical CO$_2$ and diazepam–supercritical CO$_2$ systems have occurred at 210 bar and 150 bar, respectively. As previously reported [35,58–60], both $l_{ij}$ and $k_{ij}$ display a decreasing linear relationship with temperature.

**Table 6**
Parameters of the regular solution model obtained using Eq. 10 ($\delta_s = A + B\rho_{r,supercritical \ CO_2}$) for the desired drugs.

| Drug | Model parameters | T = 308 K | T = 318 K | T = 328 K | T = 338 K | T = 348 K |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| Diazepam | A | −25.36 | −13.77 | −2.17 | 9.43 | 21.03 |
| | B | −10.59 | 1.011 | 12.61 | 24.21 | 35.81 |
| | *AARD* | 6.20 | 5.22 | 8.74 | 8.13 | 5.57 |
| | *Radj* | 0.988 | 0.990 | 0.981 | 0.983 | 0.990 |
| Alprazolam | A | 9219.03 | 8700.53 | 8031.03 | 8052.13 | – |
| | B | −792.29 | −470.36 | −30.87 | 19.55 | – |
| | *AARD* | 11.25 | 7.27 | 8.14 | 12.54 | – |
| | *Radj* | 0.986 | 0.98 | 0.981 | 0.985 | – |

**Table 7**
Parameters of the regular solution model obtained using Eq. 11 ($\delta_s = A + B\rho^C_{r,supercritical \ CO_2}$) for the desired drugs.

| Drug | Model parameters | T = 308 K | T = 318 K | T = 328 K | T = 338 K | T = 348 K |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| Diazepam | A | −258.75 | 221.81 | 33.41 | 245.00 | 9.65 |
| | B | 14.99 | 136.59 | 148.19 | 49.78 | 61.38 |
| | C | 413.59 | 22.87 | 117.32 | 161.33 | 22.37 |
| | *AARD* | 8.36 | 7.19 | 6.88 | 5.86 | 6.50 |
| | *Radj* | 0.984 | 0.989 | 0.989 | 0.990 | 0.985 |
| Alprazolam | A | −23,485.9 | −19,851 | −17,856.8 | −18,793.2 | – |
| | B | −4616.27 | −8150.7 | −10,218.4 | −8770.5 | – |
| | C | −11,229.3 | −10,406.5 | −9911.4 | −10,481.4 | – |
| | *AARD* | 7.56 | 7.95 | 7.81 | 8.52 | – |
| | *Radj* | 0.986 | 0.980 | 0.981 | 0.985 | – |

**Table 8**
Parameters of the regular solution model obtained using Eq. 12 ($\delta_s = A + B\rho_{r,supercritical \ CO_2} + C\rho^2_{r,supercritical \ CO_2}$) for the desired drugs.

| Drug | Model parameters | T = 308 K | T = 318 K | T = 328 K | T = 338 K | T = 348 K |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| Diazepam | A | −10,284.10 | −9803.55 | −91.95 | 119.65 | −10,015.7 |
| | B | −425.33 | −303.74 | −292.14 | −390.54 | −378.942 |
| | C | 373.26 | −17.45 | 77.00 | 121.00 | −17.958 |
| | *AARD* | 4.46 | 4.86 | 4.64 | 4.30 | 5.19 |
| | *Radj* | 0.991 | 0.991 | 0.992 | 0.992 | 0.991 |
| Alprazolam | A | −56,900 | −48,650 | −86,546 | −45,091 | – |
| | B | 86,017 | 77,409 | 114,991 | 73,637 | – |
| | C | 10,221 | 1041 | 10,221 | 1021 | – |
| | *AARD* | 5.02 | 10.20 | 8.41 | 4.25 | – |
| | *Radj* | 0.993 | 0.999 | 0.999 | 0.993 | – |

**Table 9**
Parameters of the regular solution model obtained using Eq. 13 ($\delta_s = A + B\rho_{r,supercritical \ CO_2} + CT$) for the desired drugs.

| Drug | Model parameters | T = 308 K | T = 318 K | T = 328 K | T = 338 K | T = 348 K |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| Diazepam | A | −10,762.4 | −22,281.9 | −12,570.3 | −12,358.7 | −10,034 |
| | B | −443.66 | −124,382.0 | −124,370.0 | −542.86 | −531.27 |
| | C | 244.94 | −145.78 | −51.325 | −7.32 | −146.28 |
| | *AARD* | 6.29 | 7.02 | 7.30 | 8.23 | 5.93 |
| | *Radj* | 0.990 | 0.986 | 0.982 | 0.985 | 0.990 |
| Alprazolam | A | 384.82 | 203.32 | −1537.82 | −1069.52 | – |
| | B | 818.87 | 496.5 | 56.413 | 5.26 | – |
| | C | −20.57 | −17.38 | −9.18 | −10.04 | – |
| | *AARD* | 6.29 | 7.55 | 8.41 | 8.87 | – |
| | *Radj* | 0.995 | 0.992 | 0.975 | 0.981 | – |

*Fig. 2. Comparison of experimental data with the regular solution model results obtained using Eq. 10.*
*Fig. 3. Comparison of experimental data with the regular solution model results obtained using Eq. 11.*
*Fig. 4. Comparison of experimental data with the regular solution model results obtained using Eq. 12.*
*Fig. 5. Comparison of experimental data with the regular solution model results obtained using Eq. 13.*

### 5.2. Regular solution model

The adjustable parameters of the regular solution model ($A$, $B$, and $C$) along with the *AARD* and *Radj* values are listed in **Tables 6–9**. Notably, the $\delta_s$ expression from Eq. 12 provides the best fit to the experimental results, as demonstrated by the mean *AARD* values of 4.69 for diazepam and 6.97 for alprazolam, along with the mean *Radj* values of 0.991 and 0.996 for diazepam and alprazolam, respectively.

Specific linear relationships derived:
$$ k_{ij} = -0.002T + 0.696 \qquad l_{ij} = -0.0024T + 0.773 \tag{27} $$
$$ k_{ij} = -0.0068T + 2.662 \qquad l_{ij} = -0.0072T + 2.579 \tag{28} $$

### 5.3. Machine learning

#### 5.3.1. GPR and KNN

The results derived from the hybrid machine learning models, specifically GPR and KNN, demonstrate their effectiveness in predicting the solubility of diazepam and alprazolam in supercritical CO$_2$, as outlined in **Table 10**.

**Table 10**
Results of two drugs solubility prediction using GPR and KNN models.

| Model | Drug | R$^2$ | RMSE | AARD |
| :--- | :--- | :--- | :--- | :--- |
| GPR | Diazepam | 0.999 | 0.20364 | 2.57 |
| KNN | Diazepam | 0.999 | 0.14563 | 2.88 |
| GPR | Alprazolam | 0.998 | 0.31580 | 2.00 |
| KNN | Alprazolam | 0.999 | 0.12390 | 3.12 |

*Fig. 6. Comparison of actual vs. predicted values using the GPR and KNN models for diazepam (a and b) and alprazolam (c and d).*
*Fig. 7. Experimental data solubility compared to data calculated with the GPR and KNN models.*

#### 5.3.2. MLP model

In this research, a multilayer perceptron-based neural network approach has been employed to estimate the solubility functions. The network has undergone training with various algorithms and an extensive array of experimental datasets. The training algorithms utilized and the corresponding *AARD* results are presented in **Table 11**.

**Table 11**
The different training algorithm for MLP network in term of AARD for diazepam and alprazolam.

| Number of hidden neurons | Training algorithm | AARD (total) |
| :--- | :--- | :--- |
| 12 | Levenberg–Marquardt backpropagation | 8.92 |
| 15 | Levenberg–Marquardt backpropagation | 4.24 |
| 18 | Levenberg–Marquardt backpropagation | 3.55 |
| 21 | BFGS quasi-Newton backpropagation | 5.83 |
| 24 | Levenberg–Marquardt backpropagation | 4.94 |
| 19 | BFGS quasi-Newton backpropagation | 5.32 |
| 21 | BFGS quasi-Newton backpropagation | 8.2 |
| 25 | Levenberg–Marquardt backpropagation | 7.71 |
| 23 | BFGS quasi-Newton backpropagation | 4.89 |
| 22 | Bayesian Regularization backpropagation | 6.02 |

**Table 12**
The matrices of weights and biases within the context of a MLP network in relation to diazepam and alprazolam.

| Weight | Bias |
| :--- | :--- |
| 0.015301 | 0.288644 | 0.602701 | 0.876044 | 1.190101 | 3.777101 |
| −0.015 | 0.286197 | 0.5724 | −0.873597 | 1.1598 | −3.7468 |
| 0.036567 | 0.288709 | −0.623967 | 0.298691 | −1.211367 | 3.798367 |
| −0.04715 | 0.9814 | 0.540252 | 1.5688 | −9.127652 | −3.714652 |
| −0.29715 | 0.2874 | −0.290252 | 0.8748 | 0.877652 | 3.464652 |

*Fig. 8. The scatter plots for comparative analysis between the experimental data and the data generated by the MLP neural network at various stages.*
*Fig. 9. MSE of MLP model at different epochs for the optimal network.*

The MLP model demonstrated an excellent fit across all steps of the dataset evaluation. The correlation coefficients ($R^2$) achieved were 0.99991, 0.99966, 0.99808 and 0.99954 for the Levenberg-Marquardt algorithm.

#### 5.3.3. Feature importance analysis

To address the need for feature importance analysis, we conducted a comprehensive evaluation of the input features’ contributions to the solubility predictions using the MLP, GPR, and KNN models. The input variables included temperature (T), pressure (P), acentric factor ($\omega$), and melting temperature (Tm).

**Table 13**
Feature importance analysis for solubility prediction.

| Feature | MLP (CWA) | GPR (Kernel Coefficient) | KNN (Permutation Importance) | Average Contribution (%) |
| :--- | :--- | :--- | :--- | :--- |
| Temperature (T) | 44.2 % | 46.5 % | 44.8 % | 45.0 ± 1.3 |
| Pressure (P) | 34.7 % | 33.9 % | 36.1 % | 34.9 ± 1.1 |
| Acentric factor ($\omega$) | 12.8 % | 11.3 % | 11.9 % | 12.0 ± 0.7 |
| Melting point (T$_m$) | 8.3 % | 8.3 % | 7.2 % | 8.0 ± 0.6 |

**Table 14**
Model performance metrics across parameter ranges.

| Parameter | MLP (AARD%) | GPR (AARD%) | KNN (AARD%) |
| :--- | :--- | :--- | :--- |
| Low T (308 K) | 3.2 | 2.9 | 3.5 |
| High T (348 K) | 4.1 | 3.8 | 4.3 |
| Low P (120 bar) | 4.5 | 4.2 | 5.0 |
| High P (355 bar) | 2.7 | 2.5 | 3.1 |
| High $\omega$ (0.98) | 6.9 | 6.5 | 7.2 |
| Low $\omega$ (0.96) | 5.1 | 4.8 | 5.4 |

### 5.4. Comparison of the models

*Fig. 10. Comparison between thermodynamic models and machine learning approaches in the context of correlating the solubility of diazepam and alprazolam in supercritical fluids.*

This section compares the accuracy of different models used to correlate and predict the solubility of diazepam and alprazolam in supercritical CO$_2$. As shown in Fig. 10, among the thermodynamic approaches, the SRK model exhibits the highest correlative accuracy for alprazolam, while the regular solution model with Eq. 12 for $\delta_s$ performs best for diazepam.
Furthermore, it is noteworthy that the machine learning models, specifically MLP, GPR and KNN, exhibited remarkable predictive capabilities for the solubility of both drugs.

### 5.5. Proposed new model

To assess the proposed new model, an analysis of variance (ANOVA) was conducted on the experimental solubility data of 15 different drugs, as reported in the literature (Table 15), using 427 data points. The ANOVA results for the new model confirm its superiority and demonstrate that the model can correlate the experimental solubility data with satisfactory accuracy.

**Table 15**
The ANOVA results of proposed model.

| Name of drugs | AARD% | Radj | F value |
| :--- | :--- | :--- | :--- |
| Erlotinib Hydrochloride [55] | 6.1 | 0.9998 | 1776.74 |
| Chloroquine [20] | 6.7 | 0.9989 | 6544.74 |
| Pazopanib hydrochloride [29] | 28.9 | 0.2922 | 263.74 |
| Palbociclib [61] | 17.7 | 0.6898 | 632.74 |
| Sitagliptin [57] | 16.2 | 0.952 | 104.74 |
| Exemestane [62] | 16.3 | 0.9847 | 232.74 |
| Rivaroxaban [54] | 23.5 | 0.8428 | 44.14 |
| carvedilol [63] | 5 | 0.9967 | 1075.74 |
| Sodium Valproate [43] | 12.7 | 0.9803 | 209.74 |
| Mebeverine hydrochloride [5] | 19.3 | 0.9327 | 112.74 |
| Amantadine [9] | 9.7 | 0.9943 | 1594.74 |
| Gemifloxacin [36] | 13.7 | 0.9568 | 99.54 |
| Flufenamic acid | 5.7 | 0.9859 | 398.74 |
| Famotidine [13] | 5.2 | 0.997 | 1545.74 |
| Levetiracetam [64] | 5.8 | 0.9904 | 568.74 |
| zolpidem [39] | 7.6 | 0.9762 | 97.74 |
| Aspirin [65] | 6.1 | 0.9998 | 1776.74 |

## 6. Conclusion

Determining the solubility of pharmaceutical compounds in supercritical CO$_2$ is essential for designing supercritical processes in the pharmaceutical industry. This study focuses on the theoretical analysis of the solubility of two benzodiazepine family drugs, diazepam and alprazolam, in supercritical CO$_2$. A comparison of the obtained results with previously published experimental solubility data confirms that all the models are suitable for evaluating the solubility of these drugs in supercritical CO$_2$. The SRK model yielded mean *AARD* values of 10.36 for diazepam and 3.15 for alprazolam. Similarly, the regular solution model, employing a specific expression for the solubility parameter, closely matched the experimental data, with mean *AARD* values of 4.69 for diazepam and 6.97 for alprazolam. The intelligent model demonstrated its capability to predict experimental solubility measurements of the both drugs in pure supercritical CO$_2$, achieving an *AARD* of 3.55 and an *Radj* of 0.99954.

**CRediT authorship contribution statement**
*   **Enwa Felix Oghenemaro:** Conceptualization, Methodology, Validation, Writing – original draft.
*   **Tawfeeq Alghazali:** Data curation, Formal analysis, Investigation, Software, Visualization.
*   **Subasini Uthirapathy:** Supervision, Methodology, Investigation.
*   **Hardik Doshi:** Writing – original draft, Software.
*   **Irfan Ahmad:** Writing – original draft, Funding acquisition.
*   **K.N. Raja Praveen:** Software, Methodology.
*   **Anirudh Gupta:** Writing – review & editing, Software.
*   **Deeksha Verma:** Validation, Software, Methodology.
*   **Abhinav Kumar:** Writing – review & editing, Formal analysis.
*   **Ahmed Hjazi:** Writing – review & editing, Writing – original draft.

**Declaration of competing interest**
The authors declare that they have no known competing financial interests or personal relationships that could have appeared to influence the work reported in this paper.

**Acknowledgments**
The authors extend their appreciation to University Higher Education Fund for funding this research work under Research Support Program for Central labs at King Khalid University through the project number CL/PAT/10.

**Data availability**
Data will be made available on request.

## References

[1] K.T. Savjani, A.K. Gajjar, J.K. Savjani, Drug solubility: importance and enhancement techniques, ISRN Pharm. 2012 (2012) 195727.
[2] A.A. Noyes, W.R. Whitney, The rate of solution of solid substances in their own solutions, J. Am. Chem. Soc. 19 (12) (1897) 930–934.
[3] W.Z. Ostwald, Ostwald ripening theory, Chem. Phys. 34 (1900) 495–503.
[4] N. Saadati Ardestani, M. Amani, A numerical approach to determine the optimal condition of the gas anti-solvent supercritical process for nanoparticles production, Sci. Rep. 12 (1) (2022) 11652.
[5] S.A. Sajadian, et al., Measurement and Modeling of the solubility of Mebeverine hydrochloride in supercritical carbon dioxide, Chem. Eng. Technol. 47 (5) (2024) 811–821.
[6] N. Esfandiari, et al., Solubility measurement of verapamil for the preparation of developed nanomedicines using supercritical fluid, Sci. Rep. 13 (1) (2023) 17089.
[7] N. Saadati Ardestani, M. Amani, S.A. Sajadian, Phenomenological modeling of supercritical fluid extraction of oil from Elaeagnus angustifolia seeds, J. Appl. Res. Med. Aromatic Plants 35 (2023) 100468.
[8] S. Sadeghi, M. Amani, Co-doped triel–pnicogen graphene as metal-free catalyst for CO oxidation: role of multi-center covalency, J. Mol. Model. 25 (3) (2019) 77.
[9] F. Arabgol, et al., Nanomedicine formulation using green supercritical processing: experimental solubility measurement and theoretical investigation, Chem. Eng. Technol. 47 (2023) 318–326.
[10] S.M. Hazaveie, G. Sodeifian, N. Saadati Ardestani, Micro and nanosizing of tamsulosin drug via supercritical CO2 antisolvent (SAS) process, J. CO2 Utilization 84 (2024) 102847.
[11] M. Mirzaie, et al., Experimental measurement and thermodynamic/intelligent modeling of yellow 2 G solubility in supercritical carbon dioxide with/without co-solvent, Chem. Eng. Res. Des. 207 (2024) 160–180.
[12] M. Amani, N. Saadati Ardestani, S.A. Sajadian, Production of dye nanoparticles via a supercritical gas anti-solvent process and optimisation of the process conditions, Color. Technol. 139 (6) (2023) 703–718.
[13] N. Saadati Ardestani, et al., Solubility of famotidine in supercritical carbon dioxide: experimental measurement and thermodynamic modeling, J. Supercrit. Fluids 201 (2023) 106031.
[14] G. Sodeifian, et al., Determination of gefitinib hydrochloride anti-cancer drug solubility in supercritical CO2: evaluation of sPC-SAFT EoS and semi-empirical models, J. Taiwan Inst. Chem. Eng. 161 (2024) 105569.
[15] S. Ali Sajadian, et al., Experimental analysis and thermodynamic modelling of lenalidomide solubility in supercritical carbon dioxide, Arab. J. Chem.15 (2022) 103821.
[16] R.S. Alwi, et al., Experimental study and thermodynamic modeling of clonazepam solubility in supercritical carbon dioxide, Fluid Phase Equilib. 574 (2023) 113880.
[17] M. Amani, et al., Solubility measurement of the fludrocortisone acetate in supercritical carbon dioxide: experimental and modeling assessments, J. Supercrit. Fluids 190 (2022) 105752.
[18] M.A.S. Abourehab, et al., Laboratory determination and thermodynamic analysis of alendronate solubility in supercritical carbon dioxide, J. Mol. Liq. 367 (2022) 120242.
[19] M. Amani, N. Saadati Ardestani, Investigation of the solubility of anticancer drugs in the supercritical solvent for development of innovative drug delivery systems; artificial intelligence paradigms (MLP-ANN) and thermodynamic correlations, J. Mol. Liq. 394 (2024) 123701.
[20] N.S. Ardestani, et al., Theoretical and experimental study on chloroquine drug solubility in supercritical carbon dioxide via the thermodynamic, multi-layer perceptron neural network (MLPNN), and molecular modeling, Arab. J. Chem. 15 (12) (2022) 104371.
[21] G. Sodeifian, et al., Determination of regorafenib monohydrate (colorectal anticancer drug) solubility in supercritical CO2: experimental and thermodynamic modeling, Heliyon 10 (8) (2024) e29049.
[22] A. Rojas, et al., Solubility of oxazepam in supercritical carbon dioxide: experimental and modeling, Fluid Phase Equilib. 585 (2024) 114165.
[23] K. Venkatesan, et al., Experimental - theoretical approach for determination of metformin solubility in supercritical carbon dioxide: thermodynamic modeling, Case Stud. Therm. Eng. 41 (2023) 102649.
[24] Y. Yamini, J. Hassan, S. Haghgo, Solubilities of some nitrogen-containing drugs in supercritical carbon dioxide, J. Chem. Eng. Data 46 (2) (2001) 451–455.
[25] S.A. Sajadian, et al., Solubility measurement and correlation of alprazolam in carbon dioxide with/without ethanol at temperatures from 308 to 338 K and pressures from 120 to 300 bar, J. Chem. Eng. Data 69 (4) (2024) 1718–1730.
[26] G. Soave, Equilibrium constants from a modified Redlich-Kwong equation of state, Chem. Eng. Sci. 27 (6) (1972) 1197–1203.
[27] J.-S. Cheng, M. Tang, Y.-P. Chen, Correlation of solid solubility for biological compounds in supercritical carbon dioxide: comparative study using solution model and other approaches, Fluid Phase Equilib. 194-197 (2002) 483–491.
[28] L.L. Williams, J.B. Rubin, H.W. Edwards, Calculation of Hansen solubility parameter values for a range of pressure and temperature conditions, including the supercritical fluid region, Ind. Eng. Chem. Res. 43 (16) (2004) 4967–4972.
[29] G. Sodeifian, et al., Solubility of pazopanib hydrochloride (PZH, anticancer drug) in supercritical CO2: experimental and thermodynamic modeling, J. Supercrit. Fluids 190 (2022) 105759.
[30] J. Marrero, R. Gani, Group-contribution based estimation of pure component properties, Fluid Phase Equilib. 183-184 (2001) 183–208.
[31] G. Sodeifian, et al., Experimental data and thermodynamic modeling of solubility of azathioprine, as an immunosuppressive and anti-cancer drug, in supercritical carbon dioxide, J. Mol. Liq. 299 (2020) 112179.
[32] G. Sodeifian, F. Razmimanesh, S.A. Sajadian, Solubility measurement of a chemotherapeutic agent (imatinib mesylate) in supercritical carbon dioxide: assessment of new empirical model, J. Supercrit. Fluids 146 (2019) 89–99.
[33] G. Sodeifian, et al., Experimental and thermodynamic analyses of supercritical CO2-solubility of minoxidil as an antihypertensive drug, Fluid Phase Equilib. 522 (2020) 112745.
[34] Y. Yu, C. Sun, W. Jiang, A comprehensive study of pharmaceutics solubility in supercritical solvent through diverse thermodynamic and hybrid machine learning approaches, Int. J. Pharm. 664 (2024) 124579.
[35] G. Sodeifian, et al., Determination of the solubility of the repaglinide drug in supercritical carbon dioxide: experimental data and thermodynamic Modeling, J. Chem. Eng. Data 64 (12) (2019) 5338–5348.
[36] F. Arabgol, et al., Experimental and thermodynamic investigation of gemifloxacin solubility in supercritical CO2 for the production of nanoparticles, J. Supercrit. Fluids 206 (2024) 106165.
[37] A.J. Obaidullah, A.A. Almehizia, Analysis experimental and modeling of the solubility of an antiepileptic drug, levetiracetam, in supercritical solvent, J. Mol. Liq. 390 (2023) 123065.
[38] S.A. Sajadian, N.S. Ardestani, A. Jouyban, Solubility of montelukast (as a potential treatment of COVID -19) in supercritical carbon dioxide: experimental data and modelling, J. Mol. Liq. 349 (2022) 118219.
[39] Z. Alhuwaymil, et al., Measurement and Modeling of zolpidem solubility in supercritical carbon dioxide: effect of two cosolvents, J. Chem. Eng. Data 69 (5) (2024) 1966–1983.
[40] A. Immirzi, B. Perini, Prediction of density in organic crystals, Acta Crystallogr. A 33 (1) (1977) 216–218.
[41] C.-Y. Hsu, et al., Comprehensive study of medications solubility in supercritical CO2 with and without CO-solvent; laboratory, theoretical, and intelligent approaches, J. Mol. Liq. 411 (2024) 125765.
[42] W.C. Edmister, Applied Hydrocarbon Thermodynamics, Part 4: Compressibility Factors and Equations of State, Gulf Publishing Company, 1961.
[43] G. Sodeifian, et al., Prediction of solubility of sodium valproate in supercritical carbon dioxide: experimental study and thermodynamic Modeling, J. Chem. Eng. Data 65 (4) (2020) 1747–1760.
[44] D. Mackay, et al., Vapor-pressure correlations for low-volatility environmental chemicals, Environ. Sci. Technol. 16 (10) (1982) 645–649.
[45] S. Verheyen, et al., Determination of partial solubility parameters of five benzodiazepines in individual solvents, Int. J. Pharm. 228 (1) (2001) 199–207.
[46] C.M. Wassvik, et al., Molecular characteristics for solid-state limited solubility, J. Med. Chem. 51 (10) (2008) 3035–3039.
[47] M.A. Khan, et al., Study of baclofen solubility in supercritical CO2 with and without cosolvents: experimental analysis, thermodynamic evaluation, and machine learning methods, J. Chem. Eng. Data,70 (2) (2025) 953–971.
[48] Y. Zhang, X. Xu, Machine learning bioactive compound solubilities in supercritical carbon dioxide, Chem. Phys. 550 (2021) 111299.
[49] M. Soleimani Lashkenari, A. KhazaiePoul, Application of KNN and semi-empirical models for prediction of polycyclic aromatic hydrocarbons solubility in supercritical carbon dioxide, Polycycl. Aromat. Compd. 37 (5) (2017) 415–425.
[50] S.M. Alshahrani, et al., Application of CO2 supercritical fluid to optimize the solubility of Oxaprozin: development of novel machine learning predictive models, Molecules (2022) 27.
[51] A. Zhu, et al., Political optimizer with interpolation strategy for global optimization, PLoS One 16 (2021) e0251204.
[52] J. Dong, et al., A hybrid greedy political optimizer with fireworks algorithm for numerical and engineering optimization problems, Sci. Rep. 12 (1) (2022) 13243.
[53] J.D. Van der Waals, Over de Continuiteit Van Den Gas-en Vloeistoftoestand (On the Continuity of the Gas and Liquid State), University of Leiden, 1873.
[54] M. Askarizadeh, et al., Binary and ternary approach of solubility of rivaroxaban for preparation of developed nano drug using supercritical fluid, Arab. J. Chem. 17(4) (2024) 105707.
[55] M. Bazaei, et al., Measurement and thermodynamic modeling of solubility of erlotinib hydrochloride, as an anti-cancer drug, in supercritical carbon dioxide, Fluid Phase Equilib. 573 (2023) 113877.
[56] N. Esfandiari, S. Ali Sajadian, Solubility of Lacosamide in supercritical carbon dioxide: an experimental analysis and thermodynamic modeling, J. Mol. Liq. 360 (2022) 119467.
[57] N.S. Ardestani, et al., Experimental and modeling of solubility of sitagliptin phosphate, in supercritical carbon dioxide: proposing a new association model, Sci. Rep. 13 (1) (2023) 17506.
[58] N.S. Ardestani, N.Y. Majd, M. Amani, Experimental measurement and thermodynamic Modeling of capecitabine (an anticancer drug) solubility in supercritical carbon dioxide in a ternary system: effect of different cosolvents, J. Chem. Eng. Data 65 (10) (2020) 4762–4779.
[59] N. Saadati Ardestani, M. Amani, L. Moharrery, Determination of anthraquinone violet 3RN solubility in supercritical carbon dioxide with/without co-solvent: experimental data and modeling (empirical and thermodynamic models), Chem. Eng. Res. Des. 159 (2020) 529–542.
[60] G. Sodeifian, et al., Experimental investigation and modeling of the solubility of oxcarbazepine (an anticonvulsant agent) in supercritical carbon dioxide, Fluid Phase Equilib. 493 (2019) 160–173.
[61] G. Sodeifian, et al., Solubility of palbociclib in supercritical carbon dioxide from experimental measurement and Peng–Robinson equation of state, Sci. Rep. 13 (1) (2023) 2172.
[62] B. Luo, et al., Experimental validation and modeling study on the drug solubility in supercritical solvent: case study on exemestane drug, J. Mol. Liq. 377 (2023) 121517.
[63] S.A. Shojaee, et al., Experimental investigation and modeling of the solubility of carvedilol in supercritical carbon dioxide, J. Supercrit. Fluids 81 (2013) 42–47.
[64] Y. Alghazwani, et al., Investigating the thermal enhancement of levetiracetam solubility in the ternary system of supercritical carbon dioxide and ethanol, J. Mol. Liq. 411 (2024) 125692.
[65] Z. Huang, et al., Solubility of aspirin in supercritical carbon dioxide with and without acetone, J. Chem. Eng. Data 49 (5) (2004) 1323–1327.