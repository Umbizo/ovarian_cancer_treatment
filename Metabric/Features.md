**Ramzi Masri**

**UMBIZO**

Breast Cancer Cohort predictive features and target variables dictionary

Data Source:

Breast Cancer (METABRIC, Nature 2012 & Nat Commun 2016) (2509 samples) <https://datacatalog.mskcc.org/dataset/11457>

Cleaning and Processing:

529 samples were missing several columns, so we dropped those rows. We also dropped columns that were either redundant or were also missing a large chunk of information to where it could cause unwanted noise in analysis. 

**On the next page is a list of every feature in the METABRIC Dataset, and a description of them. The features and target variables marked in red are those that were kept after cleaning and processing. I also explain for each unkept feature why I did not keep them.**

**For modeling, I one hot encoded categorical features. However this list are the original decoded features.**

\
\
\
\
\
\
\
\
\
\
\
\
\
\
\
\


**Study and sample metadata**

|                       |        |                                                                                                               |
| --------------------- | ------ | ------------------------------------------------------------------------------------------------------------- |
| Column                | Type   | Meaning                                                                                                       |
| Cancer Type           | String | The broad cancer category (all breast cancer). No predictive value since every row is the same.               |
| Cancer Type Detailed  | String | The more specific tumor type, such as invasive ductal or lobular carcinoma. Some Predictive Value             |
| Sex                   | String | Patient sex (nearly all female). Unkept due to combining it with another feature to create the ICD10 feature. |
| Cohort                | Number | The recruitment cohort or collection batch within METABRIC. It can encode center or era differences.          |

\


**Patient characteristics (candidate predictors)** 

|                            |        |                                                                                                               |
| -------------------------- | ------ | ------------------------------------------------------------------------------------------------------------- |
| Column                     | Type   | Meaning                                                                                                       |
| Age at Diagnosis           | Number | Patient age when the cancer was diagnosed.                                                                    |
| Inferred Menopausal State  | String | Pre- or post-menopausal status, likely inferred from age and not directly recorded. Unkept due to redundancy. |

\


**Tumor and pathology features (candidate predictors)**

|                                |        |                                                                                                                                                                                                                              |
| ------------------------------ | ------ | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Column                         | Type   | Meaning                                                                                                                                                                                                                      |
| Oncotree Code                  | String | Unique identifier assigned to a specific cancer or tumor type within the OncoTree classification system. Removed due to redundancy with “Cancer Type Detailed”                                                               |
| ICD10                          | String | ICD10 diagnostic coding, derived from “Primary Tumor Laterality” and “Sex”. The reason I’m keeping this derived feature instead of keeping those 2 features is because ICD10 is a very common feature to identify diagnosis. |
| Tumor Size                     | Number | Size of the tumor in millimeters.                                                                                                                                                                                            |
| Tumor Stage                    | Number | The stage category, unkept due since it’s essentially from tumor size and extent.                                                                                                                                            |
| Lymph nodes examined positive  | Number | The number of lymph nodes found to contain cancer.                                                                                                                                                                           |
| Neoplasm Histologic Grade      | Number | The grade (1 to 3) describing how abnormal the tumor cells look and how fast they grow.                                                                                                                                      |
| Tumor Other Histologic Subtype | String | The histologic type, such as ductal/NST, lobular, mixed, or mucinous. Removed because it is nearly identical to Cancer Type Detailed (feature weights are identical and therefore it is redundant)                           |
| Cellularity                    | String | The proportion of the sample that is tumor cells (for example low, moderate, high).                                                                                                                                          |
| Primary Tumor Laterality       | String | Whether the tumor was in the left or right breast. Unkept due to combining it with another feature to create the ICD10 feature.                                                                                              |
| Nottingham prognostic index    | Number | A composite prognostic score, higher means worse prognosis. Unkept since it’s derived from tumor size, lymph node stage, and grade.                                                                                          |

\


**Receptor status and molecular subtype (candidate predictors)** 

|                              |          |                                                                                                                                                                                 |
| :--------------------------: | -------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
|            Column            | Type     | Meaning                                                                                                                                                                         |
|          ER Status           | String   | Estrogen receptor status (positive or negative).                                                                                                                                |
|  ER status measured by IHC   | String   | ER status from immunohistochemistry staining, the standard clinical test. Unkept because it’s redundant                                                                         |
|          PR Status           | String   | Progesterone receptor status (positive or negative).                                                                                                                            |
|         HER2 Status          | String   | HER2 status (positive or negative).                                                                                                                                             |
| HER2 status measured by SNP6 | String   | HER2 status inferred from copy-number data (SNP6 array) instead of the clinical test. Unkept because it’s redundant.                                                            |
|  3-Gene classifier subtype   | String   | A subtype assigned from expression of ER, HER2, and proliferation-related genes. Removed because of many missing values and it’s derived from existing features.                |
| Pam50 + Claudin-low subtype  |   String | The intrinsic molecular subtype (Luminal A, Luminal B, HER2-enriched, Basal-like, Normal-like) and the claudin-low group.                                                       |
|     Integrative Cluster      | String   | One of the ten METABRIC-defined subgroups based on copy-number and expression patterns, each with distinct outcomes. Unkept due to redundancy with Pam50 and receptor statuses. |

\


**Treatment and surgery (candidate predictors)** 

|                         |        |                                                                                               |
| ----------------------- | ------ | --------------------------------------------------------------------------------------------- |
| Column                  | Type   | Meaning                                                                                       |
| Chemotherapy            | String | Whether the patient received chemotherapy (Yes or No). Convertible to boolean                 |
| Hormone Therapy         | String | Whether the patient received endocrine therapy (such as tamoxifen or an aromatase inhibitor). |
| Radio Therapy           | String | Whether the patient received radiotherapy. (Yes or No). Convertible to boolean                |
| Type of Breast Surgery  | String | Mastectomy or breast-conserving surgery.                                                      |

\


**Outcomes (targets features)**

|                               |        |                                                                                                                                                          |
| ----------------------------- | ------ | -------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Column                        | Type   | Meaning                                                                                                                                                  |
| Overall Survival (Months)     | Number | Time from diagnosis to death or last follow-up.                                                                                                          |
| Overall Survival Status       | String | Whether the patient died (event) or was alive at last contact (censored).                                                                                |
| Patient's Vital Status        | String | Living, Died of Disease, or Died of other Causes. Overlaps with Overall Survival Status but not removed because you could choose either or for modeling. |
| Relapse Free Status           | String | Whether the cancer recurred.                                                                                                                             |
| Relapse Free Status (Months)  | String | Time to recurrence, or to last follow-up if none.                                                                                                        |
