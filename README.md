# AI Studio Challenge Project - NLP Agent for Incident Management
# TelcoTriage - Verizon

---

### 👥 **Team Members**

**Example:**

| Name             | GitHub Handle | Contribution                                                             |
|------------------|---------------|--------------------------------------------------------------------------|
| Akhila Mahidara  | @taylornguyen | Data exploration, visualization, overall project coordination, model     |  
|                                  | selection, hyperparameter tuning, model training and optimization        |
| Zara Raza        | @zrzraz       | Data preprocessing, feature engineering, data validation, model          |
|                                  | evaluation, performance analysis, results interpretation                 |

---

## 🎯 **Project Highlights**

**Example:**

 - Developed an NLP classification model using Logistic Regression and TF-IDF to automate telecom customer-support issue classification for industry partner Verizon.
 - Achieved 80% classification accuracy on 3,000 test tweets, exceeding Verizon's 70% performance target and demonstrating the potential to streamline customer-support operations.
 - Generated actionable insights through error analysis, confidence scoring, and class distribution analysis to identify opportunities for improving automated customer-support workflows.
 - Implemented class weighting, confidence-based human escalation, and rule-based urgency scoring to address data imbalance, model reliability, and industry expectations.
 - Achieved 80% classification accuracy on 3,000 test tweets, exceeding Verizon's 70% performance target and demonstrating the potential to streamline customer-support operations.
 - Generated actionable insights through error analysis, confidence scoring, and class distribution analysis to identify opportunities for improving automated customer-support workflows.
 - Implemented class weighting, confidence-based human escalation, and rule-based urgency scoring to address data imbalance, model reliability, and industry expectations.
 -  Co-developed a Streamlit AI agent integrating Qwen 2.5 to automate response generation, ticket creation, and escalation of customer-support requests.

---

## 👩🏽‍💻 **Setup and Installation**

**Provide step-by-step instructions so someone else can run your code and reproduce your results. Depending on your setup, include:**

* How to clone the repository
* How to install dependencies
* How to set up the environment
* How to access the dataset(s)
* How to run the notebook or scripts

---

## 🏗️ **Project Overview**

TelcoTriage is an AI-powered telecom customer-support agent developed as part of the Break Through Tech AI Studio program in partnership with Verizon. Throughout the Fall 2026 semester, our team, Telecom 1A, worked under the guidance of a Verizon data analyst who served as our Challenge Advisor, providing industry context and feedback throughout the development process.

Our objective was to develop an NLP-based system capable of automatically classifying customer-support requests, determining their urgency, generating response drafts, creating support tickets, and escalating complex or uncertain cases for human review.

The system classifies customer requests into five categories:

- Billing and Payment
- Network Connectivity
- Device and Technical Support
- Account and Plan Management
- Cancellation

Telecommunication companies receive large volumes of customer-support requests, making manual classification and prioritization time-consuming. Our solution explores how machine learning and generative AI can streamline customer-support workflows, reduce manual triage, and help support teams prioritize urgent customer concerns while maintaining human oversight.

---

## 📊 **Data Exploration**

### Dataset

We utilized the Customer Support on Twitter dataset available on Kaggle, with telecom-specific classification labels provided by our Challenge Advisor.

- **Original dataset size:** 76,404 tweets
- **Filtered dataset size:** 23,928 tweets
- **Data format:** CSV
- **Data type:** Unstructured text with categorical labels
- **Target classes:** Five customer-support categories

We removed the General/Other category to focus on the five customer-support categories relevant to our project objective.

### Exploratory Data Analysis (EDA)

We conducted exploratory data analysis using Python and pandas to understand the dataset's structure, identify data quality issues, and examine the distribution of customer-support categories.

Our analysis included:

- Examining missing values and data types
- Analyzing class distributions
- Identifying class imbalances
- Examining recurring keywords and customer concerns
- Identifying duplicate and ambiguous customer messages
- Evaluating the relevance of existing classification labels

Our analysis revealed a significant class imbalance. Device and Technical Support accounted for approximately 43% of the filtered dataset, while Cancellation accounted for approximately 7%.

This imbalance informed our decision to incorporate class weighting during model training and evaluate performance using macro-averaged metrics rather than relying solely on accuracy.

### Data Preprocessing

We developed a text preprocessing pipeline to standardize customer messages and remove unnecessary noise.

Our preprocessing steps included:

- Removing user mentions and URLs
- Converting text to lowercase
- Cleaning HTML entities
- Removing unnecessary punctuation
- Filtering irrelevant categories
- Transforming text into numerical features using TF-IDF

### Data Challenges

Several challenges influenced our approach:

- Uneven distribution of customer-support categories
- Duplicate or highly similar customer messages
- Informal language, abbreviations, and inconsistent formatting
- Ambiguous requests that could belong to multiple categories
- Potential bias introduced by keyword-based classification labels

---

## 🧠 **Model Development**

### Models Evaluated

We trained and evaluated three supervised machine learning models for multiclass text classification.

| Model | Purpose |
|---|---|
| Multinomial Naive Bayes | Establish a baseline for text classification |
| Logistic Regression | Evaluate a linear classification approach with class weighting |
| Random Forest | Evaluate an ensemble-based classification approach |

### Feature Engineering

We implemented Term Frequency-Inverse Document Frequency (TF-IDF) to transform customer-support messages into numerical feature vectors.

TF-IDF assigns weights to words based on their frequency within individual documents and their relative importance across the dataset.

To prevent data leakage, the TF-IDF vectorizer was fitted exclusively on the training data and subsequently applied to the validation data.

### Training and Evaluation

Our model development process included:

- An 80/20 training and validation split
- TF-IDF feature extraction
- Class weighting for Logistic Regression and Random Forest
- Comparative evaluation across three classification models
- Confusion matrix and classification report analysis
- Evaluation of performance across majority and minority classes
- Final evaluation using 3,000 held-out test tweets

We evaluated our models using the following metrics:

- Accuracy
- Macro-averaged precision
- Macro-averaged recall
- Macro-averaged F1 score
- Per-class classification performance

Logistic Regression was selected as our final classification model due to its strong validation performance and ability to classify both majority and minority categories.

### AI Agent Development

After selecting our classification model, we integrated it into an AI-powered customer-support agent.

The agent combines traditional machine learning, rule-based decision-making, and generative AI to support an end-to-end customer-support workflow.

The system performs the following operations:

1. Receives and preprocesses a customer-support message.
2. Predicts the customer-support category using Logistic Regression.
3. Evaluates the classification confidence.
4. Determines the urgency of the customer request.
5. Generates a customer-support response draft using Qwen 2.5.
6. Creates a structured support ticket.
7. Routes low-confidence cases for human review.

A classification confidence threshold of 50% was implemented to determine when a request should be escalated for human review.

We also implemented template-based response generation as a fallback mechanism.

### Technical Stack

| Technology | Application |
|---|---|
| Python | Data processing, model development, and agent logic |
| pandas | Data manipulation and exploratory data analysis |
| scikit-learn | Feature extraction, model training, and evaluation |
| TF-IDF | Text feature extraction |
| Logistic Regression | Customer-support classification |
| Qwen 2.5 | AI-generated customer-support response drafts |
| Ollama | Local large language model execution |
| smolagents | AI agent orchestration |
| Streamlit | Interactive user interface |
| Google Colab | Model experimentation and collaborative development |
| GitHub | Version control and team collaboration |

---

## 📈 **Results & Key Findings**

### Model Validation Performance

| Model | Accuracy | Macro Precision | Macro Recall | Macro F1 Score |
|---|---:|---:|---:|---:|
| Multinomial Naive Bayes | 69.6% | 91.0% | 47.1% | 51.1% |
| Logistic Regression | 99.1% | 99.0% | 98.9% | 98.9% |
| Random Forest | 96.6% | 98.2% | 94.2% | 96.1% |

Logistic Regression demonstrated the strongest overall validation performance and maintained more consistent classification performance across the five customer-support categories.

Naive Bayes and Random Forest showed a greater tendency to misclassify minority categories as Device and Technical Support, the largest category in the dataset.

However, the high validation performance may have been influenced by keyword-based labeling and repeated patterns within the dataset. Therefore, final agent performance was evaluated separately using held-out test data.

### Final AI Agent Performance

After completing development, we froze the agent and evaluated its performance on 3,000 held-out customer-support tweets.

| Metric | Result |
|---|---:|
| Test dataset size | 3,000 tweets |
| Classification accuracy | 80% |
| Macro F1 score | 79.6% |
| Verizon's accuracy target | 70% |
| Performance above target | 10 percentage points |
| Requests escalated for human review | 16% |
| Requests classified as high urgency | 6% |
| Accuracy on non-escalated requests | 83% |
| Accuracy on escalated requests | 63% |
| Automated software tests | 65 |

Our final agent exceeded Verizon's classification accuracy target by 10 percentage points, demonstrating the potential of combining traditional machine learning with generative AI and human-in-the-loop decision-making.

### Model Reliability and Class-Level Performance

We evaluated performance across all five customer-support categories to understand how class imbalance influenced classification outcomes.

Class weighting helped address the underrepresentation of minority categories, particularly Cancellation.

Additionally, our confidence-based escalation mechanism allowed the agent to identify uncertain predictions and route them for human review rather than automatically processing every request.

The higher accuracy observed among non-escalated requests suggests that confidence-based routing can help distinguish relatively reliable predictions from more challenging cases.

This analysis focused on class-level performance and reliability. Demographic fairness was not evaluated.

### Challenging Customer Requests

We additionally evaluated the agent using 20 challenging customer-support messages that lacked obvious category-specific keywords.

- Classification accuracy: 50%
- Requests escalated for human review: 16 out of 20

These results highlighted the model's limitations when interpreting ambiguous language and customer concerns without explicit keywords.

However, the escalation mechanism successfully identified many of these challenging requests as requiring additional human review.

### Key Findings

- Logistic Regression provided the strongest validation performance among the three models evaluated.
- Class weighting helped address imbalanced customer-support categories.
- High validation accuracy did not necessarily translate into equally high final test accuracy.
- Keyword-based labeling and duplicate messages may influence model evaluation.
- Confidence-based escalation provides a mechanism for managing uncertain predictions.
- Combining machine learning, generative AI, and rule-based logic enables a more comprehensive customer-support workflow than classification alone.

---

## 🚀 **Next Steps**

### Current Limitations

Although our AI agent exceeded the project performance target, several limitations remain:

- The dataset contains duplicate or highly similar customer messages.
- Only 897 distinct sentences were identified among the 3,000 final test entries.
- Keyword-based labeling may introduce bias and inflate validation performance.
- TF-IDF may struggle to capture contextual meaning, sarcasm, and ambiguous customer concerns.
- The agent currently classifies requests into five predefined categories.
- The confidence threshold may require additional calibration.
- Generated responses require further evaluation for factual accuracy, relevance, and consistency.
- The prototype has not been evaluated in a live customer-support environment.

### Future Improvements

With additional time and resources, we would explore:

- Collecting more diverse and independently labeled telecom customer-support data.
- Removing duplicate messages before splitting datasets.
- Expanding the representation of minority customer-support categories.
- Experimenting with transformer-based NLP models such as BERT and DistilBERT.
- Exploring semantic embeddings to improve contextual understanding.
- Optimizing classification confidence thresholds and urgency scoring.
- Supporting multilingual customer-support requests.
- Evaluating generated responses through human feedback.
- Expanding the agent's ability to handle multi-intent customer requests.
- Exploring integration with existing customer relationship management (CRM) and ticketing systems.
- Monitoring model performance and data drift over time.

These improvements could help increase the system's reliability, scalability, and suitability for real-world customer-support environments.

---

## 📝 **License**

The license for this project is pending confirmation and approval from our Challenge Advisor and relevant project stakeholders.

---

## 📄 **References**

- [Customer Support on Twitter — Kaggle](https://www.kaggle.com/datasets/thoughtvector/customer-support-on-twitter)
- [Break Through Tech](https://www.breakthroughtech.org/)
- [Verizon](https://www.verizon.com/)
- [scikit-learn Documentation](https://scikit-learn.org/stable/)
- [TF-IDF Vectorizer Documentation](https://scikit-learn.org/stable/modules/generated/sklearn.feature_extraction.text.TfidfVectorizer.html)
- [Logistic Regression Documentation](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html)
- [pandas Documentation](https://pandas.pydata.org/docs/)
- [Qwen 2.5](https://github.com/QwenLM/Qwen2.5)
- [Ollama](https://ollama.com/)
- [Hugging Face smolagents](https://github.com/huggingface/smolagents)
- [Streamlit Documentation](https://docs.streamlit.io/)

---

## 🙏 **Acknowledgements**

We would like to thank Break Through Tech for providing us with the opportunity to apply our machine learning knowledge to a real-world industry challenge through the AI Studio program.

We extend our appreciation to Verizon, our industry partner, for providing the project challenge and valuable industry context throughout the semester.

We would especially like to thank:

- **Toby — Challenge Advisor:** For providing industry expertise, project guidance, technical feedback, and support throughout the development process.
- **Srihari — Team Coach:** For supporting our team's collaboration, progress, and professional development throughout AI Studio.
- **Break Through Tech AI Program Staff:** For providing the educational resources, mentorship, and opportunities that made this project possible.

Finally, we would like to acknowledge every member of Team Telecom 1A for their collaboration, dedication, and contributions to the development of TelcoTriage.thers who supported your project.
