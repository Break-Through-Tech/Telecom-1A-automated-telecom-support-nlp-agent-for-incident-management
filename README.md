# AI Studio Challenge Project - NLP Agent for Incident Management
# TelcoTriage - Verizon

---

### 👥 **Team Members**

**Example:**

| Name             | GitHub Handle | Contribution                                                             |
|------------------|---------------|--------------------------------------------------------------------------|
| Akhila Mahidhara  | @akhilaM24    | 	Data exploration, visualization, project coordination, model selection, model training and optimization, AI agent development, LLM integration, Streamlit application development      |
| Zara Raza        | @zrzraz       | Data preprocessing, feature engineering, data validation, class weighting, model evaluation, performance analysis, error analysis, results interpretation, research documentation                |
| Aura Wilson        | @       |                                                                                                                                              |

---

## 🎯 **Project Highlights**

- Developed TelcoTriage, a hybrid AI-powered telecom customer-support agent through the Break Through Tech AI Studio program in partnership with Verizon, combining machine learning, rule-based decision-making, and generative AI.
- Conducted exploratory data analysis and preprocessing on 76,404 customer-support tweets, producing a cleaned and deduplicated modeling dataset of 23,820 tweets.
- Trained and evaluated three supervised machine learning models using TF-IDF, selecting Logistic Regression and improving its validation macro F1 score from 96.8% to 98.9% through class weighting.
- Achieved 80% classification accuracy and a 79.6% macro F1 score on 3,000 separate test tweets, exceeding Verizon's 70% accuracy target by 10 percentage points.
- Integrated Qwen 2.5 3B, Ollama, and smolagents into an interactive Streamlit application supporting response generation, urgency scoring, ticket creation, batch processing, and confidence-based escalation, which flagged 16% of test requests for human review.
---

## 👩🏽‍💻 **Setup and Installation**

### Prerequisites

- Python 3 and pip
- Git
- Ollama (optional, for AI-generated customer-support responses)
- Google Colab (for data exploration and model experimentation)

### 1. Clone the Repository

```bash
git clone https://github.com/Break-Through-Tech/Telecom-1A-automated-telecom-support-nlp-agent-for-incident-management.git

cd Telecom-1A-automated-telecom-support-nlp-agent-for-incident-management
```

### 2. Create a Virtual Environment

```bash
python -m venv .venv
```

Activate the virtual environment:

**macOS/Linux:**

```bash
source .venv/bin/activate
```

**Windows (PowerShell):**

```powershell
.\.venv\Scripts\Activate.ps1
```

### 3. Install Dependencies

Install the required Python libraries using the provided `requirements.txt` file.

```bash
python -m pip install -r requirements.txt
```

The main dependencies include pandas, NumPy, scikit-learn, joblib, Matplotlib, Streamlit, smolagents, LiteLLM, and pytest.

### 4. Access the Dataset

The original dataset is available through Kaggle:

[Customer Support on Twitter](https://www.kaggle.com/datasets/thoughtvector/customer-support-on-twitter)

Our project uses telecom-specific classification labels provided by our Verizon Challenge Advisor.

The modeling dataset was cleaned, filtered, deduplicated, and divided into training and validation datasets. A separate dataset of 3,000 tweets was used for test evaluation.

The original Kaggle dataset alone does not contain the project-specific classification labels.

### 5. Load or Train the Classification Model

The application uses a trained Logistic Regression classifier and TF-IDF vectorizer stored in the `models/` directory.

If the trained model artifacts are unavailable, run the model training script after obtaining the required labeled datasets:

```bash
python train_model.py
```

### 6. Configure Ollama (Optional)

To enable AI-generated customer-support responses, install Ollama from:

[https://ollama.com/download](https://ollama.com/download)

Download the Qwen 2.5 3B language model:

```bash
ollama pull qwen2.5:3b
```

If Ollama is not already running, start its local server:

```bash
ollama serve
```

The agent connects to Ollama at `http://localhost:11434`.

If Ollama is unavailable, the application automatically uses template-based responses. Classification, urgency scoring, ticket generation, and confidence-based escalation remain available.

### 7. Run the Streamlit Application

From the repository's root directory, execute:

```bash
streamlit run app.py
```

Open the application in your browser:

[http://localhost:8501](http://localhost:8501)

### 8. Use the Application

The application supports two modes:

**Single Tweet Analysis**

- Enter a customer-support message or select a provided example.
- View the predicted category, confidence score, and urgency level.
- Review the suggested customer-support response and generated support ticket.
- Identify requests flagged for human review.

**Batch CSV Processing**

- Upload a CSV file containing a `text` column.
- Include an optional `label` column to evaluate classification accuracy.
- Review classification results, urgency distributions, and escalation rates.
- Download the processed results as a CSV file.

### 9. Run Automated Tests

Execute the project's automated test suite:

```bash
python -m pytest
```

The test suite evaluates components of the customer-support agent.


---

## 🏗️ **Project Overview**

TelcoTriage is an AI-powered telecom customer-support agent developed as part of the Break Through Tech AI Studio program in partnership with Verizon. Throughout the Fall 2026 semester, our team, Telecom 1A, worked under the guidance of our Verizon Challenge Advisor, who provided industry context and feedback throughout the development process.

Our objective was to develop an NLP-based system capable of automatically classifying customer-support requests, determining their urgency, generating response drafts, creating structured support tickets, and flagging uncertain cases for human review.

The system classifies customer requests into five categories:

- Billing & Payment
- Network & Connectivity
- Device & Technical Support
- Account & Plan Management
- Cancellation & Retention

Telecommunication companies receive large volumes of customer-support requests, making manual classification and prioritization time-consuming. Incorrect routing can also result in customers being transferred between departments and repeatedly explaining their concerns.

Our solution explores how traditional machine learning, generative AI, and human-in-the-loop decision-making can streamline customer-support workflows, reduce manual triage, and help support teams prioritize urgent customer concerns.

Verizon established a classification accuracy target of 70% for the project.

### Business Value

TelcoTriage demonstrates the potential to:

- Reduce unnecessary transfers by identifying the appropriate support category from the customer's initial message.
- Prioritize urgent customer concerns using automated urgency scoring.
- Reduce repetitive work by generating response drafts and structured support tickets.
- Direct uncertain classification predictions to human reviewers.
- Support high-volume customer-service workflows through batch processing.

These benefits represent potential operational improvements demonstrated through prototype testing rather than measured outcomes from a live customer-support environment.

---

## Project Approach

| Phase | Milestone | Key Activities |
|---|---|---|
| September | Data Exploration & Preprocessing | Exploratory data analysis, category filtering, text normalization, class imbalance analysis, deduplication, and dataset splitting |
| October | Model Training & Evaluation | TF-IDF feature extraction, class weighting, training three classification models, comparative evaluation, and model selection |
| November | AI Agent Development | Model integration, confidence-based escalation, urgency scoring, generative AI response drafting, ticket creation, and Streamlit development |
| Final Evaluation | Testing & Analysis | Batch evaluation on 3,000 test tweets, class-level error analysis, confidence analysis, challenging-message testing, and identification of limitations |

## 📊 **Data Exploration**

### Dataset

We utilized Kaggle's Customer Support on Twitter dataset, with telecom-specific classification labels provided by our Challenge Advisor.

The dataset included customer-support messages directed toward five telecommunications providers:

- Verizon
- AT&T
- T-Mobile
- Sprint
- Spectrum

| Dataset Characteristic | Description |
|---|---|
| Original training-source dataset | 76,404 records |
| General / Other records removed | 52,476 |
| Filtered dataset | 23,928 tweets |
| Duplicate cleaned messages removed | 108 |
| Final modeling dataset | 23,820 tweets |
| Training dataset | 19,056 tweets |
| Validation dataset | 4,764 tweets |
| Separate test dataset | 3,000 tweets |
| Data format | CSV |
| Data type | Unstructured text with categorical labels |
| Target classes | Five customer-support categories |

We removed the General / Other category to focus on the five customer-support categories relevant to our project objective.

### Exploratory Data Analysis (EDA)

We conducted exploratory data analysis using Python and pandas to understand the dataset's structure, identify data quality issues, and examine the distribution of customer-support categories.

Our analysis included:

- Examining missing values, data types, and malformed records.
- Analyzing class distributions and identifying class imbalances.
- Examining recurring keywords and customer concerns.
- Identifying duplicate and highly similar customer messages.
- Analyzing message lengths across customer-support categories.
- Examining differences in customer concerns across telecommunications providers.
- Investigating temporal patterns in customer-support requests.
- Evaluating the relevance and potential bias of existing classification labels.
- Comparing characteristics of the modeling and test datasets.

### Class Distribution

Following the removal of General / Other, the dataset contained the following distribution:

| Category | Tweet Count | Percentage |
|---|---:|---:|
| Device & Technical Support | 10,387 | 43.41% |
| Network & Connectivity | 6,085 | 25.43% |
| Billing & Payment | 3,088 | 12.91% |
| Account & Plan Management | 2,619 | 10.95% |
| Cancellation & Retention | 1,749 | 7.31% |

Device & Technical Support was approximately six times more prevalent than Cancellation & Retention.

This imbalance informed our decision to incorporate class weighting during model training and evaluate performance using macro-averaged metrics rather than relying solely on accuracy.

### Data Preprocessing

We developed a reusable text preprocessing function to standardize customer messages and remove unnecessary noise.

Our preprocessing steps included:

- Decoding HTML entities using `html.unescape()`.
- Removing user mentions and URLs.
- Converting text to lowercase.
- Removing apostrophes while preserving contractions as single tokens.
- Removing unnecessary punctuation and special characters.
- Normalizing whitespace.
- Filtering irrelevant classification categories.
- Preserving both original and cleaned customer messages.
- Checking for empty messages following preprocessing.
- Removing duplicate cleaned messages before dataset splitting.

No customer messages became empty following preprocessing. We removed 108 duplicate cleaned messages, leaving 23,820 records for model development. No conflicting classification labels were identified among these duplicates.

The same preprocessing function was subsequently incorporated into the AI agent to ensure consistency between model training and incoming customer requests.

### Dataset Splitting and Data Leakage Prevention

We performed an 80/20 stratified training and validation split using a fixed random seed of 42 to maintain class distributions and ensure reproducibility.

The separate 3,000-tweet test dataset contained 600 tweets from each of the five customer-support categories.

We verified that no tweet IDs or exact cleaned messages appeared across the training, validation, and test datasets.

The TF-IDF vectorizer and class weights were fitted or calculated exclusively using training data.

### Data Challenges

Several challenges influenced our approach:

- Uneven distribution of customer-support categories.
- Duplicate or highly similar customer messages.
- Informal language, abbreviations, and inconsistent formatting.
- Ambiguous requests that could belong to multiple categories.
- Potential bias introduced by keyword-based classification labels.
- Differences in message length and class distribution between modeling and test datasets.

Our analysis found that approximately 86–96% of tweets within each training-source category contained obvious category-specific keywords, suggesting that keyword-based labeling may have influenced the dataset.

This finding became particularly important when interpreting the difference between validation and test performance.

### EDA Visualizations

#### Target Class Distribution

![Target Class Distribution](target_distribution.png)

Device & Technical Support represents 43.41% of the filtered dataset, while Cancellation & Retention represents only 7.31%. This class imbalance informed our decision to incorporate balanced class weights during model training.

#### Keyword Overlap Across Categories

![Keyword Overlap](keyword_overlap.png)

Between 86% and 96% of tweets contain keywords associated with their assigned category. This suggests potential keyword-based labeling bias, which may contribute to high validation performance and reduced generalization.


## 🧠 **Model Development**

### Models Evaluated

We trained and evaluated three supervised machine learning models for multiclass text classification.

| Model | Purpose |
|---|---|
| Multinomial Naive Bayes | Establish a baseline for text classification without class weighting |
| Logistic Regression | Evaluate a linear classification approach with balanced class weights |
| Random Forest | Evaluate an ensemble-based classification approach with balanced class weights |

Logistic Regression was trained with a maximum of 1,000 iterations and a random state of 42.

Random Forest was configured with 50 decision trees instead of 100 to reduce training time, using a random state of 42.

### Feature Engineering

We implemented Term Frequency-Inverse Document Frequency (TF-IDF) to transform customer-support messages into numerical feature vectors.

TF-IDF assigns weights to words and phrases based on their frequency within individual documents and their relative importance across the dataset.

Our TF-IDF configuration included:

- Unigrams and bigrams (`ngram_range=(1, 2)`).
- Minimum document frequency of two (`min_df=2`).
- Sublinear term-frequency scaling (`sublinear_tf=True`).
- 39,840 extracted numerical features.

To prevent data leakage, the TF-IDF vectorizer was fitted exclusively on the training dataset and subsequently applied to validation and test data without refitting.

### Class Weighting

We calculated balanced class weights using scikit-learn's `compute_class_weight()` function exclusively on the training labels.

| Category | Class Weight |
|---|---:|
| Device & Technical Support | 0.460 |
| Network & Connectivity | 0.788 |
| Billing & Payment | 1.551 |
| Account & Plan Management | 1.824 |
| Cancellation & Retention | 2.734 |

Class weighting assigned greater importance to underrepresented categories during model training.

An initial Logistic Regression experiment compared performance with and without class weighting.

| Metric | Without Class Weights | With Class Weights |
|---|---:|---:|
| Accuracy | 97.5% | 99.1% |
| Macro F1 | 96.8% | 98.9% |
| Cancellation F1 | 93.8% | 98.6% |
| Account Management F1 | 96.1% | 99.2% |

These results supported our decision to apply class weighting to Logistic Regression and Random Forest while retaining Multinomial Naive Bayes as an unweighted baseline.

### Training and Evaluation

Our model development process included:

- An 80/20 stratified training and validation split.
- TF-IDF feature extraction.
- Training-only class weighting.
- Comparative evaluation across three classification models.
- Confusion matrix and normalized confusion matrix analysis.
- Classification report analysis.
- Per-class recall and F1 score evaluation.
- Analysis of frequently misclassified customer-support categories.

We evaluated our models using the following metrics:

- Accuracy
- Macro-averaged precision
- Macro-averaged recall
- Macro-averaged F1 score
- Per-class classification performance

Macro F1 was selected as our primary model selection metric because it assigns equal importance to all five customer-support categories regardless of their representation in the dataset.

Logistic Regression was selected as our final classification model due to its superior validation performance, consistent recall across all five categories, and ability to provide class probability estimates for confidence-based escalation.

### AI Agent Development

After selecting Logistic Regression as our classification model, we integrated it into an AI-powered customer-support agent.

TelcoTriage combines traditional machine learning, rule-based decision-making, and generative AI to support an end-to-end customer-support workflow.

### Agent Workflow

The agent processes customer-support messages through six primary stages:

1. **Text Preprocessing:** Applies the same reusable text-cleaning function used during model training and transforms the cleaned message using the trained TF-IDF vectorizer.

2. **Classification:** Uses Logistic Regression to predict one of the five customer-support categories.

3. **Confidence Evaluation:** Evaluates the predicted classification probability. Requests with confidence below 50% are flagged for human review.

4. **Urgency Scoring:** Applies rule-based logic to determine whether a request has low, medium, or high urgency based on indicators such as outages, repeated issues, frustration, and disruption to customer activities.

5. **Response Generation:** Uses Qwen 2.5 3B, running locally through Ollama and integrated using smolagents, to generate a suggested customer-support reply.

6. **Ticket Creation:** Generates a structured support ticket containing the predicted category, urgency level, issue summary, and recommended next step.

The classification model determines the customer-support category, while the large language model is responsible for response drafting. This separation maintains consistency in classification decisions while enabling more flexible customer-support responses.

A template-based response mechanism was implemented as a fallback when the local language model is unavailable.

### Streamlit Application

We developed an interactive Streamlit application that allows users to:

- Enter individual customer-support messages.
- View predicted categories and confidence scores.
- Examine probability scores across all five categories.
- View urgency classifications.
- Review suggested customer-support replies.
- Generate structured support tickets.
- Identify requests flagged for human review.
- Upload CSV files for batch processing.
- Examine aggregate classification and urgency distributions.

The application supports both individual customer-support requests and large-scale batch evaluation.

### Software Testing

The agent was developed alongside a suite of 65 automated software tests.

We also evaluated the agent through batch testing and manually constructed challenging customer-support messages to examine classification performance and confidence-based escalation.

## Technical Stack

| Technology | Application |
|---|---|
| Python | Data processing, model development, and agent logic |
| pandas | Data manipulation and exploratory data analysis |
| NumPy | Numerical operations and data analysis |
| Matplotlib | Data visualization and model evaluation |
| scikit-learn | Feature extraction, class weighting, model training, and evaluation |
| TF-IDF | Text feature extraction |
| Multinomial Naive Bayes | Baseline classification model |
| Logistic Regression | Final customer-support classification model |
| Random Forest | Ensemble classification model |
| Qwen 2.5 3B | AI-generated customer-support response drafts |
| Ollama | Local large language model execution |
| smolagents | AI agent orchestration |
| Streamlit | Interactive user interface and batch processing |
| Google Colab | Data exploration, model experimentation, and collaborative development |
| GitHub | Version control, documentation, and team collaboration |
| GitHub Issues & Projects | Milestone planning and task management |
---


### Code Highlights

| File | Description |
|---|---|
| [app.py](app.py) | Streamlit interface for individual and batch customer-support analysis. |
| [agent.py](agent.py) | Classification, urgency scoring, response generation, confidence-based escalation, and ticket creation. |
| [preprocess.py](preprocess.py) | Text cleaning and TF-IDF feature transformation. |
| [train_model.py](train_model.py) | Trains the weighted Logistic Regression classifier and saves model artifacts. |
| [requirements.txt](requirements.txt) | Python dependencies required to run the project. |


## 📈 **Results & Key Findings**

### Model Validation Performance

| Model | Accuracy | Macro Precision | Macro Recall | Macro F1 Score |
|---|---:|---:|---:|---:|
| Multinomial Naive Bayes | 69.6% | 91.0% | 47.1% | 51.1% |
| Logistic Regression | 99.1% | 99.0% | 98.9% | 98.9% |
| Random Forest | 96.6% | 98.2% | 94.2% | 96.0% |

Logistic Regression demonstrated the strongest overall validation performance and maintained recall above 98% across all five customer-support categories.

Multinomial Naive Bayes showed a greater tendency to misclassify minority categories as Device & Technical Support, the largest category in the dataset. Its validation recall for Cancellation & Retention was approximately 11%.

Random Forest demonstrated substantially stronger performance than Naive Bayes but remained below Logistic Regression in macro F1 and minority-class recall.

However, the unusually high validation performance may have been influenced by keyword-based labeling patterns shared between the training and validation datasets.

### Final Classification and Agent Evaluation

We evaluated the completed agent using a separate, balanced dataset of 3,000 customer-support tweets excluded from model training.

The dataset was also used during an initial Logistic Regression sanity check in the preprocessing stage.

| Metric | Result |
|---|---:|
| Test dataset size | 3,000 tweets |
| Classification accuracy | 80.0% |
| Macro F1 score | 79.6% |
| Verizon's classification accuracy target | 70.0% |
| Performance above target | 10 percentage points |
| Requests flagged for human review | 16.0% |
| Requests classified as high urgency | Approximately 6% |
| Classification accuracy on non-escalated requests | 83.2% |
| Classification accuracy on escalated requests | 62.9% |
| Automated software tests | 65 |

Our final classification accuracy exceeded Verizon's performance target by 10 percentage points.

These classification metrics evaluate the correctness of predicted customer-support categories. Response quality, urgency accuracy, and overall operational effectiveness require additional evaluation.

### Test Performance by Category

| Customer-Support Category | Test Recall |
|---|---:|
| Device & Technical Support | Approximately 99% |
| Billing & Payment | Approximately 91% |
| Account & Plan Management | Approximately 80% |
| Network & Connectivity | Approximately 66% |
| Cancellation & Retention | Approximately 63% |

The largest classification weaknesses were observed in Network & Connectivity and Cancellation & Retention.

### Error Analysis

Classification accuracy declined from 99.1% on validation data to 80.0% on the separate test dataset.

Our analysis identified several recurring misclassification patterns:

- 150 Network & Connectivity tweets were classified as Device & Technical Support.
- 214 Cancellation & Retention tweets were classified as Billing & Payment or Account & Plan Management.

For example, a customer reporting slow internet after restarting a router may be classified as Device & Technical Support because the message contains device-related terminology.

Similarly, a customer considering switching providers because a competitor offers a lower price may be classified as Billing & Payment due to pricing-related keywords.

These findings suggest that the model relies heavily on category-specific vocabulary and may struggle to distinguish customer intent when multiple categories share similar terminology.

### Confidence-Based Escalation

We implemented a 50% classification confidence threshold to flag uncertain requests for human review.

The agent flagged 16% of the test dataset for human review. Classification accuracy was 83.2% among non-escalated requests compared with 62.9% among escalated requests.

The 20.3-percentage-point difference suggests that confidence-based escalation helps distinguish relatively reliable predictions from more challenging cases.

However, confidence scores do not guarantee prediction correctness, and additional threshold calibration may be necessary.

### Challenging Customer Requests

We additionally evaluated the agent using 20 manually constructed customer-support messages that lacked obvious category-specific keywords.

| Metric | Result |
|---|---:|
| Challenging messages | 20 |
| Correct classifications | 10 |
| Classification accuracy | 50% |
| Requests flagged for human review | 16 |
| Escalation rate | 80% |

These results highlighted the limitations of TF-IDF-based classification when interpreting ambiguous customer concerns without explicit category-specific terminology.

Nevertheless, the escalation mechanism identified many of these challenging requests as requiring additional human review.

### Model Reliability and Class-Level Performance

Our evaluation examined performance across majority and minority customer-support categories.

Class weighting improved Logistic Regression's validation performance, particularly for underrepresented categories such as Cancellation & Retention.

Confidence-based escalation provided an additional mechanism for managing uncertain predictions rather than automatically processing every customer request.

This analysis focused on class-level performance and model reliability. Demographic fairness was not evaluated.

### Key Findings

- Logistic Regression achieved the strongest validation performance among the three evaluated models.
- Class weighting improved classification performance across majority and minority categories.
- High validation accuracy did not necessarily translate into equally high test accuracy.
- Network & Connectivity and Cancellation & Retention were the most challenging categories in the separate test dataset.
- Keyword-based labeling and repeated customer messages may influence evaluation results.
- Confidence-based escalation provides a mechanism for managing uncertain predictions.
- Combining traditional machine learning, generative AI, and rule-based logic enables a more comprehensive customer-support workflow than classification alone.
- The completed prototype exceeded Verizon's classification accuracy target while identifying important opportunities for improving real-world reliability.
---

## 🚀 **Next Steps**

### Current Limitations

Although our classification system exceeded the project performance target, several limitations remain:

- Approximately 86–96% of tweets within each training-source category contain obvious category-specific keywords, suggesting potential keyword-based labeling bias.
- The separate test dataset contains repeated and highly similar customer messages.
- After masking numerical values, only 897 distinct message patterns were identified among the 3,000 test entries.
- Some customer-support requests have ambiguous classification labels and could reasonably belong to multiple categories.
- TF-IDF may struggle to capture contextual meaning, sarcasm, and customer intent when obvious keywords are absent.
- Differences in class distribution and message characteristics between modeling and test datasets may influence evaluation results.
- The separate test dataset was used during an initial modeling sanity check.
- The agent currently supports five predefined customer-support categories.
- Classification confidence thresholds and urgency scoring may require additional calibration.
- Generated responses require further evaluation for factual accuracy, relevance, and consistency.
- The prototype has not been evaluated in a live customer-support environment.

### Future Improvements

#### 1. Improve Dataset Quality and Labeling

- Collect more diverse and independently labeled telecom customer-support data.
- Manually label customer messages that lack obvious category-specific keywords.
- Remove repeated messages within evaluation datasets and identify near-duplicate messages across datasets.
- Establish a new, untouched final evaluation dataset.
- Expand the representation of minority customer-support categories.
- Explore support for messages containing multiple customer concerns.

#### 2. Explore Context-Aware Classification Models

- Experiment with pretrained transformer-based NLP models such as BERT and DistilBERT.
- Explore semantic embeddings to improve contextual understanding.
- Improve classification of ambiguous requests and messages containing overlapping category terminology.
- Optimize confidence thresholds and urgency scoring.
- Explore multilingual customer-support classification.

#### 3. Develop a Customer-Support Dashboard

- Develop a centralized dashboard displaying customer-support queues by category and urgency.
- Allow support staff to review escalated requests and provide classification corrections.
- Collect human feedback on generated response drafts.
- Explore integration with existing customer relationship management (CRM) and ticketing systems.
- Monitor model performance and data drift over time.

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
