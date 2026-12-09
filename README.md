SupportPulse

SupportPulse is a machine-learning API that classifies English customer-support tickets by support queue and priority.



The project demonstrates an end-to-end NLP workflow: dataset inspection, leakage-safe preparation, baseline evaluation, model comparison, held-out testing, model persistence, FastAPI serving, validation and automated API testing.



Final Results

The selected model combines word and character TF-IDF features with a Linear Support Vector Machine.



Target	Test accuracy	Test macro-F1	Validation macro-F1

Support queue	63.37%	0.6175	0.6424

Priority	67.72%	0.6671	0.6759

Additional results:



High-priority recall: 72.2%

Median model latency: 4.32 ms

P95 model latency: 5.69 ms

Held-out test tickets: 3,544

Automated API tests: 5 passing

Data leakage across splits: 0 exact ticket-body overlaps

Latency was measured locally on 200 tickets and includes both queue and priority prediction. It measures model inference, not full network or API latency.



Problem

Customer-support teams receive messages covering billing, outages, product questions, returns, account problems and other issues. Manually routing every ticket delays responses and can cause urgent requests to be missed.



SupportPulse accepts a ticket subject and body and predicts:



The team or queue that should receive the ticket

The priority level of the ticket

Example input:



{

&#x20; "subject": "Charged twice for my subscription",

&#x20; "body": "I was charged twice for my monthly subscription. Please refund the extra payment as soon as possible."

}

Example output structure:



{

&#x20; "predicted\_queue": "Billing and Payments",

&#x20; "queue\_confidence\_margin": 1.2345,

&#x20; "predicted\_priority": "high",

&#x20; "priority\_confidence\_margin": 0.4567,

&#x20; "model\_type": "word\_char\_tfidf\_linear\_svm"

}

The confidence margin is the difference between the highest and second-highest Linear SVM decision scores. It is not a calibrated probability.



Supported Predictions

Support queues

Billing and Payments

Customer Service

General Inquiry

Human Resources

IT Support

Product Support

Returns and Exchanges

Sales and Pre-Sales

Service Outages and Maintenance

Technical Support

Priority levels

Low

Medium

High

Dataset

The project uses the public Tobi-Bueck/customer-support-tickets dataset.



Dataset page:



https://huggingface.co/datasets/Tobi-Bueck/customer-support-tickets



The original dataset contains:



61,765 tickets

English and German messages

Ticket subjects and bodies

Support queues

Priority labels

Ticket types

Agent answers

Tags

The dataset appears synthetic or generated. Therefore, the reported results demonstrate the engineering and evaluation workflow but should not be interpreted as performance on real company support traffic.



Before commercial or public deployment, the dataset licence and allowed usage must be independently verified from the dataset owner’s current documentation.



Data Preparation

The preparation pipeline performs the following operations:



Keeps English-language tickets

Keeps the 10 selected customer-support queues

Cleans whitespace and escaped line breaks

Removes missing and extremely short ticket bodies

Removes duplicate ticket bodies

Combines subject and body into one model input

Creates stratified training, validation and test splits

Checks for exact text overlap across splits

Prepared dataset

Split	Tickets	Share

Training	16,535	70%

Validation	3,543	15%

Test	3,544	15%

Total	23,622	100%

Random state: 42



Leakage checks

Comparison	Exact overlaps

Training vs validation	0

Training vs test	0

Validation vs test	0

Validation bodies repeated in training	0

The checks prevent identical cleaned tickets from appearing in multiple splits. They do not detect every possible paraphrased or near-duplicate message.



Model Development

Majority-class baselines

The majority model always predicts the most common label.



Target	Accuracy	Macro-F1

Queue	28.90%	0.0448

Priority	39.29%	0.1880

TF-IDF Logistic Regression baselines

Target	Accuracy	Macro-F1

Queue	49.65%	0.5047

Priority	61.11%	0.6027

Candidate comparison

Four configurations were compared on the validation set:



Model	Queue macro-F1	Priority macro-F1

Word TF-IDF + Logistic Regression	0.5047	0.6027

Word TF-IDF + Linear SVM	0.6384	0.6730

Word and character TF-IDF + Logistic Regression	0.4987	0.6030

Word and character TF-IDF + Linear SVM	0.6424	0.6759

The final model was selected using validation macro-F1. The test set was kept untouched until model selection was complete.



Held-Out Test Performance

Queue classification

Queue	Precision	Recall	F1	Support

Billing and Payments	0.84	0.85	0.84	361

Customer Service	0.55	0.61	0.58	533

General Inquiry	0.71	0.47	0.56	51

Human Resources	0.62	0.60	0.61	68

IT Support	0.55	0.56	0.55	424

Product Support	0.60	0.58	0.59	660

Returns and Exchanges	0.56	0.57	0.56	175

Sales and Pre-Sales	0.48	0.56	0.52	107

Service Outages and Maintenance	0.69	0.66	0.68	140

Technical Support	0.69	0.66	0.68	1,025

Overall queue results:



Accuracy: 0.6337

Macro-F1: 0.6175

Weighted F1: 0.63

Priority classification

Priority	Precision	Recall	F1	Support

High	0.71	0.72	0.72	1,398

Low	0.63	0.60	0.62	733

Medium	0.67	0.67	0.67	1,413

Overall priority results:



Accuracy: 0.6772

Macro-F1: 0.6671

Weighted F1: 0.68

High-priority recall: 72.2%

The complete confusion matrices are stored in:



docs/queue\_confusion\_matrix.csv

docs/priority\_confusion\_matrix.csv

Project Structure

supportpulse/

├── app/

│   ├── \_\_init\_\_.py

│   └── main.py

├── data/

│   └── sample\_tickets.csv

├── docs/

│   ├── baseline\_results.json

│   ├── data\_summary.json

│   ├── model\_comparison.json

│   ├── priority\_confusion\_matrix.csv

│   ├── queue\_confusion\_matrix.csv

│   └── test\_results.json

├── models/

│   ├── priority\_model.joblib

│   └── queue\_model.joblib

├── scripts/

│   ├── compare\_models.py

│   ├── evaluate\_test.py

│   ├── inspect\_data.py

│   ├── prepare\_data.py

│   └── train\_baseline.py

├── tests/

│   ├── \_\_init\_\_.py

│   └── test\_api.py

├── .gitignore

├── LICENSE

├── README.md

└── requirements.txt

Processed datasets and trained .joblib files are excluded from Git because they can be regenerated from the scripts.



Local Installation

1\. Clone the repository

git clone https://github.com/Nanthana2311/supportpulse.git

cd supportpulse

2\. Create a virtual environment

Windows:



python -m venv .venv

.venv\\Scripts\\activate

macOS or Linux:



python3 -m venv .venv

source .venv/bin/activate

3\. Install dependencies

python -m pip install --upgrade pip

pip install -r requirements.txt

Reproduce the Project

Run the scripts from the repository root in this order.



1\. Inspect the original dataset

python scripts\\inspect\_data.py

2\. Prepare leakage-safe data splits

python scripts\\prepare\_data.py

This creates:



data/processed/train.csv

data/processed/validation.csv

data/processed/test.csv

3\. Train the baseline models

python scripts\\train\_baseline.py

4\. Compare candidates and save the winning models

python scripts\\compare\_models.py

This creates:



models/queue\_model.joblib

models/priority\_model.joblib

5\. Evaluate the selected models

python scripts\\evaluate\_test.py

The test set should only be used for final evaluation, not repeated model tuning.



Run the API

The trained model files must exist in the models directory before starting the API.



Start the development server:



python -m uvicorn app.main:app --reload

Open the interactive API documentation:



http://127.0.0.1:8000/docs



Health endpoint:



http://127.0.0.1:8000/health



API Endpoints

Method	Endpoint	Purpose

GET	/	Returns API information

GET	/health	Confirms that both models are loaded

POST	/predict	Predicts ticket queue and priority

Prediction request

{

&#x20; "subject": "Unable to access customer portal",

&#x20; "body": "Our team cannot sign in to the account management portal after several attempts. Please investigate the issue."

}

The body must contain between 20 and 10,000 characters. The subject is optional and can contain up to 300 characters.



Tests

Run all automated API tests:



python -m pytest -v

Current result:



5 passed

The tests cover:



Root endpoint

Health endpoint

Valid prediction request

Rejection of an excessively short body

Rejection of a missing body

Technology Stack

Python 3.13

Pandas

scikit-learn

Hugging Face Datasets

TF-IDF

Linear SVM

FastAPI

Pydantic

Uvicorn

pytest

joblib

Key Engineering Decisions

Macro-F1 as the selection metric

The queue labels are imbalanced. Technical Support has substantially more examples than General Inquiry and Human Resources.



Accuracy alone could favour large classes while hiding poor performance on small classes. Macro-F1 gives every class equal weight and was therefore used for model selection.



Word and character features

Word features capture terms and phrases such as “refund”, “charged twice” and “service outage.”



Character features capture partial words, spelling variations and related word forms. Combining both produced the strongest validation macro-F1.



Linear SVM

Linear SVM outperformed Logistic Regression for both targets. It is also efficient for high-dimensional sparse text features.



Its decision scores are not probabilities. The API therefore reports the margin between the two strongest class scores rather than presenting the result as a probability.



Reproducibility

Data preparation uses random state 42.

Model decisions and evaluation results are saved under docs.

Raw processed datasets and trained models can be recreated by running the documented scripts.

The held-out test set was not used for model selection.

Limitations

The source data appears synthetic and may not represent real customer language or operational conditions.

The model supports English tickets only.

Priority is limited to low, medium and high.

Queue macro-F1 is 0.6175, so predictions require human review.

High-priority recall is 72.2%, meaning the model still misses approximately 27.8% of genuinely high-priority tickets.

Similar support categories, including Technical Support, IT Support and Product Support, can be confused.

Exact duplicate removal does not detect every paraphrased or near-duplicate ticket.

Linear SVM margins are not calibrated probabilities.

Local inference latency is not the same as deployed API latency.

No database, authentication, human feedback workflow or production monitoring is included in version 0.1.

SupportPulse should currently be treated as a decision-support prototype, not an autonomous ticket-routing system.



Roadmap

Planned improvements:



Add PostgreSQL ticket and prediction storage

Add a human correction and feedback workflow

Retrieve similar resolved tickets

Retrieve relevant knowledge-base articles

Add source-grounded response suggestions

Add Docker support

Add continuous integration with GitHub Actions

Measure complete API latency

Add drift and prediction-quality monitoring

Deploy a public demonstration

Author

Nanthana S



Portfolio: https://nanthana2311.github.io/

GitHub: https://github.com/Nanthana2311

LinkedIn: https://www.linkedin.com/in/nanthana-sengather-122a1b2a5/

Final-year Computer Science student interested in Machine Learning, Applied AI and production-oriented Python development.

