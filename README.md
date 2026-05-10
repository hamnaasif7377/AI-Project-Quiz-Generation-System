Project Structure:

        RACE_Project/
        ├── data/
        │   └── raw/
        │       ├── train.csv
        │       ├── val.csv
        │       └── test.csv
        ├── models/
        │   ├── model_a/
        │   │   └── traditional/
        │   │       ├── best_model.pkl
        │   │       ├── vectorizer.pkl
        │   │       ├── lr_model.pkl
        │   │       ├── svm_model.pkl
        │   │       ├── nb_model.pkl
        │   │       └── kmeans.pkl
        │   └── model_b/
        │       └── traditional/
        │           ├── distractor_lr.pkl
        │           ├── distractor_rf.pkl
        │           └── hint_scorer.pkl
        ├── src/
        │   ├── preprocessing.py
        │   ├── model_a_train.py
        │   ├── model_b_train.py
        │   ├── inference.py
        │   └── evaluate.py
        ├── ui/
        │   └── app.py
        ├── notebooks/
        │   └── RACE_Project.ipynb
        ├── requirements.txt
        └── README.md


Setup & Installation

Prerequisites:
Python 3.8 or higher
pip

Step 1 — Clone the repository:
bashgit clone https://github.com/hamnaasif7377/AI-Project-Quiz-Generation-System
cd RACE_Project
Step 2 — Create virtual environment
bashpython -m venv venv

# Windows
venv\Scripts\activate

# macOS / Linux
source venv/bin/activate
Step 3 — Install dependencies
bashpip install -r requirements.txt
Step 4 — Add RACE dataset
Place train.csv, val.csv, and test.csv inside data/raw/.
Download from: RACE Dataset on Kaggle

Running the App
bashstreamlit run ui/app.py
Open your browser at: http://localhost:8501

Training the Models (Optional)
Models are already trained and saved as .pkl files. To retrain from scratch:
bash# Step 1: Preprocess data
python src/preprocessing.py

# Step 2: Train Model A
python src/model_a_train.py

# Step 3: Train Model B
python src/model_b_train.py

# Step 4: Evaluate all models
python src/evaluate.py