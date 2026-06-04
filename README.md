# Credit Score Explainer

A machine learning project that predicts credit scores and explains model predictions using SHAP values. The application consists of a FastAPI backend for inference, a Streamlit frontend for interactive exploration, and ML pipelines for training and preprocessing.

## Project Structure

```
credit-score-explainer/
├── app/              # Streamlit frontend
├── backend/          # FastAPI REST API
├── ml/               # Preprocessing and model training scripts
├── models/           # Saved model artifacts (.pkl)
├── data/raw/         # Raw training data
└── tests/            # Backend API tests
```

## Setup

1. **Clone the repository and navigate to the project directory:**

   ```bash
   cd credit-score-explainer
   ```

2. **Create and activate a virtual environment:**

   ```bash
   python -m venv venv

   # Windows
   venv\Scripts\activate

   # macOS / Linux
   source venv/bin/activate
   ```

3. **Install dependencies:**

   ```bash
   pip install -r requirements.txt
   ```

4. **Place raw data in `data/raw/` and train the model:**

   ```bash
   python ml/preprocess.py
   python ml/train_model.py
   ```

5. **Start the backend API:**

   ```bash
   uvicorn backend.main:app --reload
   ```

6. **Start the Streamlit app (in a separate terminal):**

   ```bash
   streamlit run app/app.py
   ```

## Running Tests

```bash
pytest tests/
```

## Environment Variables

Create a `.env` file in the project root for any local configuration (API URLs, secrets, etc.). This file is excluded from version control.
