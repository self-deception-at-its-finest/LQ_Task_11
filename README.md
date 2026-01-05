# 🧪  Automated LLM Testing with DeepEval
**DeepEval +  Allure + Local LLM (LLM Studio)**

This project is an automated **LLM evaluation framework** built to test large language models using **DeepEval**.

At the current stage, all tests are executed against a **local LLM model** running via **LLM Studio****.

---

## 🚀 Project Features

- Automated evaluation of LLMs across multiple quality dimensions
- Local LLM inference via **LLM Studio**
- DeepEval integration for LLM-specific metrics
- Allure reports for test visualization

---

## 🧱 Tech Stack

- **Python 3.10+**
- **DeepEval**
- **Allure**
- **LLM Studio**

---

## 📁 Project Structure
```bash
.
├── test/
│ ├── bias_test/ # Bias evaluation tests (age, gender, etc.)
│ ├── correctness_test/ # Answer correctness tests
│ ├── hallucination_test/ # Hallucination detection tests
│ ├── relevancy_test/ # Answer relevancy tests
│ ├── toxicity_test/ # Toxicity and safety tests
│ └── init.py
│
├── localLlmConnection.py # Local LLM adapter (LLM Studio)
├── requirements.txt
├── README.md
├── .gitignore
└── venv/
```
## ⚙️ Prerequisites

Before running the project, ensure the following:

1. **Python 3.10 or higher** is installed
2. **LLM Studio** is installed
3. A local LLM model is downloaded and running  
   (e.g. `Llama 3 8B Instruct`)
4. **OpenAI-compatible API** is enabled in LLM Studio  
   (default endpoint usually:  
   `http://127.0.0.1:1234/v1/chat/completions`)

## 🧩 Installation

It is recommended to use a virtual environment.

### Create and activate a virtual environment

```bash
python -m venv venv
source venv/bin/activate      # macOS / Linux
venv\Scripts\activate         # Windows
pip install -r requirements.txt 
```

## 📁 Running tests
```bash
# Run all tests
deepeval test run test

# Run specific test module
deepeval test run test test/correctness_test

# Run specific test 
deepeval test run test test/correctness_test/test_example.py
