# Customer Intelligence & Segmentation System Using K-Means Clustering

Mall customer segmentation with K-Means, Elbow Method, Silhouette Score, PCA and business interpretation.

## Team
- Malaika Zahoor (FA24B1-CS-072)
- Tehreem Fayyaz (FA24B1-CS-086)
- Shiza Bibi (FA24B1-CS-066)
- Zukha Saeed (FA24B1-CS-101)
- Rimsha Ulfat (FA24B1-CS-063)

Instructor: Dr Nausheen Saba. Fatima Jinnah Women University.

The dashboard has 14 sections, including a New Customer Predictor, bulk CSV segmentation, a K-Means live demo,
persona cards and a 3D cluster view. `data/sample_new_customers.csv` holds made-up test rows for the upload page.

## Result
K = 6 (highest silhouette score, 0.428). PCA keeps 77.6% of variance in 2D.

## Elbow K = 4 versus Silhouette K = 6
Both are real results. The elbow rule looks only at compactness and changes with the tested range; the silhouette
score also considers separation. The final model follows the silhouette rule. See the report for the full analysis.

## Structure
    main.py              run the full pipeline
    app.py               Streamlit dashboard
    data/                Mall_Customers.csv (200 rows)
    src/                 preprocessing, clustering, evaluation, PCA, business analysis, charts
    outputs/             result CSV files, summary and saved model (created by main.py)
    visualizations/      15 charts and 3 formula images (created by main.py)
    project_report.md    report (also .docx)
    presentation.pptx    slides
    viva_questions.md    viva preparation

## Setup in PyCharm on Windows 11
1. Install Python 3.12 or 3.13 from python.org and tick "Add python.exe to PATH".
2. Extract the ZIP. In PyCharm choose File > Open and select the `Customer_Intelligence_System` folder
   (the folder that contains `main.py`).
3. File > Settings > Project > Python Interpreter > Add Interpreter > Add Local Interpreter >
   Virtualenv (new, `.venv`). Menu wording differs slightly between PyCharm versions.
4. Open the Terminal inside PyCharm (Alt+F12) and run:

       pip install -r requirements.txt

## Run
    python main.py
    streamlit run app.py

The dashboard opens at http://localhost:8501. Stop it with Ctrl+C.
Use `streamlit run app.py` in the terminal; the green Run button on app.py will not start the dashboard.

## Troubleshooting
- `streamlit is not recognized`: use `python -m streamlit run app.py`.
- `No module named src`: run commands from the project folder.
- PowerShell blocks environment activation: use a Command Prompt terminal in PyCharm.

## Dataset
Mall Customer Segmentation Data:
https://www.kaggle.com/datasets/vjchoudhary7/customer-segmentation-tutorial-in-python
The included copy was taken from the public GitHub repository
https://github.com/roma-glushko/kaggle-mall-customer-segmentation and matches the copies in two other repositories.
It is a small teaching dataset. Check the terms on its Kaggle page before redistributing it.

## Tested with
Linux, Python 3.13, with the exact library versions pinned in requirements.txt.
Not tested on Windows 11 or inside PyCharm. The code uses pathlib paths and UTF-8, so it is designed to be portable.
Changing library versions may change results slightly; if so, update the numbers in the report and slides.
The dashboard and `outputs/` recalculate automatically. The report and slides are static documents.
