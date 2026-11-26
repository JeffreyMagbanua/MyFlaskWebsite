AUTO MPG + GOOGLE COLAB NOTEBOOK DASHBOARD

1) Install Python 3.10 or newer.
2) Open a terminal in this folder.
3) Install dependencies:
   pip install -r requirements.txt
4) Start the app:
   streamlit run app.py
5) Open the local URL shown in the terminal (usually http://localhost:8501).

GOOGLE COLAB NOTEBOOKS
- In Colab, choose File > Download > Download .ipynb.
- Open Notebook Studio in the app and upload the .ipynb file.
- The app displays saved markdown, code (optional), text, tables and images/plots contained in notebook outputs.
- Click Run notebook to execute it locally and refresh its outputs. You can upload supporting CSV/data files too.
- Download executed notebook saves the run outputs back into an .ipynb file.

IMPORTANT
Running a notebook executes its Python code on your computer with the permissions of the account running Streamlit. Only run notebooks you trust. Colab-only features such as google.colab.drive.mount may not work locally and may need editing. Some notebook dependencies may need to be installed separately. The app does not silently replace notebook results with its own calculations: saved outputs are displayed as saved, and a new run displays the newly executed outputs.

AUTO MPG DASHBOARD
The original Auto MPG dashboard is preserved. Upload an Auto MPG CSV in the sidebar to use the Dashboard, Dataset Preview, Data Visualization, Descriptive Analytics, MPG Prediction and Model Comparison sections.
