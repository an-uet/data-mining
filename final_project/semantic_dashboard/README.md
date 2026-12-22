# EVA-AD semantic review
The script is experiments/semantic_dashboard.py. Copy the two semantic_review CSVs into artifacts/main/explanation_v4_benchmark/. Run from repository root. Python 3.8 compatible dependency pins are provided; prefer a separate conda environment to avoid changing detector dependencies.

conda create -n eva_review python=3.10 -y
conda activate eva_review
pip install -r requirements.txt
streamlit run experiments/semantic_dashboard.py --server.address 127.0.0.1 --server.port 8501 -- --out artifacts/main --reviewer reviewer1

From local laptop: ssh -N -L 8501:127.0.0.1:8501 user@YOUR_SERVER (use your actual SSH host/jump settings). Open http://localhost:8501.

Score every criterion then Save rating and Next unreviewed. One browser session per reviewer name; independent reviewers should use distinct names. Scores are atomically saved in semantic_scores/<reviewer>.csv. Reveal results only after all 120 ratings. No holdout evaluation or model inference. Heatmaps are reconstructed, not exact VLM screenshots. Arm masking is partial because supplied evidence differs. Paired intervals are descriptive, conditional on sample and reviewer, unadjusted. No inter-rater reliability analysis is included. Server image paths must be accessible. Never expose this dashboard publicly without authentication.
