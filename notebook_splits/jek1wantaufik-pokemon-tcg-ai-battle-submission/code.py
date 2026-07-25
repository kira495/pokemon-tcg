# Extracted from jek1wantaufik__pokemon-tcg-ai-battle-submission.ipynb
# WARNING: Untrusted third-party code. Review before running.
# Notebook outputs were intentionally omitted.

# %% [notebook cell 1]
import tarfile

with tarfile.open("/kaggle/working/submission.tar.gz", "w:gz") as tar:
    tar.add("/kaggle/input/models/jek1wantaufik/buddy/other/pokemon/1/main.py", arcname="main.py")
    tar.add("/kaggle/input/models/jek1wantaufik/buddy/other/pokemon/1/deck.pkl", arcname="deck.pkl")
    tar.add("/kaggle/input/models/jek1wantaufik/buddy/other/pokemon/1/cg", arcname="cg")

print("Submission package created successfully.")
