"""Where `load_data` reads its remote datasets from: the HuggingFace Hub.

A snapshot is a commit of the dataset repo, and HF_REVISION pins it.  A commit
hash is a promise that the bytes behind it never change.  That is what makes a
snapshot citable, and what lets `backend.py` cache it on disk forever.
"""

# Both lines are rewritten in place by scripts/huggingface_upload.sh, which also
# pushes a date-stamped tag naming the same commit for humans reading the repo
# history.
HF_REPO_ID = 'rcpaffenroth/generatedata'
HF_REVISION = '251469953ae7e6cc50dccd9b9e952c5c2fc35426'  # tag v20260811_170337
