"""Deploy folder deploy/ ke Hugging Face Space (tanpa git CLI).
  set HF_TOKEN=hf_xxx            (Windows)   /   export HF_TOKEN=hf_xxx  (Linux/Mac)
  python tools/deploy_hf.py USERNAME NAMA_SPACE
"""
import os, sys
from huggingface_hub import HfApi
if len(sys.argv) != 3 or not os.environ.get('HF_TOKEN'):
    sys.exit("Pemakaian: set HF_TOKEN lalu python tools/deploy_hf.py USERNAME NAMA_SPACE")
user, space = sys.argv[1], sys.argv[2]
repo = f"{user}/{space}"
root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
api = HfApi(token=os.environ['HF_TOKEN'])
api.create_repo(repo, repo_type='space', space_sdk='docker', exist_ok=True, private=False)
api.upload_folder(folder_path=os.path.join(root, 'deploy'), repo_id=repo, repo_type='space',
                  commit_message='Deploy aplikasi ke HF')
print("Space :", f"https://huggingface.co/spaces/{repo}")
print("App   :", f"https://{user.lower()}-{space.lower()}.hf.space")
