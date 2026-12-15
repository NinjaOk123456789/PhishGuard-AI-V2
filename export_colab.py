# Run in Colab after mounting Drive
from pathlib import Path
import zipfile
from google.colab import files
root=Path('/content/drive/MyDrive/PhishingV2/full')
with zipfile.ZipFile('/content/PhishGuard_models.zip','w',zipfile.ZIP_DEFLATED) as z:
    for norm in [False,True]:
        for seed in [42,123,2026]:
            for kind in ['RF','XGB','MLP','CNN','BiLSTM','Attention']:
                folder=root/f'{seed}_domain_{norm}'/kind
                names=['model.joblib'] if kind in ['RF','XGB'] else ['best.pt']+(['scaler.npz'] if kind=='MLP' else [])
                for name in names:
                    p=folder/name
                    if not p.is_file(): raise FileNotFoundError(p)
                    z.write(p,'models/'+str(p.relative_to(root)))
files.download('/content/PhishGuard_models.zip')
