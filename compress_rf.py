import joblib
from pathlib import Path

for p in Path("models").rglob("RF/model.joblib"):

    old_size = p.stat().st_size / 1024**2

    model = joblib.load(p)

    output = p.with_name("model_compressed.joblib")

    joblib.dump(model, output, compress=3)

    new_size = output.stat().st_size / 1024**2

    print(f"\n{p.parent}")
    print(f"Before: {old_size:.2f} MB")
    print(f"After:  {new_size:.2f} MB")
    print(f"Reduced: {100*(1-new_size/old_size):.2f}%")

    del model