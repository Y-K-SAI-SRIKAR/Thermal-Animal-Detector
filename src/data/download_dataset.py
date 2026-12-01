import kagglehub
import shutil
import os

print("Downloading IR-Wildlife dataset...")

path = kagglehub.dataset_download("wangsheng0352/ir-wildlife")

destination = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..", "dataset", "raw")
)

os.makedirs(destination, exist_ok=True)

print("Downloaded dataset location:", path)

for item in os.listdir(path):
    source = os.path.join(path, item)
    target = os.path.join(destination, item)

    if os.path.exists(target):
        if os.path.isdir(source):
            shutil.copytree(source, target, dirs_exist_ok=True)
        else:
            shutil.copy2(source, target)
    else:
        if os.path.isdir(source):
            shutil.copytree(source, target)
        else:
            shutil.copy2(source, target)

print("Dataset successfully copied to:", destination)
