# download_dataset.py
import kagglehub, os, shutil

print("→ Mulai download dataset dari KaggleHub ...")
path = kagglehub.dataset_download("agungmrf/indonesian-sign-language-bisindo")
print("📂 Dataset ditempatkan di:", path)

# cari folder root yang punya 'train'
def find_dataset_root(p):
    for root, dirs, files in os.walk(p):
        if 'train' in dirs:
            return root
    return p

dataset_root = find_dataset_root(path)
print("📁 Dataset root yang dipakai:", dataset_root)

target = "dataset_kaggle"
if os.path.exists(target):
    print("→ Menghapus folder target lama:", target)
    shutil.rmtree(target)

print("→ Menyalin dataset ke:", target)
shutil.copytree(dataset_root, target)
print("✅ Selesai. Dataset tersedia di:", os.path.abspath(target))
