# Скачать модель GigaAM Multilingual v2 (793 МБ) в папку models и проверить контрольные суммы.
# python get_model.py [папка программы, по умолчанию src]
import hashlib, os, sys, urllib.request

URL = "https://huggingface.co/Gramjr/GigaAM-Multilingual-v2-sherpa-onnx/resolve/6e65549410d0638bb58e03bdb19a282a0f5de644/"
FILES = {"encoder.int8.onnx": "585ae4b58d7b6b3a9da7c6752f67202b34cbf404135cfa07df824de23b392b48",
         "decoder.onnx": "b8485b15e2fa8b77b7d025549ca2a800bc7feacf4fb6dcc364ada2aa34e95a83",
         "joiner.onnx": "1f395c76684655825f62a5f0e08d1edb1c6066333b0f64b730958f3b682506fc",
         "tokens.txt": "0d6873073f5ba056dcd2ecd57654f27ff84c2474c7b399b6d39a9dfecdf533f1"}
folder = os.path.join(sys.argv[1] if len(sys.argv) > 1 else "src", "models", "gigaam-multilingual-v2")


def digest(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


os.makedirs(folder, exist_ok=True)
for name, want in FILES.items():
    path = os.path.join(folder, name)
    if not os.path.exists(path) or digest(path) != want:
        print("качаю", name)
        urllib.request.urlretrieve(URL + name, path + ".part")
        if digest(path + ".part") != want:
            sys.exit(f"{name}: контрольная сумма не совпала")
        os.replace(path + ".part", path)
    print("готово", name)
