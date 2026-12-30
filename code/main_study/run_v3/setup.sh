set -e
if [ -f dl/ollama.zip ]; then unzip -q -o dl/ollama.zip -x '*cuda*' '*rocm*' '*vulkan*' '*mlx*' -d ollama; ./ollama/ollama.exe --version 2>&1 | tail -1; rm dl/ollama.zip; fi
sha256sum reranker/model.safetensors | grep d9e3e081faff1eefb84019509b2f5558fd74c1a05a2c7db22f74174fcedb5286
if ls dl/torch*.whl; then sha256sum dl/torch*.whl | grep f2f1c68c7957ed8b6b56fc450482eb3fa53947fb74838b03834a1760451cf60f; fi
while tasklist | grep -q "^python.exe"; do sleep 5; done      # the earlier pip must end first
P="./env/Scripts/python -m pip install -q --no-cache-dir --retries 20 --timeout 60"
$P -r code/ragbench/requirements.txt httpx transformers sentencepiece protobuf safetensors
if ls dl/torch*.whl; then $P dl/torch*.whl; rm dl/torch*.whl; fi
./env/Scripts/python -m pip check; ./env/Scripts/python -m pip freeze > env_freeze.txt; grep -iE "bm25|numpy|scipy|transf|httpx|torch|requests" env_freeze.txt
./env/Scripts/python -c "import torch;print(torch.__version__,torch.cuda.is_available(),torch.cuda.get_device_name(0))"
df -h /i | tail -1; echo SETUP_OK
