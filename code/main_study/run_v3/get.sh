# resumable downloads (large files kept in run_v3)
g(){ for i in $(seq 1 60); do curl -sfL -C - --retry 5 --retry-all-errors --connect-timeout 20 --speed-limit 1000 --speed-time 60 -o "$2" "$1" && return 0; sleep 5; done; echo "FAILED $1"; return 1; }
B=https://huggingface.co/BAAI/bge-reranker-v2-m3/resolve/main
for f in config.json tokenizer.json tokenizer_config.json special_tokens_map.json sentencepiece.bpe.model; do g $B/$f reranker/$f; done
g "https://download-r2.pytorch.org/whl/cu126/torch-2.9.1%2Bcu126-cp312-cp312-win_amd64.whl" "dl/torch-2.9.1+cu126-cp312-cp312-win_amd64.whl" & 
g $B/model.safetensors reranker/model.safetensors &
wait; ls -la dl reranker
