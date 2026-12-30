g(){ for i in $(seq 1 60); do curl -sfL -C - --retry 5 --retry-all-errors --connect-timeout 20 --speed-limit 1000 --speed-time 60 -o "$2" "$1" && return 0; sleep 5; done; echo "FAILED $1"; return 1; }
g https://github.com/ollama/ollama/releases/download/v0.32.15/ollama-windows-amd64.zip dl/ollama.zip &
mkdir -p ollama_models/blobs ollama_models/manifests/registry.ollama.ai/library/bge-m3
curl -s --retry 5 -H "Accept: application/vnd.docker.distribution.manifest.v2+json" https://registry.ollama.ai/v2/library/bge-m3/manifests/latest -o ollama_models/manifests/registry.ollama.ai/library/bge-m3/latest
for d in $(grep -o 'sha256:[0-9a-f]\{64\}' ollama_models/manifests/registry.ollama.ai/library/bge-m3/latest); do g https://registry.ollama.ai/v2/library/bge-m3/blobs/$d ollama_models/blobs/${d/:/-}; done
wait; sha256sum ollama_models/blobs/* ollama_models/manifests/registry.ollama.ai/library/bge-m3/latest; ls -la dl
