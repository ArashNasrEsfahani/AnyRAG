P="./env/Scripts/python -m pip install -q --no-cache-dir"
$P --no-deps dl/torch*.whl && echo TORCH_IN
for i in $(seq 1 15); do $P --retries 1 --timeout 40 sympy networkx jinja2 mpmath setuptools fsspec filelock typing_extensions 2>&1 | grep -v -i "retry\|notice" ; ./env/Scripts/python -m pip check && break; sleep 5; done
./env/Scripts/python -c "import torch;print(torch.__version__,torch.cuda.is_available(),torch.cuda.get_device_name(0));x=torch.ones(3,3,device='cuda').half();print((x@x).sum().item())" && rm dl/torch*.whl && ./env/Scripts/python -m pip freeze > env_freeze.txt
df -h /i | tail -1; echo DONE2
