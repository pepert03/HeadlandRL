# Project environment on CESGA. Everything lives inside $STORE/HeadlandRL;
# the account's .bashrc is not touched. Usage: source cluster/env.sh
export PROJ=$STORE/HeadlandRL
export PATH=$PROJ/.tools/bin:$PATH
export UV_CACHE_DIR=$PROJ/.tools/uv-cache
export UV_PYTHON_INSTALL_DIR=$PROJ/.tools/uv-python
